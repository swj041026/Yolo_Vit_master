"""
核心推理引擎模块
封装 YOLO 模型加载、图片推理、结果解析与可视化。
支持多种设备（CUDA GPU / CPU），提供丰富的错误处理和结果输出。
"""

import os
import time
import threading
import atexit
from pathlib import Path

import cv2
import numpy as np
import torch

os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ["ULTRALYTICS_SETTINGS_DISABLE"] = "1"

_SETTINGS_TEMP_FILE = str(Path.cwd() / "ultralytics_settings_temp.json")
os.environ["SETTINGS_FILE"] = _SETTINGS_TEMP_FILE


def _cleanup_temp_settings():
    try:
        if os.path.exists(_SETTINGS_TEMP_FILE):
            os.remove(_SETTINGS_TEMP_FILE)
    except OSError:
        pass


atexit.register(_cleanup_temp_settings)

from image_utils import read_image, preprocess_for_display, validate_and_load


def _get_model_search_paths():
    """
    获取模型文件搜索路径列表（跨平台兼容）
    
    优先级：
    1. 环境变量 YOLO_VIT_MODEL_PATH（用户自定义）
    2. 英文标准路径 training_results/
    3. 中文兼容路径 训练结果/（向后兼容）
    4. 项目根目录的预训练模型
    """
    model_paths = []

    custom_path = os.environ.get("YOLO_VIT_MODEL_PATH", "").strip()
    if custom_path:
        model_paths.append(custom_path)

    english_paths = [
        "training_results/improved_stage2_refined/weights/best.pt",
        "training_results/improved_stage2_enhanced/weights/best.pt",
        "training_results/improved_stage2/weights/best.pt",
        "training_results/improved_stage1/weights/best.pt",
        "training_results/baseline_single_stage/weights/best.pt",
    ]

    chinese_compat_paths = [
        "训练结果/improved_stage2_refined/weights/best.pt",
        "训练结果/improved_stage2_enhanced/weights/best.pt",
        "训练结果/improved_stage2/weights/best.pt",
        "训练结果/improved_stage1/weights/best.pt",
        "训练结果/baseline_single_stage/weights/best.pt",
    ]

    pretrained_models = [
        "yolo11s.pt",
        "yolo11n.pt",
    ]

    model_paths.extend(english_paths)
    model_paths.extend(chinese_compat_paths)
    model_paths.extend(pretrained_models)

    return model_paths


MODEL_PATH_CANDIDATES = _get_model_search_paths()

DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45
DEFAULT_IMAGE_SIZE = 640


class InferenceError(Exception):
    pass


def detect_model_path():
    for candidate in MODEL_PATH_CANDIDATES:
        if Path(candidate).exists():
            return str(Path(candidate).resolve())
    raise FileNotFoundError(
        f"未找到任何可用的模型文件。已搜索路径: {MODEL_PATH_CANDIDATES}"
    )


def resolve_model_path(model_path=None):
    if model_path is None:
        return detect_model_path()
    path = Path(model_path)
    if path.exists():
        return str(path.resolve())
    raise FileNotFoundError(f"指定的模型文件不存在: {model_path}")


class InferenceEngine:
    def __init__(self, model_path=None, device=None, lazy_load=True):
        self.model_path = resolve_model_path(model_path)

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = None
        self.class_names = {}
        self.num_classes = 0
        self._loaded = threading.Event()
        self._load_error = None
        self._load_lock = threading.Lock()

        if lazy_load:
            self._load_thread = threading.Thread(target=self._load_model, daemon=True)
            self._load_thread.start()
        else:
            self._load_model()

    def _load_model(self):
        with self._load_lock:
            try:
                from ultralytics import YOLO

                self.model = YOLO(self.model_path)
                self.class_names = self.model.names
                self.num_classes = len(self.class_names)
                print(f"[InferenceEngine] 模型加载成功: {self.model_path}")
                print(f"[InferenceEngine] 设备: {self.device}")
                print(f"[InferenceEngine] 类别数: {self.num_classes}")
                print(f"[InferenceEngine] 类别名称: {self.class_names}")
                self._load_error = None
            except Exception as e:
                self._load_error = InferenceError(f"模型加载失败 ({self.model_path}): {e}")
                print(f"[InferenceEngine] {self._load_error}")
            finally:
                self._loaded.set()

    def wait_until_loaded(self, timeout=None):
        if not self._loaded.wait(timeout=timeout):
            raise InferenceError("模型加载超时，请稍后重试")
        if self._load_error is not None:
            raise self._load_error
        return True

    @property
    def is_loaded(self):
        return self._loaded.is_set() and self._load_error is None

    def predict(self, image_input, conf_threshold=DEFAULT_CONF_THRESHOLD,
                iou_threshold=DEFAULT_IOU_THRESHOLD, image_size=DEFAULT_IMAGE_SIZE):
        self.wait_until_loaded()
        image = validate_and_load(image_input)

        t_start = time.time()
        try:
            results = self.model.predict(
                source=image,
                imgsz=image_size,
                conf=conf_threshold,
                iou=iou_threshold,
                device=self.device,
                verbose=False,
                max_det=300,
                agnostic_nms=False,
                classes=None,
            )
        except Exception as e:
            raise InferenceError(f"模型推理失败: {e}")

        t_infer = time.time() - t_start
        result = results[0]
        return result, image, t_infer

    def parse_detections(self, result):
        detections = []
        if result.boxes is None:
            return detections

        names = result.names
        boxes = result.boxes
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
            conf = float(boxes.conf[i].cpu().numpy())
            cls_id = int(boxes.cls[i].cpu().numpy())
            class_name = names.get(cls_id, f"class_{cls_id}")

            detections.append({
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": round(conf, 4),
                "confidence_pct": round(conf * 100, 2),
                "bbox": xyxy.tolist(),
                "bbox_x1": int(xyxy[0]),
                "bbox_y1": int(xyxy[1]),
                "bbox_x2": int(xyxy[2]),
                "bbox_y2": int(xyxy[3]),
            })

        detections.sort(key=lambda x: x["confidence"], reverse=True)
        return detections

    def draw_boxes(self, image, detections):
        image_copy = image.copy()
        np.random.seed(42)
        colors = np.random.randint(0, 255, size=(self.num_classes, 3), dtype=int).tolist()

        risk_colors = {
            "mel": (0, 0, 255),
            "bcc": (0, 0, 220),
            "scc": (0, 0, 200),
            "akiec": (0, 80, 255),
        }

        for det in detections:
            cls_name = det["class_name"]
            x1, y1, x2, y2 = det["bbox_x1"], det["bbox_y1"], det["bbox_x2"], det["bbox_y2"]

            color = risk_colors.get(cls_name, colors[det["class_id"]])
            label = f"{cls_name} {det['confidence']:.2f}"

            thickness = 3 if det["confidence"] > 0.7 else 2

            cv2.rectangle(image_copy, (x1, y1), (x2, y2), color, thickness)

            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(image_copy, (x1, y1 - th - baseline - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(image_copy, label, (x1 + 3, y1 - baseline - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return image_copy

    def analyze(self, image_input, conf_threshold=DEFAULT_CONF_THRESHOLD,
                iou_threshold=DEFAULT_IOU_THRESHOLD, image_size=DEFAULT_IMAGE_SIZE):
        result, original_image, inference_time = self.predict(
            image_input, conf_threshold, iou_threshold, image_size
        )

        detections = self.parse_detections(result)
        annotated_image = self.draw_boxes(original_image, detections)

        preview_image = preprocess_for_display(original_image)
        annotated_preview = preprocess_for_display(annotated_image)

        return {
            "detections": detections,
            "num_detections": len(detections),
            "original_image": preview_image,
            "annotated_image": annotated_preview,
            "inference_time": round(inference_time, 3),
            "inference_time_ms": round(inference_time * 1000, 1),
            "model_path": self.model_path,
            "device": self.device,
            "class_names": self.class_names,
        }

    def reload_model(self, model_path=None):
        if model_path is not None:
            self.model_path = resolve_model_path(model_path)
        self._loaded.clear()
        self._load_error = None
        self._load_model()
        return self.model_path, self.device


def create_engine(model_path=None, device=None):
    return InferenceEngine(model_path=model_path, device=device)