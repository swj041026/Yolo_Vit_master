# infer.py
from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import json
import torch
import argparse

def get_device():
    if torch.cuda.is_available():
        return '0'
    return 'cpu'

def load_model(model_path):
    print(f"🚀 加载模型: {model_path}")
    return YOLO(model_path)

def run_inference(model, image_path, conf_threshold=0.25, iou_threshold=0.45, device=None):
    if device is None:
        device = get_device()
    print(f"🔍 推理图像: {image_path}")
    results = model.predict(
        source=image_path,
        imgsz=640,
        conf=conf_threshold,
        iou=iou_threshold,
        device=device,
        verbose=False,
        max_det=300,
        agnostic_nms=False,
        classes=None,
        line_width=2,
        show_labels=True,
        show_conf=True,
        save=False
    )
    return results[0]

def visualize_results(image_path, results, save_dir='output'):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    names = results.names
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(9, 3), dtype=int).tolist()

    for box in results.boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        conf = box.conf.cpu().numpy()[0]
        cls_id = int(box.cls.cpu().numpy()[0])
        label = f"{names[cls_id]} {conf:.2f}"
        color = colors[cls_id]

        cv2.rectangle(img, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), color, 2)
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (xyxy[0], xyxy[1]-20), (xyxy[0]+w, xyxy[1]), color, -1)
        cv2.putText(img, label, (xyxy[0], xyxy[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    save_path = Path(save_dir) / "infer_result.png"
    save_path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(save_path), img)
    print(f"✅ 检测结果图已保存: {save_path}")
    return img

def export_results(results, output_json='output/results.json'):
    detections = []
    names = results.names
    for box in results.boxes:
        det = {
            "class_id": int(box.cls.cpu().numpy()[0]),
            "class_name": names[int(box.cls.cpu().numpy()[0])],
            "confidence": float(box.conf.cpu().numpy()[0]),
            "bbox": box.xyxy[0].cpu().numpy().astype(int).tolist()
        }
        detections.append(det)

    Path(output_json).parent.mkdir(exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(detections, f, indent=2, ensure_ascii=False)
    print(f"✅ 检测结果已导出: {output_json}")
    return detections

def main():
    parser = argparse.ArgumentParser(description='YOLO-ViT 皮肤病变检测推理')
    parser.add_argument('--model', type=str, default='yolo11n.pt', help='模型路径 (默认: yolo11n.pt)')
    parser.add_argument('--source', type=str, required=True, help='输入图像路径')
    parser.add_argument('--conf', type=float, default=0.25, help='置信度阈值 (默认: 0.25)')
    parser.add_argument('--iou', type=float, default=0.45, help='IOU 阈值 (默认: 0.45)')
    parser.add_argument('--device', type=str, default=None, help='设备 (默认: 自动检测)')
    parser.add_argument('--output-dir', type=str, default='output', help='输出目录 (默认: output)')
    args = parser.parse_args()

    model = load_model(args.model)
    device = args.device if args.device else get_device()
    results = run_inference(model, args.source, args.conf, args.iou, device)
    visualize_results(args.source, results, args.output_dir)
    detections = export_results(results, f'{args.output_dir}/results.json')

    print("\n📋 检测结果:")
    for det in detections:
        print(f"  {det['class_name']} ({det['confidence']:.2f}): {det['bbox']}")
    print(f"\n🎉 推理完成！共检测到 {len(detections)} 个病变。")

if __name__ == "__main__":
    main()