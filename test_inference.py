import numpy as np
from inference_engine import create_engine
from image_utils import preprocess_for_display

print("=== 端到端推理测试 ===")
engine = create_engine()
print(f"引擎设备: {engine.device}")

test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
result = engine.analyze(test_img, conf_threshold=0.25, iou_threshold=0.45)
print(f"推理耗时: {result['inference_time_ms']}ms")
print(f"检测数量: {result['num_detections']}")
print(f"模型路径: {result['model_path']}")
print(f"输出图片尺寸: {result['annotated_image'].shape}")

if result['num_detections'] > 0:
    for det in result['detections']:
        print(f"  - {det['class_name']}: {det['confidence_pct']}%")

print()
print("=== 端到端推理测试通过 ===")