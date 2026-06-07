import sys
import traceback
sys.path.insert(0, '.')

print("=== disease_info 模块测试 ===")
from disease_info import get_disease_info, DISEASE_INFO
for cls in DISEASE_INFO:
    info = get_disease_info(cls)
    print(f"  {cls}: {info['name_zh']} - 风险: {info['risk_level']}")
    assert 'definition' in info
    assert 'clinical_features' in info
    assert 'causes' in info
print("PASS: disease_info")

print()
print("=== image_utils 模块测试 ===")
import numpy as np
from image_utils import (
    validate_file_extension, validate_file_size, validate_and_load,
    preprocess_for_display, get_image_info, ImageValidationError,
    ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB
)
print(f"  支持格式: {ALLOWED_EXTENSIONS}")
print(f"  最大大小: {MAX_FILE_SIZE_MB}MB")

test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
loaded = validate_and_load(test_img)
assert loaded.shape == (100, 100, 3)
print(f"  numpy加载: {loaded.shape}")

preview = preprocess_for_display(loaded)
assert preview.shape == (100, 100, 3)
print(f"  预处理: {preview.shape}")

info = get_image_info(loaded)
assert info['width'] == 100 and info['height'] == 100
print(f"  图片信息: {info}")

try:
    validate_file_extension('test.xyz')
    print("  FAIL: 应该抛出异常")
except ImageValidationError as e:
    print(f"  格式验证(预期): {e}")

print("PASS: image_utils")

print()
print("=== inference_engine 模块测试 ===")
from inference_engine import InferenceEngine, InferenceError, create_engine, detect_model_path

model_path = detect_model_path()
print(f"  模型路径: {model_path}")

engine = create_engine()
print(f"  设备: {engine.device}")
print(f"  类别: {engine.class_names}")
print("PASS: inference_engine")

print()
print("=== app.py 导入测试 ===")
from app import SkinLesionApp, create_ui
print("PASS: app")

print()
print("=== 全部模块测试通过 ===")