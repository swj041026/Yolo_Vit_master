"""
简单的测试脚本 - 验证项目在虚拟环境中运行
"""
import sys
print("=== YOLO-ViT 项目验证 ===")
print(f"Python 版本: {sys.version}")
print(f"Python 执行路径: {sys.executable}")

try:
    import ultralytics
    print(f"✓ Ultralytics 导入成功, 版本: {ultralytics.__version__}")
except Exception as e:
    print(f"✗ Ultralytics 导入失败: {e}")
    sys.exit(1)

try:
    import gradio
    print(f"✓ Gradio 导入成功, 版本: {gradio.__version__}")
except Exception as e:
    print(f"✗ Gradio 导入失败: {e}")
    sys.exit(1)

try:
    import torch
    print(f"✓ PyTorch 导入成功, 版本: {torch.__version__}")
    print(f"  设备: {'cuda' if torch.cuda.is_available() else 'cpu'}")
except Exception as e:
    print(f"✗ PyTorch 导入失败: {e}")
    sys.exit(1)

try:
    from inference_engine import InferenceEngine
    print(f"✓ InferenceEngine 导入成功")
    
    print("\n尝试加载模型...")
    engine = InferenceEngine()
    print(f"✓ 模型加载成功")
    print(f"  - 模型路径: {engine.model_path}")
    print(f"  - 设备: {engine.device}")
    print(f"  - 类别数: {engine.num_classes}")
    print(f"  - 类别: {engine.class_names}")
except Exception as e:
    print(f"✗ 推理引擎初始化失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n=== 虚拟环境验证成功 ===")
print("\n可以使用以下方式运行项目:")
print("1. Web 应用: python app.py")
print("2. 推理测试: python test_inference.py")
print("3. 模型训练: python train_baseline.py (或其他训练脚本)")
