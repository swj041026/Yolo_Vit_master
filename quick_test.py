#!/usr/bin/env python3
"""
简单测试脚本 - 验证虚拟环境和基本功能
"""
import sys
print("=== 测试虚拟环境 ===")
print(f"Python版本: {sys.version}")
print(f"Python路径: {sys.executable}")

print("\n测试导入...")
try:
    import ultralytics
    print(f"✓ ultralytics 导入成功, 版本: {ultralytics.__version__}")
except Exception as e:
    print(f"✗ ultralytics 导入失败: {e}")

try:
    import gradio
    print(f"✓ gradio 导入成功, 版本: {gradio.__version__}")
except Exception as e:
    print(f"✗ gradio 导入失败: {e}")

try:
    import torch
    print(f"✓ torch 导入成功, 版本: {torch.__version__}")
    print(f"  CUDA可用: {torch.cuda.is_available()}")
except Exception as e:
    print(f"✗ torch 导入失败: {e}")

try:
    from inference_engine import create_engine
    print("\n尝试加载推理引擎...")
    engine = create_engine()
    print("✓ 推理引擎创建成功!")
    print(f"  模型路径: {engine.model_path}")
    print(f"  设备: {engine.device}")
    print(f"  类别数: {engine.num_classes}")
except Exception as e:
    print(f"✗ 推理引擎创建失败: {e}")
    import traceback
    traceback.print_exc()

print("\n=== 测试完成 ===")
