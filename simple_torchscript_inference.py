# simple_torchscript_inference.py
from ultralytics import YOLO
import time
import argparse

def simple_torchscript_inference():
    """使用TorchScript模型推理"""
    parser = argparse.ArgumentParser(description='TorchScript 推理')
    parser.add_argument('--model', type=str, required=True, help='TorchScript 模型路径')
    parser.add_argument('--source', type=str, default='https://ultralytics.com/images/bus.jpg', help='输入图像')
    args = parser.parse_args()

    torchscript_path = args.model

    print("🚀 加载TorchScript模型...")

    # 加载TorchScript模型
    model = YOLO(torchscript_path)

    # 性能测试
    print("⏱️  性能测试...")
    start_time = time.time()

    # 推理
    results = model(args.source)

    inference_time = (time.time() - start_time) * 1000
    print(f"✅ 推理完成！时间: {inference_time:.2f}ms")

    # 显示结果
    results[0].show()

if __name__ == "__main__":
    simple_torchscript_inference()