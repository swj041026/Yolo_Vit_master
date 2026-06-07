# simple_tensorrt_convert.py
from ultralytics import YOLO
import argparse

def simple_tensorrt_convert():
    """最简单的TensorRT转换"""
    parser = argparse.ArgumentParser(description='TensorRT 转换')
    parser.add_argument('--model', type=str, default='yolo11n.pt', help='模型路径')
    args = parser.parse_args()

    model_path = args.model

    print("🚀 开始TensorRT转换...")

    # 加载模型
    model = YOLO(model_path)

    # 直接导出TensorRT - 最简单的参数
    model.export(format='engine')

    print("✅ TensorRT转换完成！")
    print(f"📁 生成的引擎文件: {model_path.replace('.pt', '.engine')}")

if __name__ == "__main__":
    simple_tensorrt_convert()