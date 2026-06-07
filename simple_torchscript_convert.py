# simple_torchscript_convert.py
from ultralytics import YOLO
import argparse

def simple_torchscript_convert():
    """最简单的TorchScript转换"""
    parser = argparse.ArgumentParser(description='TorchScript 转换')
    parser.add_argument('--model', type=str, default='yolo11n.pt', help='模型路径')
    args = parser.parse_args()

    model_path = args.model

    print("🚀 开始TorchScript转换...")

    # 加载模型
    model = YOLO(model_path)

    # 导出TorchScript - 最稳定的格式
    model.export(format='torchscript')

    torchscript_path = model_path.replace('.pt', '.torchscript')
    print(f"✅ TorchScript转换完成！")
    print(f"📁 生成的文件: {torchscript_path}")

if __name__ == "__main__":
    simple_torchscript_convert()