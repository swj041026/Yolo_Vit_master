# export_onnx.py
from ultralytics import YOLO
import torch
import argparse

def main():
    parser = argparse.ArgumentParser(description='导出 ONNX 模型')
    parser.add_argument('--model', type=str, default='yolo11n.pt', help='模型路径')
    parser.add_argument('--output', type=str, default=None, help='输出路径 (默认: 自动生成)')
    parser.add_argument('--imgsz', type=int, default=640, help='图像大小')
    parser.add_argument('--opset', type=int, default=12, help='ONNX opset 版本')
    parser.add_argument('--device', type=str, default=None, help='设备 (默认: 自动检测)')
    args = parser.parse_args()

    device = args.device if args.device else ('0' if torch.cuda.is_available() else 'cpu')

    print("🚀 开始导出 ONNX 模型...")
    model = YOLO(args.model)
    model.export(
        format='onnx',
        imgsz=args.imgsz,
        dynamic=False,
        simplify=True,
        opset=args.opset,
        device=device
    )
    print(f"✅ ONNX 模型已导出")

if __name__ == "__main__":
    main()