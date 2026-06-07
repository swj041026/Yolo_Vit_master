# validate.py
from ultralytics import YOLO
import torch
import argparse

def main():
    parser = argparse.ArgumentParser(description='模型验证')
    parser.add_argument('--model', type=str, default='yolo11n.pt', help='模型路径')
    parser.add_argument('--data', type=str, required=True, help='数据集 YAML 路径')
    parser.add_argument('--imgsz', type=int, default=640, help='图像大小')
    parser.add_argument('--batch', type=int, default=16, help='批大小')
    parser.add_argument('--device', type=str, default=None, help='设备 (默认: 自动检测)')
    parser.add_argument('--project', type=str, default='runs', help='项目目录')
    parser.add_argument('--name', type=str, default='val', help='验证名称')
    args = parser.parse_args()

    device = args.device if args.device else ('0' if torch.cuda.is_available() else 'cpu')

    print("🚀 加载模型...")
    model = YOLO(args.model)

    print("🔍 开始验证...")
    results = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
        verbose=True
    )

    print("\n✅ 验证完成！")
    if results.box is not None:
        print(f"mAP50:  {results.box.map:.4f}")
        print(f"mAP50-95: {results.box.map50_95:.4f}")
        print(f"Precision: {results.box.precision:.4f}")
        print(f"Recall: {results.box.recall:.4f}")

if __name__ == "__main__":
    main()