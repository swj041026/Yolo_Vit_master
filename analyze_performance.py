#!/usr/bin/env python3
"""
性能分析脚本 - 对比所有模型性能
"""

import yaml
import argparse
from pathlib import Path
from ultralytics import YOLO

def analyze_all_models():
    """分析所有模型的性能"""
    parser = argparse.ArgumentParser(description='模型性能分析')
    parser.add_argument('--models', type=str, nargs='+', required=True, help='模型路径列表')
    parser.add_argument('--data', type=str, required=True, help='数据集 YAML 路径')
    args = parser.parse_args()

    model_paths = args.models
    data_yaml = args.data

    results = {}
    
    for model_path in model_paths:
        name = Path(model_path).stem
        if Path(model_path).exists():
            print(f"🔍 分析 {name} 模型...")
            model = YOLO(model_path)
            metrics = model.val(
                data=data_yaml,
                split='val',
                verbose=False
            )
            results[name] = {
                'mAP50': metrics.box.map50,
                'mAP': metrics.box.map,
                'parameters': sum(p.numel() for p in model.model.parameters())
            }
    
    # 打印对比结果
    print("\n" + "=" * 60)
    print("📊 所有模型性能对比")
    print("=" * 60)
    for name, result in results.items():
        print(f"{name:>10}: mAP50={result['mAP50']:.4f}, mAP={result['mAP']:.4f}, Params={result['parameters']:,}")

if __name__ == '__main__':
    analyze_all_models()