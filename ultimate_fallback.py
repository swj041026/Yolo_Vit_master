# ultimate_fallback.py
import torch
import time
import numpy as np
from ultralytics import YOLO
import argparse

def ultimate_solution():
    """终极解决方案"""
    parser = argparse.ArgumentParser(description='终极优化方案')
    parser.add_argument('--model', type=str, default='yolo11n.pt', help='模型路径')
    args = parser.parse_args()

    model_path = args.model
    has_cuda = torch.cuda.is_available()
    
    print("🚀 终极优化方案启动...")
    model = YOLO(model_path)
    pytorch_model = model.model
    
    # 最大程度优化
    if has_cuda:
        pytorch_model = pytorch_model.cuda().half().eval()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True  # 启用cuDNN自动调优
        device_str = "cuda"
    else:
        pytorch_model = pytorch_model.float().eval()
        device_str = "cpu"
    
    print("✅ 优化配置完成")
    print(f"   - 设备: {device_str}")
    print(f"   - {'FP16精度' if has_cuda else 'FP32精度'}")
    
    # 性能测试
    test_tensor = torch.randn(1, 3, 640, 640)
    if has_cuda:
        test_tensor = test_tensor.cuda().half()
    
    # 预热
    with torch.no_grad():
        for _ in range(30):
            _ = pytorch_model(test_tensor)
        if has_cuda:
            torch.cuda.synchronize()
    
    # 测试
    times = []
    with torch.no_grad():
        for i in range(100):
            start_time = time.time()
            outputs = pytorch_model(test_tensor)
            if has_cuda:
                torch.cuda.synchronize()
            inference_time = time.time() - start_time
            times.append(inference_time)
    
    times_ms = [t * 1000 for t in times]
    avg_time = np.mean(times_ms)
    
    print(f"\n🎯 最终性能:")
    print(f"   平均推理时间: {avg_time:.2f}ms")
    print(f"   FPS: {1000/avg_time:.2f}")
    print(f"   🚀 相比原始加速: {17.9/avg_time:.2f}x")
    
    return avg_time

if __name__ == "__main__":
    ultimate_solution()