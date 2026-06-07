# final_torchscript_solution.py
import torch
import time
import numpy as np
import cv2
import os
from ultralytics import YOLO
import argparse

def torchscript_optimization():
    """TorchScript优化方案"""
    parser = argparse.ArgumentParser(description='TorchScript 优化方案')
    parser.add_argument('--model', type=str, default='yolo11n.pt', help='模型路径')
    args = parser.parse_args()

    model_path = args.model
    has_cuda = torch.cuda.is_available()
    device = 'cuda' if has_cuda else 'cpu'

    print("🚀 TorchScript优化方案启动...")
    
    # 检查模型是否存在
    if not os.path.exists(model_path):
        print(f"❌ 模型不存在: {model_path}")
        return
    
    print("📦 导出TorchScript格式...")
    model = YOLO(model_path)
    
    try:
        # 导出TorchScript
        model.export(format='torchscript', imgsz=640)
        torchscript_path = model_path.replace('.pt', '.torchscript')
        
        if not os.path.exists(torchscript_path):
            print("❌ TorchScript导出失败")
            return
        
        print(f"✅ TorchScript导出成功: {torchscript_path}")
        
        # 加载TorchScript模型
        print("🔧 加载优化模型...")
        ts_model = torch.jit.load(torchscript_path)
        if has_cuda:
            ts_model = ts_model.cuda().half().eval()
        else:
            ts_model = ts_model.float().eval()
        print("✅ 模型加载完成")
        
        # 性能测试
        print("📊 开始性能测试...")
        benchmark_model(ts_model, has_cuda)
        
    except Exception as e:
        print(f"❌ TorchScript失败: {e}")
        print("🔄 回退到原始模型优化...")
        fallback_optimization(model_path, has_cuda)

def benchmark_model(model, has_cuda):
    """性能基准测试"""
    # 创建测试数据
    test_tensor = torch.randn(1, 3, 640, 640)
    if has_cuda:
        test_tensor = test_tensor.cuda().half()
    
    # 预热
    print("🔥 预热...")
    with torch.no_grad():
        for _ in range(20):
            _ = model(test_tensor)
        if has_cuda:
            torch.cuda.synchronize()
    
    # 性能测试
    times = []
    print("⏱️  性能测试中...")
    with torch.no_grad():
        for i in range(100):
            start_time = time.time()
            outputs = model(test_tensor)
            if has_cuda:
                torch.cuda.synchronize()
            inference_time = time.time() - start_time
            times.append(inference_time)
            
            if (i + 1) % 20 == 0:
                print(f"  ✅ 已完成 {i + 1}/100")
    
    # 计算结果
    times_ms = [t * 1000 for t in times]
    avg_time = np.mean(times_ms)
    fps = 1000 / avg_time
    
    print(f"\n🎯 性能报告:")
    print(f"   平均推理时间: {avg_time:.2f}ms")
    print(f"   FPS: {fps:.2f}")
    print(f"   最小时间: {np.min(times_ms):.2f}ms")
    print(f"   最大时间: {np.max(times_ms):.2f}ms")

def fallback_optimization(model_path, has_cuda):
    """回退优化方案"""
    print("🔄 使用回退优化方案...")
    model = YOLO(model_path)
    pytorch_model = model.model
    if has_cuda:
        pytorch_model = pytorch_model.cuda().half().eval()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        pytorch_model = pytorch_model.float().eval()
    
    print("� 测试回退方案性能...")
    benchmark_model(pytorch_model, has_cuda)

if __name__ == "__main__":
    torchscript_optimization()