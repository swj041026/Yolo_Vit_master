# build_engine.py
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # 初始化 CUDA
import numpy as np
import os
import argparse

# 日志级别
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine_from_onnx(onnx_path, engine_path, fp16_mode=True, workspace_size_mb=2048):
    """使用 TensorRT Python API 从 ONNX 构建引擎"""
    print(f"🚀 开始构建 TensorRT 引擎...")
    print(f"   ONNX 模型: {onnx_path}")
    print(f"   输出引擎: {engine_path}")
    print(f"   FP16 模式: {'启用' if fp16_mode else '禁用'}")
    print(f"   工作区大小: {workspace_size_mb} MB")

    # 1. 创建 Builder 和 Network
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # 2. 解析 ONNX 文件
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX 文件不存在: {onnx_path}")

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            error_msgs = ""
            for i in range(parser.num_errors):
                error_msgs += f"\n{parser.get_error(i)}"
            raise RuntimeError(f"ONNX 解析失败:\n{error_msgs}")

    print("✅ ONNX 模型解析成功")

    # 3. 配置构建器
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size_mb * (1024 ** 2))

    if fp16_mode and builder.platform_has_fast_fp16():
        config.set_flag(trt.BuilderFlag.FP16)
        print("✅ 已启用 FP16 加速")

    # 4. 构建引擎
    print("🔧 正在构建引擎（可能需要 1-2 分钟）...")
    engine_data = builder.build_serialized_network(network, config)

    if engine_data is None:
        raise RuntimeError("❌ 引擎构建失败！")

    print(f"✅ 引擎构建成功，大小: {len(engine_data)} 字节")

    # 5. 保存引擎
    with open(engine_path, "wb") as f:
        f.write(engine_data)
    print(f"🎉 TensorRT 引擎已保存: {engine_path}")

    return engine_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='TensorRT 引擎构建')
    parser.add_argument('--onnx', type=str, required=True, help='ONNX 模型路径')
    parser.add_argument('--output', type=str, default=None, help='输出引擎路径')
    parser.add_argument('--fp16', action='store_true', help='启用 FP16')
    args = parser.parse_args()

    onnx_path = args.onnx
    engine_path = args.output if args.output else onnx_path.replace('.onnx', '.engine')

    if not os.path.exists(onnx_path):
        print(f"❌ 错误: {onnx_path} 不存在！")
        print("请先运行 export_onnx.py 导出 ONNX 模型。")
        exit(1)

    try:
        build_engine_from_onnx(onnx_path, engine_path, fp16_mode=args.fp16)
    except Exception as e:
        print(f"🔥 构建失败: {e}")
        exit(1)