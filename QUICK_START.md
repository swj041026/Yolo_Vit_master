# YOLO-ViT 项目快速启动指南

## 项目概述
这是一个基于 Ultralytics YOLO 和 MobileViT 的皮肤病变检测系统，包含 Web 界面、推理和训练功能。

## 环境要求
- Python 3.8+
- Windows 操作系统
- 已配置的虚拟环境 (venv)

## 1. 激活虚拟环境
在项目根目录下执行：
```powershell
.\venv\Scripts\Activate.ps1
```

## 2. 验证环境
运行以下命令验证环境配置：
```powershell
python simple_test.py
```

## 3. 项目功能使用

### 3.1 Web 应用 (推荐)
启动图形化界面：
```powershell
python app.py
```
访问地址：http://127.0.0.1:7860

功能：
- 上传皮肤病变图片
- 实时 AI 分析
- 置信度可视化
- 疾病详情展示

### 3.2 推理测试
运行端到端推理测试：
```powershell
python test_inference.py
```

### 3.3 使用推理脚本
```powershell
python infer.py --model yolo11n.pt --source <图片路径>
```

### 3.4 模型训练
- 基础训练：`python train_baseline.py`
- 阶段 1 训练：`python train_stage1.py`
- 阶段 2 训练：`python train_stage2.py`
- 增强训练：`python train_stage2_enhanced.py`

## 4. 模型信息
- 使用模型：`训练结果/improved_stage2_refined/weights/best.pt`
- 支持类别：9类皮肤病变
- 运行设备：CPU / GPU (CUDA)

## 5. 注意事项
- 本系统仅供辅助参考，不构成医疗诊断
- 如有皮肤健康疑虑，请及时就医咨询专业皮肤科医生
- 训练模型需要较大的计算资源和时间

## 项目结构
```
├── app.py                    # Web 应用主程序
├── infer.py                  # 推理脚本
├── train_baseline.py         # 基础训练脚本
├── train_stage1.py           # 阶段1训练
├── train_stage2.py           # 阶段2训练
├── simple_test.py            # 简单环境测试
├── test_inference.py         # 推理功能测试
├── venv/                     # 虚拟环境
├── 训练结果/                 # 训练模型和结果
└── ultralytics/              # YOLO 框架
```

## 已验证的功能
- ✓ 虚拟环境配置
- ✓ 核心依赖安装
- ✓ 模型加载和推理
- ✓ Gradio Web 界面
- ✓ Ultralytics YOLO 框架

## 技术栈
- Ultralytics YOLO 8.3.27
- Gradio 6.14.0
- PyTorch 2.11.0
- OpenCV, NumPy, Pillow

---
**最后更新**：2026-05-12
