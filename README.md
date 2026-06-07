# YOLO-ViT 皮肤病变智能检测系统

基于 **YOLO (Ultralytics)** 与 **MobileViT (Vision Transformer)** 的皮肤病变辅助检测与分析平台，支持 **9 类皮肤病变** 的自动识别、置信度评估、病灶分割可视化、风险等级评估及历史记录管理。

---

## 目录

- [项目简介](#项目简介)
- [功能特性](#功能特性)
- [支持的病变类型](#支持的病变类型)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [系统使用指南](#系统使用指南)
- [命令行推理](#命令行推理)
- [模型训练](#模型训练)
- [项目结构](#项目结构)
- [配置说明](#配置说明)
- [常见问题](#常见问题)

---

## 项目简介

本系统是一个面向医学辅助诊断的深度学习应用，结合了 YOLO 目标检测的高效性与 Vision Transformer 的特征提取能力，用于皮肤病变图像的智能分析。系统提供 **Web 图形界面（Gradio）** 和 **命令行工具** 两种使用方式。

> **免责声明**：本系统仅供辅助参考，不构成医疗诊断结论。如有皮肤健康疑虑，请及时就医咨询专业皮肤科医生。

---

## 功能特性

| 功能 | 说明 |
|------|------|
| **图片上传与预览** | 支持拖拽/选择上传，兼容 JPG/PNG/BMP/TIFF/WebP，最大 20MB |
| **AI 智能检测** | 基于 YOLO-ViT 混合架构，支持 GPU/CPU 推理 |
| **置信度可视化** | 渐变色进度条展示各检测结果的置信度 |
| **疾病详情展示** | 提供中英文疾病定义、临床表现、病因分析 |
| **病灶分割可视化** | 支持分割叠加、轮廓标记、原始图像、并排对比四种模式 |
| **风险评估** | 根据检测结果自动评估风险等级（无/低/中高/高/极高） |
| **历史记录管理** | 自动保存检测结果，支持分页查询、筛选、删除 |
| **数据导出** | 支持 HTML 报告、Excel、CSV（含图片压缩包）多种格式导出 |
| **模型热重载** | 运行时动态切换模型文件，无需重启服务 |

---

## 支持的病变类型

系统支持识别 **9 类** 皮肤病变：

| 类别标识 | 中文名称 | 英文名称 | 风险等级 |
|----------|----------|----------|----------|
| `normal_skin` | 正常皮肤 | Normal Skin | 无风险 |
| `akiec` | 光化性角化病 / 鲍温病 | Actinic Keratosis / Bowen's Disease | 中高风险（癌前） |
| `bcc` | 基底细胞癌 | Basal Cell Carcinoma | 高风险（恶性） |
| `bkl` | 良性角化病 | Benign Keratosis-like Lesion | 低风险（良性） |
| `df` | 皮肤纤维瘤 | Dermatofibroma | 极低风险（良性） |
| `mel` | 黑色素瘤 | Melanoma | 极高风险（高度恶性） |
| `nv` | 黑色素细胞痣 | Melanocytic Nevus | 极低风险（良性） |
| `vasc` | 血管性病变 | Vascular Lesion | 极低风险（良性） |
| `scc` | 鳞状细胞癌 | Squamous Cell Carcinoma | 高风险（恶性，可转移） |

---

## 环境要求

### 系统要求

- **操作系统**：Windows / macOS / Linux
- **Python 版本**：>= 3.8（推荐 3.10）
- **GPU**：可选（NVIDIA CUDA 11.8+ 可加速推理）

### 核心依赖

```
torch >= 2.0.0
torchvision >= 0.15.0
ultralytics >= 8.0.0
opencv-python >= 4.8.0
Pillow >= 10.0.0
gradio >= 4.12.0
PyYAML >= 6.0
numpy >= 1.24.0
pandas >= 2.0.0
openpyxl >= 3.1.0   # Excel 导出
```

完整依赖列表见 [requirements.txt](requirements.txt)。

---

## 快速开始

### 1. 克隆/进入项目目录

```bash
cd yolo_vit-master
```

### 2. 创建虚拟环境并安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv .venv

# Windows 激活虚拟环境
.venv\Scripts\activate
# macOS/Linux 激活虚拟环境
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 准备模型文件

系统会自动搜索以下路径中的模型文件（按优先级排序）：

1. 环境变量 `YOLO_VIT_MODEL_PATH` 指定的路径
2. `training_results/improved_stage2_refined/weights/best.pt`
3. `training_results/improved_stage2_enhanced/weights/best.pt`
4. `training_results/improved_stage2/weights/best.pt`
5. `training_results/improved_stage1/weights/best.pt`
6. `training_results/baseline_single_stage/weights/best.pt`
7. `yolo11s.pt`（预训练模型）
8. `yolo11n.pt`（轻量级预训练模型）

如需使用自定义模型，可将 `.pt` 文件放入上述任一路径，或通过环境变量指定。

### 4. 启动 Web 服务

```bash
python app.py
```

启动成功后，在浏览器中访问：**http://127.0.0.1:7862**

---

## 系统使用指南

### 主界面功能区域

#### 图片上传区（左侧面板）

1. **上传图片**：点击或拖拽图片到上传区域（支持 JPG/PNG/BMP/TIFF/WebP，最大 20MB）
2. **参数调整**：
   - **置信度阈值**（0.05 ~ 0.95）：值越低检测越敏感（可能误检），值越高越严格（可能漏检）。默认 **0.25**
   - **IoU 重叠阈值**（0.1 ~ 0.9）：用于去除重复检测框。默认 **0.45**
3. **开始分析**：点击「开始分析」按钮进行 AI 推理

#### 结果查看区（右侧 Tab 页签）

| Tab 页 | 内容 |
|--------|------|
| **检测可视化** | 带标注框的检测结果图 |
| **置信度分析** | 各检测结果的渐变色置信度条 |
| **疾病详情** | 首位检测结果的疾病定义与建议 |
| **原因分析** | 可能的致病因素列表 |
| **临床表现** | 典型临床特征描述 |
| **病灶分割** | 病灶区域分割可视化（支持 4 种视图模式切换） |
| **风险评估** | 综合风险评估报告与等级标尺 |
| **历史记录** | 历史检测记录的查询、筛选、导出管理 |

### 病灶分割视图模式

在「病灶分割」Tab 中可切换以下 4 种显示模式：

- **分割叠加**：半透明彩色遮罩叠加在原图上
- **轮廓标记**：仅显示病灶边界轮廓线
- **原始图像**：显示未处理的原始图片
- **并排对比**：原图与分割结果左右并列

### 历史记录管理

1. **查询记录**：设置筛选条件后点击「查询」按钮
   - **检测类型筛选**：按病变类别过滤
   - **风险等级筛选**：按风险等级过滤
2. **翻页浏览**：使用「上一页」「下一页」按钮，或输入页码后「跳转」
3. **统计概览**：点击「统计概览」查看总体统计数据
4. **导出数据**：
   - 勾选需要导出的记录（支持全选/取消全选）
   - 选择导出格式（HTML 报告 / Excel 文件 / CSV 文件）
   - 点击「导出选中记录」下载
5. **删除记录**：点击记录旁的「删除」按钮（需确认）

### 高级设置

展开底部的「高级设置」折叠面板：
- **模型路径**：查看/修改当前使用的模型文件路径
- **重载模型**：输入新模型路径后点击「重载模型」动态切换模型
- **模型状态**：实时显示模型加载状态和推理设备信息

---

## 命令行推理

除 Web 界面外，还提供独立的命令行推理工具：

```bash
python infer.py --model <模型路径> --source <图片路径> [选项]
```

### 参数说明

| 参数 | 缩写 | 默认值 | 说明 |
|------|------|--------|------|
| `--model` | - | `yolo11n.pt` | 模型文件路径 (.pt) |
| `--source` | - | （必填） | 输入图像路径 |
| `--conf` | - | `0.25` | 置信度阈值 |
| `--iou` | - | `0.45` | IoU 重叠阈值 |
| `--device` | - | 自动检测 | 推理设备 (`cpu` / `cuda:0`) |
| `--output-dir` | - | `output` | 输出目录 |

### 使用示例

```bash
# 基础用法
python infer.py --model yolo11s.pt --source test_image.jpg

# 自定义参数
python infer.py --model training_results/improved_stage2/weights/best.pt \
    --source my_photo.jpg \
    --conf 0.30 \
    --iou 0.50 \
    --device cuda:0 \
    --output-dir ./my_results
```

输出结果保存在指定目录下：
- `infer_result.png` — 带标注框的可视化结果图
- `results.json` — 结构化的检测结果 JSON 数据

---

## 模型训练

本项目提供了多阶段训练脚本，基于 HAM10000 皮肤病变数据集。

### 训练流程

| 脚本文件 | 阶段 | 说明 |
|----------|------|------|
| [train_baseline.py](train_baseline.py) | Baseline | 基线单阶段训练 |
| [train_stage1.py](train_stage1.py) | Stage 1 | 改进网络第一阶段：HAM10000 预训练 |
| [train_stage2.py](train_stage2.py) | Stage 2 | 改进网络第二阶段：微调优化 |
| [train_stage2_enhanced.py](train_stage2_enhanced.py) | Stage 2 Enhanced | 增强版第二阶段训练（含更多增强策略） |

### 训练示例

```bash
# 第一阶段训练（HAM10000 预训练）
python train_stage1.py

# 第二阶段微调
python train_stage2.py

# 增强版第二阶段训练
python train_stage2_enhanced.py
```

训练完成后，权重文件保存在对应的 `training_results/` 或 `训练结果/` 目录下。

### 模型验证

```bash
python validate.py
```

---

## 项目结构

```
yolo_vit-master/
├── app.py                      # Web 应用主入口（Gradio 界面）
├── infer.py                    # 命令行推理工具
├── config.py                   # 配置加载模块
├── config.yaml                 # 系统配置文件
├── requirements.txt            # Python 依赖列表
│
├── inference_engine.py         # 核心推理引擎（模型加载/推理/解析）
├── image_utils.py              # 图像处理工具（加载/预处理/校验）
├── disease_info.py             # 皮肤病变知识库（9 类疾病的医学信息）
├── risk_assessor.py            # 风险评估模块
├── segmentation_visualizer.py  # 病灶分割可视化模块
├── history_manager.py          # 历史记录管理（SQLite 存储/查询/导出）
│
├── train_baseline.py           # 基线训练脚本
├── train_stage1.py             # 第一阶段训练脚本
├── train_stage2.py             # 第二阶段训练脚本
├── train_stage2_enhanced.py    # 增强版第二阶段训练
├── validate.py                 # 模型验证脚本
│
├── ultralytics/                # Ultralytics YOLO 框架（定制版本）
│   ├── nn/modules/mobilevit.py # MobileViT 模块集成
│   └── cfg/models/             # 模型配置定义
│
├── data/                       # 运行时数据目录
│   ├── detection_history.db    # SQLite 历史记录数据库
│   └── images/                 # 检测图像存储
│
├── output/                     # 推理输出目录
├── training_results/           # 训练结果（英文路径）
├── 训练结果/                    # 训练结果（中文路径，兼容）
│
└── src/                        # 前端源码（React + TypeScript + Vite）
    ├── App.tsx
    ├── main.tsx
    └── ...
```

---

## 配置说明

所有系统配置集中在 [config.yaml](config.yaml) 文件中，也可通过 `config.py` 模块以代码方式访问。

### 关键配置项

```yaml
# 模型配置
model:
  path: "auto"                  # 模型路径 ("auto"=自动搜索, 或指定具体路径)
  device: "auto"               # 设备 ("auto"/"cuda:0"/"cpu")

# 推理参数
inference:
  confidence_threshold: 0.25    # 置信度阈值
  iou_threshold: 0.45           # IoU 阈值
  image_size: 640               # 输入图像尺寸
  max_detections: 300           # 最大检测数量

# 服务器配置
server:
  host: "127.0.0.1"
  port: 7862
  share: false                 # 是否生成公开分享链接
  concurrency_limit: 1         # 并发限制
  max_queue_size: 20            # 最大队列长度

# 数据存储
data:
  base_dir: "./data"
  database_name: "detection_history.db"
  page_size: 3                  # 历史记录每页条数

# 性能优化
performance:
  lazy_load: true               # 模型懒加载（启动时后台加载）
  amp: true                     # 启用混合精度推理加速
  num_threads: 4                # 多线程数
```

### 通过代码访问配置

```python
from config import get_config, CFG

# 方式一：点号键路径访问
port = get_config("server.port")           # 7862
conf = get_config("inference.confidence_threshold")  # 0.25

# 方式二：便捷属性访问
device = CFG.device()                       # 解析后的设备 ("cuda:0" 或 "cpu")
model_path = CFG.model_path()               # 解析后的模型路径
server_port = CFG.server_port()             # 服务器端口
```

### 环境变量覆盖

| 环境变量 | 说明 |
|----------|------|
| `YOLO_VIT_MODEL_PATH` | 自定义模型文件路径（优先级最高） |
| `YOLO_VERBOSE` | Ultralytics 详细日志输出 |
| `ULTRALYTICS_SETTINGS_DISABLE` | 禁用 Ultralytics 设置弹窗 |

---

## 常见问题

### Q1: 启动时报错找不到模型文件？

确保模型文件存在于以下任一路径，或在 `config.yaml` 的 `model.search_paths` 中添加自定义路径。也可以通过环境变量指定：

```bash
# Windows
set YOLO_VIT_MODEL_PATH=C:\path\to\your\model.pt

# macOS/Linux
export YOLO_VIT_MODEL_PATH=/path/to/your/model.pt
```

### Q2: 如何切换到 CPU 模式？

在 `config.yaml` 中修改：

```yaml
model:
  device: "cpu"
```

或启动前设置环境变量强制使用 CPU。

### Q3: 推理速度很慢怎么办？

1. 确认是否使用了 GPU（界面底部「高级设置」→「模型状态」会显示当前设备）
2. 安装 GPU 版本的 PyTorch：`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
3. 在 `config.yaml` 中启用 AMP：`performance.amp: true`
4. 减小输入图像尺寸：`inference.image_size: 480`

### Q4: 支持批量图片检测吗？

Web 界面目前支持单张图片检测。如需批量处理，可使用命令行工具编写循环脚本，或通过 FastAPI 接口（`/api/delete_record` 为示例）自行扩展批量接口。

### Q5: 如何导出所有历史记录？

在「历史记录」Tab 中：
1. 点击「全选本页」选中当前页记录
2. 选择需要的导出格式（HTML/Excel/CSV）
3. 点击「导出选中记录」

### Q6: 检测结果不准确？

1. 尝试调整置信度阈值（降低可增加敏感度，提高可减少误检）
2. 确保上传图片清晰、光照均匀、病变区域明显
3. 尝试不同角度或距离拍摄的照片
4. 如使用的是预训练模型（yolo11n/yolo11s），建议使用在皮肤病变数据集上微调过的模型（`training_results/` 下的权重）

---

## 技术栈

- **目标检测框架**：[Ultralytics YOLO v8/v11](https://docs.ultralytics.com/)
- **视觉 Transformer**：[MobileViT](https://github.com/apple/ml-mobilevit)（集成于 YOLO Neck）
- **Web 界面**：[Gradio](https://www.gradio-docs.com/) + [FastAPI](https://fastapi.tiangolo.com/)
- **前端**：React + TypeScript + Vite（独立前端项目位于 `src/` 目录）
- **数据库**：SQLite（历史记录存储）
- **图像处理**：OpenCV + Pillow + NumPy

---

## 许可证

本项目仅供学习和研究使用。Ultralytics YOLO 遵循 [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) 许可证。
