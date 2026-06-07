"""
YOLO-ViT 皮肤病变检测系统 - 图形化用户界面
基于 Gradio 构建的交互式 Web 界面，支持：
    - 图片拖拽/选择上传（JPG、PNG、BMP、TIFF、WebP），最大 20MB
    - 图片预览与信息展示
    - AI 模型推理分析
    - 置信度可视化
    - 详细疾病参考信息展示
    - 病因分析展示
    - 历史结果保存与管理
    - 病灶区域分割可视化
    - 风险等级评估
"""

import traceback
import os
import json
from datetime import datetime

import gradio as gr
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import numpy as np

from disease_info import get_disease_info, get_class_name_zh, CLASS_NAME_ZH_MAP
from image_utils import (
    ImageValidationError,
    validate_and_load,
    preprocess_for_display,
    get_image_info,
    MAX_FILE_SIZE_MB,
    ALLOWED_EXTENSIONS,
)
from inference_engine import InferenceEngine, InferenceError, detect_model_path
from history_manager import (
    save_detection_result,
    query_history,
    get_record_detail,
    delete_record,
    delete_records_batch,
    get_statistics,
    get_available_classes,
    get_available_risk_levels,
    get_filter_options,
    export_selected_to_csv,
    export_selected_to_html,
    export_selected_to_excel,
    export_detailed_csv,
    batch_export_with_progress,
)
from segmentation_visualizer import (
    generate_segmentation_overlay,
    generate_contour_overlay,
    generate_side_by_side,
    generate_legend_html,
    generate_view_mode_html,
)
from risk_assessor import (
    assess_risk_level,
    generate_risk_report_html,
    generate_risk_level_scale_html,
    RISK_LEVEL_CONFIG,
)

RISK_COLOR_MAP = {
    "正常皮肤": "#4CAF50",
    "无风险": "#4CAF50",
    "低风险": "#8BC34A",
    "极低风险": "#8BC34A",
    "中高风险": "#FF9800",
    "高风险": "#F44336",
    "极高风险": "#D32F2F",
    "未知": "#9E9E9E",
}

RISK_ICON_MAP = {
    "正常皮肤": "✅",
    "无风险": "✅",
    "低风险": "🟢",
    "极低风险": "🟢",
    "中高风险": "🟠",
    "高风险": "🔴",
    "极高风险": "🔴",
    "未知": "⚪",
}

CONFIDENCE_COLORS = [
    "#4CAF50", "#66BB6A", "#81C784", "#A5D6A7",
    "#FFF176", "#FFD54F", "#FFB74D", "#FF9800",
    "#F44336", "#D32F2F"
]

THEME_CSS = """
<style>
/* ===== CSS变量定义 - 统一色调系统 ===== */
:root {
    --primary-50: #E8EAF6;
    --primary-100: #C5CAE9;
    --primary-200: #9FA8DA;
    --primary-300: #7986CB;
    --primary-400: #5C6BC0;
    --primary-500: #3F51B5;
    --primary-600: #3949AB;
    --primary-700: #303F9F;
    --primary-800: #283593;
    --primary-900: #1A237E;
    --accent-blue: #2196F3;
    --light-blue: #64B5F6;
    --success-green: #4CAF50;
    --warning-orange: #FF9800;
    --danger-red: #F44336;
    --text-primary: #212121;
    --text-secondary: #757575;
    --text-hint: #BDBDBD;
    --bg-light: #FAFAFA;
    --bg-white: #FFFFFF;
    --shadow-sm: 0 1px 3px rgba(0,0,0,0.08);
    --shadow-md: 0 4px 12px rgba(0,0,0,0.1);
    --shadow-lg: 0 8px 24px rgba(0,0,0,0.12);
    --border-radius-sm: 6px;
    --border-radius-md: 10px;
    --border-radius-lg: 14px;
    --transition-fast: 0.2s ease;
    --transition-normal: 0.3s ease;
}

/* ===== 全局容器优化 ===== */
.gradio-container {
    width: 96% !important;
    max-width: 1600px !important;
    margin: 0 auto !important;
    padding: clamp(16px, 2.5vw, 28px) !important;
    background: linear-gradient(135deg, var(--bg-light) 0%, #F5F5F5 100%) !important;
}

.gradio-hidden { display: none !important; }

/* ===== 头部区域 - 增强视觉冲击力 ===== */
.header-title {
    text-align: center;
    padding: clamp(20px, 3.5vw, 32px) clamp(20px, 4vw, 36px);
    background: linear-gradient(135deg, var(--primary-900) 0%, var(--primary-700) 40%, var(--primary-600) 70%, var(--primary-500) 100%);
    color: white;
    border-radius: var(--border-radius-lg);
    margin-bottom: clamp(16px, 2.5vw, 24px);
    box-shadow: 0 8px 32px rgba(26, 35, 126, 0.25), inset 0 1px 0 rgba(255,255,255,0.1);
    position: relative;
    overflow: hidden;
}

.header-title::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 60%);
    animation: headerShine 8s ease-in-out infinite;
}

@keyframes headerShine {
    0%, 100% { transform: translate(0, 0); }
    50% { transform: translate(30px, 30px); }
}

.header-title h1 {
    font-size: clamp(1.6em, 3.2vw, 2.4em);
    margin: 0;
    font-weight: 800;
    letter-spacing: -0.02em;
    position: relative;
    z-index: 1;
    text-shadow: 0 2px 4px rgba(0,0,0,0.15);
}

.header-title p {
    font-size: clamp(0.92em, 1.6vw, 1.12em);
    opacity: 0.95;
    margin: 10px 0 0 0;
    line-height: 1.6;
    position: relative;
    z-index: 1;
    font-weight: 400;
}

/* ===== 上传区域 - 现代化设计 ===== */
.upload-box {
    border: 2.5px dashed var(--primary-400) !important;
    border-radius: var(--border-radius-lg) !important;
    padding: clamp(20px, 3vw, 28px) !important;
    transition: all var(--transition-normal) !important;
    background: linear-gradient(135deg, rgba(232, 234, 246, 0.5) 0%, rgba(245, 245, 245, 0.8) 100%) !important;
    position: relative;
    overflow: hidden;
}

.upload-box::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    background: linear-gradient(135deg, transparent 0%, rgba(57, 73, 171, 0.03) 100%);
    pointer-events: none;
}

.upload-box:hover {
    border-color: var(--primary-600) !important;
    background: linear-gradient(135deg, rgba(197, 202, 233, 0.4) 0%, rgba(232, 234, 246, 0.6) 100%) !important;
    box-shadow: 0 8px 24px rgba(57, 73, 171, 0.18), 0 0 0 4px rgba(57, 73, 171, 0.05) !important;
    transform: translateY(-2px);
}

/* ===== 结果卡片 - 统一设计语言 ===== */
.result-card {
    background: linear-gradient(135deg, var(--bg-white) 0%, #FDFDFF 100%) !important;
    border-radius: var(--border-radius-md) !important;
    padding: clamp(18px, 2.5vw, 24px) !important;
    margin: 10px 0 !important;
    box-shadow: var(--shadow-md) !important;
    border: 1px solid var(--primary-50) !important;
    border-left: 4px solid var(--primary-500) !important;
    transition: all var(--transition-normal) !important;
}

.result-card:hover {
    box-shadow: var(--shadow-lg) !important;
    border-left-color: var(--primary-700) !important;
    transform: translateX(4px);
}

/* ===== 疾病名称样式 ===== */
.disease-name {
    font-size: clamp(1.25em, 2.2vw, 1.6em) !important;
    font-weight: 800 !important;
    color: var(--primary-900) !important;
    letter-spacing: -0.01em;
}

/* ===== 置信度条 - 渐变增强 ===== */
.confidence-bar-wrapper {
    display: flex;
    align-items: center;
    margin: 8px 0;
    flex-wrap: wrap;
    gap: 10px;
}

.confidence-bar-bg {
    flex: 1;
    min-width: 160px;
    height: 26px;
    background: linear-gradient(90deg, #E0E0E0 0%, #EEEEEE 100%);
    border-radius: 13px;
    overflow: hidden;
    margin-right: 14px;
    box-shadow: inset 0 2px 4px rgba(0,0,0,0.06);
}

.confidence-bar-fill {
    height: 100% !important;
    border-radius: 13px !important;
    transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1) !important;
    background: linear-gradient(90deg, var(--primary-600) 0%, var(--primary-400) 50%, var(--accent-blue) 100%) !important;
    box-shadow: 0 2px 8px rgba(33, 150, 243, 0.3);
    position: relative;
    overflow: hidden;
}

.confidence-bar-fill::after {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    background: linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.3) 50%, transparent 100%);
    animation: shimmer 2s infinite;
}

@keyframes shimmer {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
}

/* ===== 风险标签 - 柔和配色方案 ===== */
.risk-badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.88em;
    letter-spacing: 0.01em;
    box-shadow: 0 2px 6px rgba(0,0,0,0.1);
    transition: all var(--transition-fast);
}

.risk-badge:hover {
    transform: scale(1.05);
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
}

.risk-badge.high-risk {
    background: linear-gradient(135deg, #FFCDD2 0%, #EF9A9A 100%) !important;
    color: #C62828 !important;
    border: 1px solid #EF9A9A;
}

.risk-badge.medium-risk {
    background: linear-gradient(135deg, #FFE0B2 0%, #FFCC80 100%) !important;
    color: #E65100 !important;
    border: 1px solid #FFCC80;
}

.risk-badge.low-risk {
    background: linear-gradient(135deg, #C8E6C9 0%, #A5D6A7 100%) !important;
    color: #2E7D32 !important;
    border: 1px solid #A5D6A7;
}

/* ===== 章节标题 - 清晰的视觉层级 ===== */
.section-title {
    font-size: clamp(1.05em, 1.6vw, 1.2em) !important;
    font-weight: 700 !important;
    color: var(--primary-800) !important;
    border-left: 4px solid var(--primary-500) !important;
    padding-left: 12px !important;
    margin: 18px 0 12px 0 !important;
    background: linear-gradient(90deg, transparent 0%, rgba(57, 73, 171, 0.04) 100%) !important;
    padding: 10px 12px 10px 16px !important;
    border-radius: 0 var(--border-radius-sm) var(--border-radius-sm) 0 !important;
}

/* ===== 原因列表 - 交互式设计 ===== */
.cause-list {
    list-style-type: none;
    padding-left: 0;
}

.cause-list li {
    padding: 10px 14px;
    margin: 6px 0;
    background: linear-gradient(135deg, var(--primary-50) 0%, #F5F5F5 100%);
    border-radius: var(--border-radius-sm);
    border-left: 3px solid var(--primary-400);
    transition: all var(--transition-fast);
    font-size: 0.95em;
    line-height: 1.6;
}

.cause-list li:hover {
    background: linear-gradient(135deg, var(--primary-100) 0%, var(--primary-50) 100%);
    transform: translateX(6px);
    border-left-color: var(--primary-600);
    box-shadow: var(--shadow-sm);
}

/* ===== 页脚 - 简洁优雅 ===== */
.footer-note {
    text-align: center;
    color: var(--text-secondary);
    font-size: 0.86em;
    margin-top: 32px;
    padding: 18px;
    border-top: 2px solid var(--primary-100);
    background: linear-gradient(135deg, var(--bg-white) 0%, var(--primary-50) 100%);
    border-radius: var(--border-radius-md);
    line-height: 1.7;
}

/* ===== 主内容区网格布局 ===== */
.main-content-grid {
    display: grid;
    grid-template-columns: minmax(360px, 420px) 1fr;
    gap: clamp(20px, 2.5vw, 32px);
    width: 100%;
}

/* ===== 图片容器响应式 ===== */
.image-container-responsive {
    width: 100%;
    height: auto;
    min-height: 320px;
    max-height: 72vh;
    border-radius: var(--border-radius-md);
    overflow: hidden;
    box-shadow: var(--shadow-md);
}

/* ===== Tab内容区 ===== */
.tab-content-responsive {
    width: 100%;
    overflow-x: auto;
}

/* ===== 表格响应式 ===== */
.table-responsive {
    display: block;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    border-radius: var(--border-radius-sm);
}

/* ===== 按钮组布局 ===== */
.button-group-responsive {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 10px !important;
    align-items: center !important;
    justify-content: flex-start !important;
    margin: 10px 0 !important;
}

.button-group-responsive button {
    min-width: fit-content !important;
}

/* ===== 统计卡片网格 ===== */
.stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 14px;
    margin: 18px 0;
}

.stats-grid > div {
    background: linear-gradient(135deg, var(--bg-white) 0%, var(--primary-50) 100%);
    border-radius: var(--border-radius-md);
    padding: 16px;
    text-align: center;
    box-shadow: var(--shadow-sm);
    border: 1px solid var(--primary-100);
    transition: all var(--transition-normal);
}

.stats-grid > div:hover {
    transform: translateY(-4px);
    box-shadow: var(--shadow-md);
    border-color: var(--primary-300);
}

/* ===== 历史记录列表项 ===== */
.history-list-item {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    padding: 16px;
    margin: 8px 0;
    background: linear-gradient(135deg, var(--bg-white) 0%, #FEFEFF 100%);
    border-radius: var(--border-radius-md);
    box-shadow: var(--shadow-sm);
    border-left: 4px solid var(--accent-blue);
    flex-wrap: wrap;
    transition: all var(--transition-normal);
}

.history-list-item:hover {
    box-shadow: var(--shadow-md);
    border-left-color: var(--primary-600);
    transform: translateX(4px);
}

/* ===== 导出工具栏 ===== */
.export-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 14px 18px;
    background: linear-gradient(135deg, var(--primary-50) 0%, #E3F2FD 100%);
    border-radius: var(--border-radius-md);
    margin-bottom: 14px;
    border: 1px solid var(--primary-200);
    box-shadow: var(--shadow-sm);
}

/* ===== 分页信息 ===== */
.pagination-info {
    text-align: center;
    padding: 16px;
    margin: 14px 0;
    background: linear-gradient(135deg, var(--primary-50) 0%, #E8EAF6 100%);
    border-radius: var(--border-radius-md);
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 18px;
    flex-wrap: wrap;
    border: 1px solid var(--primary-200);
    box-shadow: var(--shadow-sm);
    color: var(--primary-900);
    font-weight: 500;
}

/* ===== Primary按钮 - 蓝色主题统一 ===== */
button.primary,
.gradio-button.primary,
button[class*="primary"],
.btn-primary,
.lg.primary,
/* Gradio 6.x 特定选择器 */
button[data-testid*="primary"],
.gradio-button[data-variant="primary"],
.lg button,
button.lg,
/* 更广泛的选择器覆盖 */
div[class*="button"] button,
.gradio-row button:first-of-type,
#analyze-btn,
#export-selected-btn,
button[id*="btn"] {
    background: linear-gradient(135deg, var(--primary-900) 0%, var(--primary-700) 45%, var(--primary-600) 100%) !important;
    border: none !important;
    color: white !important;
    border-radius: var(--border-radius-md) !important;
    font-weight: 700 !important;
    letter-spacing: 0.02em;
    box-shadow: 0 4px 16px rgba(26, 35, 126, 0.35), 0 2px 4px rgba(0,0,0,0.1) !important;
    transition: all var(--transition-normal) !important;
    position: relative;
    overflow: hidden;
}

/* 强制覆盖所有主要操作按钮 - 最高优先级 */
.gradio-container button:not([class*="secondary"]):not([class*="danger"]):not(#delete-record-btn),
.gradio-container .primary,
.gradio-container [data-testid] button:not(.secondary):not(.delete-btn-warning) {
    background: linear-gradient(135deg, #1A237E 0%, #303F9F 40%, #3949AB 100%) !important;
    border-color: transparent !important;
    color: #FFFFFF !important;
}

/* 特别针对标记处的按钮 */
#analyze-btn,
#export-selected-btn,
button:has(span):contains("开始分析"),
button:has(span):contains("导出"),
button:has(span):contains("查询"),
button:has(span):contains("跳转") {
    background: linear-gradient(135deg, var(--primary-900) 0%, var(--primary-700) 50%, var(--primary-600) 100%) !important;
    color: white !important;
    border: none !important;
    box-shadow: 0 4px 16px rgba(26, 35, 126, 0.35) !important;
}

button.primary::before,
.gradio-button.primary::before {
    content: '';
    position: absolute;
    top: 0;
    left: -100%;
    width: 100%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
    transition: left 0.5s;
}

button.primary:hover,
.gradio-button.primary:hover,
button[class*="primary"]:hover,
.btn-primary:hover,
.lg.primary:hover {
    background: linear-gradient(135deg, var(--primary-800) 0%, var(--primary-600) 45%, var(--primary-500) 100%) !important;
    box-shadow: 0 6px 24px rgba(26, 35, 126, 0.45), 0 4px 8px rgba(0,0,0,0.15) !important;
    transform: translateY(-3px) !important;
}

button.primary:hover::before,
.gradio-button.primary::before:hover {
    left: 100%;
}

button.primary:active,
.gradio-button.primary:active,
button[class*="primary"]:active,
.btn-primary:active,
.lg.primary:active {
    transform: translateY(-1px) !important;
    box-shadow: 0 2px 8px rgba(26, 35, 126, 0.3) !important;
}

/* ===== Secondary按钮 - 柔和蓝色 ===== */
button.secondary,
.gradio-button.secondary,
.sm.secondary {
    background: linear-gradient(135deg, var(--primary-50) 0%, var(--primary-100) 100%) !important;
    border: 1.5px solid var(--primary-300) !important;
    color: var(--primary-800) !important;
    border-radius: var(--border-radius-sm) !important;
    font-weight: 600 !important;
    transition: all var(--transition-normal) !important;
    box-shadow: 0 2px 6px rgba(57, 73, 171, 0.12) !important;
}

button.secondary:hover,
.gradio-button.secondary:hover,
.sm.secondary:hover {
    background: linear-gradient(135deg, var(--primary-100) 0%, var(--primary-200) 100%) !important;
    border-color: var(--primary-500) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 4px 12px rgba(57, 73, 171, 0.2) !important;
}

/* ===== 大号按钮特殊样式 ===== */
.lg.primary,
button[size="lg"].primary {
    padding: 16px 36px !important;
    font-size: 1.08em !important;
    letter-spacing: 0.03em !important;
    border-radius: var(--border-radius-md) !important;
}

/* ===== 小号按钮优化 ===== */
.sm.primary,
.sm.secondary {
    padding: 7px 18px !important;
    font-size: 0.9em !important;
    border-radius: var(--border-radius-sm) !important;
}

/* ===== 卡片和容器统一 ===== */
.result-card,
.history-list-item {
    background: linear-gradient(135deg, var(--bg-white) 0%, #FDFDFF 100%) !important;
    border: 1px solid var(--primary-50) !important;
    border-left: 4px solid var(--primary-500) !important;
    box-shadow: 0 3px 14px rgba(57, 73, 171, 0.09) !important;
    transition: all var(--transition-normal) !important;
}

.result-card:hover,
.history-list-item:hover {
    box-shadow: 0 6px 22px rgba(57, 73, 171, 0.17) !important;
    border-left-color: var(--primary-700) !important;
    transform: translateX(4px) !important;
}

/* ===== Tab标签页统一样式 ===== */
.tab-nav button,
.tabs button {
    background: transparent !important;
    color: var(--primary-600) !important;
    border-bottom: 2.5px solid transparent !important;
    font-weight: 600 !important;
    font-size: 0.95em !important;
    transition: all var(--transition-normal) !important;
    padding: 12px 18px !important;
    letter-spacing: 0.01em;
}

.tab-nav button.selected,
.tabs button.selected,
.tab-nav button:hover,
.tabs button:hover {
    color: var(--primary-900) !important;
    border-bottom-color: var(--primary-500) !important;
    background: linear-gradient(180deg, transparent 0%, rgba(57, 73, 171, 0.04) 100%) !important;
}

/* ===== 输入框和下拉框统一样式 ===== */
input[type="text"],
input[type="number"],
select,
textarea {
    border: 1.5px solid var(--primary-200) !important;
    border-radius: var(--border-radius-sm) !important;
    transition: all var(--transition-normal) !important;
    background: var(--bg-white) !important;
    font-size: 0.95em !important;
}

input[type="text"]:focus,
input[type="number"]:focus,
select:focus,
textarea:focus {
    border-color: var(--primary-500) !important;
    box-shadow: 0 0 0 4px rgba(57, 73, 171, 0.12), 0 2px 8px rgba(57, 73, 171, 0.1) !important;
    outline: none !important;
}

/* ===== 删除按钮特殊样式 - 红色警告色（保持功能性区分） ===== */
#delete-record-btn,
button#delete-record-btn,
.delete-btn-warning {
    background: linear-gradient(135deg, #D32F2F 0%, #C62828 50%, #B71C1C 100%) !important;
    border: none !important;
    color: white !important;
    border-radius: var(--border-radius-sm) !important;
    font-weight: 700 !important;
    box-shadow: 0 3px 12px rgba(198, 40, 40, 0.3) !important;
    transition: all var(--transition-normal) !important;
}

#delete-record-btn:hover,
button#delete-record-btn:hover,
.delete-btn-warning:hover {
    background: linear-gradient(135deg, #E53935 0%, #D32F2F 50%, #C62828 100%) !important;
    box-shadow: 0 5px 20px rgba(198, 40, 40, 0.4) !important;
    transform: translateY(-2px) !important;
}

/* ===== 删除链接样式 ===== */
[onclick*="deleteRecord"] {
    color: var(--danger-red) !important;
    cursor: pointer !important;
    transition: all var(--transition-fast) !important;
    padding: 5px 10px !important;
    border-radius: var(--border-radius-sm) !important;
    background: transparent !important;
    font-weight: 600 !important;
}

[onclick*="deleteRecord"]:hover {
    background: rgba(244, 67, 54, 0.08) !important;
    color: #C62828 !important;
    text-decoration: none !important;
}

/* ===== 媒体查询 - 响应式优化 ===== */

/* 平板及以下 */
@media screen and (max-width: 1200px) {
    .main-content-grid {
        grid-template-columns: 1fr;
        gap: 24px;
    }

    .gradio-container {
        width: 98% !important;
        padding: 12px !important;
    }
}

/* 手机竖屏 */
@media screen and (max-width: 768px) {
    .header-title h1 {
        font-size: 1.5em;
    }

    .header-title p {
        font-size: 0.88em;
    }

    .stats-grid {
        grid-template-columns: repeat(2, 1fr);
    }

    .export-toolbar {
        flex-direction: column;
        align-items: stretch;
    }

    .button-group-responsive {
        justify-content: center;
    }

    .tab-nav button,
    .tabs button {
        padding: 10px 14px;
        font-size: 0.88em;
    }

    .lg.primary,
    button[size="lg"].primary {
        padding: 14px 28px !important;
        font-size: 1em !important;
    }
}

/* 超小屏手机 */
@media screen and (max-width: 480px) {
    .header-title {
        padding: 16px;
    }

    .header-title h1 {
        font-size: 1.3em;
    }

    .stats-grid {
        grid-template-columns: 1fr;
    }

    .history-list-item {
        flex-direction: column;
    }

    .pagination-info {
        font-size: 0.9em;
        padding: 12px;
        gap: 12px;
    }

    .main-content-grid {
        gap: 18px;
    }
}

/* 大屏幕优化 */
@media screen and (min-width: 1600px) {
    .gradio-container {
        width: 94% !important;
        max-width: 1800px !important;
        padding: clamp(24px, 3vw, 36px) !important;
    }

    .main-content-grid {
        grid-template-columns: minmax(440px, 480px) 1fr;
        gap: 36px;
    }

    .header-title h1 {
        font-size: 2.6em;
    }
}

/* ===== 图片区域特殊处理 ===== */
img, canvas {
    max-width: 100% !important;
    height: auto !important;
    object-fit: contain;
    border-radius: var(--border-radius-sm);
}

/* ===== 隐藏滚动条但保持功能 ===== */
.hide-scrollbar::-webkit-scrollbar {
    display: none;
}
.hide-scrollbar {
    -ms-overflow-style: none;
    scrollbar-width: none;
}

/* ===== 全局动画优化 ===== */
* {
    transition-property: width, height, padding, margin, font-size, background-color, border-color, box-shadow;
    transition-duration: var(--transition-fast);
    transition-timing-function: ease-out;
}

/* ===== Accordion组件优化 ===== */
.gradio-accordion {
    border: 1px solid var(--primary-100) !important;
    border-radius: var(--border-radius-md) !important;
    box-shadow: var(--shadow-sm) !important;
    overflow: hidden;
}

.gradio-accordion summary {
    background: linear-gradient(135deg, var(--primary-50) 0%, var(--bg-white) 100%) !important;
    color: var(--primary-900) !important;
    font-weight: 700 !important;
    padding: 14px 18px !important;
    border-bottom: 1px solid var(--primary-100) !important;
}

/* ===== Slider滑块优化 - 蓝色主题 ===== */
input[type="range"] {
    accent-color: var(--primary-500) !important;
    height: 6px !important;
    background: linear-gradient(90deg, var(--primary-200) 0%, var(--primary-400) 100%) !important;
    border-radius: 3px !important;
    outline: none !important;
}

/* Gradio Slider组件特殊处理 */
.gradio-slider input[type="range"],
.slider input[type="range"],
input[type="range"]::-webkit-slider-thumb,
input[type="range"]::-moz-range-thumb {
    accent-color: var(--primary-600) !important;
    background: var(--primary-600) !important;
}

input[type="range"]::-webkit-slider-runnable-track {
    background: linear-gradient(90deg, var(--primary-200), var(--primary-500)) !important;
    height: 6px !important;
    border-radius: 3px !important;
}

input[type="range"]::-webkit-slider-thumb {
    appearance: none !important;
    width: 18px !important;
    height: 18px !important;
    background: linear-gradient(135deg, var(--primary-600), var(--primary-500)) !important;
    border: 2px solid white !important;
    border-radius: 50% !important;
    box-shadow: 0 2px 6px rgba(57, 73, 171, 0.3) !important;
    cursor: pointer !important;
    margin-top: -6px !important;
}

input[type="range"]::-moz-range-track {
    background: linear-gradient(90deg, var(--primary-200), var(--primary-500)) !important;
    height: 6px !important;
    border-radius: 3px !important;
}

input[type="range"]::-moz-range-thumb {
    width: 18px !important;
    height: 18px !important;
    background: linear-gradient(135deg, var(--primary-600), var(--primary-500)) !important;
    border: 2px solid white !important;
    border-radius: 50% !important;
    box-shadow: 0 2px 6px rgba(57, 73, 171, 0.3) !important;
    cursor: pointer !important;
}

/* 强制覆盖滑块颜色 - 针对Gradio默认橙色 */
.gradio-container .slider-container,
.gradio-container [data-testid] input[type="range"],
.gradio-slider [class*="slider"] {
    --thumb-color: var(--primary-600) !important;
    --track-color: var(--primary-300) !important;
}

/* ===== Checkbox复选框优化 ===== */
input[type="checkbox"] {
    accent-color: var(--primary-500) !important;
    cursor: pointer !important;
    width: 18px !important;
    height: 18px !important;
}

/* ===== 下拉选择器优化 ===== */
select {
    cursor: pointer !important;
    appearance: none !important;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath fill='%233F51B5' d='M6 8L1 3h10z'/%3E%3C/svg%3E") !important;
    background-repeat: no-repeat !important;
    background-position: right 12px center !important;
    padding-right: 36px !important;
}

/* ===== 工具提示优化 ===== */
[title] {
    position: relative;
}

/* ===== 加载状态指示器 ===== */
.loading-indicator {
    display: inline-block;
    width: 20px;
    height: 20px;
    border: 3px solid var(--primary-100);
    border-top-color: var(--primary-500);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
}

@keyframes spin {
    to { transform: rotate(360deg); }
}

/* ===== 成功/错误消息统一样式 ===== */
.message-success {
    background: linear-gradient(135deg, #E8F5E9 0%, #C8E6C9 100%);
    color: #2E7D32;
    padding: 12px 18px;
    border-radius: var(--border-radius-sm);
    border-left: 4px solid var(--success-green);
    font-weight: 600;
}

.message-error {
    background: linear-gradient(135deg, #FFEBEE 0%, #FFCDD2 100%);
    color: #C62828;
    padding: 12px 18px;
    border-radius: var(--border-radius-sm);
    border-left: 4px solid var(--danger-red);
    font-weight: 600;
}

.message-warning {
    background: linear-gradient(135deg, #FFF3E0 0%, #FFE0B2 100%);
    color: #E65100;
    padding: 12px 18px;
    border-radius: var(--border-radius-sm);
    border-left: 4px solid var(--warning-orange);
    font-weight: 600;
}

/* ===== 打印样式优化 ===== */
@media print {
    body {
        background: white !important;
    }

    .gradio-container {
        box-shadow: none !important;
        width: 100% !important;
        max-width: 100% !important;
    }

    .header-title {
        background: var(--primary-900) !important;
        -webkit-print-color-adjust: exact;
        print-color-adjust: exact;
    }

    button, .upload-box {
        display: none !important;
    }
}

/* ===== 强制颜色覆盖 - 解决Gradio 6.x橙色遗留问题 ===== */

/* 全局按钮颜色强制覆盖 */
.gradio-container button:not(.secondary):not(.delete-btn-warning):not([style*="red"]):not([style*="danger"]) {
    background: linear-gradient(135deg, #1A237E 0%, #303F9F 50%, #3949AB 100%) !important;
    color: #FFFFFF !important;
    border-color: transparent !important;
}

/* 按钮悬停状态 */
.gradio-container button:hover:not(.secondary):not(.delete-btn-warning) {
    background: linear-gradient(135deg, #283593 0%, #3949AB 50%, #5C6BC0 100%) !important;
    box-shadow: 0 6px 24px rgba(26, 35, 126, 0.4) !important;
}

/* 强制移除所有橙色相关样式 */
button[style*="orange"],
button[style*="#FF"],
button[style*="rgb(255"],
.gradio-container [class*="primary"] {
    background-image: linear-gradient(135deg, #1A237E 0%, #303F9F 50%, #3949AB 100%) !important;
    background-color: #303F9F !important;
}

/* 针对特定ID的按钮 */
#analyze-btn,
#export-selected-btn {
    background: linear-gradient(135deg, var(--primary-900) 0%, var(--primary-700) 50%, var(--primary-600) 100%) !important;
    color: white !important;
    border: none !important;
    box-shadow: 0 4px 16px rgba(26, 35, 126, 0.35) !important;
    font-weight: 800 !important;
}

#analyze-btn:hover,
#export-selected-btn:hover {
    background: linear-gradient(135deg, var(--primary-800) 0%, var(--primary-600) 50%, var(--primary-500) 100%) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 24px rgba(26, 35, 126, 0.45) !important;
}
</style>
"""


def create_confidence_bar_html(confidence, class_name, index=0):
    pct = confidence * 100
    color = CONFIDENCE_COLORS[min(int(pct // 10), len(CONFIDENCE_COLORS) - 1)]
    bar_height = 28 if pct > 70 else 20
    class_name_zh = get_class_name_zh(class_name)

    return f"""
    <div style="display:flex;align-items:center;margin:6px 0;gap:10px;">
        <span style="min-width:120px;font-weight:600;">{class_name_zh}</span>
        <div style="flex:1;height:{bar_height}px;background:#e0e0e0;border-radius:14px;overflow:hidden;">
            <div style="width:{pct:.1f}%;height:100%;background:{color};border-radius:14px;
                transition:width 0.8s ease;display:flex;align-items:center;justify-content:flex-end;padding-right:10px;">
                <span style="color:white;font-weight:700;font-size:0.9em;text-shadow:0 1px 2px rgba(0,0,0,0.3);">
                    {pct:.1f}%
                </span>
            </div>
        </div>
        <span style="min-width:55px;text-align:right;font-weight:600;font-size:0.95em;">{confidence:.4f}</span>
    </div>
    """


def create_disease_card_html(disease_info, class_name, confidence):
    name_zh = disease_info["name_zh"]
    name_en = disease_info["name_en"]
    risk_level = disease_info["risk_level"]
    definition = disease_info["definition"]
    recommendation = disease_info["recommendation"]

    risk_color = RISK_COLOR_MAP.get(_extract_base_risk_label(risk_level), "#9E9E9E")
    risk_icon = RISK_ICON_MAP.get(_extract_base_risk_label(risk_level), "⚪")

    return f"""
    <div style="background:#ffffff;border-radius:12px;padding:20px;margin:8px 0;
        box-shadow:0 2px 8px rgba(0,0,0,0.08);border-left:5px solid {risk_color};">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">
            <div>
                <div style="font-size:1.4em;font-weight:700;color:#1a237e;">{name_zh}</div>
                <div style="color:#666;font-size:0.9em;margin-top:2px;">{name_en}</div>
            </div>
            <div style="display:flex;align-items:center;gap:10px;">
                <span style="background:{risk_color};color:white;padding:5px 16px;border-radius:20px;
                    font-weight:600;font-size:0.9em;">{risk_icon} {risk_level}</span>
            </div>
        </div>
        <div style="margin-top:12px;padding:12px;background:#f5f5f5;border-radius:8px;">
            <div style="font-weight:600;color:#283593;margin-bottom:6px;">📖 疾病定义</div>
            <div style="color:#333;line-height:1.7;">{definition}</div>
        </div>
        <div style="margin-top:10px;padding:12px;background:#fff3e0;border-radius:8px;border-left:3px solid #FF9800;">
            <div style="font-weight:600;color:#E65100;margin-bottom:4px;">💡 建议</div>
            <div style="color:#555;line-height:1.6;">{recommendation}</div>
        </div>
    </div>
    """


def create_causes_html(causes):
    items_html = ""
    for cause in causes:
        items_html += f'<li>{cause}</li>'
    return f"""
    <div style="background:#ffffff;border-radius:12px;padding:20px;margin:8px 0;
        box-shadow:0 2px 8px rgba(0,0,0,0.08);">
        <div style="font-size:1.2em;font-weight:700;color:#1a237e;margin-bottom:12px;">
            🔬 可能的原因分析
        </div>
        <ul style="list-style:none;padding:0;margin:0;">
            {items_html}
        </ul>
    </div>
    """


def create_clinical_features_html(features):
    items_html = ""
    for f in features:
        items_html += f'<li style="padding:6px 0;color:#333;">• {f}</li>'
    return f"""
    <div style="background:#ffffff;border-radius:12px;padding:20px;margin:8px 0;
        box-shadow:0 2px 8px rgba(0,0,0,0.08);">
        <div style="font-size:1.2em;font-weight:700;color:#1a237e;margin-bottom:12px;">
            🏥 临床表现
        </div>
        <ul style="list-style:none;padding:0 8px;margin:0;">
            {items_html}
        </ul>
    </div>
    """


class SkinLesionApp:
    def __init__(self):
        self.engine = None
        self._engine_error = None
        self._last_detections = []
        self._last_original_bgr = None
        self.hist_page = None
        self.hist_search_btn = None
        self.hist_prev_btn = None
        self.hist_next_btn = None
        self._init_engine()

    def _init_engine(self):
        try:
            self.engine = InferenceEngine(lazy_load=True)
        except (InferenceError, FileNotFoundError) as e:
            print(f"[警告] 模型路径查找失败: {e}")
            self.engine = None
            self._engine_error = str(e)

    def _ensure_engine(self):
        if self.engine is None:
            raise gr.Error(
                f"模型未加载，请检查模型文件是否存在。\n错误详情: {getattr(self, '_engine_error', '未知错误')}"
            )
        try:
            self.engine.wait_until_loaded(timeout=300)
        except InferenceError as e:
            raise gr.Error(f"模型加载失败: {e}")

    def get_model_status(self):
        if self.engine is None:
            return "❌ 模型路径查找失败 - 请检查模型文件"
        if self.engine.is_loaded:
            return f"✅ 模型已就绪 | 设备: {self.engine.device} | 路径: {self.engine.model_path}"
        return "⏳ 模型正在后台加载中，请稍候...（首次加载预计需要 10-30 秒）"

    def process_image(self, image, conf_threshold, iou_threshold):
        import time as _time
        _t0 = _time.time()

        empty_html = "<div style='color:#999;text-align:center;padding:40px;'>请先上传一张皮肤病变图片</div>"
        empty_status = "等待分析..."

        if image is None:
            return (
                None, None, None,
                empty_html,
                empty_html,
                empty_html,
                empty_html,
                empty_html,
                empty_html,
                empty_status
            )

        try:
            self._ensure_engine()
            print(f"[计时] 模型就绪检查: {(_time.time() - _t0)*1000:.0f}ms")
        except gr.Error as e:
            return (
                image, None, None,
                f"<div style='color:#F44336;text-align:center;padding:40px;'>❌ {str(e)}</div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "模型加载失败"
            )

        try:
            img_info = get_image_info(validate_and_load(image))
            img_info["image_name"] = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            result_data = self.engine.analyze(image, conf_threshold, iou_threshold)
        except ImageValidationError as e:
            return (
                None, None, None,
                f"<div style='color:#F44336;text-align:center;padding:40px;'>❌ 图片错误: {str(e)}</div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "图片格式错误"
            )
        except InferenceError as e:
            return (
                image, None, None,
                f"<div style='color:#F44336;text-align:center;padding:40px;'>❌ 推理失败: {str(e)}</div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "推理失败"
            )
        except Exception as e:
            traceback.print_exc()
            return (
                None, None, None,
                f"<div style='color:#F44336;text-align:center;padding:40px;'>❌ 系统错误: {str(e)}</div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "<div style='color:#999;text-align:center;padding:40px;'></div>",
                "系统错误"
            )

        detections = result_data["detections"]
        annotated_image = result_data["annotated_image"]
        inference_time = result_data["inference_time_ms"]

        self._last_detections = detections
        self._last_original_bgr = validate_and_load(image)

        risk_assessment = assess_risk_level(detections, conf_threshold)
        risk_report_html = generate_risk_report_html(risk_assessment)

        original_bgr = self._last_original_bgr
        segmentation_preview = result_data["original_image"]
        if detections:
            try:
                segmentation_overlay = generate_segmentation_overlay(original_bgr, detections)
                segmentation_preview = preprocess_for_display(segmentation_overlay)
            except Exception:
                traceback.print_exc()
                print("[警告] 病灶分割可视化生成失败，使用原始图像替代")
                segmentation_preview = result_data["original_image"]

        info_str = (
            f"图片尺寸: {img_info['width']}×{img_info['height']} | "
            f"大小: {img_info['size_mb']:.2f}MB | "
            f"推理耗时: {inference_time:.0f}ms | "
            f"检测数量: {len(detections)} | "
            f"风险等级: {risk_assessment['risk_level_label']}"
        )

        try:
            import cv2
            from pathlib import Path

            images_dir = Path(__file__).parent / "data" / "images"
            images_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            record_id_prefix = f"{timestamp}_{img_info.get('image_name', 'unknown')}"

            original_image_path = None
            annotated_image_path = None
            segmentation_image_path = None

            original_bgr = self._last_original_bgr
            if original_bgr is not None:
                orig_filename = f"{record_id_prefix}_original.jpg"
                orig_path = images_dir / orig_filename
                cv2.imwrite(str(orig_path), original_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                original_image_path = str(orig_path)

            if annotated_image is not None:
                ann_filename = f"{record_id_prefix}_annotated.jpg"
                ann_path = images_dir / ann_filename
                ann_bgr = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(ann_path), ann_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                annotated_image_path = str(ann_path)

            if segmentation_preview is not None and not np.array_equal(segmentation_preview, result_data["original_image"]):
                seg_filename = f"{record_id_prefix}_segmentation.jpg"
                seg_path = images_dir / seg_filename
                seg_bgr = cv2.cvtColor(segmentation_preview, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(seg_path), seg_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                segmentation_image_path = str(seg_path)

            save_record_id = save_detection_result(
                user_id="default",
                image_info=img_info,
                result_data=result_data,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                risk_assessment=risk_assessment,
                original_image_path=original_image_path,
                annotated_image_path=annotated_image_path,
                segmentation_image_path=segmentation_image_path,
            )
            info_str += f" | 💾 已保存 (ID: {save_record_id[:8]}...)"
        except Exception as save_err:
            traceback.print_exc()
            info_str += f" | ⚠️ 保存失败: {save_err}"

        if len(detections) == 0:
            return (
                result_data["original_image"],
                annotated_image if annotated_image is not None else None,
                result_data["original_image"],
                "<div style='color:#FF9800;text-align:center;padding:30px;font-size:1.1em;'>"
                "🔍 未检测到明确的皮肤病变<br>"
                "<span style='font-size:0.9em;color:#888;'>"
                "建议尝试调整置信度阈值或使用不同角度/光照的图片重试<br>"
                "如有疑虑，请咨询专业皮肤科医生</span></div>",
                "<div style='color:#888;text-align:center;padding:30px;'>未检测到病变，暂无详情</div>",
                "<div style='color:#888;text-align:center;padding:30px;'>未检测到病变，暂无详情</div>",
                "<div style='color:#888;text-align:center;padding:30px;'>未检测到病变，暂无详情</div>",
                risk_report_html,
                "<div style='color:#888;text-align:center;padding:30px;'>未检测到病灶，无需分割</div>",
                info_str
            )

        confidence_html = '<div style="padding:10px;">'
        for i, det in enumerate(detections):
            confidence_html += create_confidence_bar_html(
                det["confidence"], det["class_name"], i
            )
        confidence_html += '</div>'

        top_detection = detections[0]
        top_class = top_detection["class_name"]
        top_conf = top_detection["confidence"]
        disease_info = get_disease_info(top_class)
        disease_card = create_disease_card_html(disease_info, top_class, top_conf)
        causes_html = create_causes_html(disease_info["causes"])
        clinical_html = create_clinical_features_html(disease_info["clinical_features"])

        seg_legend_html = generate_legend_html(detections)
        seg_html = seg_legend_html + generate_view_mode_html("overlay")

        print(f"[计时] 总处理耗时: {(_time.time() - _t0)*1000:.0f}ms")

        return (
            result_data["original_image"],
            annotated_image if annotated_image is not None else None,
            segmentation_preview,
            confidence_html,
            disease_card,
            causes_html,
            clinical_html,
            risk_report_html,
            seg_html,
            info_str
        )

    def reload_model_handler(self, model_path):
        if self.engine is None:
            raise gr.Error("引擎未初始化")
        try:
            new_path, device = self.engine.reload_model(model_path)
            return f"✅ 模型已重新加载: {new_path}\n🖥️ 设备: {device}"
        except Exception as e:
            raise gr.Error(f"模型重载失败: {str(e)}")

    def _get_filter_choices(self):
        from disease_info import CLASS_NAME_ZH_MAP as cn_map

        try:
            opts = get_filter_options()
        except Exception:
            opts = {"classes": [], "risk_levels": []}

        all_classes = set(cn_map.keys())
        db_classes = set(opts["classes"])
        merged_classes = sorted(all_classes | db_classes)

        class_choices = ["全部"] + [
            f"{cls} ({cn_map.get(cls, cls)})" for cls in merged_classes
        ]
        risk_choices = ["全部"] + opts["risk_levels"]
        return {"classes": class_choices, "risk_levels": risk_choices}

    def _parse_class_value(self, value):
        if not value or value == "全部":
            return None
        return value.split(" (")[0] if " (" in value else value

    def load_filter_options_handler(self):
        choices = self._get_filter_choices()
        return (
            gr.Dropdown(choices=choices["classes"], value="全部"),
            gr.Dropdown(choices=choices["risk_levels"], value="全部"),
        )

    def _generate_pagination_html(self, current_page, total_pages, total_records):
        if total_pages <= 1:
            return ""

        page_buttons = []
        max_visible = 7

        def create_page_btn(page_num, label=None):
            is_current = page_num == current_page
            btn_text = str(label or page_num)
            if is_current:
                return (f'<span style="display:inline-flex;align-items:center;justify-content:center;'
                        f'min-width:32px;height:32px;padding:0 8px;margin:2px;'
                        f'background:#1976D2;color:white;border-radius:8px;font-weight:700;'
                        f'font-size:0.9em;cursor:default;box-shadow:0 2px 4px rgba(25,118,210,0.3);">'
                        f'{btn_text}</span>')
            return (f'<span style="display:inline-flex;align-items:center;justify-content:center;'
                    f'min-width:32px;height:32px;padding:0 8px;margin:2px;'
                    f'background:white;color:#1976D2;border:1px solid #90CAF9;border-radius:8px;'
                    f'font-weight:600;font-size:0.9em;">'
                    f'{btn_text}</span>')

        if total_pages <= max_visible + 2:
            for p in range(1, total_pages + 1):
                page_buttons.append(create_page_btn(p))
        else:
            page_buttons.append(create_page_btn(1))

            if current_page > 4:
                page_buttons.append('<span style="margin:2px 4px;color:#999;font-weight:700;">...</span>')

            start = max(2, current_page - 2)
            end = min(total_pages - 1, current_page + 2)

            if current_page <= 4:
                end = max_visible - 1
            if current_page >= total_pages - 3:
                start = total_pages - max_visible + 2

            for p in range(start, end + 1):
                page_buttons.append(create_page_btn(p))

            if current_page < total_pages - 3:
                page_buttons.append('<span style="margin:2px 4px;color:#999;font-weight:700;">...</span>')

            page_buttons.append(create_page_btn(total_pages))

        pagination_html = f"""
        <div style="background:linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);border-radius:12px;
            padding:16px;margin:12px 0;display:flex;align-items:center;justify-content:center;gap:12px;
            flex-wrap:wrap;box-shadow:0 2px 8px rgba(0,0,0,0.08);">
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
                <div style="display:flex;align-items:center;gap:6px;">
                    <span style="font-weight:700;color:#1565C0;font-size:1.05em;">📄 第 {current_page}/{total_pages} 页</span>
                    <span style="color:#ccc;">|</span>
                    <span style="color:#555;font-size:0.92em;">共 <b style="color:#1976D2;">{total_records}</b> 条</span>
                    <span style="color:#ccc;">|</span>
                    <span style="color:#555;font-size:0.88em;">每页 <b style="color:#1976D2;">3</b> 条</span>
                </div>
                <div style="display:flex;align-items:center;gap:4px;margin-left:10px;padding-left:10px;border-left:2px solid #90CAF9;">
                    {''.join(page_buttons)}
                </div>
                <div style="margin-left:10px;padding-left:10px;border-left:2px solid #90CAF9;
                    color:#666;font-size:0.85em;font-style:italic;">
                    💡 使用左侧"⚡ 跳转"按钮快速跳转至指定页码
                </div>
            </div>
        </div>
        """
        return pagination_html

    def jump_to_page_handler(self, detection_class, risk_level, target_page):
        try:
            page_num = int(target_page) if target_page else 1
            if page_num < 1:
                page_num = 1
        except (ValueError, TypeError):
            page_num = 1
        return self._query_with_page(detection_class, risk_level, page_num)

    def query_history_handler(self, detection_class, risk_level, page):
        page = 1
        try:
            detection_class_value = self._parse_class_value(detection_class)
            result = query_history(
                user_id="default",
                detection_class=detection_class_value,
                risk_level=risk_level if risk_level and risk_level != "全部" else None,
                page=max(1, int(page)) if page else 1,
                page_size=3,
            )
            records = result["records"]
            if not records:
                return (
                    "<div style='color:#888;text-align:center;padding:40px;'>📭 暂无匹配的历史记录</div>",
                    gr.Dropdown(choices=self._get_filter_choices()["classes"], value=detection_class),
                    gr.Dropdown(choices=self._get_filter_choices()["risk_levels"], value=risk_level),
                    "",
                    1
                )

            html_parts = []
            for rec in records:
                risk_level_label = rec.get("top_detection_risk_level", "未知") or "未知"
                risk_config = RISK_LEVEL_CONFIG.get(
                    _risk_label_to_key(risk_level_label),
                    {"color": "#9E9E9E", "icon": "⚪"}
                )

                class_zh = CLASS_NAME_ZH_MAP.get(rec.get("top_detection_class", ""), rec.get("top_detection_class", "无"))

                detail_summary = ""
                for d in rec.get("details", [])[:5]:
                    d_zh = d.get("class_name_zh", d.get("class_name", ""))
                    detail_summary += f"""<span style="display:inline-block;background:#f0f0f0;
                        padding:2px 8px;border-radius:10px;margin:2px;font-size:0.78em;">
                        {d_zh} {(d.get('confidence_pct') or 0):.1f}%</span> """

                created_at = rec.get("created_at", "")
                if created_at:
                    created_display = created_at[:16] if len(created_at) >= 16 else created_at

                html_parts.append(f"""
                <div style="background:white;border-radius:10px;padding:14px;margin:6px 0;
                    box-shadow:0 2px 6px rgba(0,0,0,0.07);border-left:4px solid {risk_config['color']};
                    display:flex;align-items:center;gap:12px;">
                    <input type="checkbox" class="record-checkbox" value="{rec['id']}"
                        style="width:18px;height:18px;cursor:pointer;flex-shrink:0;"
                        onchange="updateSelectionCount()">
                    <div style="flex:1;">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                            <div>
                                <span style="font-size:1.1em;font-weight:700;color:#1a237e;">{class_zh}</span>
                                <span style="margin-left:8px;background:{risk_config['color']};color:white;
                                    padding:2px 10px;border-radius:12px;font-size:0.82em;font-weight:600;">
                                    {risk_config['icon']} {risk_level_label}</span>
                            </div>
                            <div style="font-size:0.82em;color:#888;">📅 {created_display}</div>
                        </div>
                        <div style="margin-top:6px;font-size:0.85em;color:#555;">
                            置信度: {(rec.get('top_detection_confidence') or 0):.2%} |
                            检测数量: {rec.get('num_detections') or 0} |
                            推理耗时: {(rec.get('inference_time_ms') or 0):.0f}ms
                        </div>
                        <div style="margin-top:4px;">{detail_summary}</div>
                        <div style="margin-top:6px;display:flex;gap:6px;">
                            <span style="cursor:pointer;color:#F44336;font-size:0.8em;font-weight:600;"
                                onclick="deleteRecord('{rec['id']}')">
                                🗑️ 删除</span>
                        </div>
                    </div>
                </div>
                """)

            prev_btn_bg = "#1976D2" if result["page"] > 1 else "#ccc"
            prev_btn_cursor = "pointer" if result["page"] > 1 else "not-allowed"
            next_btn_bg = "#1976D2" if result["page"] < result["total_pages"] else "#ccc"
            next_btn_cursor = "pointer" if result["page"] < result["total_pages"] else "not-allowed"

            page_info = self._generate_pagination_html(
                result['page'], result['total_pages'], result['total']
            )

            all_record_ids = ",".join([rec['id'] for rec in records])
            html_result = page_info + "".join(html_parts)
            return (
                html_result,
                gr.Dropdown(choices=self._get_filter_choices()["classes"], value=detection_class),
                gr.Dropdown(choices=self._get_filter_choices()["risk_levels"], value=risk_level),
                all_record_ids,
                result["page"]
            )
        except Exception as e:
            return (
                f"<div style='color:#F44336;text-align:center;padding:20px;'>❌ 查询失败: {str(e)}</div>",
                gr.Dropdown(),
                gr.Dropdown(),
                "",
                1
            )

    def prev_page_handler(self, detection_class, risk_level, current_page):
        new_page = max(1, (current_page or 1) - 1)
        return self._query_with_page(detection_class, risk_level, new_page)

    def next_page_handler(self, detection_class, risk_level, current_page):
        new_page = (current_page or 1) + 1
        return self._query_with_page(detection_class, risk_level, new_page)

    def _query_with_page(self, detection_class, risk_level, page):
        try:
            detection_class_value = self._parse_class_value(detection_class)
            result = query_history(
                user_id="default",
                detection_class=detection_class_value,
                risk_level=risk_level if risk_level and risk_level != "全部" else None,
                page=max(1, int(page)) if page else 1,
                page_size=3,
            )
            records = result["records"]
            if not records:
                return (
                    "<div style='color:#888;text-align:center;padding:40px;'>📭 暂无匹配的历史记录</div>",
                    gr.Dropdown(choices=self._get_filter_choices()["classes"], value=detection_class),
                    gr.Dropdown(choices=self._get_filter_choices()["risk_levels"], value=risk_level),
                    "",
                    result["page"]
                )

            html_parts = []
            for rec in records:
                risk_level_label = rec.get("top_detection_risk_level", "未知") or "未知"
                risk_config = RISK_LEVEL_CONFIG.get(
                    _risk_label_to_key(risk_level_label),
                    {"color": "#9E9E9E", "icon": "⚪"}
                )

                class_zh = CLASS_NAME_ZH_MAP.get(rec.get("top_detection_class", ""), rec.get("top_detection_class", "无"))

                detail_summary = ""
                for d in rec.get("details", [])[:5]:
                    d_zh = d.get("class_name_zh", d.get("class_name", ""))
                    detail_summary += f"""<span style="display:inline-block;background:#f0f0f0;
                        padding:2px 8px;border-radius:10px;margin:2px;font-size:0.78em;">
                        {d_zh} {(d.get('confidence_pct') or 0):.1f}%</span> """

                created_at = rec.get("created_at", "")
                if created_at:
                    created_display = created_at[:16] if len(created_at) >= 16 else created_at

                html_parts.append(f"""
                <div style="background:white;border-radius:10px;padding:14px;margin:6px 0;
                    box-shadow:0 2px 6px rgba(0,0,0,0.07);border-left:4px solid {risk_config['color']};
                    display:flex;align-items:center;gap:12px;">
                    <input type="checkbox" class="record-checkbox" value="{rec['id']}"
                        style="width:18px;height:18px;cursor:pointer;flex-shrink:0;"
                        onchange="updateSelectionCount()">
                    <div style="flex:1;">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                            <div>
                                <span style="font-size:1.1em;font-weight:700;color:#1a237e;">{class_zh}</span>
                                <span style="margin-left:8px;background:{risk_config['color']};color:white;
                                    padding:2px 10px;border-radius:12px;font-size:0.82em;font-weight:600;">
                                    {risk_config['icon']} {risk_level_label}</span>
                            </div>
                            <div style="font-size:0.82em;color:#888;">📅 {created_display}</div>
                        </div>
                        <div style="margin-top:6px;font-size:0.85em;color:#555;">
                            置信度: {(rec.get('top_detection_confidence') or 0):.2%} |
                            检测数量: {rec.get('num_detections') or 0} |
                            推理耗时: {(rec.get('inference_time_ms') or 0):.0f}ms
                        </div>
                        <div style="margin-top:4px;">{detail_summary}</div>
                        <div style="margin-top:6px;display:flex;gap:6px;">
                            <span style="cursor:pointer;color:#F44336;font-size:0.8em;font-weight:600;"
                                onclick="deleteRecord('{rec['id']}')">
                                🗑️ 删除</span>
                        </div>
                    </div>
                </div>
                """)

            prev_btn_bg = "#1976D2" if result["page"] > 1 else "#ccc"
            prev_btn_cursor = "pointer" if result["page"] > 1 else "not-allowed"
            next_btn_bg = "#1976D2" if result["page"] < result["total_pages"] else "#ccc"
            next_btn_cursor = "pointer" if result["page"] < result["total_pages"] else "not-allowed"

            page_info = self._generate_pagination_html(
                result['page'], result['total_pages'], result['total']
            )

            all_record_ids = ",".join([rec['id'] for rec in records])
            html_result = page_info + "".join(html_parts)
            return (
                html_result,
                gr.Dropdown(choices=self._get_filter_choices()["classes"], value=detection_class),
                gr.Dropdown(choices=self._get_filter_choices()["risk_levels"], value=risk_level),
                all_record_ids,
                result["page"]
            )
        except Exception as e:
            return (
                f"<div style='color:#F44336;text-align:center;padding:20px;'>❌ 查询失败: {str(e)}</div>",
                gr.Dropdown(),
                gr.Dropdown(),
                "",
                page
            )

    def view_record_detail_handler(self, record_id):
        if not record_id:
            return "<div style='color:#888;text-align:center;padding:40px;'>请选择一条记录查看</div>"
        try:
            rec = get_record_detail(record_id)
            if not rec:
                return "<div style='color:#F44336;text-align:center;padding:40px;'>❌ 记录不存在</div>"

            risk_label = rec.get("top_detection_risk_level", "未知") or "未知"
            risk_config = RISK_LEVEL_CONFIG.get(
                _risk_label_to_key(risk_label),
                {"color": "#9E9E9E", "icon": "⚪", "bg_color": "#f5f5f5", "border_color": "#9E9E9E"}
            )

            class_zh = CLASS_NAME_ZH_MAP.get(rec.get("top_detection_class", ""), rec.get("top_detection_class", "无"))

            details_rows = ""
            for d in rec.get("details", []):
                d_zh = d.get("class_name_zh", d.get("class_name", ""))
                d_risk = d.get("risk_level", "未知") or "未知"
                details_rows += f"""
                <tr>
                    <td style="padding:5px 8px;">{d_zh}</td>
                    <td style="padding:5px 8px;">{d.get('class_name', '')}</td>
                    <td style="padding:5px 8px;text-align:center;">{(d.get('confidence_pct') or 0):.1f}%</td>
                    <td style="padding:5px 8px;text-align:center;">
                        [{d.get('bbox_x1', 0)},{d.get('bbox_y1', 0)},{d.get('bbox_x2', 0)},{d.get('bbox_y2', 0)}]</td>
                    <td style="padding:5px 8px;text-align:center;">{d_risk}</td>
                </tr>
                """

            csv_data = export_detailed_csv(record_id)
            csv_escaped = csv_data.replace('"', '&quot;').replace('\n', '\\\\n') if csv_data else ''

            return f"""
            <div style="background:{risk_config['bg_color']};border-radius:14px;padding:20px;
                margin:4px 0;border:2px solid {risk_config['border_color']};">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">
                    <div>
                        <div style="font-size:1.3em;font-weight:700;color:#1a237e;">{class_zh}</div>
                        <div style="color:#888;font-size:0.85em;">{rec.get('top_detection_class', '')}</div>
                    </div>
                    <span style="background:{risk_config['color']};color:white;padding:6px 16px;
                        border-radius:20px;font-weight:700;font-size:0.9em;">
                        {risk_config['icon']} {risk_label}</span>
                </div>
                <div style="margin-top:12px;display:flex;flex-wrap:wrap;gap:12px;font-size:0.88em;color:#555;">
                    <span>📅 {rec.get('created_at', '')[:19] if rec.get('created_at') else '-'}</span>
                    <span>📏 {rec.get('image_width', 0)}×{rec.get('image_height', 0)}</span>
                    <span>📦 {(rec.get('image_size_mb') or 0):.2f}MB</span>
                    <span>⚡ {(rec.get('inference_time_ms') or 0):.0f}ms</span>
                    <span>🎯 置信度: {(rec.get('top_detection_confidence') or 0):.2%}</span>
                    <span>🔢 检测数: {rec.get('num_detections', 0)}</span>
                    <span>⚙️ conf={rec.get('conf_threshold', '-')}, iou={rec.get('iou_threshold', '-')}</span>
                </div>
            </div>
            <div style="background:white;border-radius:10px;padding:14px;margin:6px 0;
                box-shadow:0 2px 6px rgba(0,0,0,0.06);">
                <div style="font-weight:700;color:#1a237e;margin-bottom:8px;
                    border-left:4px solid #3949ab;padding-left:8px;">📋 检测详情</div>
                <div style="overflow-x:auto;">
                    <table style="width:100%;border-collapse:collapse;font-size:0.88em;">
                        <thead><tr style="background:#f5f5f5;">
                            <th style="padding:6px 8px;text-align:left;">中文名</th>
                            <th style="padding:6px 8px;text-align:left;">英文名</th>
                            <th style="padding:6px 8px;text-align:center;">置信度</th>
                            <th style="padding:6px 8px;text-align:center;">边界框</th>
                            <th style="padding:6px 8px;text-align:center;">风险</th>
                        </tr></thead>
                        <tbody>{details_rows}</tbody>
                    </table>
                </div>
            </div>
            <div style="text-align:right;margin-top:6px;">
                <span id="csv-detail-data" style="display:none;">{csv_escaped}</span>
            </div>
            """
        except Exception as e:
            return f"<div style='color:#F44336;text-align:center;padding:20px;'>❌ 查看失败: {str(e)}</div>"

    def export_selected_handler(self, selected_ids, export_format):
        if not selected_ids or not selected_ids.strip():
            return None, "<div style='color:#FF9800;text-align:center;padding:20px;'>⚠️ 请先选择要导出的记录（勾选复选框）</div>"

        try:
            record_ids = [rid.strip() for rid in selected_ids.split(",") if rid.strip()]
            if not record_ids:
                return None, "<div style='color:#FF9800;text-align:center;padding:20px;'>⚠️ 选择的记录ID无效</div>"

            progress_info = {"progress": 0, "status": "准备中...", "error": None}

            def progress_callback(progress, processed, total, error=None):
                progress_info["progress"] = progress
                if error:
                    progress_info["status"] = f"错误: {error}"
                    progress_info["error"] = error
                elif progress >= 100:
                    progress_info["status"] = f"✅ 完成！已处理 {processed}/{total} 条记录"
                else:
                    progress_info["status"] = f"正在处理... {processed}/{total} 条 ({progress:.0f}%)"

            result_data, processed_count = batch_export_with_progress(
                record_ids,
                export_format=export_format,
                progress_callback=progress_callback,
                batch_size=50
            )

            if result_data is None:
                return None, "<div style='color:#FF9800;text-align:center;padding:20px;'>⚠️ 没有找到匹配的记录数据</div>"

            import tempfile
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

            if export_format.lower() == "html":
                filename = f"detection_report_{timestamp}.html"
                tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False, encoding="utf-8")
                tmp.write(result_data)
                tmp.close()
                status_html = f"""<div style='color:#4CAF50;text-align:center;padding:20px;'>
                    ✅ HTML报告导出成功！<br>
                    <span style='font-size:0.9em;'>📊 共导出 <b>{processed_count}</b> 条记录</span><br>
                    <span style='font-size:0.85em;color:#666;'>报告包含完整的统计信息和详细检测数据，支持浏览器直接打开查看</span>
                    </div>"""

            elif export_format.lower() == "excel":
                try:
                    filename = f"detection_records_{timestamp}.xlsx"
                    tmp_path = tempfile.mktemp(suffix=".xlsx")
                    result_data.save(tmp_path)
                    status_html = f"""<div style='color:#4CAF50;text-align:center;padding:20px;'>
                        ✅ Excel文件导出成功！<br>
                        <span style='font-size:0.9em;'>📊 共导出 <b>{processed_count}</b> 条记录</span><br>
                        <span style='font-size:0.85em;color:#666;'>Excel文件包含格式化的表格和颜色标记，支持Microsoft Excel/WPS打开</span>
                        </div>"""
                    return tmp_path, status_html
                except Exception as excel_err:
                    return None, f"<div style='color:#F44336;text-align:center;padding:20px;'>❌ Excel保存失败: {str(excel_err)}<br><button onclick=\"retryExport('{export_format}')\" style='margin-top:8px;padding:6px 16px;background:#F44336;color:white;border:none;border-radius:6px;cursor:pointer;'>🔄 重试</button></div>"

            else:
                from history_manager import export_selected_to_csv_with_images

                zip_path = export_selected_to_csv_with_images(record_ids)
                if zip_path and os.path.exists(zip_path):
                    status_html = f"""<div style='color:#4CAF50;text-align:center;padding:20px;'>
                        ✅ CSV+图片压缩包导出成功！<br>
                        <span style='font-size:0.9em;'>📊 共导出 <b>{processed_count}</b> 条记录</span><br>
                        <span style='font-size:0.85em;color:#666;'>ZIP压缩包包含CSV数据文件和所有相关图片，解压后可用Excel打开查看</span><br>
                        <span style='font-size:0.82em;color:#888;margin-top:5px;display:inline-block;'>💡 提示：包含原始图片、标注图和分割图，方便离线查看和存档</span>
                        </div>"""
                    return zip_path, status_html
                else:
                    filename = f"detection_records_{timestamp}.csv"
                    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8-sig")
                    tmp.write(result_data)
                    tmp.close()
                    status_html = f"""<div style='color:#4CAF50;text-align:center;padding:20px;'>
                        ✅ CSV文件导出成功！<br>
                        <span style='font-size:0.9em;'>📊 共导出 <b>{processed_count}</b> 条记录</span><br>
                        <span style='font-size:0.85em;color:#666;'>CSV文件可用Excel/记事本等程序打开</span>
                        </div>"""

            return tmp.name, status_html

        except ImportError as ie:
            return None, f"<div style='color:#F44336;text-align:center;padding:20px;'>❌ 缺少依赖库: {str(ie)}<br><span style='font-size:0.85em;'>请运行: pip install openpyxl</span></div>"
        except Exception as e:
            error_msg = str(e)
            retry_btn = f"<button onclick=\"retryExport('{export_format}')\" style='margin-top:8px;padding:6px 16px;background:#F44336;color:white;border:none;border-radius:6px;cursor:pointer;'>🔄 重试</button>"
            return None, f"<div style='color:#F44336;text-align:center;padding:20px;'>❌ 导出失败: {error_msg}<br>{retry_btn}<br><span style='font-size:0.85em;color:#888;margin-top:5px;display:block;'>提示：请检查选择的数据是否有效，或尝试减少导出数量</span></div>"

    def get_stats_handler(self):
        try:
            stats = get_statistics(user_id="default")
            class_items = ""
            for item in stats.get("class_distribution", []):
                cn = CLASS_NAME_ZH_MAP.get(item.get("top_detection_class", ""), item.get("top_detection_class", "未知"))
                class_items += f"<span style='display:inline-block;background:#e8eaf6;padding:3px 10px;border-radius:12px;margin:3px;font-size:0.85em;'>{cn}: {item['cnt']}次</span>"

            risk_items = ""
            for item in stats.get("risk_distribution", []):
                label = item.get("top_detection_risk_level", "未知") or "未知"
                risk_key = _risk_label_to_key(label)
                risk_conf = RISK_LEVEL_CONFIG.get(risk_key, {"color": "#9E9E9E", "icon": "⚪"})
                risk_items += f"<span style='display:inline-block;background:#f5f5f5;padding:3px 10px;border-radius:12px;margin:3px;font-size:0.85em;color:{risk_conf['color']};font-weight:600;'>{risk_conf['icon']} {label}: {item['cnt']}次</span>"

            return f"""
            <div style="background:white;border-radius:12px;padding:18px;
                box-shadow:0 2px 8px rgba(0,0,0,0.06);margin:6px 0;">
                <div style="font-weight:700;color:#1a237e;margin-bottom:12px;
                    border-left:4px solid #3949ab;padding-left:8px;">📊 检测统计概览</div>
                <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:10px;">
                    <div style="flex:1;min-width:100px;background:#e3f2fd;border-radius:8px;
                        padding:12px;text-align:center;">
                        <div style="font-size:1.8em;font-weight:700;color:#1565C0;">
                            {stats['total_records']}</div>
                        <div style="font-size:0.82em;color:#555;">总记录数</div>
                    </div>
                    <div style="flex:1;min-width:100px;background:#e8f5e9;border-radius:8px;
                        padding:12px;text-align:center;">
                        <div style="font-size:1.8em;font-weight:700;color:#2E7D32;">
                            {stats['today_count']}</div>
                        <div style="font-size:0.82em;color:#555;">今日检测</div>
                    </div>
                    <div style="flex:1;min-width:100px;background:#fff3e0;border-radius:8px;
                        padding:12px;text-align:center;">
                        <div style="font-size:1.8em;font-weight:700;color:#E65100;">
                            {stats['avg_detections']}</div>
                        <div style="font-size:0.82em;color:#555;">平均检测数</div>
                    </div>
                    <div style="flex:1;min-width:100px;background:#f3e5f5;border-radius:8px;
                        padding:12px;text-align:center;">
                        <div style="font-size:1.8em;font-weight:700;color:#6A1B9A;">
                            {stats['avg_inference_ms']}ms</div>
                        <div style="font-size:0.82em;color:#555;">平均推理耗时</div>
                    </div>
                </div>
                <div style="margin-top:8px;"><b>检测类型分布:</b> {class_items or '暂无数据'}</div>
                <div style="margin-top:4px;"><b>风险等级分布:</b> {risk_items or '暂无数据'}</div>
            </div>
            """
        except Exception as e:
            return f"<div style='color:#F44336;'>❌ 统计失败: {str(e)}</div>"

    def delete_record_handler(self, record_id, detection_class, risk_level, page):
        print(f"[Delete Handler] Received request - ID: {record_id}, Page: {page}")
        status_html = ""
        if not record_id:
            print("[Delete Handler] Error: No record ID provided")
            status_html = "<div style='color:#F44336;'>❌ 请提供记录ID</div>"
        else:
            try:
                print(f"[Delete Handler] Attempting to delete record: {record_id}")
                ok = delete_record(record_id)
                print(f"[Delete Handler] Delete result: {ok}")
                if ok:
                    status_html = f"<div style='color:#4CAF50;'>✅ 记录 {record_id[:8]}... 已成功删除</div>"
                else:
                    status_html = "<div style='color:#FF9800;'>⚠️ 记录不存在或已被删除</div>"
            except Exception as e:
                print(f"[Delete Handler] Exception occurred: {str(e)}")
                import traceback
                traceback.print_exc()
                status_html = f"<div style='color:#F44336;'>❌ 删除失败: {str(e)}</div>"

        try:
            print("[Delete Handler] Refreshing history list...")
            detection_class_value = self._parse_class_value(detection_class)
            result = query_history(
                user_id="default",
                detection_class=detection_class_value,
                risk_level=risk_level if risk_level and risk_level != "全部" else None,
                page=max(1, int(page)) if page else 1,
                page_size=3,
            )
            records = result["records"]
            print(f"[Delete Handler] Query returned {len(records)} records, total: {result['total']}")
            if not records:
                print("[Delete Handler] No records to display")
                return (
                    "<div style='color:#888;text-align:center;padding:40px;'>📭 暂无匹配的历史记录</div>",
                    status_html,
                    gr.Dropdown(choices=self._get_filter_choices()["classes"], value=detection_class),
                    gr.Dropdown(choices=self._get_filter_choices()["risk_levels"], value=risk_level),
                    "",
                    result["page"]
                )

            html_parts = []
            for rec in records:
                risk_level_label = rec.get("top_detection_risk_level", "未知") or "未知"
                risk_config = RISK_LEVEL_CONFIG.get(
                    _risk_label_to_key(risk_level_label),
                    {"color": "#9E9E9E", "icon": "⚪"}
                )
                class_zh = CLASS_NAME_ZH_MAP.get(rec.get("top_detection_class", ""), rec.get("top_detection_class", "无"))
                detail_summary = ""
                for d in rec.get("details", [])[:5]:
                    d_zh = d.get("class_name_zh", d.get("class_name", ""))
                    detail_summary += f"""<span style="display:inline-block;background:#f0f0f0;
                        padding:2px 8px;border-radius:10px;margin:2px;font-size:0.78em;">
                        {d_zh} {(d.get('confidence_pct') or 0):.1f}%</span> """
                created_at = rec.get("created_at", "")
                if created_at:
                    created_display = created_at[:16] if len(created_at) >= 16 else created_at
                html_parts.append(f"""
                <div style="background:white;border-radius:10px;padding:14px;margin:6px 0;
                    box-shadow:0 2px 6px rgba(0,0,0,0.07);border-left:4px solid {risk_config['color']};
                    display:flex;align-items:center;gap:12px;">
                    <input type="checkbox" class="record-checkbox" value="{rec['id']}"
                        style="width:18px;height:18px;cursor:pointer;flex-shrink:0;"
                        onchange="updateSelectionCount()">
                    <div style="flex:1;">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                            <div>
                                <span style="font-size:1.1em;font-weight:700;color:#1a237e;">{class_zh}</span>
                                <span style="margin-left:8px;background:{risk_config['color']};color:white;
                                    padding:2px 10px;border-radius:12px;font-size:0.82em;font-weight:600;">
                                    {risk_config['icon']} {risk_level_label}</span>
                            </div>
                            <div style="font-size:0.82em;color:#888;">📅 {created_display}</div>
                        </div>
                        <div style="margin-top:6px;font-size:0.85em;color:#555;">
                            置信度: {(rec.get('top_detection_confidence') or 0):.2%} |
                            检测数量: {rec.get('num_detections') or 0} |
                            推理耗时: {(rec.get('inference_time_ms') or 0):.0f}ms
                        </div>
                        <div style="margin-top:4px;">{detail_summary}</div>
                        <div style="margin-top:6px;display:flex;gap:6px;">
                            <span style="cursor:pointer;color:#F44336;font-size:0.8em;font-weight:600;"
                                onclick="deleteRecord('{rec['id']}')">
                                🗑️ 删除</span>
                        </div>
                    </div>
                </div>
                """)
            page_info = self._generate_pagination_html(
                result['page'], result['total_pages'], result['total']
            )
            all_record_ids = ",".join([rec['id'] for rec in records])
            history_html = page_info + "".join(html_parts)
            return (
                history_html,
                status_html,
                gr.Dropdown(choices=self._get_filter_choices()["classes"], value=detection_class),
                gr.Dropdown(choices=self._get_filter_choices()["risk_levels"], value=risk_level),
                all_record_ids,
                result["page"]
            )
        except Exception as e:
            return (
                f"<div style='color:#F44336;text-align:center;padding:20px;'>❌ 查询失败: {str(e)}</div>",
                status_html,
                gr.Dropdown(),
                gr.Dropdown(),
                "",
                (page or 1)
            )

    def switch_segmentation_view_handler(self, image, view_mode):
        if image is None:
            return image, ""
        if not self._last_detections:
            return image, "<div style='color:#888;text-align:center;padding:20px;'>请先进行检测分析</div>"

        try:
            detections = self._last_detections
            original_bgr = validate_and_load(image)

            if view_mode == "contour":
                seg_img = generate_contour_overlay(original_bgr, detections)
            elif view_mode == "side_by_side":
                seg_img = generate_side_by_side(original_bgr, detections)
            elif view_mode == "original":
                seg_img = original_bgr
            else:
                seg_img = generate_segmentation_overlay(original_bgr, detections)

            seg_preview = preprocess_for_display(seg_img)
            seg_html = generate_legend_html(detections) + generate_view_mode_html(view_mode)
        except Exception:
            traceback.print_exc()
            return image, "<div style='color:#F44336;text-align:center;padding:20px;'>分割可视化生成失败，请重试</div>"

        return seg_preview, seg_html


def _extract_base_risk_label(label):
    if not label:
        return "未知"
    for prefix in ["极高风险", "高风险", "中高风险", "中等风险", "低风险", "极低风险", "无风险", "正常皮肤", "未知"]:
        if label.startswith(prefix):
            return prefix
    return label


def _risk_label_to_key(label):
    base_label = _extract_base_risk_label(label)
    mapping = {
        "无风险": "low",
        "正常皮肤": "low",
        "低风险": "low",
        "极低风险": "low",
        "中等风险": "medium",
        "中高风险": "high",
        "高风险": "high",
        "极高风险": "critical",
    }
    return mapping.get(base_label, "low")


def setup_api_routes(demo):
    """设置FastAPI路由用于删除操作"""

    @demo.app.post("/api/delete_record")
    async def api_delete_record(request: Request):
        try:
            data = await request.json()
            record_id = data.get("record_id")

            print(f"[API Delete] Received request for record: {record_id}")

            if not record_id:
                return JSONResponse({
                    "success": False,
                    "message": "缺少记录ID"
                }, status_code=400)

            from history_manager import delete_record, query_history

            deleted = delete_record(record_id)
            print(f"[API Delete] Result: {deleted}")

            if deleted:
                return JSONResponse({
                    "success": True,
                    "message": f"记录 {record_id[:8]}... 已成功删除",
                    "record_id": record_id
                })
            else:
                return JSONResponse({
                    "success": False,
                    "message": "记录不存在或已被删除"
                })

        except Exception as e:
            print(f"[API Delete] Error: {e}")
            import traceback
            traceback.print_exc()
            return JSONResponse({
                "success": False,
                "message": f"删除失败: {str(e)}"
            }, status_code=500)


def create_ui():
    app_instance = SkinLesionApp()

    # 使用Gradio Blocks构建UI（CSS将在launch()中应用以兼容Gradio 6.x）
    with gr.Blocks(title="YOLO-ViT 皮肤病变智能检测系统") as demo:
        gr.HTML("""
        <div class="header-title">
            <h1>🔬 YOLO-ViT 皮肤病变智能检测系统</h1>
            <p>
                基于深度学习与 Vision Transformer 的皮肤病变辅助分析平台
                &nbsp;|&nbsp; 支持 9 类皮肤病变识别 &nbsp;|&nbsp; 实时置信度评估
                &nbsp;|&nbsp; 风险等级评估 &nbsp;|&nbsp; 历史记录管理
            </p>
        </div>
        """)

        with gr.Row(elem_classes="main-content-grid"):
            with gr.Column(scale=4, min_width=350):
                with gr.Group():
                    gr.Markdown("### 📤 图片上传")
                    upload_image = gr.Image(
                        label="请上传或拖拽皮肤病变图片",
                        type="numpy",
                        sources=["upload", "clipboard"],
                        image_mode="RGB",
                        height=None,
                        elem_classes="image-container-responsive",
                    )

                with gr.Accordion("⚙️ 分析参数设置", open=True):
                    with gr.Row():
                        conf_slider = gr.Slider(
                            minimum=0.05, maximum=0.95, value=0.25, step=0.05,
                            label="🔍 置信度阈值",
                            info="值越低检测越敏感（可能误检），值越高越严格（可能漏检）"
                        )
                        iou_slider = gr.Slider(
                            minimum=0.1, maximum=0.9, value=0.45, step=0.05,
                            label="📐 IoU 重叠阈值",
                            info="用于去除重复检测框，值越大允许越多重叠"
                        )

                analyze_btn = gr.Button(
                    "🚀 开始分析",
                    variant="primary",
                    size="lg",
                    elem_id="analyze-btn"
                )

                image_info = gr.Textbox(
                    label="📊 图片与推理信息",
                    value="等待分析...",
                    interactive=False,
                    lines=1,
                )

                gr.Markdown("---")
                gr.HTML("""
                <div style="font-size:0.8em;color:#888;text-align:center;">
                    ⚠️ <b>免责声明</b>：本系统仅供辅助参考，不构成医疗诊断。
                    如有皮肤健康疑虑，请及时就医咨询专业皮肤科医生。
                </div>
                """)

            with gr.Column(scale=7, min_width=500):
                with gr.Tabs(elem_classes="tab-content-responsive"):
                    with gr.TabItem("🖼️ 检测可视化"):
                        annotated_output = gr.Image(
                            label="检测结果标注图",
                            type="numpy",
                            height=None,
                            elem_classes="image-container-responsive",
                        )

                    with gr.TabItem("📈 置信度分析"):
                        confidence_output = gr.HTML(
                            value="<div style='color:#999;text-align:center;padding:40px;'>"
                                  "请先上传图片并点击「开始分析」</div>"
                        )

                    with gr.TabItem("📋 疾病详情"):
                        disease_output = gr.HTML(
                            value="<div style='color:#999;text-align:center;padding:40px;'>"
                                  "请先上传图片并点击「开始分析」</div>"
                        )

                    with gr.TabItem("🔬 原因分析"):
                        causes_output = gr.HTML(
                            value="<div style='color:#999;text-align:center;padding:40px;'>"
                                  "请先上传图片并点击「开始分析」</div>"
                        )

                    with gr.TabItem("🏥 临床表现"):
                        clinical_output = gr.HTML(
                            value="<div style='color:#999;text-align:center;padding:40px;'>"
                                  "请先上传图片并点击「开始分析」</div>"
                        )

                    with gr.TabItem("🎨 病灶分割"):
                        seg_output = gr.Image(
                            label="病灶区域分割可视化",
                            type="numpy",
                            height=None,
                            elem_classes="image-container-responsive",
                        )
                        seg_info_html = gr.HTML(
                            value="<div style='color:#999;text-align:center;padding:40px;'>"
                                  "请先上传图片并点击「开始分析」以查看分割结果</div>"
                        )
                        with gr.Row(elem_classes="button-group-responsive"):
                            seg_view_overlay = gr.Button("🔵 分割叠加", size="sm", variant="secondary")
                            seg_view_contour = gr.Button("🟢 轮廓标记", size="sm", variant="secondary")
                            seg_view_original = gr.Button("⬜ 原始图像", size="sm", variant="secondary")
                            seg_view_side = gr.Button("🔲 并排对比", size="sm", variant="secondary")

                    with gr.TabItem("⚠️ 风险评估"):
                        risk_output = gr.HTML(
                            value="<div style='color:#999;text-align:center;padding:40px;'>"
                                  "请先上传图片并点击「开始分析」以查看风险评估报告</div>"
                        )

                    with gr.TabItem("📜 历史记录"):
                        with gr.Row():
                            with gr.Column(scale=3):
                                hist_class_filter = gr.Dropdown(
                                    label="🔬 检测类型筛选",
                                    choices=["全部"],
                                    value="全部",
                                    allow_custom_value=False,
                                )
                                hist_risk_filter = gr.Dropdown(
                                    label="⚠️ 风险等级筛选",
                                    choices=["全部"],
                                    value="全部",
                                    allow_custom_value=False,
                                )
                                with gr.Row(elem_classes="button-group-responsive"):
                                    hist_search_btn = gr.Button("🔍 查询", variant="primary", size="sm")
                                    hist_prev_btn = gr.Button("⬅️ 上一页", size="sm", variant="secondary")
                                    hist_next_btn = gr.Button("➡️ 下一页", size="sm", variant="secondary")
                                with gr.Row(elem_classes="button-group-responsive"):
                                    hist_page_jump_input = gr.Number(
                                        label="📄 跳转至页码",
                                        value=1,
                                        minimum=1,
                                        step=1,
                                        precision=0,
                                        scale=2,
                                    )
                                    hist_jump_btn = gr.Button("⚡ 跳转", size="sm", variant="primary", scale=1)
                                hist_page = gr.State(value=1)
                                app_instance.hist_page = hist_page
                                app_instance.hist_search_btn = hist_search_btn
                                app_instance.hist_prev_btn = hist_prev_btn
                                app_instance.hist_next_btn = hist_next_btn
                                with gr.Row(elem_classes="button-group-responsive"):
                                    hist_stats_btn = gr.Button("📊 统计概览", variant="secondary", size="sm")
                                    hist_refresh_btn = gr.Button("🔄 刷新筛选选项", variant="secondary", size="sm")

                            with gr.Column(scale=7):
                                gr.HTML("""
                                <div class="export-toolbar">
                                    <div style="display:flex;align-items:center;gap:10px;">
                                        <span style="font-weight:600;color:#1565C0;">☑️ 选择记录导出:</span>
                                        <button onclick="selectAllRecords()" style="padding:4px 12px;background:#1976D2;
                                            color:white;border:none;border-radius:6px;cursor:pointer;font-size:0.82em;">
                                            全选本页</button>
                                        <button onclick="deselectAllRecords()" style="padding:4px 12px;background:#90CAF9;
                                            color:#0D47A1;border:none;border-radius:6px;cursor:pointer;font-size:0.82em;">
                                            取消全选</button>
                                        <span id="selection-count" style="font-size:0.85em;color:#666;">已选择 0 条</span>
                                    </div>
                                    <div style="display:flex;align-items:center;gap:8px;">
                                        <select id="export-format-select" style="padding:4px 8px;border:1px solid #ddd;
                                            border-radius:6px;font-size:0.85em;">
                                            <option value="html">📄 HTML报告</option>
                                            <option value="excel">📊 Excel文件</option>
                                            <option value="csv">📋 CSV文件</option>
                                        </select>
                                    </div>
                                </div>
                                """)
                                hist_results_html = gr.HTML(
                                    value="<div style='color:#999;text-align:center;padding:40px;'>"
                                          "点击「查询」加载历史检测记录</div>"
                                )
                                hist_detail_html = gr.HTML(
                                    value=""
                                )
                                with gr.Row():
                                    export_selected_btn = gr.Button(
                                        "📤 导出选中记录",
                                        variant="primary",
                                        size="lg",
                                        elem_id="export-selected-btn"
                                    )

                        with gr.Row():
                            export_status_html = gr.HTML(value="")
                        hist_csv_file = gr.File(label="导出文件下载", visible=True)
                        selected_records_state = gr.Textbox(label="已选择的记录ID", visible=False, elem_classes="gradio-hidden")

        with gr.Accordion("🔄 高级设置", open=False):
            with gr.Row():
                model_path_input = gr.Textbox(
                    label="模型路径",
                    value=detect_model_path(),
                    placeholder="输入模型文件路径 (.pt)",
                    lines=1,
                )
                reload_btn = gr.Button("🔄 重载模型", variant="secondary", size="sm")

            reload_status = gr.Textbox(
                label="模型状态",
                value="⏳ 模型正在后台加载中...",
                interactive=False,
                lines=1,
            )

        status_timer = gr.Timer(value=2, active=True)

        delete_record_state = gr.State(value="")
        delete_record_btn = gr.Button("🗑️ 执行删除", visible=False, elem_id="delete-record-btn")
        delete_status_html = gr.HTML(value="", visible=False)

        analyze_btn.click(
            fn=app_instance.process_image,
            inputs=[upload_image, conf_slider, iou_slider],
            outputs=[
                upload_image, annotated_output, seg_output,
                confidence_output, disease_output, causes_output,
                clinical_output, risk_output, seg_info_html, image_info
            ],
        )

        reload_btn.click(
            fn=app_instance.reload_model_handler,
            inputs=[model_path_input],
            outputs=[reload_status],
        )

        hist_search_btn.click(
            fn=app_instance.query_history_handler,
            inputs=[hist_class_filter, hist_risk_filter, hist_page],
            outputs=[hist_results_html, hist_class_filter, hist_risk_filter, selected_records_state, hist_page],
        )

        hist_prev_btn.click(
            fn=app_instance.prev_page_handler,
            inputs=[hist_class_filter, hist_risk_filter, hist_page],
            outputs=[hist_results_html, hist_class_filter, hist_risk_filter, selected_records_state, hist_page],
        )

        hist_next_btn.click(
            fn=app_instance.next_page_handler,
            inputs=[hist_class_filter, hist_risk_filter, hist_page],
            outputs=[hist_results_html, hist_class_filter, hist_risk_filter, selected_records_state, hist_page],
        )

        hist_stats_btn.click(
            fn=app_instance.get_stats_handler,
            inputs=[],
            outputs=[hist_results_html],
        )

        export_selected_btn.click(
            fn=lambda sel_ids, fmt: app_instance.export_selected_handler(sel_ids, fmt),
            inputs=[selected_records_state, gr.Textbox(value="html", visible=False)],
            outputs=[hist_csv_file, export_status_html],
            js="""
            (sel_ids, fmt) => {
                const formatSelect = document.getElementById('export-format-select');
                const selectedFormat = formatSelect ? formatSelect.value : 'html';
                const checkboxes = document.querySelectorAll('.record-checkbox:checked');
                const selectedIds = Array.from(checkboxes).map(cb => cb.value).join(',');
                return [selectedIds, selectedFormat];
            }
            """
        )

        delete_record_btn.click(
            fn=app_instance.delete_record_handler,
            inputs=[delete_record_state, hist_class_filter, hist_risk_filter, hist_page],
            outputs=[hist_results_html, delete_status_html, hist_class_filter, hist_risk_filter, selected_records_state, hist_page],
            js="(state, cls, risk, page) => { console.log('[JS] Getting delete ID from global:', window.__pending_delete_id); return [window.__pending_delete_id || '', cls, risk, page]; }"
        )

        hist_jump_btn.click(
            fn=app_instance.jump_to_page_handler,
            inputs=[hist_class_filter, hist_risk_filter, hist_page_jump_input],
            outputs=[hist_results_html, hist_class_filter, hist_risk_filter, selected_records_state, hist_page],
        )

        for btn, mode in [
            (seg_view_overlay, "overlay"),
            (seg_view_contour, "contour"),
            (seg_view_original, "original"),
            (seg_view_side, "side_by_side"),
        ]:
            btn.click(
                fn=lambda img, m=mode: app_instance.switch_segmentation_view_handler(img, m),
                inputs=[upload_image],
                outputs=[seg_output, seg_info_html],
            )

        hist_refresh_btn.click(
            fn=app_instance.load_filter_options_handler,
            inputs=[],
            outputs=[hist_class_filter, hist_risk_filter],
        )

        status_timer.tick(
            fn=app_instance.get_model_status,
            inputs=[],
            outputs=[reload_status],
        )

        demo.load(
            fn=app_instance.load_filter_options_handler,
            inputs=[],
            outputs=[hist_class_filter, hist_risk_filter],
            js="""
            () => {
                window.gradioSetValue = function(elemId, value) {
                    console.log('[GradioHelper] Setting value for:', elemId, value);
                    const el = document.getElementById(elemId);
                    if (!el) {
                        console.error('[GradioHelper] Element not found:', elemId);
                        return false;
                    }

                    try {
                        if (el.shadowRoot) {
                            const inp = el.shadowRoot.querySelector('input') || el.shadowRoot.querySelector('textarea');
                            if (inp) {
                                const nativeInputValueSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                                nativeInputValueSetter.call(inp, value);
                                inp.dispatchEvent(new Event('input', {bubbles: true, composed: true}));
                                inp.dispatchEvent(new Event('change', {bubbles: true, composed: true}));
                                console.log('[GradioHelper] Value set via Shadow DOM');
                                return true;
                            } else {
                                console.warn('[GradioHelper] No input found in Shadow DOM');
                            }
                        } else {
                            el.value = value;
                            el.dispatchEvent(new Event('input', {bubbles: true}));
                            el.dispatchEvent(new Event('change', {bubbles: true}));
                            console.log('[GradioHelper] Value set directly');
                            return true;
                        }
                    } catch (err) {
                        console.error('[GradioHelper] setValue error:', err);
                    }
                    return false;
                };

                window.gradioClick = function(elemId) {
                    console.log('[GradioHelper] Clicking element:', elemId);
                    const el = document.getElementById(elemId);
                    if (!el) {
                        console.error('[GradioHelper] Click element not found:', elemId);
                        return false;
                    }

                    setTimeout(() => {
                        try {
                            let clicked = false;

                            if (el.shadowRoot) {
                                const btn = el.shadowRoot.querySelector('button');
                                if (btn) {
                                    btn.click();
                                    clicked = true;
                                    console.log('[GradioHelper] Clicked via Shadow DOM button');
                                }
                            }

                            if (!clicked && el.tagName === 'BUTTON') {
                                el.click();
                                clicked = true;
                                console.log('[GradioHelper] Clicked directly as button');
                            }

                            if (!clicked) {
                                el.click();
                                clicked = true;
                                console.log('[GradioHelper] Clicked as fallback');
                            }

                            if (!clicked) {
                                console.error('[GradioHelper] Failed to click element');
                            }
                        } catch (err) {
                            console.error('[GradioHelper] click error:', err);
                        }
                    }, 150);

                    return true;
                };

                window.deleteRecord = function(recordId) {
                      console.log('[Delete] Attempting to delete record:', recordId);
                      if (!recordId) {
                          alert('错误：缺少记录ID');
                          return false;
                      }

                      if (!confirm('确定要删除这条检测记录吗？\\n此操作不可撤销。')) {
                          console.log('[Delete] Cancelled by user');
                          return false;
                      }

                      console.log('[Delete] Calling API directly...');

                      // 显示加载状态
                      const event = new CustomEvent('delete-started', { detail: { recordId } });
                      document.dispatchEvent(event);

                      // 直接调用FastAPI端点
                      fetch('/api/delete_record', {
                          method: 'POST',
                          headers: {
                              'Content-Type': 'application/json',
                          },
                          body: JSON.stringify({ record_id: recordId })
                      })
                      .then(response => {
                          console.log('[Delete] API Response status:', response.status);
                          if (!response.ok) {
                              throw new Error(`HTTP ${response.status}: ${response.statusText}`);
                          }
                          return response.json();
                      })
                      .then(data => {
                          console.log('[Delete] API Response:', data);
                          if (data.success) {
                              alert('✅ ' + data.message);
                              // 延迟刷新页面以更新列表
                              setTimeout(() => {
                                  window.location.reload();
                              }, 500);
                          } else {
                              alert('❌ ' + (data.message || '删除失败'));
                          }
                      })
                      .catch(error => {
                          console.error('[Delete] API Error:', error);
                          alert('❌ 删除请求失败: ' + error.message + '\\n请检查网络连接或联系管理员');
                      });

                      return true;
                  };

                window.selectAllRecords = function() {
                    const checkboxes = document.querySelectorAll('.record-checkbox');
                    checkboxes.forEach(cb => cb.checked = true);
                    window.updateSelectionCount();
                };

                window.deselectAllRecords = function() {
                    const checkboxes = document.querySelectorAll('.record-checkbox');
                    checkboxes.forEach(cb => cb.checked = false);
                    window.updateSelectionCount();
                };

                window.updateSelectionCount = function() {
                    const countEl = document.getElementById('selection-count');
                    if (countEl) {
                        const checked = document.querySelectorAll('.record-checkbox:checked').length;
                        countEl.textContent = '已选择 ' + checked + ' 条';
                        countEl.style.color = checked > 0 ? '#1976D2' : '#666';
                        countEl.style.fontWeight = checked > 0 ? '600' : '400';
                    }
                };

                window.retryExport = function(format) {
                    const exportBtn = document.getElementById('export-selected-btn');
                    if (exportBtn && exportBtn.shadowRoot) {
                        const btn = exportBtn.shadowRoot.querySelector('button');
                        if (btn) btn.click();
                    } else if (exportBtn) {
                        exportBtn.click();
                    }
                };

                console.log('[GradioHelper] All helper functions initialized');

                // ===== 强制应用蓝色主题样式 - 解决Gradio 6.x橙色遗留问题 =====
                function forceBlueTheme() {
                    const blueGradient = 'linear-gradient(135deg, #1A237E 0%, #303F9F 50%, #3949AB 100%)';
                    const blueHover = 'linear-gradient(135deg, #283593 0%, #3949AB 50%, #5C6BC0 100%)';

                    // 强制修改所有主要按钮
                    document.querySelectorAll('button').forEach(btn => {
                        // 跳过secondary、delete按钮
                        if (btn.classList.contains('secondary') ||
                            btn.id === 'delete-record-btn' ||
                            btn.classList.contains('delete-btn-warning') ||
                            btn.style.background?.includes('red') ||
                            btn.style.background?.includes('danger')) {
                            return;
                        }

                        // 检查是否是主要操作按钮（包含特定文本或ID）
                        const text = btn.textContent || '';
                        const isPrimaryBtn = btn.id.includes('analyze') ||
                                          btn.id.includes('export') ||
                                          btn.id.includes('search') ||
                                          btn.id.includes('jump') ||
                                          text.includes('开始分析') ||
                                          text.includes('导出') ||
                                          text.includes('查询') ||
                                          text.includes('跳转') ||
                                          btn.classList.contains('primary') ||
                                          btn.variant === 'primary';

                        if (isPrimaryBtn) {
                            btn.style.background = blueGradient;
                            btn.style.color = '#FFFFFF';
                            btn.style.border = 'none';
                            btn.style.boxShadow = '0 4px 16px rgba(26, 35, 126, 0.35)';
                            btn.style.fontWeight = '700';
                            btn.setAttribute('data-blue-themed', 'true');
                        }
                    });

                    // 强制修改滑块颜色
                    document.querySelectorAll('input[type="range"]').forEach(slider => {
                        slider.style.accentColor = '#3949AB';
                    });
                }

                // 立即执行一次
                forceBlueTheme();

                // 延迟执行（等待Gradio完全渲染）
                setTimeout(forceBlueTheme, 500);
                setTimeout(forceBlueTheme, 1500);
                setTimeout(forceBlueTheme, 3000);

                // 使用MutationObserver监听DOM变化
                const observer = new MutationObserver((mutations) => {
                    let shouldUpdate = false;
                    mutations.forEach(mutation => {
                        if (mutation.addedNodes.length > 0) {
                            mutation.addedNodes.forEach(node => {
                                if (node.nodeType === 1 && (
                                    node.tagName === 'BUTTON' ||
                                    node.querySelector?.('button') ||
                                    node.querySelector?.('input[type="range"]')
                                )) {
                                    shouldUpdate = true;
                                }
                            });
                        }
                    });

                    if (shouldUpdate) {
                        setTimeout(forceBlueTheme, 100);
                    }
                });

                observer.observe(document.body, {
                    childList: true,
                    subtree: true
                });

                console.log('[BlueTheme] 蓝色主题强制应用器已启动');
            }
            """
        )

        gr.HTML("""
        <div style="text-align:center;color:#888;font-size:0.82em;margin-top:24px;padding:16px;
            border-top:1px solid #e0e0e0;">
            YOLO-ViT Skin Lesion Detection System &copy; 2024-2026 &nbsp;|&nbsp;
            基于 Ultralytics YOLO & MobileViT &nbsp;|&nbsp;
            支持 GPU / CPU 推理
        </div>
        """)

    return demo


if __name__ == "__main__":
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    import uvicorn

    demo = create_ui()

    # Gradio 6.x 兼容：在queue()中传递css和theme参数
    try:
        # 新API (Gradio 6.x+)
        demo.queue(
            default_concurrency_limit=1,
            max_size=20,
            css=THEME_CSS,  # 在这里传递CSS
            theme=gr.themes.Soft(primary_hue="indigo")  # 在这里传递主题
        )
    except TypeError:
        # 旧版本回退
        demo.queue(default_concurrency_limit=1, max_size=20)

    api_app = FastAPI()

    @api_app.post("/api/delete_record")
    async def api_delete_record(request: Request):
        try:
            data = await request.json()
            record_id = data.get("record_id")
            print(f"[API Delete] Received request for record: {record_id}")
            if not record_id:
                return JSONResponse({"success": False, "message": "缺少记录ID"}, status_code=400)
            from history_manager import delete_record
            deleted = delete_record(record_id)
            print(f"[API Delete] Result: {deleted}")
            if deleted:
                return JSONResponse({"success": True, "message": f"记录 {record_id[:8]}... 已成功删除", "record_id": record_id})
            else:
                return JSONResponse({"success": False, "message": "记录不存在或已被删除"})
        except Exception as e:
            print(f"[API Delete] Error: {e}")
            import traceback
            traceback.print_exc()
            return JSONResponse({"success": False, "message": f"删除失败: {str(e)}"}, status_code=500)

    app = gr.mount_gradio_app(api_app, demo, path="/")
    print("[System] API routes configured (FastAPI mount mode)")
    print("=" * 60)
    print("YOLO-ViT 系统启动中...")
    print("主界面: http://127.0.0.1:7862")
    print("删除API: http://127.0.0.1:7862/api/delete_record (POST)")
    print("=" * 60)
    uvicorn.run(app, host="127.0.0.1", port=7862)