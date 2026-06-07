"""
风险等级评估模块
基于检测结果实现多维度风险等级评估算法，划分低/中/高/极高四个风险等级。
设计醒目的视觉提示（颜色编码、图标标识），在检测报告中突出显示风险等级，
并针对不同风险等级提供相应的建议和处理指引。
"""

from disease_info import get_disease_info, CLASS_NAME_ZH_MAP

RISK_LEVEL_LOW = "low"
RISK_LEVEL_MEDIUM = "medium"
RISK_LEVEL_HIGH = "high"
RISK_LEVEL_CRITICAL = "critical"

RISK_LEVEL_CONFIG = {
    RISK_LEVEL_LOW: {
        "label": "低风险",
        "color": "#4CAF50",
        "bg_color": "#E8F5E9",
        "border_color": "#4CAF50",
        "icon": "🟢",
        "score_range": (0, 25),
        "description": "检测到的病变为良性可能性大，无需紧急处理。",
    },
    RISK_LEVEL_MEDIUM: {
        "label": "中等风险",
        "color": "#FF9800",
        "bg_color": "#FFF3E0",
        "border_color": "#FF9800",
        "icon": "🟠",
        "score_range": (25, 55),
        "description": "检测到可疑病变，建议密切观察或就医评估。",
    },
    RISK_LEVEL_HIGH: {
        "label": "高风险",
        "color": "#F44336",
        "bg_color": "#FFEBEE",
        "border_color": "#F44336",
        "icon": "🔴",
        "score_range": (55, 80),
        "description": "检测到高风险病变，强烈建议尽快就医进行专业诊断。",
    },
    RISK_LEVEL_CRITICAL: {
        "label": "极高风险",
        "color": "#D32F2F",
        "bg_color": "#FFCDD2",
        "border_color": "#B71C1C",
        "icon": "⛔",
        "score_range": (80, 100),
        "description": "检测到高度可疑的恶性病变，请立即就医！",
    },
}

CLASS_RISK_BASE_SCORES = {
    "mel": 95,
    "scc": 85,
    "bcc": 75,
    "akiec": 55,
    "bkl": 18,
    "df": 8,
    "nv": 5,
    "vasc": 5,
    "normal_skin": 0,
}

CLASS_MALIGNANCY_WEIGHT = {
    "mel": 1.0,
    "scc": 0.95,
    "bcc": 0.85,
    "akiec": 0.55,
    "bkl": 0.10,
    "df": 0.03,
    "nv": 0.02,
    "vasc": 0.02,
    "normal_skin": 0.0,
}

RISK_GUIDANCE = {
    RISK_LEVEL_LOW: {
        "title": "低风险建议",
        "urgency": "非紧急",
        "actions": [
            "保持日常皮肤护理，注意防晒保湿",
            "每季度进行皮肤自检，关注任何新出现的皮肤变化",
            "拍摄清晰照片记录病变外观，便于后续对比观察",
            "如病变出现增大、变色、瘙痒或出血等变化，请及时就医"
        ],
        "follow_up": "建议 3-6 个月后复查或自检",
        "lifestyle_tips": [
            "每日使用 SPF30+ 防晒霜",
            "避免在日光强烈时段（10:00-16:00）长时间暴晒",
            "穿着防护性衣物（长袖、宽檐帽）",
            "保持健康饮食，多摄入富含抗氧化物质的食物"
        ]
    },
    RISK_LEVEL_MEDIUM: {
        "title": "中等风险建议",
        "urgency": "建议就医",
        "actions": [
            "建议在 2-4 周内预约皮肤科医生进行专业检查",
            "医生可能会建议进行皮肤镜检查以进一步评估",
            "记录病变的发现时间、外观变化和任何不适症状",
            "避免搔抓、挤压或自行用药处理病变部位"
        ],
        "follow_up": "建议 1-3 个月后专科随访",
        "lifestyle_tips": [
            "严格防晒，使用 SPF50+ 广谱防晒产品",
            "减少户外活动中的紫外线暴露",
            "避免使用日晒床/美黑设备",
            "定期进行全身皮肤自检"
        ]
    },
    RISK_LEVEL_HIGH: {
        "title": "高风险建议",
        "urgency": "尽快就医",
        "actions": [
            "强烈建议在 1 周内就医皮肤科或皮肤肿瘤专科",
            "医生可能需要进行组织病理活检以明确诊断",
            "请勿延误就医，早期诊断对预后至关重要",
            "就医时请携带既往皮肤照片（如有），便于对比",
            "告知医生病变的发生发展过程及任何伴随症状"
        ],
        "follow_up": "遵医嘱进行定期随访和复查",
        "lifestyle_tips": [
            "严格执行全面防晒措施",
            "进行全身皮肤检查，排查其他潜在病变",
            "告知家庭成员（部分皮肤癌有家族倾向）",
            "戒烟、限酒，维持健康生活方式"
        ]
    },
    RISK_LEVEL_CRITICAL: {
        "title": "极高风险建议",
        "urgency": "立即就医",
        "actions": [
            "请立即前往医院皮肤科急诊或皮肤肿瘤专科就诊",
            "高度怀疑为恶性病变，需紧急进行完整切除活检",
            "医生将进行全身皮肤检查和淋巴结触诊",
            "可能需要进行影像学检查（超声、CT等）评估有无转移",
            "请务必由专业医生进行诊断和治疗，不可自行处理"
        ],
        "follow_up": "严格遵医嘱进行多学科综合治疗和长期随访",
        "lifestyle_tips": [
            "立即开始严格的全面防晒",
            "配合医生完成所有必要的检查和治疗",
            "寻求心理支持和患者互助团体（如需要）",
            "告知直系亲属，建议他们也进行皮肤筛查"
        ]
    }
}


def assess_risk_level(detections, conf_threshold=0.25):
    if not detections:
        return _create_no_detection_result()

    risk_scores = []
    malignancy_scores = []
    factor_details = []

    for det in detections:
        class_name = det["class_name"]
        confidence = det.get("confidence", 0)
        bbox = det.get("bbox", [0, 0, 0, 0])

        base_score = CLASS_RISK_BASE_SCORES.get(class_name, 15)
        malignancy_weight = CLASS_MALIGNANCY_WEIGHT.get(class_name, 0.1)

        size_factor = _calculate_size_factor(bbox)
        confidence_factor = _calculate_confidence_factor(confidence, class_name)

        weighted_score = base_score * confidence_factor * (1.0 + 0.15 * size_factor)

        risk_scores.append(weighted_score)
        malignancy_scores.append(malignancy_weight * confidence)

        disease_info = get_disease_info(class_name)

        factor_details.append({
            "class_name": class_name,
            "class_name_zh": CLASS_NAME_ZH_MAP.get(class_name, class_name),
            "confidence": round(confidence, 4),
            "confidence_pct": round(confidence * 100, 2),
            "base_risk_score": base_score,
            "size_factor": round(size_factor, 2),
            "confidence_factor": round(confidence_factor, 2),
            "weighted_score": round(weighted_score, 2),
            "malignancy_weight": round(malignancy_weight, 2),
            "risk_level_label": disease_info.get("risk_level", "未知"),
            "bbox": bbox
        })

    multi_lesion_penalty = min(len(detections) * 3, 20)

    overall_raw_score = max(risk_scores) if risk_scores else 0
    avg_malignancy = sum(malignancy_scores) / len(malignancy_scores) if malignancy_scores else 0
    overall_score = min(overall_raw_score + multi_lesion_penalty + avg_malignancy * 25, 100)

    overall_score = round(overall_score, 1)

    risk_level = _score_to_risk_level(overall_score)
    risk_config = RISK_LEVEL_CONFIG[risk_level]

    return {
        "overall_score": overall_score,
        "risk_level": risk_level,
        "risk_level_label": risk_config["label"],
        "risk_icon": risk_config["icon"],
        "risk_color": risk_config["color"],
        "risk_bg_color": risk_config["bg_color"],
        "risk_border_color": risk_config["border_color"],
        "risk_description": risk_config["description"],
        "factor_details": factor_details,
        "num_detections": len(detections),
        "highest_class": factor_details[0]["class_name"] if factor_details else None,
        "highest_class_zh": factor_details[0]["class_name_zh"] if factor_details else None,
        "highest_confidence": factor_details[0]["confidence"] if factor_details else 0,
        "multi_lesion_penalty": multi_lesion_penalty,
        "avg_malignancy": round(avg_malignancy, 4),
        "guidance": RISK_GUIDANCE[risk_level],
    }


def _calculate_size_factor(bbox):
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    area = width * height
    relative_area = area / (640 * 640)

    if relative_area > 0.5:
        return 2.5
    elif relative_area > 0.3:
        return 2.0
    elif relative_area > 0.15:
        return 1.5
    elif relative_area > 0.05:
        return 0.8
    elif relative_area > 0.02:
        return 0.5
    else:
        return 0.2


def _calculate_confidence_factor(confidence, class_name):
    if class_name in ("mel", "scc", "bcc"):
        return max(confidence * 1.2, 0.3)
    elif class_name in ("akiec",):
        return max(confidence * 1.1, 0.25)
    else:
        return max(confidence, 0.1)


def _score_to_risk_level(score):
    if score >= 80:
        return RISK_LEVEL_CRITICAL
    elif score >= 55:
        return RISK_LEVEL_HIGH
    elif score >= 25:
        return RISK_LEVEL_MEDIUM
    else:
        return RISK_LEVEL_LOW


def _create_no_detection_result():
    return {
        "overall_score": 0,
        "risk_level": RISK_LEVEL_LOW,
        "risk_level_label": "未检测到病变",
        "risk_icon": "✅",
        "risk_color": "#4CAF50",
        "risk_bg_color": "#E8F5E9",
        "risk_border_color": "#4CAF50",
        "risk_description": "当前图片中未检测到明确的皮肤病变特征。",
        "factor_details": [],
        "num_detections": 0,
        "highest_class": None,
        "highest_class_zh": None,
        "highest_confidence": 0,
        "multi_lesion_penalty": 0,
        "avg_malignancy": 0,
        "guidance": {
            "title": "建议",
            "urgency": "常规",
            "actions": [
                "保持日常皮肤护理和定期自检",
                "如有任何皮肤疑虑，建议咨询皮肤科医生",
                "尝试在不同光线和角度下重新拍摄图片"
            ],
            "follow_up": "如持续担忧，建议就医咨询",
            "lifestyle_tips": [
                "保持良好的皮肤护理习惯",
                "日常注意防晒",
                "定期进行皮肤自检"
            ]
        },
    }


def generate_risk_level_scale_html(current_score):
    levels = [
        (RISK_LEVEL_LOW, "低"),
        (RISK_LEVEL_MEDIUM, "中"),
        (RISK_LEVEL_HIGH, "高"),
        (RISK_LEVEL_CRITICAL, "极高"),
    ]

    marker_pct = max(min(current_score, 100), 0)

    segments_html = ""
    for level, label in levels:
        config = RISK_LEVEL_CONFIG[level]
        segments_html += f"""
        <div style="flex:1;background:{config['color']};height:10px;border-right:1px solid #fff;"></div>
        """

    labels_html = ""
    for level, label in levels:
        config = RISK_LEVEL_CONFIG[level]
        labels_html += f"""
        <div style="flex:1;text-align:center;font-size:0.72em;color:{config['color']};
            font-weight:600;padding-top:4px;">
            {config['icon']} {label}
        </div>
        """

    return f"""
    <div style="background:white;border-radius:10px;padding:16px;
        box-shadow:0 2px 6px rgba(0,0,0,0.08);margin:8px 0;">
        <div style="font-weight:700;color:#1a237e;margin-bottom:10px;
            border-left:4px solid #3949ab;padding-left:8px;">
            📊 风险等级量表
        </div>
        <div style="display:flex;border-radius:6px;overflow:hidden;margin-bottom:8px;">
            {segments_html}
        </div>
        <div style="display:flex;margin-bottom:10px;">
            {labels_html}
        </div>
        <div style="position:relative;height:36px;">
            <div style="position:absolute;left:{marker_pct}%;transform:translateX(-50%);">
                <div style="width:0;height:0;border-left:8px solid transparent;
                    border-right:8px solid transparent;border-bottom:12px solid #333;
                    margin:0 auto;"></div>
                <div style="background:#333;color:white;padding:3px 10px;border-radius:4px;
                    font-weight:700;font-size:0.85em;white-space:nowrap;">
                    当前评分: {current_score:.0f}/100
                </div>
            </div>
        </div>
    </div>
    """


def generate_risk_report_html(risk_assessment):
    if not risk_assessment:
        return "<div style='color:#999;text-align:center;padding:40px;'>无法生成风险评估报告</div>"

    risk_level = risk_assessment.get("risk_level", RISK_LEVEL_LOW)
    config = RISK_LEVEL_CONFIG.get(risk_level, RISK_LEVEL_CONFIG[RISK_LEVEL_LOW])

    scale_html = generate_risk_level_scale_html(risk_assessment.get("overall_score", 0))

    factor_rows = ""
    for i, factor in enumerate(risk_assessment.get("factor_details", [])):
        factor_rows += f"""
        <tr>
            <td style="padding:6px 8px;font-weight:600;">{i + 1}</td>
            <td style="padding:6px 8px;">{factor.get('class_name_zh', '')}<br>
                <span style="color:#888;font-size:0.8em;">{factor.get('class_name', '')}</span></td>
            <td style="padding:6px 8px;text-align:center;">
                <span style="font-weight:700;">{factor.get('confidence_pct', 0):.1f}%</span></td>
            <td style="padding:6px 8px;text-align:center;">{factor.get('base_risk_score', 0)}</td>
            <td style="padding:6px 8px;text-align:center;">{factor.get('size_factor', 0):.2f}</td>
            <td style="padding:6px 8px;text-align:center;font-weight:700;color:{config['color']};">
                {factor.get('weighted_score', 0):.1f}</td>
        </tr>
        """

    guidance = risk_assessment.get("guidance", {})
    actions_html = ""
    for action in guidance.get("actions", []):
        actions_html += f'<li style="padding:6px 0;color:#333;">• {action}</li>'

    return f"""
    <div style="background:{config['bg_color']};border-radius:14px;padding:24px;
        margin:8px 0;border:2px solid {config['border_color']};box-shadow:0 3px 12px rgba(0,0,0,0.1);">

        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
            <div style="display:flex;align-items:center;gap:10px;">
                <span style="font-size:2.2em;">{config['icon']}</span>
                <div>
                    <div style="font-size:1.6em;font-weight:800;color:{config['color']};">
                        {config['label']} — 风险评分: {risk_assessment.get('overall_score', 0):.0f}/100
                    </div>
                    <div style="color:#666;font-size:0.95em;margin-top:2px;">
                        {config['description']}
                    </div>
                </div>
            </div>
            <div style="background:{config['color']};color:white;padding:8px 20px;
                border-radius:24px;font-weight:700;font-size:1em;">
                {guidance.get('urgency', '常规')}
            </div>
        </div>

        <div style="margin-top:12px;padding:10px 14px;background:white;border-radius:8px;
            font-size:0.88em;color:#666;">
            <b>判定依据：</b>基于检测到 {risk_assessment.get('num_detections', 0)} 个病灶区域，
            综合病灶类型、置信度、尺寸大小及恶性权重进行多维度评估。
            多病灶附加分: +{risk_assessment.get('multi_lesion_penalty', 0)} 分，
            恶性权重均值: {risk_assessment.get('avg_malignancy', 0):.3f}
        </div>
    </div>

    {scale_html}

    <div style="background:white;border-radius:12px;padding:16px;
        box-shadow:0 2px 8px rgba(0,0,0,0.08);margin:8px 0;">
        <div style="font-size:1.15em;font-weight:700;color:#1a237e;margin-bottom:12px;
            border-left:4px solid #3949ab;padding-left:8px;">
            📋 各病灶评分明细
        </div>
        <div style="overflow-x:auto;">
            <table style="width:100%;border-collapse:collapse;font-size:0.9em;">
                <thead>
                    <tr style="background:#f5f5f5;">
                        <th style="padding:8px;text-align:left;">#</th>
                        <th style="padding:8px;text-align:left;">病变类型</th>
                        <th style="padding:8px;text-align:center;">置信度</th>
                        <th style="padding:8px;text-align:center;">基础风险分</th>
                        <th style="padding:8px;text-align:center;">尺寸因子</th>
                        <th style="padding:8px;text-align:center;">加权评分</th>
                    </tr>
                </thead>
                <tbody>
                    {factor_rows}
                </tbody>
            </table>
        </div>
    </div>

    <div style="background:white;border-radius:12px;padding:16px;
        box-shadow:0 2px 8px rgba(0,0,0,0.08);margin:8px 0;
        border-left:5px solid {config['color']};">
        <div style="font-size:1.15em;font-weight:700;color:#1a237e;margin-bottom:10px;">
            💡 {guidance.get('title', '建议')}
        </div>
        <div style="margin-bottom:12px;">
            <div style="font-weight:600;color:#555;margin-bottom:6px;">
                📌 建议采取的行动：
            </div>
            <ul style="list-style:none;padding:0 8px;margin:0;">
                {actions_html}
            </ul>
        </div>
        <div style="padding:8px 12px;background:#f5f5f5;border-radius:6px;margin-bottom:8px;">
            <b>📅 随访建议：</b>{guidance.get('follow_up', '定期自检')}
        </div>
        <div>
            <div style="font-weight:600;color:#555;margin-bottom:4px;">🌿 生活方式建议：</div>
            <ul style="list-style:none;padding:0 8px;margin:0;">
                {''.join(f'<li style="padding:3px 0;color:#555;font-size:0.88em;">• {t}</li>'
                         for t in guidance.get('lifestyle_tips', []))}
            </ul>
        </div>
    </div>

    <div style="text-align:center;color:#888;font-size:0.78em;margin-top:8px;padding:8px;">
        ⚠️ 以上风险评估仅基于 AI 模型分析结果，仅供辅助参考，不构成医疗诊断。
        如有任何健康疑虑，请咨询专业医生。
    </div>
    """