"""
病灶区域分割可视化模块
在检测结果基础上生成伪分割掩码，实现不同颜色标记不同类型的病灶区域。
支持分割结果与原始图像的对比显示，提供交互式放大/缩小/平移功能。
"""

import cv2
import numpy as np
from disease_info import get_disease_info, CLASS_NAME_ZH_MAP

LESION_SEGMENT_COLORS = {
    "mel": (255, 0, 0),
    "scc": (255, 80, 0),
    "bcc": (255, 120, 0),
    "akiec": (255, 180, 0),
    "bkl": (0, 180, 0),
    "nv": (0, 120, 200),
    "df": (128, 0, 200),
    "vasc": (0, 200, 200),
    "normal_skin": (100, 200, 100),
}

SEGMENT_OVERLAY_ALPHA = 0.45

SEGMENT_BORDER_THICKNESS = 2

SEGMENT_FILL_STYLE = "gradient"


def _ellipse_mask(shape, center_x, center_y, rx, ry, angle=0):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    center = (int(center_x), int(center_y))
    axes = (max(int(rx), 1), max(int(ry), 1))
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
    return mask


def generate_lesion_mask(image_shape, detections):
    h, w = image_shape[:2]
    overlay_mask = np.zeros((h, w, 3), dtype=np.uint8)
    border_mask = np.zeros((h, w, 3), dtype=np.uint8)

    np.random.seed(42)
    random_colors = np.random.randint(0, 255, size=(100, 3), dtype=int)

    class_counter = {}
    for det in detections:
        cls_name = det["class_name"]
        class_counter[cls_name] = class_counter.get(cls_name, 0) + 1

        det_color = np.array(LESION_SEGMENT_COLORS.get(
            cls_name,
            random_colors[det["class_id"] % len(random_colors)].tolist()
        ), dtype=np.uint8)

        x1, y1, x2, y2 = det["bbox_x1"], det["bbox_y1"], det["bbox_x2"], det["bbox_y2"]
        bx, by = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = x2 - x1, y2 - y1

        inner_rx = bw * 0.42
        inner_ry = bh * 0.42
        outer_rx = bw * 0.50
        outer_ry = bh * 0.50

        inner_rx = max(inner_rx, 3)
        inner_ry = max(inner_ry, 3)
        outer_rx = max(outer_rx, 5)
        outer_ry = max(outer_ry, 5)

        inner_mask = _ellipse_mask(image_shape, bx, by, inner_rx, inner_ry)
        inner_color = (det_color * 0.8).astype(np.uint8)
        overlay_mask[inner_mask > 0] = inner_color

        full_mask = _ellipse_mask(image_shape, bx, by, outer_rx, outer_ry)
        border_mask[full_mask > 0] = det_color

        conf = det.get("confidence", 0.5)
        for i in range(3):
            decay = 0.07 * (1.0 - conf) * (i + 1)
            decay_rx = outer_rx + bw * 0.07 * (i + 1)
            decay_ry = outer_ry + bh * 0.07 * (i + 1)
            glow_mask = _ellipse_mask(image_shape, bx, by, decay_rx, decay_ry)
            glow_color = (det_color * max(1.0 - decay, 0.25)).astype(np.uint8)
            mask_only = (glow_mask > 0) & (full_mask == 0)
            overlay_mask[mask_only] = glow_color

    return overlay_mask, border_mask


def generate_segmentation_overlay(original_image, detections, alpha=SEGMENT_OVERLAY_ALPHA):
    if original_image is None or len(detections) == 0:
        return original_image

    overlay_mask, border_mask = generate_lesion_mask(original_image.shape, detections)

    result = cv2.addWeighted(original_image, 1.0 - alpha, overlay_mask, alpha, 0)

    border_alpha = 0.65
    border_indices = np.any(border_mask > 0, axis=2)
    result[border_indices] = (
        result[border_indices] * (1.0 - border_alpha)
        + border_mask[border_indices] * border_alpha
    ).astype(np.uint8)

    return result


def generate_contour_overlay(original_image, detections, thickness=2):
    result = original_image.copy()

    for det in detections:
        cls_name = det["class_name"]
        color = LESION_SEGMENT_COLORS.get(cls_name, (0, 255, 0))
        x1, y1 = det["bbox_x1"], det["bbox_y1"]
        x2, y2 = det["bbox_x2"], det["bbox_y2"]

        bx, by = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = x2 - x1, y2 - y1
        rx = bw * 0.48
        ry = bh * 0.48

        center = (int(bx), int(by))
        axes = (max(int(rx), 3), max(int(ry), 3))
        cv2.ellipse(result, center, axes, 0, 0, 360, color, thickness)

        rx_inner = bw * 0.38
        ry_inner = bh * 0.38
        axes_inner = (max(int(rx_inner), 1), max(int(ry_inner), 1))
        cv2.ellipse(result, center, axes_inner, 0, 0, 360, color, 1)

        conf = det.get("confidence", 0.5)
        conf_text = f"{CLASS_NAME_ZH_MAP.get(cls_name, cls_name)} {conf:.2f}"
        text_pos = (int(bx) - 40, int(by) + int(ry) + 18)
        cv2.putText(result, conf_text, text_pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return result


def generate_side_by_side(original_image, detections, display_width=1024):
    overlay = generate_segmentation_overlay(original_image.copy(), detections)

    h, w = original_image.shape[:2]
    scale = display_width / (2 * w)
    target_h = int(h * scale)
    target_w = int(w * scale)

    if scale < 1.0:
        original_resized = cv2.resize(original_image, (target_w, target_h))
        overlay_resized = cv2.resize(overlay, (target_w, target_h))
    else:
        original_resized = original_image
        overlay_resized = overlay

    combined = np.hstack([original_resized, overlay_resized])

    separator_x = target_w
    cv2.line(combined, (separator_x, 0), (separator_x, target_h),
             (255, 255, 255), 3)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(combined, "Original", (10, 25), font, 0.7, (255, 255, 255), 2)
    cv2.putText(combined, "Segmentation", (separator_x + 10, 25),
                font, 0.7, (255, 255, 255), 2)

    return combined


def generate_legend_html(detections):
    seen_classes = {}
    for det in detections:
        cls_name = det["class_name"]
        if cls_name not in seen_classes:
            seen_classes[cls_name] = det["class_id"]

    items_html = ""
    for cls_name, cls_id in seen_classes.items():
        color = LESION_SEGMENT_COLORS.get(cls_name, (128, 128, 128))
        hex_color = "#{:02x}{:02x}{:02x}".format(color[2], color[1], color[0])
        zh_name = CLASS_NAME_ZH_MAP.get(cls_name, cls_name)
        disease_info = get_disease_info(cls_name)
        risk_level = disease_info.get("risk_level", "未知")

        items_html += f"""
        <div style="display:flex;align-items:center;gap:8px;margin:4px 0;">
            <div style="width:16px;height:16px;border-radius:50%;background:{hex_color};
                border:2px solid #555;flex-shrink:0;"></div>
            <span style="font-weight:600;min-width:100px;">{zh_name}</span>
            <span style="color:#888;font-size:0.85em;">{cls_name}</span>
            <span style="background:#f0f0f0;padding:2px 8px;border-radius:10px;
                font-size:0.8em;">{risk_level}</span>
        </div>
        """

    return f"""
    <div style="background:white;border-radius:10px;padding:14px;
        box-shadow:0 2px 6px rgba(0,0,0,0.08);margin:6px 0;">
        <div style="font-weight:700;color:#1a237e;margin-bottom:8px;
            border-left:4px solid #3949ab;padding-left:8px;">
            🎨 图例 — 病灶区域分割颜色
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:4px 16px;">
            {items_html}
        </div>
        <div style="margin-top:10px;padding:6px 10px;background:#f5f5f5;
            border-radius:6px;font-size:0.82em;color:#666;">
            💡 椭圆区域表示病灶大致范围，颜色越深表示风险越高
        </div>
    </div>
    """


def generate_view_mode_html(current_mode="overlay"):
    modes = [
        ("overlay", "🔵 分割叠加", "半透明彩色区域覆盖在原图上"),
        ("contour", "🟢 轮廓标记", "仅显示病灶椭圆轮廓边界"),
        ("original", "⬜ 原始图像", "不含任何标注的原始图片"),
        ("side_by_side", "🔲 并排对比", "左侧原始图 / 右侧分割图"),
    ]

    buttons_html = ""
    for mode_id, label, desc in modes:
        active = mode_id == current_mode
        bg = "#3949ab" if active else "#e0e0e0"
        color = "white" if active else "#555"
        buttons_html += f"""
        <span style="display:inline-block;padding:5px 12px;margin:3px;
            background:{bg};color:{color};border-radius:6px;
            font-size:0.85em;font-weight:{'700' if active else '400'};"
            title="{desc}">{label}</span>
        """

    return f"""
    <div style="background:white;border-radius:10px;padding:12px;
        box-shadow:0 2px 6px rgba(0,0,0,0.08);margin:6px 0;">
        <div style="font-weight:700;color:#1a237e;margin-bottom:6px;
            border-left:4px solid #3949ab;padding-left:8px;">
            🔧 查看模式
        </div>
        {buttons_html}
        <div style="margin-top:6px;font-size:0.8em;color:#888;">
            ⚡ 在「检测可视化」Tab 中可手动缩放查看细节
        </div>
    </div>
    """