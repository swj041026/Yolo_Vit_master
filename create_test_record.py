"""
手动创建一条带图片的测试记录用于验证导出功能
"""

import os
import sys
from pathlib import Path

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, str(Path(__file__).parent))

import sqlite3
import uuid
import json
from datetime import datetime


def create_test_record_with_images():
    """创建一条带有真实图片路径的测试记录"""
    print("=" * 70)
    print("🔧 创建测试记录 - 用于验证图片显示功能")
    print("=" * 70)

    db_path = Path(__file__).parent / "data" / "detection_history.db"
    images_dir = Path(__file__).parent / "data" / "images"

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    print("\n📸 扫描可用图片...")

    image_files = list(images_dir.glob("*.jpg"))
    if not image_files:
        print("   ❌ images/ 目录中没有图片文件")
        return None

    print(f"   ✅ 找到 {len(image_files)} 个图片文件:")
    for img in sorted(image_files):
        size = os.path.getsize(img) / 1024
        print(f"      • {img.name} ({size:.1f} KB)")

    original_image_path = None
    annotated_image_path = None

    for img in image_files:
        if "original" in img.name:
            original_image_path = str(img)
        elif "annotated" in img.name:
            annotated_image_path = str(img)

    if not original_image_path and image_files:
        original_image_path = str(image_files[0])
    if not annotated_image_path and len(image_files) > 1:
        annotated_image_path = str(image_files[1])

    print(f"\n📝 使用图片:")
    print(f"      原始图: {Path(original_image_path).name if original_image_path else 'N/A'}")
    print(f"      标注图: {Path(annotated_image_path).name if annotated_image_path else 'N/A'}")

    record_id = str(uuid.uuid4())
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    test_detections = [
        {
            "class_id": 0,
            "class_name": "akiec",
            "confidence": 0.8321,
            "confidence_pct": 83.21,
            "bbox": [21, 24, 456, 309],
        }
    ]

    print(f"\n💾 创建测试记录...")
    print(f"      记录ID: {record_id[:12]}...")

    cursor.execute("""
        INSERT INTO detection_records (
            id, user_id, image_name, image_width, image_height, image_size_mb,
            original_image_path, annotated_image_path, segmentation_image_path,
            conf_threshold, iou_threshold, inference_time_ms,
            model_path, device, num_detections,
            top_detection_class, top_detection_confidence, top_detection_risk_level,
            detections_json, risk_assessment_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record_id,
        "default",
        "test_image_with_photos",
        478,
        336,
        0.46,
        original_image_path,
        annotated_image_path,
        None,
        0.25,
        0.45,
        588.0,
        "",
        "cpu",
        1,
        "akiec",
        0.8321,
        "中高风险（癌前病变）",
        json.dumps(test_detections, ensure_ascii=False),
        json.dumps({"risk_level": "中高风险", "score": 75}, ensure_ascii=False),
        now,
        now
    ),)

    cursor.execute("""
        INSERT INTO detection_details (
            record_id, class_id, class_name, class_name_zh,
            confidence, confidence_pct,
            bbox_x1, bbox_y1, bbox_x2, bbox_y2,
            bbox_width, bbox_height, bbox_area, risk_level
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record_id,
        0,
        "akiec",
        "光化性角化病",
        0.8321,
        83.21,
        21, 24, 456, 309,
        435, 285, 123975,
        "中高风险（癌前病变）"
    ))

    conn.commit()
    conn.close()

    print(f"   ✅ 测试记录创建成功!")
    print(f"\n📋 记录详情:")
    print(f"      ID: {record_id}")
    print(f"      原始图路径: {original_image_path}")
    print(f"      标注图路径: {annotated_image_path}")
    print(f"      创建时间: {now}")

    print("\n" + "=" * 70)
    print("✨ 现在可以使用此记录ID测试导出功能")
    print("=" * 70)

    return record_id


if __name__ == "__main__":
    record_id = create_test_record_with_images()
    if record_id:
        print(f"\n💡 下一步: 运行 test_export_images.py 来测试导出功能")
        print(f"   或者直接在Web界面中导出这条新记录")
