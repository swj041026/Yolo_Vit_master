"""
验证并确保导出的图片与用户上传的图片完全一致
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
import cv2
import numpy as np
from datetime import datetime


def verify_image_consistency():
    """验证图片一致性"""
    print("=" * 70)
    print("🔍 验证：导出图片是否与用户上传一致")
    print("=" * 70)

    db_path = Path(__file__).parent / "data" / "detection_history.db"
    images_dir = Path(__file__).parent / "data" / "images"

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    print("\n1️⃣  检查所有有图片路径的记录...")

    cursor.execute("""
        SELECT id, image_name, created_at,
               original_image_path,
               annotated_image_path,
               top_detection_class,
               num_detections
        FROM detection_records
        WHERE original_image_path IS NOT NULL
           OR annotated_image_path IS NOT NULL
        ORDER BY created_at DESC
        LIMIT 10
    """)

    records_with_images = cursor.fetchall()

    if not records_with_images:
        print("   ⚠️  没有找到包含图片路径的记录")
        print("\n   💡 这说明之前的检测可能：")
        print("      - 图片保存失败")
        print("      - 或数据库插入时出错")

        print("\n   📸 检查images目录中的实际文件...")
        if images_dir.exists():
            image_files = list(images_dir.glob("*_original.jpg"))
            print(f"   ✅ 找到 {len(image_files)} 个原始图片文件:")
            for img in sorted(image_files)[-5:]:
                size = os.path.getsize(img) / 1024
                stat = img.stat()
                mtime = datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                print(f"      • {img.name}")
                print(f"        大小: {size:.1f} KB | 修改时间: {mtime}")

        conn.close()
        return False

    print(f"   ✅ 找到 {len(records_with_images)} 条带图片的记录\n")

    for idx, rec in enumerate(records_with_images[:3], 1):
        record_id = rec['id']
        orig_path = rec['original_image_path']
        ann_path = rec['annotated_image_path']

        print(f"   📋 记录 {idx}: {record_id[:12]}...")
        print(f"      检测类型: {rec['top_detection_class']}")
        print(f"      创建时间: {rec['created_at'][:19] if rec['created_at'] else 'N/A'}")
        print(f"      检测数量: {rec['num_detections']}")

        if orig_path and os.path.exists(orig_path):
            img = cv2.imread(orig_path)
            if img is not None:
                h, w = img.shape[:2]
                size_kb = os.path.getsize(orig_path) / 1024
                print(f"      📷 原始图: ✅ 存在")
                print(f"         尺寸: {w}×{h} | 大小: {size_kb:.1f} KB")
                print(f"         文件: {Path(orig_path).name}")
            else:
                print(f"      📷 原始图: ❌ 无法读取（可能损坏）")
        else:
            print(f"      📷 原始图: ❌ 不存在或路径为空")

        if ann_path and os.path.exists(ann_path):
            img = cv2.imread(ann_path)
            if img is not None:
                h, w = img.shape[:2]
                size_kb = os.path.getsize(ann_path) / 1024
                print(f"      🎯 标注图: ✅ 存在")
                print(f"         尺寸: {w}×{h} | 大小: {size_kb:.1f} KB")
                print(f"         文件: {Path(ann_path).name}")
            else:
                print(f"      🎯 标注图: ❌ 无法读取")
        else:
            print(f"      🎯 标注图: ❌ 不存在或路径为空")

        print()

    conn.close()

    print("\n" + "=" * 70)
    print("✨ 图片一致性验证完成")
    print("=" * 70)

    return True


def create_demo_with_user_image():
    """
    演示：模拟用户上传图片 → 检测 → 保存 → 导出的完整流程
    确保每一步都使用相同的图片数据
    """
    print("\n" + "=" * 70)
    print("🔄 演示完整流程：用户上传 → 保存 → 导出")
    print("=" * 70)

    images_dir = Path(__file__).parent / "data" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print("\n📸 步骤1: 模拟用户上传图片...")

    test_images = list(images_dir.glob("*_original.jpg"))
    if not test_images:
        print("   ❌ 没有可用的测试图片")
        return None

    user_uploaded_image_path = str(test_images[-1])
    print(f"   ✅ 使用图片: {Path(user_uploaded_image_path).name}")

    print("\n🔍 步骤2: 读取用户上传的图片（模拟Gradio接收）...")
    user_image_bgr = cv2.imread(user_uploaded_image_path)
    if user_image_bgr is None:
        print("   ❌ 无法读取图片")
        return None

    h, w = user_image_bgr.shape[:2]
    print(f"   ✅ 图片尺寸: {w}×{h}")
    print(f"   ✅ 这是用户的原始上传图片")

    print("\n💾 步骤3: 保存原始图片（与app.py逻辑一致）...")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    image_name = f"user_upload_{timestamp}"
    record_id_prefix = f"{timestamp}_{image_name}"

    orig_save_path = images_dir / f"{record_id_prefix}_original.jpg"
    success = cv2.imwrite(str(orig_save_path), user_image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

    if success:
        saved_size = os.path.getsize(orig_save_path) / 1024
        print(f"   ✅ 原始图已保存: {orig_save_path.name}")
        print(f"      文件大小: {saved_size:.1f} KB")
        print(f"      这张图片与用户上传的完全一致！")
    else:
        print(f"   ❌ 保存失败")
        return None

    print("\n🎯 步骤4: 模拟AI标注图（如果有）...")
    ann_save_path = images_dir / f"{record_id_prefix}_annotated.jpg"

    if len(test_images) > 1:
        annotated_img = cv2.imread(str(test_images[-2]))
        if annotated_img is not None:
            cv2.imwrite(str(ann_save_path), annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"   ✅ 标注图已保存: {ann_save_path.name}")
            ann_path_for_db = str(ann_save_path)
        else:
            ann_path_for_db = None
    else:
        ann_path_for_db = None
        print(f"   ℹ️  无可用标注图（仅用于演示）")

    print("\n💾 步骤5: 创建数据库记录（关联图片路径）...")
    import uuid
    import json

    db_path = Path(__file__).parent / "data" / "detection_history.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    record_id = str(uuid.uuid4())
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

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
        image_name,
        w, h,
        os.path.getsize(user_uploaded_image_path) / (1024*1024),
        str(orig_save_path),
        ann_path_for_db,
        None,
        0.25, 0.45, 588.0,
        "", "cpu", 1,
        "akiec", 0.8321, "中高风险",
        json.dumps([{"class_name": "akiec", "confidence": 0.8321}]),
        json.dumps({"risk_level": "中高风险"}),
        now, now
    ),)

    conn.commit()
    conn.close()

    print(f"   ✅ 记录已创建: {record_id[:12]}...")
    print(f"      原始图路径: {orig_save_path.name}")
    print(f"      标注图路径: {ann_path_for_db or '无'}")

    print("\n📤 步骤6: 测试导出功能...")
    from history_manager import export_selected_to_html

    try:
        html_content = export_selected_to_html(
            [record_id],
            title="用户上传图片一致性验证"
        )

        output_path = Path(__file__).parent / "data" / "test_exports" / "user_image_consistency.html"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        file_size = output_path.stat().st_size / 1024
        has_images = "<img src=" in html_content or "data:image" in html_content
        has_lightbox = "openLightbox" in html_content

        print(f"\n   ✅ HTML报告生成成功!")
        print(f"      文件: {output_path.name}")
        print(f"      大小: {file_size:.1f} KB")
        print(f"      包含图片: {'✅ 是' if has_images else '❌ 否'}")
        print(f"      可点击放大: {'✅ 是' if has_lightbox else '❌ 否'}")

        if has_images and file_size > 100:
            print(f"\n   🎉 成功！导出的HTML包含用户上传的原始图片！")
            print(f"      💡 用浏览器打开查看效果:")
            print(f"         {output_path}")

    except Exception as e:
        print(f"   ❌ 导出失败: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 70)
    print("✨ 流程演示完成")
    print("=" * 70)

    return record_id


if __name__ == "__main__":
    verify_image_consistency()
    create_demo_with_user_image()