"""
修复图片保存问题 - 为现有记录补充图片路径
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
from datetime import datetime
import shutil


def fix_missing_image_paths():
    """为数据库记录补充缺失的图片路径"""
    print("=" * 70)
    print("🔧 修复：为现有记录关联图片文件")
    print("=" * 70)

    db_path = Path(__file__).parent / "data" / "detection_history.db"
    images_dir = Path(__file__).parent / "data" / "images"

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    print("\n📸 扫描 images/ 目录中的所有图片...")

    image_files = {}
    if images_dir.exists():
        for img_file in images_dir.glob("*_*.jpg"):
            filename = img_file.name
            parts = filename.split("_")

            if len(parts) >= 3:
                timestamp_part = parts[0]
                image_name_part = "_".join(parts[1:-1])
                type_part = parts[-1].replace(".jpg","")

                key = f"{timestamp_part}_{image_name_part}"

                if key not in image_files:
                    image_files[key] = {}

                if "original" in type_part:
                    image_files[key]["original"] = str(img_file)
                elif "annotated" in type_part:
                    image_files[key]["annotated"] = str(img_file)
                elif "segmentation" in type_part:
                    image_files[key]["segmentation"] = str(img_file)

        print(f"   ✅ 找到 {len(image_files)} 组图片文件:")
        for key, paths in image_files.items():
            print(f"      • {key}")
            for ptype, path in paths.items():
                size = os.path.getsize(path) / 1024
                print(f"        - {ptype}: {Path(path).name} ({size:.1f} KB)")

    print("\n📋 查询数据库中图片路径为空的记录...")

    cursor.execute("""
        SELECT id, image_name, created_at,
               original_image_path,
               annotated_image_path,
               segmentation_image_path
        FROM detection_records
        WHERE original_image_path IS NULL
           OR annotated_image_path IS NULL
        ORDER BY created_at DESC
    """)

    empty_records = cursor.fetchall()

    print(f"   ✅ 找到 {len(empty_records)} 条缺少图片路径的记录\n")

    fixed_count = 0

    for rec in empty_records:
        record_id = rec['id']
        image_name = rec['image_name']
        created_at = rec['created_at']

        if created_at:
            created_dt = datetime.strptime(created_at[:19], '%Y-%m-%d %H:%M:%S')
            timestamp_str = created_dt.strftime('%Y%m%d_%H%M%S')
            search_key = f"{timestamp_str}_{image_name}"
        else:
            continue

        print(f"   🔄 处理记录: {record_id[:12]}...")
        print(f"      图片名称: {image_name}")
        print(f"      创建时间: {created_at[:19] if created_at else 'N/A'}")
        print(f"      搜索关键词: {search_key}")

        if search_key in image_files:
            paths = image_files[search_key]

            orig_path = paths.get("original")
            ann_path = paths.get("annotated")
            seg_path = paths.get("segmentation")

            print(f"      ✅ 找到匹配的图片文件!")

            update_sql = """
                UPDATE detection_records
                SET original_image_path = ?,
                    annotated_image_path = ?,
                    segmentation_image_path = ?,
                    updated_at = ?
                WHERE id = ?
            """

            now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            cursor.execute(update_sql, (
                orig_path,
                ann_path,
                seg_path,
                now,
                record_id
            ))

            fixed_count += 1
            print(f"      ✅ 已更新数据库记录!")
            print(f"         - 原始图: {Path(orig_path).name if orig_path else 'N/A'}")
            print(f"         - 标注图: {Path(ann_path).name if ann_path else 'N/A'}")
            print(f"         - 分割图: {Path(seg_path).name if seg_path else 'N/A'}")
        else:
            print(f"      ⚠️  未找到匹配的图片文件")

        print()

    conn.commit()
    conn.close()

    print("=" * 70)
    print(f"✨ 修复完成！共更新 {fixed_count} 条记录")
    print("=" * 70)

    if fixed_count > 0:
        print("\n💡 下一步操作：")
        print("   1. 重新导出HTML报告，现在应该包含图片了")
        print("   2. 用浏览器打开导出的HTML文件查看效果")
        print("   3. 点击图片应该可以Lightbox放大查看")


if __name__ == "__main__":
    fix_missing_image_paths()