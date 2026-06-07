"""
诊断导出报告中图片缺失问题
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
from history_manager import _get_connection, get_record_detail


def diagnose_image_issue():
    """诊断图片缺失原因"""
    print("=" * 70)
    print("🔍 诊断：为什么导出报告中没有显示图片")
    print("=" * 70)

    conn = _get_connection()
    cursor = conn.cursor()

    print("\n1️⃣  检查数据库中的记录...")
    cursor.execute("""
        SELECT id, image_name,
               original_image_path,
               annotated_image_path,
               segmentation_image_path,
               created_at
        FROM detection_records
        ORDER BY created_at DESC
        LIMIT 5
    """)

    records = cursor.fetchall()

    if not records:
        print("   ❌ 数据库中没有找到任何记录！")
        conn.close()
        return

    print(f"   ✅ 找到 {len(records)} 条最近记录\n")

    for idx, rec in enumerate(records, 1):
        record_id = rec['id']
        image_name = rec['image_name']
        orig_path = rec['original_image_path']
        ann_path = rec['annotated_image_path']
        seg_path = rec['segmentation_image_path']
        created_at = rec['created_at']

        print(f"   记录 {idx}: {record_id[:12]}...")
        print(f"      图片名称: {image_name}")
        print(f"      创建时间: {created_at[:19] if created_at else 'N/A'}")
        print(f"      原始图片路径: {orig_path or '❌ NULL/空'}")
        print(f"      标注图片路径: {ann_path or '❌ NULL/空'}")
        print(f"      分割图片路径: {seg_path or '❌ NULL/空'}")

        has_any_path = orig_path or ann_path or seg_path

        if not has_any_path:
            print(f"      ⚠️  问题发现：该记录的所有图片路径字段都为空！")
        else:
            print(f"\n   📁 检查文件是否存在:")

            for path_type, path in [("原始图", orig_path), ("标注图", ann_path), ("分割图", seg_path)]:
                if path:
                    exists = os.path.exists(path)
                    size = 0
                    if exists:
                        size = os.path.getsize(path) / 1024
                        status = f"✅ 存在 ({size:.1f} KB)"
                    else:
                        status = "❌ 文件不存在"

                    print(f"      [{path_type}] {status}")
                    print(f"             路径: {path}")

        print()

    conn.close()

    print("\n2️⃣  检查 data/images/ 目录中的实际图片文件...")

    images_dir = Path(__file__).parent / "data" / "images"
    if images_dir.exists():
        image_files = list(images_dir.glob("*.*"))
        print(f"   📂 目录存在: {images_dir}")
        print(f"   📸 找到 {len(image_files)} 个图片文件:")

        for img_file in sorted(image_files)[:10]:
            size = img_file.stat().st_size / 1024
            print(f"      • {img_file.name} ({size:.1f} KB)")

        if len(image_files) > 10:
            print(f"      ... 还有 {len(image_files) - 10} 个文件")

        if len(image_files) == 0:
            print("   ⚠️  images目录为空（没有保存过图片）")
    else:
        print(f"   ❌ images目录不存在: {images_dir}")
        print("   💡 这意味着系统从未成功保存过检测图片到磁盘")

    print("\n3️⃣  测试 image_to_base64() 函数...")

    from history_manager import image_to_base64

    test_images = []
    if images_dir.exists():
        test_images = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))

    if test_images:
        test_img = test_images[0]
        print(f"   使用测试图片: {test_img.name}")

        result = image_to_base64(str(test_img))
        if result:
            preview_len = min(len(result), 100)
            print(f"   ✅ Base64转换成功!")
            print(f"   📊 数据长度: {len(result):,} 字符")
            print(f"   🔍 预览: {result[:preview_len]}...")
        else:
            print(f"   ❌ Base64转换返回 None (失败)")
    else:
        print("   ⚠️  没有可用的测试图片")

    print("\n4️⃣  获取一条完整记录详情并测试导出...")

    cursor = _get_connection().cursor()
    cursor.execute("SELECT id FROM detection_records ORDER BY created_at DESC LIMIT 1")
    latest_rec = cursor.fetchone()

    if latest_rec:
        record_id = latest_rec['id']
        print(f"   使用最新记录ID: {record_id}")

        detail = get_record_detail(record_id)
        if detail:
            print(f"\n   📋 记录详情:")
            print(f"      ID: {detail.get('id')}")
            print(f"      图片名称: {detail.get('image_name')}")
            print(f"      original_image_path: {detail.get('original_image_path')}")
            print(f"      annotated_image_path: {detail.get('annotated_image_path')}")
            print(f"      segmentation_image_path: {detail.get('segmentation_image_path')}")

            from history_manager import export_selected_to_html

            try:
                html_content = export_selected_to_html([record_id], title="诊断测试")

                has_images_tag = "<img src=" in html_content
                has_data_uri = "data:image" in html_content
                has_lightbox = "openLightbox" in html_content
                has_gallery = "image-gallery" in html_content

                print(f"\n   🧪 HTML导出结果:")
                print(f"      包含<img>标签: {'✅' if has_images_tag else '❌'}")
                print(f"      包含data:image Base64: {'✅' if has_data_uri else '❌'}")
                print(f"      包含Lightbox功能: {'✅' if has_lightbox else '❌'}")
                print(f"      包含图片画廊: {'✅' if has_gallery else '❌'}")

                if not has_images_tag and not has_data_uri:
                    print(f"\n   🔴 根本原因确认：导出的HTML中完全没有图片数据！")
                    print(f"   💡 可能原因：")
                    print(f"      1. 数据库中的图片路径为NULL")
                    print(f"      2. 图片文件已被删除或移动")
                    print(f"      3. 检测时图片保存失败")

            except Exception as e:
                print(f"   ❌ 导出测试失败: {e}")
                import traceback
                traceback.print_exc()

    print("\n" + "=" * 70)
    print("📝 诊断总结与解决方案")
    print("=" * 70)


if __name__ == "__main__":
    diagnose_image_issue()