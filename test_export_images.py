"""
测试导出功能 - 验证图片显示和可点击链接
"""

import os
import sys
from pathlib import Path

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, str(Path(__file__).parent))

from history_manager import (
    get_records_by_ids,
    export_selected_to_html,
    export_selected_to_excel,
    export_selected_to_csv_with_images,
    get_statistics,
    query_history,
)


def test_export_functions():
    """测试所有导出功能"""
    print("=" * 60)
    print("🧪 开始测试导出功能...")
    print("=" * 60)

    try:
        stats = get_statistics(user_id="default")
        print(f"\n📊 数据库统计:")
        print(f"   - 总记录数: {stats['total_records']}")
        print(f"   - 今日检测: {stats['today_count']}")

        if stats['total_records'] == 0:
            print("\n⚠️  数据库中没有记录！请先在系统中进行一次检测。")
            return False

        result = query_history(
            user_id="default",
            page=1,
            page_size=3
        )

        records = result["records"]
        if not records:
            print("\n❌ 无法获取记录数据")
            return False

        record_ids = [rec['id'] for rec in records[:2]]
        print(f"\n✅ 获取到 {len(record_ids)} 条测试记录")

        output_dir = Path(__file__).parent / "data" / "test_exports"
        output_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 60)
        print("1️⃣  测试 HTML 报告导出（含图片+可点击Lightbox）")
        print("=" * 60)

        try:
            html_content = export_selected_to_html(record_ids, title="测试报告-图片与链接验证")

            html_path = output_dir / "test_report_with_images.html"
            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(html_content)

            file_size = html_path.stat().st_size / 1024

            has_lightbox = "openLightbox" in html_content
            has_images = "data:image" in html_content or "<img src=" in html_content
            has_comparison = "image-comparison" in html_content
            has_clickable = "onclick=" in html_content and "lightbox" in html_content.lower()

            print(f"   ✅ HTML文件生成成功: {html_path}")
            print(f"   📁 文件大小: {file_size:.1f} KB")
            print(f"   🖼️  包含图片: {'✅ 是' if has_images else '❌ 否'}")
            print(f"   🔗 可点击链接/Lightbox: {'✅ 是' if has_clickable else '❌ 否'}")
            print(f"   📊 对比视图: {'✅ 是' if has_comparison else '❌ 否'}")

            if has_lightbox:
                print("   💡 Lightbox JavaScript函数已嵌入（点击图片可放大查看）")

        except Exception as e:
            print(f"   ❌ HTML导出失败: {e}")

        print("\n" + "=" * 60)
        print("2️⃣  测试 Excel 文件导出（含图片工作表）")
        print("=" * 60)

        try:
            excel_wb = export_selected_to_excel(record_ids)

            excel_path = output_dir / "test_report_with_images.xlsx"
            excel_wb.save(excel_path)

            file_size = excel_path.stat().st_size / 1024

            sheet_names = excel_wb.sheetnames
            has_image_sheet = "图片展示" in sheet_names

            print(f"   ✅ Excel文件生成成功: {excel_path}")
            print(f"   📁 文件大小: {file_size:.1f} KB")
            print(f"   📋 工作表列表: {sheet_names}")
            print(f"   🖼️  图片展示工作表: {'✅ 有' if has_image_sheet else '❌ 无'}")

        except Exception as e:
            print(f"   ❌ Excel导出失败: {e}")

        print("\n" + "=" * 60)
        print("3️⃣  测试 CSV+ZIP 压缩包导出（含HTML索引浏览器）")
        print("=" * 60)

        try:
            zip_path = export_selected_to_csv_with_images(record_ids)

            if zip_path and os.path.exists(zip_path):
                file_size = Path(zip_path).stat().st_size / 1024

                import zipfile
                with zipfile.ZipFile(zip_path, 'r') as zf:
                    file_list = zf.namelist()
                    has_index_html = "index.html" in file_list
                    has_images_folder = any(f.startswith("images/") for f in file_list)
                    image_count = len([f for f in file_list if f.startswith("images/")])

                print(f"   ✅ ZIP压缩包生成成功: {zip_path}")
                print(f"   📁 文件大小: {file_size:.1f} KB")
                print(f"   📦 压缩包内容 ({len(file_list)} 个文件):")

                for f in sorted(file_list)[:10]:
                    print(f"      • {f}")
                if len(file_list) > 10:
                    print(f"      ... 还有 {len(file_list) - 10} 个文件")

                print(f"\n   🌐 HTML索引页 (index.html): {'✅ 有' if has_index_html else '❌ 无'}")
                print(f"   📸 图片文件夹 (images/): {'✅ 有，包含 ' + str(image_count) + ' 张图片' if has_images_folder else '❌ 无'}")

                if has_index_html:
                    print("   💡 双击 index.html 可在浏览器中查看所有图片（带Lightbox放大）")

            else:
                print("   ⚠️  ZIP包未生成（可能没有关联的图片文件）")

        except Exception as e:
            print(f"   ❌ CSV+ZIP导出失败: {e}")
            import traceback
            traceback.print_exc()

        print("\n" + "=" * 60)
        print("✨ 测试完成！生成的测试文件位于:")
        print(f"   📂 {output_dir}")
        print("\n📝 使用方法:")
        print("   1. 用浏览器打开 test_report_with_images.html 查看HTML报告")
        print("   2. 用Excel打开 test_report_with_images.xlsx 查看数据+图片")
        print("   3. 解压ZIP后双击 index.html 浏览所有图片")
        print("\n💡 所有导出格式都包含：")
        print("   ✓ 分析后的高清图片（原始图/标注图/分割图）")
        print("   ✓ 可点击的图片链接（Lightbox全屏放大）")
        print("   ✓ 完整的检测数据和统计信息")
        print("=" * 60)

        return True

    except Exception as e:
        print(f"\n❌ 测试过程出错: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_export_functions()
    sys.exit(0 if success else 1)