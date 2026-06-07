import traceback
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from history_manager import delete_record, query_history, get_record_detail

print("=" * 60)
print("测试删除功能 - 完整诊断")
print("=" * 60)

# 1. 测试获取记录
print("\n[测试1] 获取记录列表...")
try:
    result = query_history(page=1, page_size=3)
    print(f"[OK] 查询成功，共 {result['total']} 条记录")
    if result["records"]:
        for i, rec in enumerate(result["records"][:3], 1):
            print(f"  {i}. ID: {rec['id']}")
            print(f"     图片: {rec.get('image_name', 'N/A')}")
            print(f"     时间: {rec.get('created_at', 'N/A')}")
except Exception as e:
    print(f"[FAIL] 查询失败: {e}")
    traceback.print_exc()

# 2. 测试删除单条记录
print("\n[测试2] 删除第一条记录...")
try:
    if result["records"]:
        record_id = result["records"][0]["id"]
        print(f"尝试删除: {record_id}")

        # 删除前确认记录存在
        detail = get_record_detail(record_id)
        if detail:
            print(f"[OK] 记录存在，图片: {detail.get('image_name', 'N/A')}")
        else:
            print("[WARN] 记录不存在")

        # 执行删除
        deleted = delete_record(record_id)
        print(f"删除函数返回: {deleted}")

        # 验证删除结果
        detail_after = get_record_detail(record_id)
        if detail_after is None:
            print("[OK] 验证成功：记录已被删除")
        else:
            print("[FAIL] 验证失败：记录仍然存在")

        # 检查总数变化
        result_after = query_history(page=1, page_size=1)
        print(f"删除后总记录数: {result_after['total']}")
    else:
        print("没有可删除的记录")
except Exception as e:
    print(f"[FAIL] 删除过程出错: {e}")
    traceback.print_exc()

# 3. 测试删除不存在的记录
print("\n[测试3] 删除不存在的记录...")
try:
    fake_id = "non-existent-id-12345"
    result = delete_record(fake_id)
    print(f"删除不存在记录的结果: {result}")
    print("（应该返回 False）")
except Exception as e:
    print(f"[FAIL] 出错: {e}")
    traceback.print_exc()

# 4. 测试空ID
print("\n[测试4] 使用空ID删除...")
try:
    result = delete_record("")
    print(f"空ID删除结果: {result}")
except Exception as e:
    print(f"空ID删除出错: {e}")

# 5. 检查数据库完整性
print("\n[测试5] 数据库完整性检查...")
try:
    import sqlite3
    conn = sqlite3.connect('data/detection_history.db')
    cursor = conn.cursor()

    cursor.execute("PRAGMA integrity_check")
    integrity = cursor.fetchone()[0]
    print(f"数据库完整性: {integrity}")

    cursor.execute("SELECT COUNT(*) FROM detection_records")
    count_main = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM detection_details")
    count_details = cursor.fetchone()[0]

    print(f"主表记录数: {count_main}")
    print(f"详情表记录数: {count_details}")

    # 检查孤立记录
    cursor.execute("""
        SELECT COUNT(*) FROM detection_details d
        LEFT JOIN detection_records r ON d.record_id = r.id
        WHERE r.id IS NULL
    """)
    orphan_count = cursor.fetchone()[0]
    if orphan_count > 0:
        print(f"[WARN] 发现 {orphan_count} 条孤立的详情记录")
    else:
        print("[OK] 无孤立记录")

    conn.close()
except Exception as e:
    print(f"[FAIL] 数据库检查失败: {e}")
    traceback.print_exc()

print("\n" + "=" * 60)
print("诊断完成")
print("=" * 60)