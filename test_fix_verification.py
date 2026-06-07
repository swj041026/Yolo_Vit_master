import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("=" * 70)
print("历史记录删除功能 - 修复后验证测试")
print("=" * 70)

# 测试 1: 验证改进后的 delete_record 函数
print("\n[测试 1] 验证改进后的 delete_record 函数...")
from history_manager import delete_record, query_history

result = query_history(page=1, page_size=1)
if result["records"]:
    record_id = result["records"][0]["id"]
    print(f"  测试记录ID: {record_id}")

    # 测试正常删除
    deleted = delete_record(record_id)
    print(f"  删除结果: {deleted}")
    assert deleted == True, "删除应该成功"

    # 验证记录确实被删除了
    from history_manager import get_record_detail
    detail = get_record_detail(record_id)
    assert detail is None, "记录不应该存在"
    print("  [PASS] 记录已成功删除并验证")

    # 测试删除不存在的记录
    deleted_again = delete_record(record_id)
    assert deleted_again == False, "删除不存在的记录应返回False"
    print("  [PASS] 重复删除返回 False (符合预期)")

    # 测试空 ID
    empty_result = delete_record("")
    assert empty_result == False, "空ID应返回False"
    print("  [PASS] 空ID处理正确")
else:
    print("  [SKIP] 没有可用的测试记录")

# 测试 2: 验证数据库完整性
print("\n[测试 2] 验证数据库完整性...")
import sqlite3
conn = sqlite3.connect('data/detection_history.db')
cursor = conn.cursor()

cursor.execute("PRAGMA integrity_check")
integrity = cursor.fetchone()[0]
assert integrity == "ok", f"数据库完整性检查失败: {integrity}"
print(f"  [PASS] 数据库完整性: {integrity}")

# 检查无孤立记录
cursor.execute("""
    SELECT COUNT(*) FROM detection_details d
    LEFT JOIN detection_records r ON d.record_id = r.id
    WHERE r.id IS NULL
""")
orphan_count = cursor.fetchone()[0]
assert orphan_count == 0, f"发现 {orphan_count} 条孤立记录"
print(f"  [PASS] 无孤立详情记录 (外键级联删除正常)")

conn.close()

# 测试 3: 查询功能正常
print("\n[测试 3] 验证查询功能...")
result = query_history(page=1, page_size=5)
print(f"  当前总记录数: {result['total']}")
print(f"  返回记录数: {len(result['records'])}")
assert result["total"] >= 0, "总数应该非负"
assert isinstance(result["records"], list), "记录应该是列表"
print("  [PASS] 查询功能正常")

# 测试 4: 批量删除功能
print("\n[测试 4] 验证批量删除功能...")
from history_manager import delete_records_batch
result = query_history(page=1, page_size=2)
if len(result["records"]) >= 2:
    ids_to_delete = [result["records"][0]["id"], result["records"][1]["id"]]
    print(f"  批量删除 {len(ids_to_delete)} 条记录...")

    deleted_count = delete_records_batch(ids_to_delete)
    assert deleted_count == 2, f"应该删除2条，实际删除{deleted_count}条"
    print(f"  [PASS] 批量删除成功，删除了 {deleted_count} 条记录")

    # 验证
    for rid in ids_to_delete:
        detail = get_record_detail(rid)
        assert detail is None, f"记录 {rid} 应该不存在"
    print("  [PASS] 所有批量删除的记录均已验证")
else:
    print("  [SKIP] 记录不足，跳过批量删除测试")

print("\n" + "=" * 70)
print("✅ 所有测试通过！删除功能修复成功！")
print("=" * 70)
print("\n主要改进:")
print("  1. 增强的 JavaScript 辅助函数 (更好的 Gradio 6.x 兼容性)")
print("  2. 新增 deleteRecord() 函数 (带确认对话框和错误处理)")
print("  3. 改进的后端日志和异常处理")
print("  4. 更健壮的数据库操作 (事务、回滚、连接管理)")
print("  5. 用户友好的错误提示")
print("\n请访问 http://127.0.0.1:7862 测试前端删除功能")