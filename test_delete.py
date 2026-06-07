from history_manager import delete_record, query_history

result = query_history(page=1, page_size=1)
if result["records"]:
    record_id = result["records"][0]["id"]
    print(f"尝试删除记录: {record_id}")
    ok = delete_record(record_id)
    print(f"删除结果: {ok}")
    result2 = query_history(page=1, page_size=1)
    print(f"删除后总记录数: {result2['total']}")
else:
    print("没有记录可删除")