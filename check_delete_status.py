import sqlite3
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

conn = sqlite3.connect('data/detection_history.db')
cursor = conn.cursor()

# 检查总记录数
cursor.execute("SELECT COUNT(*) FROM detection_records")
total = cursor.fetchone()[0]
print(f"Total records in database: {total}")

# 检查特定记录是否存在
test_id = "fde91127-2b10-4d0b-a043-d7aeada430fd"
cursor.execute("SELECT id, image_name, created_at FROM detection_records WHERE id = ?", (test_id,))
result = cursor.fetchone()

if result:
    print(f"\n❌ Record STILL EXISTS:")
    print(f"   ID: {result[0]}")
    print(f"   Image: {result[1]}")
    print(f"   Time: {result[2]}")
else:
    print(f"\n✅ Record DELETED successfully!")
    print(f"   ID {test_id[:12]}... no longer exists")

# 显示最近5条记录
print("\n--- Recent 5 records ---")
cursor.execute("SELECT id, image_name, created_at FROM detection_records ORDER BY created_at DESC LIMIT 5")
records = cursor.fetchall()
for i, rec in enumerate(records, 1):
    print(f"{i}. {rec[0][:16]}... | {rec[1][:30]} | {rec[2][:19]}")

conn.close()