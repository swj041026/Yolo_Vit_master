"""
查找今天（20260529）的记录并关联图片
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


def find_today_records():
    """查找今天的记录"""
    print("=" * 70)
    print("🔍 查找今天的检测记录")
    print("=" * 70)

    db_path = Path(__file__).parent / "data" / "detection_history.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    today = "2026-05-29"
    print(f"\n📅 查找 {today} 的记录...")

    cursor.execute("""
        SELECT id, image_name, created_at,
               original_image_path,
               annotated_image_path,
               segmentation_image_path,
               num_detections,
               top_detection_class
        FROM detection_records
        WHERE created_at LIKE ?
        ORDER BY created_at DESC
    """, (f"{today}%",))

    records = cursor.fetchall()

    if records:
        print(f"   ✅ 找到 {len(records)} 条今天的记录:\n")
        for idx, rec in enumerate(records, 1):
            print(f"   记录 {idx}:")
            print(f"      ID: {rec['id']}")
            print(f"      图片名称: {rec['image_name']}")
            print(f"      创建时间: {rec['created_at']}")
            print(f"      检测类型: {rec['top_detection_class']}")
            print(f"      检测数量: {rec['num_detections']}")
            print(f"      原始图路径: {rec['original_image_path'] or 'NULL'}")
            print(f"      标注图路径: {rec['annotated_image_path'] or 'NULL'}")
            print(f"      分割图路径: {rec['segmentation_image_path'] or 'NULL'}")
            print()
    else:
        print(f"   ❌ 没有找到 {today} 的记录！")

        print("\n📋 查看所有记录的时间范围...")
        cursor.execute("""
            SELECT MIN(created_at) as earliest,
                   MAX(created_at) as latest,
                   COUNT(*) as total
            FROM detection_records
        """)
        result = cursor.fetchone()
        print(f"   总记录数: {result['total']}")
        print(f"   最早记录: {result['earliest']}")
        print(f"   最新记录: {result['latest']}")

        print("\n📸 查看最近的5条记录:")
        cursor.execute("""
            SELECT id, image_name, created_at
            FROM detection_records
            ORDER BY created_at DESC
            LIMIT 5
        """)
        recent = cursor.fetchall()
        for rec in recent:
            print(f"      • {rec['created_at']} - {rec['image_name']} ({rec['id'][:12]}...)")

    conn.close()


if __name__ == "__main__":
    find_today_records()