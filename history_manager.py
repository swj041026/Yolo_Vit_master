"""
历史结果保存与管理模块
支持检测结果的自动保存、查询筛选、导出等功能。
数据存储基于 SQLite，支持按时间、检测类型等条件查询。
"""

import base64
import csv
import io
import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta
from pathlib import Path

DB_DIR = Path(__file__).parent / "data"
DB_PATH = DB_DIR / "detection_history.db"


def get_db_path():
    DB_DIR.mkdir(parents=True, exist_ok=True)
    return str(DB_PATH)


def _get_connection():
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _init_db():
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS detection_records (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL DEFAULT 'default',
            image_name TEXT,
            image_width INTEGER,
            image_height INTEGER,
            image_size_mb REAL,
            original_image_path TEXT,
            annotated_image_path TEXT,
            segmentation_image_path TEXT,
            conf_threshold REAL,
            iou_threshold REAL,
            inference_time_ms REAL,
            model_path TEXT,
            device TEXT,
            num_detections INTEGER DEFAULT 0,
            top_detection_class TEXT,
            top_detection_confidence REAL,
            top_detection_risk_level TEXT,
            detections_json TEXT,
            risk_assessment_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS detection_details (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id TEXT NOT NULL,
            class_id INTEGER,
            class_name TEXT,
            class_name_zh TEXT,
            confidence REAL,
            confidence_pct REAL,
            bbox_x1 INTEGER,
            bbox_y1 INTEGER,
            bbox_x2 INTEGER,
            bbox_y2 INTEGER,
            bbox_width INTEGER,
            bbox_height INTEGER,
            bbox_area INTEGER,
            risk_level TEXT,
            FOREIGN KEY (record_id) REFERENCES detection_records(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_records_user_id ON detection_records(user_id);
        CREATE INDEX IF NOT EXISTS idx_records_created_at ON detection_records(created_at);
        CREATE INDEX IF NOT EXISTS idx_records_detection_class ON detection_records(top_detection_class);
        CREATE INDEX IF NOT EXISTS idx_records_risk_level ON detection_records(top_detection_risk_level);
        CREATE INDEX IF NOT EXISTS idx_records_class_risk ON detection_records(top_detection_class, top_detection_risk_level);
        CREATE INDEX IF NOT EXISTS idx_details_record_id ON detection_details(record_id);
        CREATE INDEX IF NOT EXISTS idx_details_class_name ON detection_details(class_name);
    """)
    conn.commit()
    conn.close()


_init_db()


def image_to_base64(image_path, max_size=(1200, 900)):
    if not image_path or not os.path.exists(image_path):
        return None

    try:
        from PIL import Image

        img = Image.open(image_path)

        img.thumbnail(max_size, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        img_format = image_path.lower().split('.')[-1]
        if img_format in ('jpg', 'jpeg'):
            img.save(buffer, format='JPEG', quality=95)
            mime_type = 'image/jpeg'
        elif img_format == 'png':
            img.save(buffer, format='PNG')
            mime_type = 'image/png'
        else:
            img.save(buffer, format='JPEG', quality=95)
            mime_type = 'image/jpeg'

        base64_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return f'data:{mime_type};base64,{base64_str}'
    except Exception as e:
        print(f"[警告] 图片转base64失败: {image_path}, 错误: {e}")
        return None


def save_detection_result(user_id, image_info, result_data, conf_threshold, iou_threshold,
                          risk_assessment=None, original_image_path=None,
                          annotated_image_path=None, segmentation_image_path=None):
    record_id = str(uuid.uuid4())
    detections = result_data.get("detections", [])

    top_detection = detections[0] if detections else None

    from disease_info import get_disease_info

    conn = _get_connection()
    cursor = conn.cursor()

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
        record_id, user_id,
        image_info.get("image_name", "unknown"),
        image_info.get("width", 0), image_info.get("height", 0),
        image_info.get("size_mb", 0),
        original_image_path, annotated_image_path, segmentation_image_path,
        conf_threshold, iou_threshold,
        result_data.get("inference_time_ms", 0),
        result_data.get("model_path", ""), result_data.get("device", ""),
        len(detections),
        top_detection["class_name"] if top_detection else None,
        top_detection["confidence"] if top_detection else None,
        get_disease_info(top_detection["class_name"]).get("risk_level", "未知") if top_detection else None,
        json.dumps(detections, ensure_ascii=False),
        json.dumps(risk_assessment, ensure_ascii=False) if risk_assessment else None,
        now, now
    ))

    from disease_info import CLASS_NAME_ZH_MAP

    for det in detections:
        class_name = det["class_name"]
        disease_info = get_disease_info(class_name)
        bbox = det.get("bbox", [0, 0, 0, 0])
        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
        bw, bh = x2 - x1, y2 - y1

        cursor.execute("""
            INSERT INTO detection_details (
                record_id, class_id, class_name, class_name_zh,
                confidence, confidence_pct,
                bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                bbox_width, bbox_height, bbox_area, risk_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record_id, det.get("class_id", 0), class_name,
            CLASS_NAME_ZH_MAP.get(class_name, class_name),
            det.get("confidence", 0), det.get("confidence_pct", 0),
            x1, y1, x2, y2, bw, bh, bw * bh,
            disease_info.get("risk_level", "未知")
        ))

    conn.commit()
    conn.close()
    return record_id


def query_history(user_id=None, detection_class=None, risk_level=None,
                  sort_by="created_at", sort_order="DESC",
                  page=1, page_size=20):
    conn = _get_connection()
    cursor = conn.cursor()

    conditions = []
    params = []

    if user_id:
        conditions.append("r.user_id = ?")
        params.append(user_id)

    if detection_class:
        conditions.append("r.top_detection_class = ?")
        params.append(detection_class)

    if risk_level:
        risk_levels = [rl.strip() for rl in risk_level.split(",") if rl.strip()]
        if risk_levels:
            placeholders = ",".join("?" for _ in risk_levels)
            conditions.append(f"r.top_detection_risk_level IN ({placeholders})")
            params.extend(risk_levels)

    where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""

    allowed_sort_columns = ["created_at", "num_detections", "inference_time_ms", "top_detection_confidence"]
    if sort_by not in allowed_sort_columns:
        sort_by = "created_at"
    sort_order = "DESC" if sort_order.upper() == "DESC" else "ASC"

    count_query = f"SELECT COUNT(*) as total FROM detection_records r {where_clause}"
    cursor.execute(count_query, params)
    total_count = cursor.fetchone()["total"]

    offset = (page - 1) * page_size
    query = f"""
        SELECT r.* FROM detection_records r
        {where_clause}
        ORDER BY r.{sort_by} {sort_order}
        LIMIT ? OFFSET ?
    """
    cursor.execute(query, params + [page_size, offset])
    records = [dict(row) for row in cursor.fetchall()]

    if records:
        record_ids = [r["id"] for r in records]
        placeholders = ",".join("?" for _ in record_ids)
        cursor.execute(
            f"SELECT * FROM detection_details WHERE record_id IN ({placeholders}) ORDER BY record_id, confidence DESC",
            record_ids
        )
        details_by_record = {}
        for row in cursor.fetchall():
            row_dict = dict(row)
            rid = row_dict["record_id"]
            if rid not in details_by_record:
                details_by_record[rid] = []
            details_by_record[rid].append(row_dict)

        for record in records:
            record["details"] = details_by_record.get(record["id"], [])

    conn.close()

    return {
        "records": records,
        "total": total_count,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total_count + page_size - 1) // page_size)
    }


def get_record_detail(record_id):
    conn = _get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM detection_records WHERE id = ?", (record_id,))
    record = cursor.fetchone()
    if record is None:
        conn.close()
        return None

    record = dict(record)

    cursor.execute(
        "SELECT * FROM detection_details WHERE record_id = ? ORDER BY confidence DESC",
        (record_id,)
    )
    record["details"] = [dict(row) for row in cursor.fetchall()]

    if record.get("detections_json"):
        try:
            record["detections"] = json.loads(record["detections_json"])
        except json.JSONDecodeError:
            record["detections"] = []

    if record.get("risk_assessment_json"):
        try:
            record["risk_assessment"] = json.loads(record["risk_assessment_json"])
        except json.JSONDecodeError:
            record["risk_assessment"] = None

    conn.close()
    return record


def delete_record(record_id):
    if not record_id:
        print("[History Manager] delete_record called with empty ID")
        return False

    print(f"[History Manager] Deleting record: {record_id}")
    conn = None
    try:
        conn = _get_connection()
        cursor = conn.cursor()

        # 先检查记录是否存在
        cursor.execute("SELECT id FROM detection_records WHERE id = ?", (record_id,))
        exists = cursor.fetchone()
        if not exists:
            print(f"[History Manager] Record not found: {record_id}")
            conn.close()
            return False

        # 执行删除（会级联删除 detection_details）
        cursor.execute("DELETE FROM detection_records WHERE id = ?", (record_id,))
        deleted = cursor.rowcount > 0

        conn.commit()
        print(f"[History Manager] Delete completed, rows affected: {cursor.rowcount}")
        conn.close()
        return deleted
    except Exception as e:
        print(f"[History Manager] Error deleting record {record_id}: {e}")
        import traceback
        traceback.print_exc()
        if conn:
            try:
                conn.rollback()
                conn.close()
            except:
                pass
        return False


def delete_records_batch(record_ids):
    if not record_ids:
        print("[History Manager] delete_records_batch called with empty list")
        return 0

    print(f"[History Manager] Batch deleting {len(record_ids)} records")
    conn = None
    try:
        conn = _get_connection()
        cursor = conn.cursor()
        placeholders = ",".join("?" for _ in record_ids)
        cursor.execute(f"DELETE FROM detection_records WHERE id IN ({placeholders})", record_ids)
        deleted = cursor.rowcount
        conn.commit()
        print(f"[History Manager] Batch delete completed, {deleted} records removed")
        conn.close()
        return deleted
    except Exception as e:
        print(f"[History Manager] Error in batch delete: {e}")
        import traceback
        traceback.print_exc()
        if conn:
            try:
                conn.rollback()
                conn.close()
            except:
                pass
        return 0


def get_statistics(user_id=None):
    conn = _get_connection()
    cursor = conn.cursor()

    stats = {}

    conditions = ""
    params = []
    if user_id:
        conditions = "WHERE user_id = ?"
        params = [user_id]

    cursor.execute(f"SELECT COUNT(*) as total FROM detection_records {conditions}", params)
    stats["total_records"] = cursor.fetchone()["total"]

    cursor.execute(f"""
        SELECT top_detection_class, COUNT(*) as cnt
        FROM detection_records {conditions}
        GROUP BY top_detection_class
        ORDER BY cnt DESC
        LIMIT 10
    """, params)
    stats["class_distribution"] = [dict(row) for row in cursor.fetchall()]

    cursor.execute(f"""
        SELECT top_detection_risk_level, COUNT(*) as cnt
        FROM detection_records {conditions}
        GROUP BY top_detection_risk_level
        ORDER BY cnt DESC
    """, params)
    stats["risk_distribution"] = [dict(row) for row in cursor.fetchall()]

    cursor.execute(f"""
        SELECT AVG(num_detections) as avg_detections,
               AVG(inference_time_ms) as avg_inference_ms
        FROM detection_records {conditions}
    """, params)
    row = cursor.fetchone()
    stats["avg_detections"] = round(row["avg_detections"] or 0, 2)
    stats["avg_inference_ms"] = round(row["avg_inference_ms"] or 0, 1)

    today = datetime.now().strftime("%Y-%m-%d")
    where_or_and = "AND" if conditions else "WHERE"
    cursor.execute(f"""
        SELECT COUNT(*) as today_count
        FROM detection_records {conditions}
        {where_or_and} created_at >= ?
    """, params + [today])
    stats["today_count"] = cursor.fetchone()["today_count"]

    conn.close()
    return stats


def export_to_csv(user_id=None, detection_class=None, risk_level=None):
    result = query_history(
        user_id=user_id, detection_class=detection_class, risk_level=risk_level,
        page=1, page_size=10000
    )
    records = result["records"]

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "记录ID", "用户ID", "图片名称", "图片尺寸", "图片大小(MB)",
        "置信度阈值", "IoU阈值", "推理耗时(ms)",
        "检测数量", "首要检测类型", "首要检测置信度", "风险等级",
        "创建时间"
    ])

    for rec in records:
        writer.writerow([
            rec.get("id", ""), rec.get("user_id", ""),
            rec.get("image_name", ""),
            f"{rec.get('image_width', 0)}x{rec.get('image_height', 0)}",
            rec.get("image_size_mb", ""),
            rec.get("conf_threshold", ""), rec.get("iou_threshold", ""),
            rec.get("inference_time_ms", ""),
            rec.get("num_detections", ""),
            rec.get("top_detection_class", ""),
            rec.get("top_detection_confidence", ""),
            rec.get("top_detection_risk_level", ""),
            rec.get("created_at", "")
        ])

    return output.getvalue()


def export_detailed_csv(record_id):
    record = get_record_detail(record_id)
    if not record:
        return None

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "类别ID", "英文名称", "中文名称", "置信度", "置信度百分比",
        "边界框X1", "边界框Y1", "边界框X2", "边界框Y2",
        "宽度", "高度", "面积", "风险等级"
    ])

    for detail in record.get("details", []):
        writer.writerow([
            detail.get("class_id", ""), detail.get("class_name", ""),
            detail.get("class_name_zh", ""), detail.get("confidence", ""),
            detail.get("confidence_pct", ""),
            detail.get("bbox_x1", ""), detail.get("bbox_y1", ""),
            detail.get("bbox_x2", ""), detail.get("bbox_y2", ""),
            detail.get("bbox_width", ""), detail.get("bbox_height", ""),
            detail.get("bbox_area", ""), detail.get("risk_level", "")
        ])

    return output.getvalue()


def get_available_classes():
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT top_detection_class FROM detection_records WHERE top_detection_class IS NOT NULL ORDER BY top_detection_class")
    classes = [row["top_detection_class"] for row in cursor.fetchall()]
    conn.close()
    return classes


def get_available_risk_levels():
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT top_detection_risk_level FROM detection_records WHERE top_detection_risk_level IS NOT NULL ORDER BY top_detection_risk_level")
    levels = [row["top_detection_risk_level"] for row in cursor.fetchall()]
    conn.close()
    return levels


def get_filter_options():
    conn = _get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT DISTINCT top_detection_class FROM detection_records "
        "WHERE top_detection_class IS NOT NULL ORDER BY top_detection_class"
    )
    classes = [row["top_detection_class"] for row in cursor.fetchall()]

    cursor.execute(
        "SELECT DISTINCT top_detection_risk_level FROM detection_records "
        "WHERE top_detection_risk_level IS NOT NULL ORDER BY top_detection_risk_level"
    )
    risk_levels = [row["top_detection_risk_level"] for row in cursor.fetchall()]

    conn.close()
    return {"classes": classes, "risk_levels": risk_levels}


def get_records_by_ids(record_ids):
    if not record_ids:
        return []

    conn = _get_connection()
    cursor = conn.cursor()

    placeholders = ",".join("?" for _ in record_ids)
    cursor.execute(
        f"SELECT * FROM detection_records WHERE id IN ({placeholders}) ORDER BY created_at DESC",
        record_ids
    )
    records = [dict(row) for row in cursor.fetchall()]

    if records:
        record_id_list = [r["id"] for r in records]
        placeholders = ",".join("?" for _ in record_id_list)
        cursor.execute(
            f"SELECT * FROM detection_details WHERE record_id IN ({placeholders}) ORDER BY record_id, confidence DESC",
            record_id_list
        )
        details_by_record = {}
        for row in cursor.fetchall():
            row_dict = dict(row)
            rid = row_dict["record_id"]
            if rid not in details_by_record:
                details_by_record[rid] = []
            details_by_record[rid].append(row_dict)

        for record in records:
            record["details"] = details_by_record.get(record["id"], [])

    conn.close()
    return records


def export_selected_to_csv(record_ids):
    records = get_records_by_ids(record_ids)
    if not records:
        return None

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "记录ID", "用户ID", "图片名称", "图片尺寸", "图片大小(MB)",
        "置信度阈值", "IoU阈值", "推理耗时(ms)",
        "检测数量", "首要检测类型", "首要检测置信度", "风险等级",
        "原始图片路径", "标注图片路径", "分割图片路径",
        "创建时间"
    ])

    for rec in records:
        writer.writerow([
            rec.get("id", ""), rec.get("user_id", ""),
            rec.get("image_name", ""),
            f"{rec.get('image_width', 0)}x{rec.get('image_height', 0)}",
            rec.get("image_size_mb", ""),
            rec.get("conf_threshold", ""), rec.get("iou_threshold", ""),
            rec.get("inference_time_ms", ""),
            rec.get("num_detections", ""),
            rec.get("top_detection_class", ""),
            rec.get("top_detection_confidence", ""),
            rec.get("top_detection_risk_level", ""),
            rec.get("original_image_path", "") or "",
            rec.get("annotated_image_path", "") or "",
            rec.get("segmentation_image_path", "") or "",
            rec.get("created_at", "")
        ])

    return output.getvalue()


def export_selected_to_csv_with_images(record_ids):
    import zipfile
    import shutil

    records = get_records_by_ids(record_ids)
    if not records:
        return None

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    temp_dir = Path(__file__).parent / "data" / "temp_export" / timestamp
    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        csv_content = export_selected_to_csv(record_ids)
        csv_path = temp_dir / f"detection_records_{timestamp}.csv"
        with open(csv_path, 'w', encoding='utf-8-sig') as f:
            f.write(csv_content)

        images_dir = temp_dir / "images"
        images_dir.mkdir(exist_ok=True)

        image_count = 0
        for rec in records:
            for img_type, img_key in [("original", "original_image_path"),
                                       ("annotated", "annotated_image_path"),
                                       ("segmentation", "segmentation_image_path")]:
                img_path = rec.get(img_key)
                if img_path and os.path.exists(img_path):
                    try:
                        record_id_short = rec.get("id", "")[:8]
                        img_filename = f"{record_id_short}_{img_type}_{os.path.basename(img_path)}"
                        dest_path = images_dir / img_filename
                        shutil.copy2(img_path, dest_path)
                        image_count += 1
                    except Exception as e:
                        print(f"[警告] 复制图片失败: {img_path}, 错误: {e}")

        zip_filename = f"detection_export_with_images_{timestamp}.zip"
        zip_path = Path(__file__).parent / "data" / zip_filename

        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(csv_path, os.path.basename(csv_path))

            if images_dir.exists() and any(images_dir.iterdir()):
                for img_file in images_dir.iterdir():
                    if img_file.is_file():
                        arcname = f"images/{img_file.name}"
                        zipf.write(img_file, arcname)

        readme_content = f"""皮肤病变检测记录导出包
========================

导出时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
包含记录数: {len(records)}
附带图片数: {image_count}

文件说明:
- detection_records_*.csv: 检测记录数据（可用Excel打开）
- index.html: 图片浏览器索引页（推荐使用此文件查看）
- images/: 图片文件夹
  - *_original_*.jpg: 原始上传图片
  - *_annotated_*.jpg: AI检测结果标注图
  - *_segmentation_*.jpg: 病灶区域分割图

使用方法:
1. 双击打开 index.html 文件可在浏览器中查看所有图片
2. 或使用 Excel 打开 CSV 文件查看数据
3. images 文件夹中包含所有原始图片文件

注意事项:
⚠️ 本数据仅供辅助参考，不构成医疗诊断建议
⚠️ 请妥善保管包含患者隐私信息的图片数据
⚠️ 建议定期清理临时导出文件
⚠️ 图片和CSV数据通过记录ID关联

技术支持: YOLO-ViT 皮肤病变智能检测系统
"""

        readme_path = temp_dir / "README.txt"
        with open(readme_path, 'w', encoding='utf-8') as f:
            f.write(readme_content)

        from disease_info import CLASS_NAME_ZH_MAP

        html_index_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>皮肤病变检测记录 - 图片浏览器</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Microsoft YaHei', sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        }}
        .header {{
            text-align: center;
            background: linear-gradient(135deg, #1a237e 0%, #283593 50%, #3949ab 100%);
            color: white;
            padding: 30px;
            border-radius: 12px;
            margin-bottom: 25px;
        }}
        .header h1 {{
            margin: 0;
            font-size: 2em;
        }}
        .stats {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 25px;
        }}
        .stat-card {{
            background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }}
        .stat-number {{
            font-size: 2.5em;
            font-weight: 700;
            color: #1565C0;
        }}
        .stat-label {{
            color: #555;
            font-size: 0.9em;
            margin-top: 5px;
        }}
        .record-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(400px, 1fr));
            gap: 20px;
        }}
        .record-card {{
            background: white;
            border: 2px solid #e0e0e0;
            border-radius: 12px;
            overflow: hidden;
            transition: all 0.3s ease;
            box-shadow: 0 3px 10px rgba(0,0,0,0.08);
        }}
        .record-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 8px 25px rgba(0,0,0,0.15);
            border-color: #3949ab;
        }}
        .record-header {{
            background: linear-gradient(135deg, #f5f5f5 0%, #eeeeee 100%);
            padding: 15px;
            border-bottom: 2px solid #3949ab;
        }}
        .record-title {{
            font-weight: 700;
            color: #1a237e;
            font-size: 1.1em;
            margin-bottom: 8px;
        }}
        .record-meta {{
            font-size: 0.85em;
            color: #666;
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
        }}
        .image-container {{
            padding: 15px;
            background: #fafafa;
        }}
        .image-row {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
            gap: 10px;
            margin-top: 10px;
        }}
        .thumb {{
            width: 100%;
            height: 150px;
            object-fit: cover;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.3s ease;
            border: 2px solid #ddd;
        }}
        .thumb:hover {{
            transform: scale(1.05);
            border-color: #3949ab;
            box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        }}
        .lightbox {{
            display: none;
            position: fixed;
            z-index: 9999;
            left: 0;
            top: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0, 0, 0, 0.92);
            backdrop-filter: blur(8px);
        }}
        .lightbox img {{
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            max-width: 90%;
            max-height: 90vh;
            border-radius: 10px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.5);
        }}
        .lightbox-close {{
            position: absolute;
            top: 30px;
            right: 40px;
            color: white;
            font-size: 40px;
            cursor: pointer;
            z-index: 10000;
        }}
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>🔬 皮肤病变检测记录浏览器</h1>
        <p style="margin:10px 0 0;font-size:1.1em;">共 {len(records)} 条记录 | {image_count} 张图片 | 导出于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>

    <div class="stats">
        <div class="stat-card">
            <div class="stat-number">{len(records)}</div>
            <div class="stat-label">📋 检测记录数</div>
        </div>
        <div class="stat-card">
            <div class="stat-number">{image_count}</div>
            <div class="stat-label">📸 附带图片数</div>
        </div>
        <div class="stat-card">
            <div class="stat-number">{sum(r.get('num_detections', 0) for r in records)}</div>
            <div class="stat-label">🎯 总检测病灶数</div>
        </div>
    </div>

    <div class="record-grid">
"""

        for idx, rec in enumerate(records, 1):
            class_zh = CLASS_NAME_ZH_MAP.get(rec.get("top_detection_class", ""), rec.get("top_detection_class", "未知"))
            risk_label = rec.get("top_detection_risk_level", "未知") or "未知"

            record_id_short = rec.get("id", "")[:8]

            html_index_content += f"""
        <div class="record-card">
            <div class="record-header">
                <div class="record-title">{idx}. {class_zh}</div>
                <div class="record-meta">
                    <span>⚠️ {risk_label}</span>
                    <span>📅 {rec.get('created_at', '')[:16]}</span>
                    <span>🔢 {rec.get('num_detections', 0)}个病灶</span>
                </div>
            </div>
            <div class="image-container">
                <div class="image-row">
"""

            for img_type, label, icon in [("original", "原始图", "📷"),
                                          ("annotated", "标注图", "🎯"),
                                          ("segmentation", "分割图", "🔬")]:
                img_path = rec.get(f"{img_type}_image_path")
                if img_path and os.path.exists(img_path):
                    try:
                        record_id_short_for_file = rec.get("id", "")[:8]
                        img_filename = f"{record_id_short_for_file}_{img_type}_{os.path.basename(img_path)}"
                        dest_filename = f"images/{img_filename}"
                        html_index_content += f"""                    <div>
                        <img src="{dest_filename}" alt="{label}" class="thumb"
                             onclick="showLightbox(this.src)" title="{icon} {label}（点击放大）">
                        <div style="text-align:center;margin-top:5px;font-size:0.85em;color:#555;">{icon} {label}</div>
                    </div>
"""
                    except:
                        pass

            html_index_content += """
                </div>
            </div>
        </div>
"""

        html_index_content += f"""
    </div>

    <div style="text-align:center;margin-top:30px;padding:20px;background:#f5f5f5;border-radius:10px;color:#666;">
        <p>💡 提示：点击任意图片可放大查看 | 数据详情请打开 detection_records_*.csv 文件</p>
        <p style="margin-top:8px;font-size:0.9em;">YOLO-ViT 皮肤病变智能检测系统 | ⚠️ 本数据仅供辅助参考</p>
    </div>
</div>

<div id="lightbox" class="lightbox" onclick="this.style.display='none'">
    <span class="lightbox-close" onclick="event.stopPropagation();document.getElementById('lightbox').style.display='none'">&times;</span>
    <img id="lightbox-img" alt="放大查看">
</div>

<script>
function showLightbox(src) {{
    document.getElementById('lightbox-img').src = src;
    document.getElementById('lightbox').style.display = 'block';
}}
</script>
</body>
</html>
"""

        index_html_path = temp_dir / "index.html"
        with open(index_html_path, 'w', encoding='utf-8') as f:
            f.write(html_index_content)
        zipf = zipfile.ZipFile(zip_path, 'a', zipfile.ZIP_DEFLATED)
        zipf.write(readme_path, "README.txt")
        zipf.write(index_html_path, "index.html")
        zipf.close()

        return str(zip_path)

    except Exception as e:
        print(f"[错误] CSV+图片打包失败: {e}")
        raise
    finally:
        try:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
        except:
            pass


def export_selected_to_html(record_ids, title="皮肤病变检测记录报告"):
    from disease_info import CLASS_NAME_ZH_MAP

    records = get_records_by_ids(record_ids)
    if not records:
        return None

    risk_color_map = {
        "正常皮肤": "#4CAF50",
        "无风险": "#4CAF50",
        "低风险": "#8BC34A",
        "极低风险": "#8BC34A",
        "中高风险": "#FF9800",
        "高风险": "#F44336",
        "极高风险": "#D32F2F",
        "未知": "#9E9E9E",
    }

    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Microsoft YaHei', sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 2px 12px rgba(0,0,0,0.1);
        }}
        .header {{
            text-align: center;
            background: linear-gradient(135deg, #1a237e 0%, #283593 50%, #3949ab 100%);
            color: white;
            padding: 25px;
            border-radius: 10px;
            margin-bottom: 25px;
        }}
        .header h1 {{
            margin: 0;
            font-size: 1.8em;
            font-weight: 700;
        }}
        .header p {{
            margin: 8px 0 0;
            opacity: 0.9;
            font-size: 1em;
        }}
        .summary {{
            display: flex;
            gap: 15px;
            margin-bottom: 25px;
            flex-wrap: wrap;
        }}
        .summary-card {{
            flex: 1;
            min-width: 150px;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }}
        .summary-card.total {{ background: #e3f2fd; color: #1565C0; }}
        .summary-card.today {{ background: #e8f5e9; color: #2E7D32; }}
        .summary-card.avg {{ background: #fff3e0; color: #E65100; }}
        .summary-card.risk {{ background: #f3e5f5; color: #6A1B9A; }}
        .summary-number {{
            font-size: 2em;
            font-weight: 700;
            margin: 5px 0;
        }}
        .summary-label {{
            font-size: 0.85em;
            opacity: 0.8;
        }}
        .record {{
            background: white;
            border-radius: 10px;
            padding: 18px;
            margin: 12px 0;
            box-shadow: 0 2px 6px rgba(0,0,0,0.07);
            border-left: 5px solid #3949ab;
        }}
        .record-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
            flex-wrap: wrap;
            gap: 10px;
        }}
        .record-title {{
            font-size: 1.15em;
            font-weight: 700;
            color: #1a237e;
        }}
        .record-date {{
            color: #888;
            font-size: 0.88em;
        }}
        .record-info {{
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
            margin: 10px 0;
            font-size: 0.88em;
            color: #555;
        }}
        .info-item {{
            background: #f8f9fa;
            padding: 6px 12px;
            border-radius: 6px;
        }}
        .image-gallery {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
            gap: 20px;
            margin-top: 18px;
            padding: 18px;
            background: linear-gradient(135deg, #fafafa 0%, #f5f5f5 100%);
            border-radius: 10px;
            border: 1px solid #e8e8e8;
        }}
        .image-item {{
            text-align: center;
            background: white;
            padding: 12px;
            border-radius: 10px;
            box-shadow: 0 3px 10px rgba(0,0,0,0.08);
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }}
        .image-item:hover {{
            transform: translateY(-5px);
            box-shadow: 0 8px 20px rgba(0,0,0,0.15);
        }}
        .image-item img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.12);
            border: 2px solid #e0e0e0;
            transition: all 0.3s ease;
            cursor: pointer;
        }}
        .image-item img:hover {{
            transform: scale(1.02);
            box-shadow: 0 4px 16px rgba(0,0,0,0.2);
            border-color: #3949ab;
        }}
        .image-label {{
            margin-top: 10px;
            font-size: 0.9em;
            font-weight: 600;
            color: #1a237e;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
        }}
        .image-info {{
            margin-top: 6px;
            font-size: 0.78em;
            color: #888;
            font-style: italic;
        }}

        /* Lightbox 样式 */
        .lightbox {{
            display: none;
            position: fixed;
            z-index: 9999;
            left: 0;
            top: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0, 0, 0, 0.92);
            backdrop-filter: blur(8px);
        }}
        .lightbox-content {{
            margin: auto;
            display: block;
            max-width: 90%;
            max-height: 85vh;
            object-fit: contain;
            border-radius: 8px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.5);
            animation: zoomIn 0.3s ease;
        }}
        @keyframes zoomIn {{
            from {{ transform: scale(0.8); opacity: 0; }}
            to {{ transform: scale(1); opacity: 1; }}
        }}
        .lightbox-close {{
            position: absolute;
            top: 30px;
            right: 40px;
            color: white;
            font-size: 36px;
            font-weight: bold;
            cursor: pointer;
            z-index: 10000;
            transition: all 0.2s ease;
            background: rgba(255,255,255,0.1);
            width: 50px;
            height: 50px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            line-height: 1;
        }}
        .lightbox-close:hover {{
            background: rgba(255,255,255,0.25);
            transform: rotate(90deg);
        }}
        .lightbox-caption {{
            position: absolute;
            bottom: 30px;
            left: 50%;
            transform: translateX(-50%);
            color: white;
            text-align: center;
            padding: 12px 24px;
            background: rgba(0,0,0,0.7);
            border-radius: 8px;
            font-size: 0.95em;
            backdrop-filter: blur(4px);
        }}

        /* 图片对比容器 */
        .image-comparison {{
            grid-column: 1 / -1;
            margin-top: 15px;
            padding: 20px;
            background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
            border-radius: 10px;
            border: 2px solid #1976D2;
        }}
        .comparison-title {{
            font-weight: 700;
            color: #1565C0;
            margin-bottom: 15px;
            font-size: 1.05em;
            text-align: center;
        }}
        .comparison-images {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
        }}
        @media (max-width: 1024px) {{
            .comparison-images {{
                grid-template-columns: 1fr;
            }}
        }}
        .details-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 12px;
            font-size: 0.88em;
        }}
        .details-table th {{
            background: #f5f5f5;
            padding: 8px 10px;
            text-align: left;
            font-weight: 600;
            color: #333;
            border-bottom: 2px solid #ddd;
        }}
        .details-table td {{
            padding: 7px 10px;
            border-bottom: 1px solid #eee;
        }}
        .details-table tr:hover {{
            background: #fafafa;
        }}
        .confidence-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 12px;
            font-weight: 600;
            font-size: 0.82em;
        }}
        .risk-badge {{
            display: inline-block;
            padding: 4px 14px;
            border-radius: 16px;
            font-weight: 600;
            color: white;
            font-size: 0.85em;
        }}
        .footer {{
            text-align: center;
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #e0e0e0;
            color: #888;
            font-size: 0.85em;
        }}
        @media print {{
            body {{ background: white; }}
            .container {{ box-shadow: none; }}
        }}
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>🔬 {title}</h1>
        <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 共 {len(records)} 条记录</p>
    </div>

    <div class="summary">
        <div class="summary-card total">
            <div class="summary-number">{len(records)}</div>
            <div class="summary-label">总记录数</div>
        </div>
        <div class="summary-card today">
            <div class="summary-number">{sum(1 for r in records if r.get('created_at', '').startswith(datetime.now().strftime('%Y-%m-%d')))}</div>
            <div class="summary-label">今日检测</div>
        </div>
        <div class="summary-card avg">
            <div class="summary-number">{round(sum(r.get('num_detections', 0) for r in records) / max(len(records), 1), 1)}</div>
            <div class="summary-label">平均检测数</div>
        </div>
        <div class="summary-card risk">
            <div class="summary-number">{round(sum(r.get('inference_time_ms', 0) for r in records) / max(len(records), 1), 0)}ms</div>
            <div class="summary-label">平均耗时</div>
        </div>
    </div>
"""

    for idx, rec in enumerate(records, 1):
        risk_label = rec.get("top_detection_risk_level", "未知") or "未知"
        base_risk = risk_label.split(" - ")[0] if " - " in risk_label else risk_label
        risk_color = risk_color_map.get(base_risk, "#9E9E9E")

        class_zh = CLASS_NAME_ZH_MAP.get(rec.get("top_detection_class", ""), rec.get("top_detection_class", "无"))

        details_rows = ""
        for detail in rec.get("details", [])[:10]:
            d_conf = detail.get("confidence_pct", 0)
            conf_color = "#4CAF50" if d_conf >= 70 else "#FF9800" if d_conf >= 40 else "#F44336"

            details_rows += f"""
            <tr>
                <td>{detail.get('class_name_zh', detail.get('class_name', ''))}</td>
                <td>{detail.get('class_name', '')}</td>
                <td><span class="confidence-badge" style="background:{conf_color};color:white;">{d_conf:.1f}%</span></td>
                <td style="text-align:center;">[{detail.get('bbox_x1', 0)},{detail.get('bbox_y1', 0)},{detail.get('bbox_x2', 0)},{detail.get('bbox_y2', 0)}]</td>
                <td>{detail.get('risk_level', '')}</td>
            </tr>
            """

        html_content += f"""
    <div class="record" style="border-left-color: {risk_color};">
        <div class="record-header">
            <div>
                <span class="record-title">{idx}. {class_zh}</span>
                <span class="risk-badge" style="background:{risk_color};margin-left:10px;">{risk_label}</span>
            </div>
            <span class="record-date">📅 {rec.get('created_at', '')[:19] if rec.get('created_at') else '-'}</span>
        </div>
        <div class="record-info">
            <span class="info-item">📏 {rec.get('image_width', 0)}×{rec.get('image_height', 0)}</span>
            <span class="info-item">📦 {(rec.get('image_size_mb') or 0):.2f}MB</span>
            <span class="info-item">⚡ {(rec.get('inference_time_ms') or 0):.0f}ms</span>
            <span class="info-item">🎯 置信度: {(rec.get('top_detection_confidence') or 0):.2%}</span>
            <span class="info-item">🔢 检测数: {rec.get('num_detections', 0)}</span>
        </div>
"""

        original_img_base64 = image_to_base64(rec.get("original_image_path"))
        annotated_img_base64 = image_to_base64(rec.get("annotated_image_path"))
        segmentation_img_base64 = image_to_base64(rec.get("segmentation_image_path"))

        if original_img_base64 or annotated_img_base64 or segmentation_img_base64:
            html_content += """        <div class="image-gallery">
"""
            if original_img_base64:
                html_content += f"""            <div class="image-item">
                <img src="{original_img_base64}" alt="原始图片" loading="lazy"
                     onclick="openLightbox(this, '原始图片 - {rec.get('image_name', '未知图片')}')">
                <div class="image-label">📷 原始图片</div>
                <div class="image-info">上传的原始皮肤病变图像</div>
            </div>
"""
            if annotated_img_base64:
                html_content += f"""            <div class="image-item">
                <img src="{annotated_img_base64}" alt="检测结果标注图" loading="lazy"
                     onclick="openLightbox(this, 'AI检测结果标注图 - 检测到{rec.get('num_detections', 0)}个病灶区域')">
                <div class="image-label">🎯 AI检测结果标注图</div>
                <div class="image-info">包含边界框、置信度标签和颜色标记</div>
            </div>
"""
            if segmentation_img_base64:
                html_content += f"""            <div class="image-item">
                <img src="{segmentation_img_base64}" alt="病灶分割图" loading="lazy"
                     onclick="openLightbox(this, '病灶区域分割可视化图')">
                <div class="image-label">🔬 病灶区域分割图</div>
                <div class="image-info">高亮显示检测到的病变区域</div>
            </div>
"""

            if len([x for x in [original_img_base64, annotated_img_base64, segmentation_img_base64] if x]) >= 2:
                html_content += """        </div>
        <div class="image-comparison">
            <div class="comparison-title">📊 图片对比分析视图</div>
            <div class="comparison-images">
"""
                if original_img_base64:
                    html_content += f"""                <div class="image-item" style="background:rgba(255,255,255,0.9);">
                    <img src="{original_img_base64}" alt="对比-原始图" loading="lazy"
                         onclick="openLightbox(this, '原始图片（对比视图）')"
                         style="max-height:400px;">
                    <div class="image-label">📷 原始输入</div>
                </div>
"""
                if annotated_img_base64:
                    html_content += f"""                <div class="image-item" style="background:rgba(255,255,255,0.9);">
                    <img src="{annotated_img_base64}" alt="对比-标注图" loading="lazy"
                         onclick="openLightbox(this, 'AI检测结果标注（对比视图）')"
                         style="max-height:400px;">
                    <div class="image-label">🎯 智能标注</div>
                </div>
"""
                if segmentation_img_base64:
                    html_content += f"""                <div class="image-item" style="background:rgba(255,255,255,0.9);">
                    <img src="{segmentation_img_base64}" alt="对比-分割图" loading="lazy"
                         onclick="openLightbox(this, '病灶分割可视化（对比视图）')"
                         style="max-height:400px;">
                    <div class="image-label">🔬 分割结果</div>
                </div>
"""
                html_content += """            </div>
        </div>
"""
            else:
                html_content += """        </div>
"""

        html_content += f"""        {f'<table class="details-table"><thead><tr><th>中文名</th><th>英文名</th><th>置信度</th><th>边界框</th><th>风险</th></tr></thead><tbody>{details_rows}</tbody></table>' if details_rows else ''}
    </div>
"""

    html_content += f"""
    <div class="footer">
        <p>YOLO-ViT 皮肤病变智能检测系统 | 报告自动生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p style="margin-top:5px;font-size:0.9em;">⚠️ 本报告仅供辅助参考，不构成医疗诊断建议</p>
    </div>

    <!-- Lightbox 图片放大查看器 -->
    <div id="lightbox" class="lightbox" onclick="closeLightbox(event)">
        <span class="lightbox-close" onclick="closeLightbox(event)">&times;</span>
        <img id="lightbox-img" class="lightbox-content" alt="放大查看">
        <div id="lightbox-caption" class="lightbox-caption"></div>
    </div>

    <script>
        function openLightbox(imgElement, caption) {{
            const lightbox = document.getElementById('lightbox');
            const lightboxImg = document.getElementById('lightbox-img');
            const lightboxCaption = document.getElementById('lightbox-caption');

            lightboxImg.src = imgElement.src;
            lightboxCaption.textContent = caption || '';
            lightbox.style.display = 'block';
            document.body.style.overflow = 'hidden';

            setTimeout(() => {{
                lightbox.style.opacity = '1';
            }}, 10);
        }}

        function closeLightbox(event) {{
            if (event && event.target !== event.currentTarget &&
                !event.target.classList.contains('lightbox-close')) {{
                return;
            }}

            const lightbox = document.getElementById('lightbox');
            lightbox.style.opacity = '0';

            setTimeout(() => {{
                lightbox.style.display = 'none';
                document.body.style.overflow = 'auto';
            }}, 300);
        }}

        document.addEventListener('keydown', function(event) {{
            if (event.key === 'Escape') {{
                closeLightbox(event);
            }}
        }});
    </script>
</div>
</body>
</html>
"""
    return html_content


def export_selected_to_excel(record_ids, title="皮肤病变检测记录"):
    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
        from openpyxl.utils import get_column_letter
        from openpyxl.drawing.image import Image as XLImage
    except ImportError:
        raise ImportError("需要安装openpyxl库: pip install openpyxl")

    records = get_records_by_ids(record_ids)
    if not records:
        return None

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "检测记录"

    header_font = Font(bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill(start_color="283593", end_color="283593", fill_type="solid")
    header_alignment = Alignment(horizontal="center", vertical="center")
    thin_border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )

    headers = [
        "序号", "记录ID", "图片名称", "图片尺寸", "图片大小(MB)",
        "首要检测类型", "首要检测中文", "置信度", "风险等级",
        "检测数量", "推理耗时(ms)", "置信度阈值", "IoU阈值", "创建时间"
    ]

    for col_idx, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border

    from disease_info import CLASS_NAME_ZH_MAP

    risk_fills = {
        "正常皮肤": PatternFill(start_color="C8E6C9", end_color="C8E6C9", fill_type="solid"),
        "无风险": PatternFill(start_color="C8E6C9", end_color="C8E6C9", fill_type="solid"),
        "低风险": PatternFill(start_color="DCEDC8", end_color="DCEDC8", fill_type="solid"),
        "极低风险": PatternFill(start_color="DCEDC8", end_color="DCEDC8", fill_type="solid"),
        "中高风险": PatternFill(start_color="FFE0B2", end_color="FFE0B2", fill_type="solid"),
        "高风险": PatternFill(start_color="FFCDD2", end_color="FFCDD2", fill_type="solid"),
        "极高风险": PatternFill(start_color="EF9A9A", end_color="EF9A9A", fill_type="solid"),
    }

    for row_idx, rec in enumerate(records, 2):
        risk_label = rec.get("top_detection_risk_level", "未知") or "未知"
        base_risk = risk_label.split(" - ")[0] if " - " in risk_label else risk_label
        risk_fill = risk_fills.get(base_risk, PatternFill())

        class_en = rec.get("top_detection_class", "")
        class_zh = CLASS_NAME_ZH_MAP.get(class_en, class_en)

        row_data = [
            row_idx - 1,
            rec.get("id", "")[:12] + "...",
            rec.get("image_name", ""),
            f"{rec.get('image_width', 0)}x{rec.get('image_height', 0)}",
            round(rec.get("image_size_mb", 0), 2),
            class_en,
            class_zh,
            rec.get("top_detection_confidence", 0),
            risk_label,
            rec.get("num_detections", 0),
            rec.get("inference_time_ms", 0),
            rec.get("conf_threshold", ""),
            rec.get("iou_threshold", ""),
            rec.get("created_at", "")
        ]

        for col_idx, value in enumerate(row_data, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.border = thin_border
            cell.alignment = Alignment(vertical="center")
            if col_idx == 9:
                cell.fill = risk_fill

    col_widths = [6, 14, 18, 14, 12, 18, 16, 12, 14, 10, 12, 12, 10, 20]
    for idx, width in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(idx)].width = width

    ws.freeze_panes = 'A2'

    has_images = any(rec.get("original_image_path") or rec.get("annotated_image_path") or rec.get("segmentation_image_path") for rec in records)

    if has_images:
        ws_images = wb.create_sheet(title="图片展示")
        img_headers = ["序号", "记录ID", "检测类型", "风险等级", "检测时间", "原始图片", "标注图片", "分割图片"]

        for col_idx, header in enumerate(img_headers, 1):
            cell = ws_images.cell(row=1, column=col_idx, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment
            cell.border = thin_border

        img_row = 2
        for idx, rec in enumerate(records, 1):
            original_path = rec.get("original_image_path")
            annotated_path = rec.get("annotated_image_path")
            segmentation_path = rec.get("segmentation_image_path")

            if not (original_path or annotated_path or segmentation_path):
                continue

            class_en = rec.get("top_detection_class", "")
            class_zh = CLASS_NAME_ZH_MAP.get(class_en, class_en)
            risk_label = rec.get("top_detection_risk_level", "未知") or "未知"

            ws_images.cell(row=img_row, column=1, value=idx).border = thin_border
            ws_images.cell(row=img_row, column=2, value=rec.get("id", "")[:12] + "...").border = thin_border
            ws_images.cell(row=img_row, column=3, value=class_zh).border = thin_border
            ws_images.cell(row=img_row, column=4, value=risk_label).border = thin_border
            ws_images.cell(row=img_row, column=5, value=rec.get("created_at", "")[:16] if rec.get("created_at") else "").border = thin_border

            ws_images.row_dimensions[img_row].height = 160

            try:
                img_width = 180
                img_height = 140

                if original_path and os.path.exists(original_path):
                    img = XLImage(original_path)
                    img.width = img_width
                    img.height = img_height
                    ws_images.add_image(img, f"F{img_row}")

                if annotated_path and os.path.exists(annotated_path):
                    img = XLImage(annotated_path)
                    img.width = img_width
                    img.height = img_height
                    ws_images.add_image(img, f"G{img_row}")

                if segmentation_path and os.path.exists(segmentation_path):
                    img = XLImage(segmentation_path)
                    img.width = img_width
                    img.height = img_height
                    ws_images.add_image(img, f"H{img_row}")
            except Exception as e:
                print(f"[警告] Excel嵌入图片失败 (记录 {rec.get('id', '')[:8]}): {e}")

            img_row += 1

        img_col_widths = [6, 14, 18, 14, 18, 22, 22, 22]
        for idx, width in enumerate(img_col_widths, 1):
            ws_images.column_dimensions[get_column_letter(idx)].width = width

        title_row = img_row + 1
        ws_images.merge_cells(f'A{title_row}:H{title_row}')
        title_cell = ws_images.cell(row=title_row, column=1, value="📸 图片说明：点击图片可查看完整尺寸 | 原始图=上传图片 | 标注图=AI检测结果 | 分割图=病灶区域可视化")
        title_cell.font = Font(italic=True, color="666666", size=10)
        title_cell.alignment = Alignment(horizontal="center")

    if any(rec.get("details") for rec in records):
        ws_details = wb.create_sheet(title="检测详情")
        detail_headers = ["记录ID", "类别ID", "英文名", "中文名", "置信度%", "边界框", "宽度", "高度", "面积", "风险等级"]

        for col_idx, header in enumerate(detail_headers, 1):
            cell = ws_details.cell(row=1, column=col_idx, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment
            cell.border = thin_border

        detail_row = 2
        for rec in records:
            for detail in rec.get("details", []):
                detail_data = [
                    rec.get("id", "")[:12] + "...",
                    detail.get("class_id", ""),
                    detail.get("class_name", ""),
                    detail.get("class_name_zh", ""),
                    detail.get("confidence_pct", 0),
                    f"[{detail.get('bbox_x1', 0)},{detail.get('bbox_y1', 0)},{detail.get('bbox_x2', 0)},{detail.get('bbox_y2', 0)}]",
                    detail.get("bbox_width", 0),
                    detail.get("bbox_height", 0),
                    detail.get("bbox_area", 0),
                    detail.get("risk_level", "")
                ]

                for col_idx, value in enumerate(detail_data, 1):
                    cell = ws_details.cell(row=detail_row, column=col_idx, value=value)
                    cell.border = thin_border
                    cell.alignment = Alignment(vertical="center")

                detail_row += 1

        detail_col_widths = [14, 8, 16, 14, 10, 22, 8, 8, 8, 12]
        for idx, width in enumerate(detail_col_widths, 1):
            ws_details.column_dimensions[get_column_letter(idx)].width = width

    return wb


def batch_export_with_progress(record_ids, export_format="html", progress_callback=None, batch_size=50):
    total = len(record_ids)
    if total == 0:
        return None, 0

    results = []
    processed = 0

    for i in range(0, total, batch_size):
        batch_ids = record_ids[i:i + batch_size]

        try:
            if export_format.lower() == "csv":
                result = export_selected_to_csv(batch_ids)
            elif export_format.lower() == "html":
                result = export_selected_to_html(batch_ids)
            elif export_format.lower() == "excel":
                result = export_selected_to_excel(batch_ids)
            else:
                raise ValueError(f"不支持的导出格式: {export_format}")

            results.append(result)
            processed += len(batch_ids)

            if progress_callback:
                progress = min(processed / total * 100, 100)
                progress_callback(progress, processed, total)

        except Exception as e:
            if progress_callback:
                progress_callback(-1, processed, total, error=str(e))
            raise

    if export_format.lower() == "excel":
        try:
            import openpyxl
            main_wb = results[0] if results else None
            if main_wb and len(results) > 1:
                pass
            return main_wb, processed
        except:
            return results[0] if results else None, processed

    if export_format.lower() == "html":
        combined_html = "\n".join(r for r in results if r)
        return combined_html, processed

    if export_format.lower() == "csv":
        combined_csv = "\n".join(r for r in results if r)
        return combined_csv, processed

    return results[0] if results else None, processed