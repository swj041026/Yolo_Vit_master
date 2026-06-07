"""
YOLO-ViT 启动脚本 - 带自定义API路由
解决Gradio 6.x的删除功能问题
"""

import gradio as gr
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

# 创建独立的FastAPI应用
api_app = FastAPI()

@api_app.post("/api/delete_record")
async def api_delete_record(request: Request):
    """自定义删除记录的API端点"""
    try:
        data = await request.json()
        record_id = data.get("record_id")

        print(f"[API Delete] Received request for record: {record_id}")

        if not record_id:
            return JSONResponse({
                "success": False,
                "message": "缺少记录ID"
            }, status_code=400)

        from history_manager import delete_record

        deleted = delete_record(record_id)
        print(f"[API Delete] Result: {deleted}")

        if deleted:
            return JSONResponse({
                "success": True,
                "message": f"记录 {record_id[:8]}... 已成功删除",
                "record_id": record_id
            })
        else:
            return JSONResponse({
                "success": False,
                "message": "记录不存在或已被删除"
            })

    except Exception as e:
        print(f"[API Delete] Error: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse({
            "success": False,
            "message": f"删除失败: {str(e)}"
        }, status_code=500)


# 导入并创建Gradio界面
from app import create_ui

print("[System] Creating Gradio UI...")
demo = create_ui()
print("[System] Mounting Gradio to FastAPI...")

# 将Gradio挂载到FastAPI应用上
app = gr.mount_gradio_app(api_app, demo, path="/")
print("[System] Application ready!")
print("=" * 60)
print("YOLO-ViT 系统启动中...")
print("主界面: http://127.0.0.1:7862")
print("删除API: http://127.0.0.1:7862/api/delete_record (POST)")
print("=" * 60)

# 启动服务器
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7862)