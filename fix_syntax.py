#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复 app.py 中的 f-string 语法错误
"""

# 读取原始文件
with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# 找到有问题的代码行（从 page_info = f 开始）并替换
new_lines = []
i = 0
found = False
while i < len(lines):
    line = lines[i]
    if 'page_info = f"""' in line and not found:
        found = True
        # 添加新变量
        new_lines.append('            prev_btn_bg = "#1976D2" if result["page"] > 1 else "#ccc"\n')
        new_lines.append('            prev_btn_cursor = "pointer" if result["page"] > 1 else "not-allowed"\n')
        new_lines.append('            next_btn_bg = "#1976D2" if result["page"] < result["total_pages"] else "#ccc"\n')
        new_lines.append('            next_btn_cursor = "pointer" if result["page"] < result["total_pages"] else "not-allowed"\n')
        new_lines.append('            \n')
        
        # 添加修改后的 page_info
        new_lines.append('''            page_info = f"""
            <div style="background:linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);border-radius:12px;padding:14px;margin:12px 0;
                display:flex;align-items:center;justify-content:center;gap:16px;flex-wrap:wrap;box-shadow:0 2px 8px rgba(0,0,0,0.08);">
                <div style="display:flex;align-items:center;gap:8px;">
                    <span style="font-weight:700;color:#1565C0;font-size:1.05em;">📄 第 {result['page']}/{result['total_pages']} 页</span>
                    <span style="color:#666;">|</span>
                    <span style="color:#555;font-size:0.92em;">共 <b style="color:#1976D2;">{result['total']}</b> 条记录</span>
                    <span style="color:#666;">|</span>
                    <span style="color:#555;font-size:0.88em;">每页 <b style="color:#1976D2;">3</b> 条</span>
                </div>
                <div style="display:flex;gap:6px;">
                    <button onclick="gradioSetValue('{hist_page.elem_id or 'hist_page'}','{max(1, result['page']-1)}');gradioClick('{hist_search_btn.elem_id or 'hist_search_btn'}');" style="padding:6px 14px;background:{prev_btn_bg};color:white;border:none;border-radius:8px;cursor:{prev_btn_cursor};font-weight:600;font-size:0.88em;transition:all 0.3s;">上一页</button>
                    <button onclick="gradioSetValue('{hist_page.elem_id or 'hist_page'}','{min(result['total_pages'], result['page']+1)}');gradioClick('{hist_search_btn.elem_id or 'hist_search_btn'}');" style="padding:6px 14px;background:{next_btn_bg};color:white;border:none;border-radius:8px;cursor:{next_btn_cursor};font-weight:600;font-size:0.88em;transition:all 0.3s;">下一页</button>
                </div>
            </div>
            """\n''')
        
        # 跳过原始的 page_info f-string (直到找到结尾的 """)
        while i < len(lines) and '"""' not in lines[i]:
            i += 1
        i += 1  # 跳过结尾的 """
        
        # 继续处理其他行
        continue
    new_lines.append(line)
    i += 1

# 写回文件
with open('app.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)

print("[OK] Fixed f-string syntax error in app.py")
