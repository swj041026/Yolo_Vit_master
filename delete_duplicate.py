#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
删除 app.py 中重复的代码行
"""

# 读取原始文件
with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# 删除第616-630行（索引595-629），保留631行之后的内容
# 新的正确代码应该是：
# 行616: """
# 行633: all_record_ids = ...

# 保留行0-615（索引0-614），然后跳过行616-630（索引615-629），保留行631及以后（索引630+）
new_lines = lines[:615] + lines[630:]

# 写回文件
with open('app.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)

print("[OK] Deleted duplicate lines from app.py")
