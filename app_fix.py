#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
app.py 缩进修复补丁
此文件修复了app.py中的缩进错误
"""

import os
import sys
import re

def fix_app_indentation():
    """
    修复app.py中的缩进错误
    """
    app_path = 'app.py'
    backup_path = 'app.py.bak'
    
    # 先创建备份
    if os.path.exists(app_path):
        with open(app_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        with open(backup_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"已创建备份: {backup_path}")
    else:
        print(f"错误: 找不到源文件 {app_path}")
        return False
    
    # 修复第一处缩进错误 - 大约在1251行
    content = re.sub(
        r'print\(f"使用\'(.*?)\'作为标题列"\)\s+else:',
        r'print(f"使用\'\g<1>\'作为标题列")\n            else:',
        content
    )
    
    # 修复第二处缩进错误 - 大约在1349行
    content = re.sub(
        r'full_path = path\s+else:',
        r'full_path = path\n        else:',
        content
    )
    
    # 保存修复后的文件
    with open(app_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"已修复app.py中的缩进错误")
    return True

if __name__ == "__main__":
    print("=" * 50)
    print("app.py 缩进修复补丁")
    print("=" * 50)
    
    success = fix_app_indentation()
    
    if success:
        print("\n修复成功！请重新启动Flask应用查看效果。")
    else:
        print("\n修复失败，请手动检查app.py文件中的缩进。") 