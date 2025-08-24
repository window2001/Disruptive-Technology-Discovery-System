#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
颠覆性技术识别结果页面图表路径修复补丁
此文件修复了app.py中图表路径处理逻辑
"""

import os
import json
import shutil
import sys
from flask import session

def patch_disruptive_results():
    """
    修复颠覆性技术识别结果页面的图表路径问题
    """
    # 定义图表路径
    output_dir = 'static/outputs/disruptive'
    charts = ['score_chart.png', 'growth_chart.png', 'radar_chart.png']
    
    # 创建正确的图表路径数据
    vis_paths = {}
    for chart in charts:
        chart_name = chart.split('.')[0]
        chart_path = f"{output_dir}/{chart}"
        
        # 检查真实图表是否存在
        if os.path.exists(chart_path):
            vis_paths[chart_name] = chart_path
        else:
            # 尝试使用demo图表
            demo_path = f"{output_dir}/demo_{chart}"
            if os.path.exists(demo_path):
                vis_paths[chart_name] = demo_path
            else:
                # 尝试使用default图表
                default_path = f"{output_dir}/default_{chart}"
                if os.path.exists(default_path):
                    vis_paths[chart_name] = default_path
                else:
                    print(f"警告: 找不到任何可用的图表: {chart}")
                    vis_paths[chart_name] = ""
    
    # 如果session中存在disruptive_results，更新其vis_paths
    if 'disruptive_results' in session:
        session['disruptive_results']['vis_paths'] = vis_paths
        print("已修复颠覆性技术识别结果页面的图表路径")
    
    return vis_paths

# 如果此文件作为主程序运行
if __name__ == "__main__":
    print("此文件应当作为修复模块导入到app.py中")
    print("请在app.py的disruptive_results函数开始处添加以下代码:")
    print("""
    # 导入图表路径修复补丁
    try:
        from app_chart_patch import patch_disruptive_results
        # 应用补丁修复图表路径
        vis_paths = patch_disruptive_results()
        print("已应用图表路径修复补丁")
    except Exception as e:
        print(f"应用图表路径修复补丁失败: {e}")
    """)
