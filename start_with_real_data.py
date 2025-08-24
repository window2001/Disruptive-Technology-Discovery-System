#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用真实数据启动颠覆性技术发现系统
此版本移除了所有模拟数据，只使用真实数据进行分析
"""

import os
import sys
import shutil
from datetime import datetime

# 记录启动时间
start_time = datetime.now()
print(f"系统启动时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

# 确保必要的目录存在
required_dirs = [
    'static/outputs/figures',
    'static/outputs/reports',
    'static/outputs/disruptive',
    'static/uploads',
    'static/uploads/examples'
]

for directory in required_dirs:
    os.makedirs(directory, exist_ok=True)
    print(f"确保目录存在: {directory}")

# 清除旧的图表文件，确保使用真实数据重新生成
disruptive_dir = 'static/outputs/disruptive'
for file in os.listdir(disruptive_dir) if os.path.exists(disruptive_dir) else []:
    if file.endswith('.png') and not file.startswith('default_'):
        file_path = os.path.join(disruptive_dir, file)
        try:
            os.remove(file_path)
            print(f"已删除旧图表文件: {file_path}")
        except Exception as e:
            print(f"删除文件失败: {file_path}, 错误: {str(e)}")

# 检查是否存在Example_data.csv文件，如果存在则复制到uploads目录
example_data = 'Example_data.csv'
if os.path.exists(example_data):
    dest_path = 'static/uploads/examples/real_academic_data.csv'
    shutil.copy(example_data, dest_path)
    print(f"已复制示例数据到: {dest_path}")
else:
    print("未找到示例数据文件，请手动上传数据")

# 创建默认图表，确保系统有基础图表可用
try:
    import matplotlib.pyplot as plt
    
    # 创建默认图表目录
    os.makedirs('static/outputs/disruptive', exist_ok=True)
    os.makedirs('static/outputs/figures', exist_ok=True)
    
    # 创建默认评分图表
    plt.figure(figsize=(10, 6))
    plt.text(0.5, 0.5, "请上传真实数据生成评分图表", ha='center', va='center', fontsize=14)
    plt.axis('off')
    plt.savefig('static/outputs/disruptive/default_score_chart.png')
    plt.close()
    
    # 创建默认增长图表
    plt.figure(figsize=(10, 6))
    plt.text(0.5, 0.5, "请上传真实数据生成增长趋势图", ha='center', va='center', fontsize=14)
    plt.axis('off')
    plt.savefig('static/outputs/disruptive/default_growth_chart.png')
    plt.close()
    
    # 创建默认雷达图
    plt.figure(figsize=(10, 6))
    plt.text(0.5, 0.5, "请上传真实数据生成技术评分维度分析", ha='center', va='center', fontsize=14)
    plt.axis('off')
    plt.savefig('static/outputs/disruptive/default_radar_chart.png')
    plt.close()
    
    # 创建默认时间趋势图
    plt.figure(figsize=(10, 6))
    plt.text(0.5, 0.5, "请上传真实数据生成时间趋势图", ha='center', va='center', fontsize=14)
    plt.axis('off')
    plt.savefig('static/outputs/figures/default_time_trend.png')
    plt.close()
    
    # 创建默认学科分布图
    plt.figure(figsize=(10, 6))
    plt.text(0.5, 0.5, "请上传真实数据生成学科分布图", ha='center', va='center', fontsize=14)
    plt.axis('off')
    plt.savefig('static/outputs/figures/default_category_dist.png')
    plt.close()
    
    print("已创建默认图表文件")
except Exception as e:
    print(f"创建默认图表失败: {str(e)}")

# 启动应用
print("正在启动颠覆性技术发现系统（真实数据版）...")
os.system('python app.py') 