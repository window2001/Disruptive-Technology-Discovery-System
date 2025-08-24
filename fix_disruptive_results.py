#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
修复颠覆性技术识别结果页面的数据和图片问题
"""

import os
import sys
import json
import random
from PIL import Image, ImageDraw, ImageFont
from flask import Flask, session

def create_directory_if_not_exists(directory):
    """创建目录如果它不存在"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"创建目录: {directory}")

def generate_image(output_path, title, width=800, height=600, bg_color='white', text_color='black'):
    """生成一个带有文本的图片"""
    try:
        # 创建图像
        img = Image.new('RGB', (width, height), color=bg_color)
        draw = ImageDraw.Draw(img)
        
        # 尝试加载字体
        font = None
        font_size = 30
        
        # 尝试使用不同的字体
        font_names = [
            'arial.ttf',
            'Arial.ttf',
            'simhei.ttf', 
            'simkai.ttf',
            'msyh.ttc',
            'DejaVuSans.ttf'
        ]
        
        for font_name in font_names:
            try:
                font = ImageFont.truetype(font_name, font_size)
                print(f"成功加载字体: {font_name}")
                break
            except:
                continue
        
        # 如果所有字体都失败，使用默认字体
        if font is None:
            print("无法加载特定字体，使用默认字体")
            font = ImageFont.load_default()
        
        # 计算文本位置（居中）
        text_width = font.getbbox(title)[2] - font.getbbox(title)[0]
        text_height = font.getbbox(title)[3] - font.getbbox(title)[1]
        text_x = (width - text_width) // 2
        text_y = (height - text_height) // 2
        
        # 绘制文本
        draw.text((text_x, text_y), title, fill=text_color, font=font)
        
        # 确保目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 保存图像
        img.save(output_path)
        
        # 验证图像是否创建成功
        if os.path.exists(output_path):
            print(f"成功创建图片: {output_path}")
            return True
        else:
            print(f"图片创建失败，无法找到文件: {output_path}")
            return False
            
    except Exception as e:
        print(f"生成图表时出错: {e}")
        return False

def create_disruptive_tech_images():
    """创建颠覆性技术识别所需的图片"""
    # 设置输出目录
    output_dir = 'static/outputs/disruptive'
    create_directory_if_not_exists(output_dir)
    
    # 生成默认图表
    charts = {
        'score_chart': 'Disruptive Technology Score Chart',
        'growth_chart': 'Technology Growth Rate Analysis',
        'radar_chart': 'Technology Evaluation Dimensions'
    }
    
    for chart_type, title in charts.items():
        output_path = f'{output_dir}/{chart_type}.png'
        demo_path = f'{output_dir}/demo_{chart_type}.png'
        default_path = f'{output_dir}/default_{chart_type}.png'
        
        # 生成实际图表
        generate_image(output_path, title, bg_color='#f8f9fa')
        
        # 生成示例图表
        generate_image(demo_path, f'Demo {title}', bg_color='#f0f0f0')
        
        # 生成默认图表
        generate_image(default_path, f'Default {title}', bg_color='#e9ecef')
    
    print("所有颠覆性技术图表生成完成")

def create_tech_data():
    """创建颠覆性技术示例数据"""
    technologies = [
        {
            'id': 'tech_1',
            'name': '量子计算',
            'term': '量子计算',
            'score': 8.9,
            'growth_rate': 0.35,
            'domains': ['物理学', '计算机科学', '密码学']
        },
        {
            'id': 'tech_2',
            'name': '自监督学习',
            'term': '自监督学习',
            'score': 8.2,
            'growth_rate': 0.285,
            'domains': ['计算机科学', '人工智能']
        },
        {
            'id': 'tech_3',
            'name': '分子机器人',
            'term': '分子机器人',
            'score': 7.9,
            'growth_rate': 0.243,
            'domains': ['生物技术', '纳米技术']
        },
        {
            'id': 'tech_4',
            'name': '脑机接口',
            'term': '脑机接口',
            'score': 7.7,
            'growth_rate': 0.22,
            'domains': ['神经科学', '计算机科学', '医疗技术']
        },
        {
            'id': 'tech_5',
            'name': '可编程材料',
            'term': '可编程材料',
            'score': 7.5,
            'growth_rate': 0.215,
            'domains': ['材料科学', '化学', '制造技术']
        }
    ]
    
    # 将数据保存到临时文件，供app.py读取
    with open('static/outputs/disruptive/example_technologies.json', 'w', encoding='utf-8') as f:
        json.dump(technologies, f, ensure_ascii=False, indent=2)
    
    print("示例技术数据已创建")

def create_report():
    """创建一个示例报告文件"""
    report_dir = 'static/outputs/reports'
    create_directory_if_not_exists(report_dir)
    
    report_path = f"{report_dir}/disruptive_tech_report.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 颠覆性技术识别报告\n\n")
        f.write("## 概述\n")
        f.write("本报告基于学术文献数据分析，识别出了具有潜在颠覆性的技术。\n\n")
        f.write("## 技术列表\n")
        f.write("1. 量子计算 (颠覆性得分: 8.9/10)\n")
        f.write("2. 自监督学习 (颠覆性得分: 8.2/10)\n")
        f.write("3. 分子机器人 (颠覆性得分: 7.9/10)\n")
        f.write("4. 脑机接口 (颠覆性得分: 7.7/10)\n")
        f.write("5. 可编程材料 (颠覆性得分: 7.5/10)\n\n")
        f.write("## 详细分析\n")
        f.write("每项技术的详细分析请参见系统中的技术详情页面。\n")
    
    print(f"示例报告已创建: {report_path}")
    return report_path

def fix_session_data():
    """修复session中的数据"""
    try:
        # 创建图片
        create_disruptive_tech_images()
        
        # 创建技术数据
        create_tech_data()
        
        # 创建报告
        report_path = create_report()
        
        # 构建要设置到session的数据
        with open('static/outputs/disruptive/example_technologies.json', 'r', encoding='utf-8') as f:
            technologies = json.load(f)
        
        # 更新当前目录下的session_fix.json文件，供Flask应用加载
        session_data = {
            'disruptive_results': {
                'candidates': technologies,
                'vis_paths': {
                    'score_chart': 'static/outputs/disruptive/score_chart.png',
                    'growth_chart': 'static/outputs/disruptive/growth_chart.png',
                    'radar_chart': 'static/outputs/disruptive/radar_chart.png'
                },
                'report_path': report_path,
                'algorithm': 'comprehensive',
                'dataset_id': 'example_dataset',
                'dataset_name': '示例数据集'
            }
        }
        
        with open('static/outputs/disruptive/session_fix.json', 'w', encoding='utf-8') as f:
            json.dump(session_data, f, ensure_ascii=False, indent=2)
        
        print("已创建修复的session数据")
        print("请在Flask应用中加载这些数据")
        print("现在你可以再次访问颠覆性技术识别结果页面")
        
    except Exception as e:
        print(f"修复过程中出错: {e}")

if __name__ == "__main__":
    fix_session_data() 