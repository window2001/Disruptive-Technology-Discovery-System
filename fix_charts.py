#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
修复颠覆性技术识别结果页面的图表显示问题
生成所需的默认图表文件
"""

import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

def main():
    """生成所有需要的默认图表文件"""
    print("开始生成默认图表文件...")
    
    # 确保输出目录存在
    os.makedirs('static/outputs/disruptive', exist_ok=True)
    print("已创建目录: static/outputs/disruptive")
    
    # 删除可能存在的旧图表文件
    try:
        old_files = [
            'static/outputs/disruptive/score_chart.png',
            'static/outputs/disruptive/growth_chart.png',
            'static/outputs/disruptive/radar_chart.png',
            'static/outputs/disruptive/default_score_chart.png',
            'static/outputs/disruptive/default_growth_chart.png',
            'static/outputs/disruptive/default_radar_chart.png'
        ]
        
        for file in old_files:
            if os.path.exists(file):
                os.remove(file)
                print(f"已删除旧文件: {file}")
    except Exception as e:
        print(f"删除旧文件时出错: {str(e)}")
    
    # 设置中文字体支持
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans', 'sans-serif']
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    except Exception as e:
        print(f"设置字体时出错: {str(e)}")
    
    # 1. 生成默认评分图表
    try:
        plt.figure(figsize=(10, 6))
        plt.text(0.5, 0.5, "请上传真实数据生成颠覆性技术评分分布图", ha='center', va='center', fontsize=16)
        plt.text(0.5, 0.4, "Upload real data to generate disruptive technology score chart", ha='center', va='center', fontsize=12, color='gray')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig('static/outputs/disruptive/default_score_chart.png', dpi=100, bbox_inches='tight')
        plt.close()
        print("已生成: default_score_chart.png")
    except Exception as e:
        print(f"生成评分图表时出错: {str(e)}")
    
    # 2. 生成默认增长率图表
    try:
        plt.figure(figsize=(10, 6))
        plt.text(0.5, 0.5, "请上传真实数据生成技术增长率分析图", ha='center', va='center', fontsize=16)
        plt.text(0.5, 0.4, "Upload real data to generate technology growth rate chart", ha='center', va='center', fontsize=12, color='gray')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig('static/outputs/disruptive/default_growth_chart.png', dpi=100, bbox_inches='tight')
        plt.close()
        print("已生成: default_growth_chart.png")
    except Exception as e:
        print(f"生成增长率图表时出错: {str(e)}")
    
    # 3. 生成默认雷达图
    try:
        plt.figure(figsize=(10, 6))
        plt.text(0.5, 0.5, "请上传真实数据生成技术评分维度分析图", ha='center', va='center', fontsize=16)
        plt.text(0.5, 0.4, "Upload real data to generate technology dimension analysis chart", ha='center', va='center', fontsize=12, color='gray')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig('static/outputs/disruptive/default_radar_chart.png', dpi=100, bbox_inches='tight')
        plt.close()
        print("已生成: default_radar_chart.png")
    except Exception as e:
        print(f"生成雷达图时出错: {str(e)}")
    
    # 4. 生成演示图表（更美观的默认图表）
    try:
        # 演示评分图表
        plt.figure(figsize=(10, 6))
        tech_names = ["技术A", "技术B", "技术C", "技术D", "技术E"]
        scores = [8.5, 7.2, 6.8, 6.3, 5.9]
        y_pos = range(len(tech_names))
        plt.barh(y_pos, scores, color='skyblue')
        plt.yticks(y_pos, tech_names)
        plt.xlabel('颠覆性评分')
        plt.title('颠覆性技术评分分布（演示数据）')
        plt.xlim(0, 10)
        plt.tight_layout()
        plt.savefig('static/outputs/disruptive/demo_score_chart.png', dpi=100)
        plt.close()
        print("已生成: demo_score_chart.png")
        
        # 演示增长率图表
        plt.figure(figsize=(10, 6))
        growth_rates = [45.2, 32.8, 28.5, 20.1, 15.6]
        plt.barh(y_pos, growth_rates, color='lightgreen')
        plt.yticks(y_pos, tech_names)
        plt.xlabel('增长率 (%)')
        plt.title('技术增长率分析（演示数据）')
        plt.tight_layout()
        plt.savefig('static/outputs/disruptive/demo_growth_chart.png', dpi=100)
        plt.close()
        print("已生成: demo_growth_chart.png")
        
        # 演示雷达图
        plt.figure(figsize=(8, 8))
        categories = ['颠覆性', '新颖性', '增长潜力', '跨领域性', '影响力']
        N = len(categories)
        
        # 计算角度
        angles = [n / float(N) * 2 * 3.14159 for n in range(N)]
        angles += angles[:1]  # 闭合雷达图
        
        # 初始化雷达图
        ax = plt.subplot(111, polar=True)
        
        # 设置角度标签位置
        ax.set_theta_offset(3.14159 / 2)  # 从顶部开始
        ax.set_theta_direction(-1)  # 顺时针
        
        # 设置雷达图的角度刻度
        plt.xticks(angles[:-1], categories)
        
        # 设置y轴的范围
        ax.set_ylim(0, 10)
        
        # 绘制多个技术的雷达图
        values1 = [8.5, 7.8, 9.2, 6.5, 7.9, 8.5]  # 技术A
        values2 = [7.2, 8.5, 6.8, 8.2, 5.4, 7.2]  # 技术B
        
        ax.plot(angles, values1, linewidth=2, linestyle='solid', label="技术A")
        ax.fill(angles, values1, alpha=0.1)
        
        ax.plot(angles, values2, linewidth=2, linestyle='solid', label="技术B")
        ax.fill(angles, values2, alpha=0.1)
        
        # 添加图例
        plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
        plt.title('技术评分维度分析（演示数据）')
        plt.grid(True)
        
        plt.savefig('static/outputs/disruptive/demo_radar_chart.png', dpi=100)
        plt.close()
        print("已生成: demo_radar_chart.png")
    except Exception as e:
        print(f"生成演示图表时出错: {str(e)}")
    
    print("默认图表文件生成完成")

if __name__ == "__main__":
    main() 