"""
测试图片生成和显示
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from cross_domain_analyzer import CrossDomainAnalyzer

def test_image_generation():
    """测试图片生成和显示"""
    print("开始测试图片生成...")
    
    # 确保输出目录存在
    os.makedirs('static/outputs/cross_domain', exist_ok=True)
    
    # 创建一个简单的相似度矩阵
    domains = ['计算机科学', '物理学', '生物学', '数学']
    similarity = np.array([
        [1.0, 0.5, 0.3, 0.7],
        [0.5, 1.0, 0.2, 0.6],
        [0.3, 0.2, 1.0, 0.1],
        [0.7, 0.6, 0.1, 1.0]
    ])
    similarity_df = pd.DataFrame(similarity, index=domains, columns=domains)
    
    # 创建一个单领域相似度矩阵
    single_domain = ['计算机科学']
    single_similarity = np.array([[1.0]])
    single_similarity_df = pd.DataFrame(single_similarity, index=single_domain, columns=single_domain)
    
    # 创建跨领域分析器
    analyzer = CrossDomainAnalyzer()
    
    # 测试多领域网络图生成
    print("\n测试多领域网络图生成...")
    network_path = analyzer.visualize_domain_network(
        similarity_df,
        output_path='static/outputs/cross_domain/test_network.png'
    )
    print(f"多领域网络图保存路径: {network_path}")
    
    # 测试单领域网络图生成
    print("\n测试单领域网络图生成...")
    single_network_path = analyzer.visualize_domain_network(
        single_similarity_df,
        output_path='static/outputs/cross_domain/test_single_network.png'
    )
    print(f"单领域网络图保存路径: {single_network_path}")
    
    # 创建一些测试概念
    concepts = [
        {
            'concept': '人工智能',
            'domains_count': 3,
            'total_frequency': 15,
            'cross_domain_score': 8.5
        },
        {
            'concept': '机器学习',
            'domains_count': 2,
            'total_frequency': 12,
            'cross_domain_score': 7.8
        },
        {
            'concept': '深度学习',
            'domains_count': 2,
            'total_frequency': 10,
            'cross_domain_score': 7.2
        },
        {
            'concept': '神经网络',
            'domains_count': 2,
            'total_frequency': 8,
            'cross_domain_score': 6.5
        }
    ]
    
    # 测试概念图生成
    print("\n测试概念图生成...")
    concepts_path = analyzer.visualize_cross_domain_concepts(
        concepts,
        output_path='static/outputs/cross_domain/test_concepts.png'
    )
    print(f"概念图保存路径: {concepts_path}")
    
    # 测试空概念列表
    print("\n测试空概念列表...")
    empty_concepts_path = analyzer.visualize_cross_domain_concepts(
        [],
        output_path='static/outputs/cross_domain/test_empty_concepts.png'
    )
    print(f"空概念图保存路径: {empty_concepts_path}")
    
    print("\n测试完成!")
    return {
        'network': network_path,
        'single_network': single_network_path,
        'concepts': concepts_path,
        'empty_concepts': empty_concepts_path
    }

if __name__ == "__main__":
    paths = test_image_generation()
    print("\n生成的图片路径:")
    for key, path in paths.items():
        print(f"{key}: {path}") 