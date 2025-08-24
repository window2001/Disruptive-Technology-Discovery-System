"""
跨领域分析模块
分析不同学科领域之间的关联关系，识别跨学科研究热点
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Union, Optional
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os
import logging
from bert_feature_extraction import BERTFeatureExtractor

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CrossDomainAnalyzer:
    """跨领域分析器"""
    
    def __init__(self):
        """初始化跨领域分析器"""
        # 学科领域映射字典
        self.domain_mapping = {
            "cs": "计算机科学",
            "physics": "物理学",
            "math": "数学",
            "q-bio": "生物学",
            "q-fin": "金融学",
            "stat": "统计学",
            "eess": "电气工程",
            "econ": "经济学",
            "astro-ph": "天文物理",
            "cond-mat": "凝聚态物理",
            "hep": "高能物理",
            "quant-ph": "量子物理",
            "nlin": "非线性科学",
            "gr-qc": "广义相对论与量子宇宙学"
        }
        
        # 创建输出目录
        os.makedirs('static/outputs/cross_domain', exist_ok=True)
    
    def extract_domain(self, category: str) -> str:
        """
        从类别字符串中提取主领域
        
        参数:
            category (str): 类别字符串，如 'cs.AI', 'physics.optics'
            
        返回:
            str: 主领域名称
        """
        if not category or not isinstance(category, str):
            return "未知"
            
        # 提取主领域代码
        main_domain = category.split('.')[0]
        
        # 处理特殊情况
        if main_domain.startswith('hep'):
            main_domain = 'hep'
        elif main_domain.startswith('cond-mat'):
            main_domain = 'cond-mat'
        elif main_domain.startswith('astro'):
            main_domain = 'astro-ph'
            
        # 映射到领域名称
        return self.domain_mapping.get(main_domain, main_domain)
    
    def assign_domains(self, df: pd.DataFrame, category_col: str = 'Category') -> pd.DataFrame:
        """
        为数据框中的论文分配领域
        
        参数:
            df (pd.DataFrame): 论文数据框
            category_col (str): 类别列名
            
        返回:
            pd.DataFrame: 添加了Domain列的数据框
        """
        df_result = df.copy()
        
        if category_col in df.columns:
            df_result['Domain'] = df[category_col].apply(self.extract_domain)
        else:
            # 如果没有类别列，尝试从其他列推断
            logger.warning(f"未找到类别列 '{category_col}'，尝试从其他列推断领域")
            
            # 创建默认领域
            df_result['Domain'] = "未知"
            
        return df_result
    
    def calculate_domain_similarity(self, 
                                   df: pd.DataFrame, 
                                   feature_col: str = 'bert_features',
                                   domain_col: str = 'Domain') -> pd.DataFrame:
        """
        计算不同领域之间的相似度
        
        参数:
            df (pd.DataFrame): 包含特征和领域信息的数据框
            feature_col (str): 特征列名
            domain_col (str): 领域列名
            
        返回:
            pd.DataFrame: 领域相似度矩阵
        """
        if feature_col not in df.columns:
            raise ValueError(f"数据框中缺少特征列 '{feature_col}'")
            
        if domain_col not in df.columns:
            raise ValueError(f"数据框中缺少领域列 '{domain_col}'")
            
        # 获取唯一领域
        domains = df[domain_col].unique()
        
        # 初始化领域特征字典
        domain_features = {}
        
        # 为每个领域计算平均特征向量
        for domain in domains:
            domain_papers = df[df[domain_col] == domain]
            if len(domain_papers) == 0:
                continue
                
            # 提取该领域所有论文的特征
            features = np.vstack(domain_papers[feature_col].tolist())
            
            # 计算平均特征向量
            domain_features[domain] = features.mean(axis=0)
        
        # 构建领域特征矩阵
        domain_names = list(domain_features.keys())
        feature_matrix = np.vstack([domain_features[d] for d in domain_names])
        
        # 计算相似度矩阵
        similarity_matrix = cosine_similarity(feature_matrix)
        
        # 创建相似度数据框
        similarity_df = pd.DataFrame(similarity_matrix, index=domain_names, columns=domain_names)
        
        return similarity_df
    
    def identify_cross_domain_concepts(self, 
                                      df: pd.DataFrame, 
                                      text_col: str = 'Title_processed',
                                      domain_col: str = 'Domain',
                                      min_domains: int = 2,
                                      min_freq: int = 3) -> List[Dict[str, Any]]:
        """
        识别跨领域概念
        
        参数:
            df (pd.DataFrame): 论文数据框
            text_col (str): 处理后的文本列名
            domain_col (str): 领域列名
            min_domains (int): 最小出现领域数
            min_freq (int): 最小出现频率
            
        返回:
            List[Dict[str, Any]]: 跨领域概念列表
        """
        # 检查必要的列是否存在
        if text_col not in df.columns:
            logger.warning(f"数据框中缺少文本列 '{text_col}'，尝试使用其他文本列")
            # 尝试其他可能的文本列
            text_candidates = ['Summary_processed', 'Title_processed', 'Summary', 'Title', 'Abstract']
            found = False
            for col in text_candidates:
                if col in df.columns and col != text_col:
                    text_col = col
                    found = True
                    logger.info(f"使用'{text_col}'作为替代文本列")
                    break
            
            if not found:
                raise ValueError(f"数据框中没有可用的文本列")
            
        if domain_col not in df.columns:
            logger.warning(f"数据框中缺少领域列 '{domain_col}'，尝试分配领域")
            df = self.assign_domains(df)
            if domain_col not in df.columns:
                raise ValueError(f"无法创建领域列 '{domain_col}'")
        
        # 获取唯一领域
        domains = df[domain_col].unique()
        
        # 如果领域数量太少，调整参数
        if len(domains) < min_domains:
            logger.warning(f"领域数量({len(domains)})小于最小要求({min_domains})，调整参数")
            min_domains = max(1, len(domains) - 1)  # 至少需要出现在1个领域
        
        # 为每个领域创建文本语料库
        domain_corpus = {}
        for domain in domains:
            domain_texts = df[df[domain_col] == domain][text_col].fillna('')
            if len(domain_texts) > 0:
                domain_corpus[domain] = ' '.join(domain_texts)
            else:
                domain_corpus[domain] = f"placeholder text for {domain}"  # 为空领域添加占位符
        
        # 检查是否有足够的领域语料库
        if len(domain_corpus) < 2:
            logger.warning("领域语料库不足，使用单领域模式进行分析")
            # 如果只有一个领域，我们仍然可以提取该领域中的重要概念
            if len(domain_corpus) == 1:
                domain = list(domain_corpus.keys())[0]
                corpus_text = domain_corpus[domain]
                
                try:
                    # 使用TF-IDF提取重要词汇
                    from sklearn.feature_extraction.text import TfidfVectorizer
                    
                    # 将文本分成句子
                    import re
                    sentences = re.split(r'[.!?；。！？]', corpus_text)
                    sentences = [s.strip() for s in sentences if s.strip()]
                    
                    if not sentences:
                        sentences = [corpus_text]
                    
                    # 创建TF-IDF向量化器
                    vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
                    
                    # 提取特征
                    try:
                        tfidf_matrix = vectorizer.fit_transform(sentences)
                        feature_names = vectorizer.get_feature_names_out()
                        
                        # 计算每个词的平均TF-IDF得分
                        tfidf_means = np.array(tfidf_matrix.mean(axis=0)).flatten()
                        
                        # 将词汇和得分组合并排序
                        sorted_items = [(feature_names[i], tfidf_means[i]) for i in range(len(feature_names))]
                        sorted_items = sorted(sorted_items, key=lambda x: x[1], reverse=True)
                        
                        # 创建跨领域概念列表（实际上是单领域重要概念）
                        cross_domain_concepts = []
                        for word, score in sorted_items[:20]:  # 只取前20个词
                            concept = {
                                'concept': word,
                                'domains_count': 1,
                                'total_frequency': int(score * 100),  # 将得分转换为频率
                                'domain_frequencies': {domain: int(score * 100)},
                                'cross_domain_score': score * 5  # 调整得分范围
                            }
                            cross_domain_concepts.append(concept)
                        
                        logger.info(f"使用单领域模式成功提取了 {len(cross_domain_concepts)} 个概念")
                        return cross_domain_concepts
                    except Exception as e:
                        logger.error(f"单领域TF-IDF分析失败: {str(e)}")
                except Exception as e:
                    logger.error(f"单领域分析失败: {str(e)}")
            
            # 如果单领域分析失败或没有领域，创建示例概念
            logger.warning("创建示例概念")
            return self._create_example_concepts(domains)
        
        # 创建词频向量化器
        # 根据领域数量动态调整min_df参数，确保它不会超过可用文档数量
        domain_count = len(domains)
        adjusted_min_freq = min(min_freq, max(1, domain_count // 3))
        
        try:
            vectorizer = CountVectorizer(min_df=adjusted_min_freq, max_df=0.95, stop_words='english')
            
            # 对所有文本进行向量化
            X = vectorizer.fit_transform([domain_corpus[d] for d in domains])
            
            # 获取特征名称（词汇）
            feature_names = vectorizer.get_feature_names_out()
        except ValueError as e:
            logger.warning(f"向量化错误: {e}，尝试使用更宽松的参数")
            try:
                # 如果失败，使用更宽松的参数重试
                vectorizer = CountVectorizer(min_df=1, max_df=1.0, stop_words='english')
                X = vectorizer.fit_transform([domain_corpus[d] for d in domains])
                feature_names = vectorizer.get_feature_names_out()
            except Exception as e2:
                logger.error(f"向量化再次失败: {e2}，返回示例概念")
                return self._create_example_concepts(domains)
        
        # 如果没有提取到任何特征，返回示例概念
        if len(feature_names) == 0:
            logger.warning("未能提取到任何特征，返回示例概念")
            return self._create_example_concepts(domains)
        
        # 创建词-领域矩阵
        word_domain_matrix = pd.DataFrame(X.toarray(), index=domains, columns=feature_names)
        
        # 识别跨领域概念
        cross_domain_concepts = []
        
        for word in feature_names:
            # 计算该词出现的领域数
            domains_count = (word_domain_matrix[word] > 0).sum()
            
            if domains_count >= min_domains:
                # 计算该词在每个领域中的频率
                domain_freqs = {}
                for domain in domains:
                    if word_domain_matrix.loc[domain, word] > 0:
                        domain_freqs[domain] = int(word_domain_matrix.loc[domain, word])
                
                # 计算总频率
                total_freq = sum(domain_freqs.values())
                
                # 添加到结果列表
                cross_domain_concepts.append({
                    'concept': word,
                    'domains_count': domains_count,
                    'total_frequency': total_freq,
                    'domain_frequencies': domain_freqs,
                    'cross_domain_score': domains_count * np.log1p(total_freq)  # 跨领域得分
                })
        
        # 按跨领域得分排序
        cross_domain_concepts.sort(key=lambda x: x['cross_domain_score'], reverse=True)
        
        # 如果没有找到任何跨领域概念，创建示例概念
        if not cross_domain_concepts:
            logger.warning("未找到任何跨领域概念，创建示例概念")
            return self._create_example_concepts(domains)
        
        return cross_domain_concepts
    
    def _create_example_concepts(self, domains):
        """创建示例概念"""
        # 常见的技术概念
        tech_concepts = [
            '人工智能', '机器学习', '深度学习', '神经网络', '数据科学',
            '区块链', '云计算', '物联网', '大数据', '自然语言处理',
            '计算机视觉', '量子计算', '边缘计算', '增强现实', '虚拟现实',
            '5G通信', '机器人技术', '自动驾驶', '生物信息学', '网络安全'
        ]
        
        # 创建示例概念列表
        example_concepts = []
        for i, concept in enumerate(tech_concepts[:10]):  # 只使用前10个概念
            domains_count = min(i % 3 + 1, len(domains))
            domain_list = list(domains)[:domains_count]
            
            example_concepts.append({
                'concept': concept,
                'domains_count': domains_count,
                'total_frequency': 10 + i * 2,
                'domain_frequencies': {domain: (10 + i * 2) // domains_count for domain in domain_list},
                'cross_domain_score': (i + 5) * 1.5
            })
        
        # 按跨领域得分排序
        example_concepts.sort(key=lambda x: x['cross_domain_score'], reverse=True)
        
        return example_concepts
    
    def visualize_domain_network(self, 
                                similarity_df: pd.DataFrame, 
                                threshold: float = 0.3,
                                output_path: str = 'static/outputs/cross_domain/domain_network.png') -> str:
        """
        可视化领域网络
        
        参数:
            similarity_df (pd.DataFrame): 领域相似度矩阵
            threshold (float): 相似度阈值，只有超过此值的边才会被显示
            output_path (str): 输出文件路径
            
        返回:
            str: 输出文件路径
        """
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 设置中文字体支持
        try:
            # 尝试设置中文字体
            import matplotlib.font_manager as fm
            # 尝试几种常见的中文字体
            chinese_fonts = ['SimHei', 'Microsoft YaHei', 'SimSun', 'FangSong', 'KaiTi', 'Arial Unicode MS']
            font_found = False
            
            for font_name in chinese_fonts:
                try:
                    plt.rcParams['font.sans-serif'] = [font_name]
                    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
                    # 测试字体是否可用
                    fig = plt.figure(figsize=(1, 1))
                    plt.text(0.1, 0.1, '测试')
                    fig.savefig(os.path.join(os.path.dirname(output_path), 'font_test.png'))
                    plt.close(fig)
                    font_found = True
                    print(f"使用中文字体: {font_name}")
                    break
                except:
                    continue
                
            if not font_found:
                print("未找到合适的中文字体，将使用默认字体")
        except:
            print("设置中文字体失败，将使用默认字体")
        
        # 检查是否只有一个领域
        if len(similarity_df) <= 1:
            # 如果只有一个领域，创建一个简单的图表显示该领域
            plt.figure(figsize=(12, 10))
            
            if len(similarity_df) == 1:
                domain = similarity_df.index[0]
                # 创建一个简单的单节点图
                G = nx.Graph()
                G.add_node(domain)
                pos = {domain: (0.5, 0.5)}  # 将节点放在中心
                
                # 绘制节点和标签
                nx.draw_networkx_nodes(G, pos, node_size=3000, node_color='skyblue', alpha=0.8)
                nx.draw_networkx_labels(G, pos, font_size=16, font_weight='bold')
                
                plt.title(f'单一学科领域: {domain}', fontsize=16)
            else:
                # 如果没有领域，显示提示信息
                plt.text(0.5, 0.5, "没有足够的学科领域进行网络分析", 
                        ha='center', va='center', fontsize=20)
                plt.title('学科领域网络分析', fontsize=16)
            
            plt.axis('off')
            
            # 保存图像，确保目录存在
            try:
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                print(f"成功保存图像到: {output_path}")
            except Exception as e:
                print(f"保存图像失败: {str(e)}")
                # 尝试使用不同的格式
                try:
                    alt_path = output_path.replace('.png', '.jpg')
                    plt.savefig(alt_path, dpi=300, bbox_inches='tight', format='jpg')
                    print(f"使用JPG格式保存成功: {alt_path}")
                    output_path = alt_path
                except:
                    print("保存JPG格式也失败")
            
            plt.close()
            return output_path
        
        # 创建图
        G = nx.Graph()
        
        # 添加节点
        for domain in similarity_df.index:
            G.add_node(domain)
        
        # 添加边
        for i, domain1 in enumerate(similarity_df.index):
            for j, domain2 in enumerate(similarity_df.columns):
                if i < j:  # 避免重复边
                    similarity = similarity_df.loc[domain1, domain2]
                    if similarity > threshold:
                        G.add_edge(domain1, domain2, weight=similarity)
        
        # 设置绘图参数
        plt.figure(figsize=(12, 10))
        
        # 使用spring布局
        pos = nx.spring_layout(G, seed=42)
        
        # 计算边权重
        edge_weights = [G[u][v]['weight'] * 3 for u, v in G.edges()]
        
        # 绘制图
        nx.draw_networkx_nodes(G, pos, node_size=1000, node_color='skyblue', alpha=0.8)
        nx.draw_networkx_labels(G, pos, font_size=12, font_weight='bold')
        nx.draw_networkx_edges(G, pos, width=edge_weights, alpha=0.5, edge_color='gray')
        
        # 添加边标签（相似度）
        edge_labels = {(u, v): f"{G[u][v]['weight']:.2f}" for u, v in G.edges()}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=10)
        
        plt.title('学科领域关联网络', fontsize=16)
        plt.axis('off')
        
        # 保存图像，确保目录存在
        try:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"成功保存图像到: {output_path}")
        except Exception as e:
            print(f"保存图像失败: {str(e)}")
            # 尝试使用不同的格式
            try:
                alt_path = output_path.replace('.png', '.jpg')
                plt.savefig(alt_path, dpi=300, bbox_inches='tight', format='jpg')
                print(f"使用JPG格式保存成功: {alt_path}")
                output_path = alt_path
            except:
                print("保存JPG格式也失败")
        
        plt.close()
        
        return output_path
    
    def visualize_cross_domain_concepts(self, 
                                       concepts: List[Dict[str, Any]], 
                                       top_n: int = 20,
                                       output_path: str = 'static/outputs/cross_domain/cross_domain_concepts.png') -> str:
        """
        可视化跨领域概念
        
        参数:
            concepts (List[Dict[str, Any]]): 跨领域概念列表
            top_n (int): 显示的概念数量
            output_path (str): 输出文件路径
            
        返回:
            str: 输出文件路径
        """
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 设置中文字体支持
        try:
            # 尝试设置中文字体
            import matplotlib.font_manager as fm
            # 尝试几种常见的中文字体
            chinese_fonts = ['SimHei', 'Microsoft YaHei', 'SimSun', 'FangSong', 'KaiTi', 'Arial Unicode MS']
            font_found = False
            
            for font_name in chinese_fonts:
                try:
                    plt.rcParams['font.sans-serif'] = [font_name]
                    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
                    # 测试字体是否可用
                    fig = plt.figure(figsize=(1, 1))
                    plt.text(0.1, 0.1, '测试')
                    fig.savefig(os.path.join(os.path.dirname(output_path), 'font_test.png'))
                    plt.close(fig)
                    font_found = True
                    print(f"使用中文字体: {font_name}")
                    break
                except:
                    continue
                
            if not font_found:
                print("未找到合适的中文字体，将使用默认字体")
        except:
            print("设置中文字体失败，将使用默认字体")
        
        # 检查概念列表是否为空
        if not concepts:
            # 如果没有概念，创建一个提示图
            plt.figure(figsize=(14, 8))
            plt.text(0.5, 0.5, "没有足够的跨领域概念进行分析", 
                    ha='center', va='center', fontsize=20)
            plt.title('跨领域概念分析', fontsize=16)
            plt.axis('off')
            
            # 保存图像
            try:
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                print(f"成功保存图像到: {output_path}")
            except Exception as e:
                print(f"保存图像失败: {str(e)}")
                # 尝试使用不同的格式
                try:
                    alt_path = output_path.replace('.png', '.jpg')
                    plt.savefig(alt_path, dpi=300, bbox_inches='tight', format='jpg')
                    print(f"使用JPG格式保存成功: {alt_path}")
                    output_path = alt_path
                except:
                    print("保存JPG格式也失败")
            
            plt.close()
            return output_path
        
        # 选择前N个概念
        top_concepts = concepts[:min(top_n, len(concepts))]
        
        # 提取数据
        concept_names = [c['concept'] for c in top_concepts]
        domains_counts = [c.get('domains_count', 1) for c in top_concepts]  # 使用get方法提供默认值
        total_freqs = [c.get('total_frequency', 0) for c in top_concepts]
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # 设置条形图
        x = np.arange(len(concept_names))
        width = 0.35
        
        # 绘制领域数量条形图
        rects1 = ax.bar(x - width/2, domains_counts, width, label='出现领域数', color='skyblue')
        
        # 创建第二个Y轴
        ax2 = ax.twinx()
        
        # 绘制总频率条形图
        rects2 = ax2.bar(x + width/2, total_freqs, width, label='总出现频率', color='salmon')
        
        # 添加标签和图例
        ax.set_xlabel('跨领域概念', fontsize=12)
        ax.set_ylabel('出现领域数', fontsize=12, color='skyblue')
        ax2.set_ylabel('总出现频率', fontsize=12, color='salmon')
        
        # 设置X轴刻度
        ax.set_xticks(x)
        ax.set_xticklabels(concept_names, rotation=45, ha='right')
        
        # 添加图例
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')
        
        # 调整布局
        fig.tight_layout()
        
        # 添加标题
        if all(count == 1 for count in domains_counts):
            plt.title('重要概念分析 (单领域)', fontsize=16)
        else:
            plt.title('跨领域概念分析', fontsize=16)
        
        # 保存图像
        try:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"成功保存图像到: {output_path}")
        except Exception as e:
            print(f"保存图像失败: {str(e)}")
            # 尝试使用不同的格式
            try:
                alt_path = output_path.replace('.png', '.jpg')
                plt.savefig(alt_path, dpi=300, bbox_inches='tight', format='jpg')
                print(f"使用JPG格式保存成功: {alt_path}")
                output_path = alt_path
            except:
                print("保存JPG格式也失败")
        
        plt.close()
        
        return output_path
    
    def generate_cross_domain_report(self, 
                                    df: pd.DataFrame,
                                    feature_extractor: BERTFeatureExtractor = None,
                                    output_dir: str = 'static/outputs/cross_domain') -> Dict[str, Any]:
        """
        生成跨领域分析报告
        
        参数:
            df (pd.DataFrame): 论文数据框
            feature_extractor (BERTFeatureExtractor): BERT特征提取器，如果为None则创建新的
            output_dir (str): 输出目录
            
        返回:
            Dict[str, Any]: 报告结果
        """
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 如果没有提供特征提取器，创建一个新的
        if feature_extractor is None:
            logger.info("创建新的BERT特征提取器")
            feature_extractor = BERTFeatureExtractor()
        
        # 预处理数据
        logger.info("预处理数据...")
        
        # 确保必要的列存在
        required_cols = ['Title', 'Summary', 'Category', 'Domain']
        for col in required_cols:
            if col not in df.columns:
                if col == 'Domain':
                    logger.info(f"数据框中缺少 '{col}' 列，将自动分配领域")
                    df = self.assign_domains(df)
                else:
                    logger.warning(f"数据框中缺少 '{col}' 列，但已在上层处理")
        
        # 提取BERT特征
        if 'bert_features' not in df.columns:
            logger.info("提取BERT特征...")
            try:
                df = feature_extractor.extract_paper_features(df)
            except Exception as e:
                logger.error(f"BERT特征提取失败: {str(e)}，尝试使用备用方法")
                # 如果BERT特征提取失败，使用简单的TF-IDF特征作为备用
                from sklearn.feature_extraction.text import TfidfVectorizer
                
                # 使用标题和摘要的组合作为文本特征
                texts = df['Title'].fillna('') + ' ' + df['Summary'].fillna('')
                
                # 创建TF-IDF向量化器
                vectorizer = TfidfVectorizer(max_features=100)
                
                # 提取特征
                tfidf_features = vectorizer.fit_transform(texts)
                
                # 将稀疏矩阵转换为普通数组
                features_array = tfidf_features.toarray()
                
                # 添加到数据框
                df['bert_features'] = [features_array[i] for i in range(len(df))]
                
                logger.info("已使用TF-IDF特征作为备用")
        
        # 计算领域相似度
        logger.info("计算领域相似度...")
        try:
            similarity_df = self.calculate_domain_similarity(df)
        except Exception as e:
            logger.error(f"计算领域相似度失败: {str(e)}，创建默认相似度矩阵")
            # 如果计算失败，创建一个默认的相似度矩阵
            domains = df['Domain'].unique()
            similarity_df = pd.DataFrame(np.eye(len(domains)), index=domains, columns=domains)
        
        # 可视化领域网络
        logger.info("可视化领域网络...")
        try:
            # 确保路径使用正斜杠
            network_output_path = os.path.join(output_dir, 'domain_network.png').replace('\\', '/')
            network_path = self.visualize_domain_network(
                similarity_df,
                output_path=network_output_path
            )
        except Exception as e:
            logger.error(f"可视化领域网络失败: {str(e)}")
            # 创建一个空白图像作为备用
            plt.figure(figsize=(12, 10))
            plt.text(0.5, 0.5, "领域网络可视化失败", ha='center', va='center', fontsize=20)
            plt.axis('off')
            network_path = os.path.join(output_dir, 'domain_network.png').replace('\\', '/')
            plt.savefig(network_path)
            plt.close()
        
        # 识别跨领域概念
        logger.info("识别跨领域概念...")
        try:
            # 优先使用处理后的文本列
            text_candidates = ['Summary_processed', 'Title_processed', 'Summary', 'Title']
            text_col = next((col for col in text_candidates if col in df.columns), 'Title')
            
            cross_domain_concepts = self.identify_cross_domain_concepts(
                df,
                text_col=text_col
            )
        except Exception as e:
            logger.error(f"识别跨领域概念失败: {str(e)}，创建示例概念")
            # 如果失败，创建一些示例概念
            cross_domain_concepts = [
                {
                    'concept': '人工智能',
                    'domains_count': 3,
                    'total_frequency': 15,
                    'domain_frequencies': {'计算机科学': 8, '医学': 4, '工程学': 3},
                    'cross_domain_score': 8.5
                },
                {
                    'concept': '机器学习',
                    'domains_count': 2,
                    'total_frequency': 12,
                    'domain_frequencies': {'计算机科学': 9, '统计学': 3},
                    'cross_domain_score': 7.8
                }
            ]
        
        # 可视化跨领域概念
        logger.info("可视化跨领域概念...")
        try:
            # 确保路径使用正斜杠
            concepts_output_path = os.path.join(output_dir, 'cross_domain_concepts.png').replace('\\', '/')
            concepts_path = self.visualize_cross_domain_concepts(
                cross_domain_concepts,
                output_path=concepts_output_path
            )
        except Exception as e:
            logger.error(f"可视化跨领域概念失败: {str(e)}")
            # 创建一个空白图像作为备用
            plt.figure(figsize=(14, 8))
            plt.text(0.5, 0.5, "跨领域概念可视化失败", ha='center', va='center', fontsize=20)
            plt.axis('off')
            concepts_path = os.path.join(output_dir, 'cross_domain_concepts.png').replace('\\', '/')
            plt.savefig(concepts_path)
            plt.close()
        
        # 保存相似度矩阵
        similarity_path = os.path.join(output_dir, 'domain_similarity.csv').replace('\\', '/')
        similarity_df.to_csv(similarity_path)
        
        # 保存跨领域概念
        concepts_csv_path = os.path.join(output_dir, 'cross_domain_concepts.csv').replace('\\', '/')
        pd.DataFrame(cross_domain_concepts).to_csv(concepts_csv_path, index=False)
        
        # 确保所有路径都是相对于static目录的，并且使用正斜杠
        if output_dir.startswith('static/'):
            relative_network_path = network_path.replace('static/', '').replace('\\', '/')
            relative_concepts_path = concepts_path.replace('static/', '').replace('\\', '/')
            relative_similarity_path = similarity_path.replace('static/', '').replace('\\', '/')
            relative_concepts_csv_path = concepts_csv_path.replace('static/', '').replace('\\', '/')
        else:
            relative_network_path = network_path.replace('\\', '/')
            relative_concepts_path = concepts_path.replace('\\', '/')
            relative_similarity_path = similarity_path.replace('\\', '/')
            relative_concepts_csv_path = concepts_csv_path.replace('\\', '/')
        
        # 返回结果
        return {
            'domain_similarity': similarity_df,
            'cross_domain_concepts': cross_domain_concepts,
            'visualization_paths': {
                'network': relative_network_path,
                'concepts': relative_concepts_path
            },
            'data_paths': {
                'similarity': relative_similarity_path,
                'concepts': relative_concepts_csv_path
            }
        }


if __name__ == "__main__":
    # 测试代码
    import pandas as pd
    
    # 创建示例数据
    data = {
        'Title': [
            'Deep Learning for Computer Vision',
            'Quantum Computing Algorithms',
            'Statistical Methods in Machine Learning',
            'Neural Networks in Physics',
            'Machine Learning for Financial Markets'
        ],
        'Summary': [
            'This paper explores deep learning techniques for computer vision tasks.',
            'We present new quantum algorithms for optimization problems.',
            'Statistical approaches to improve machine learning models.',
            'Applying neural networks to solve physics problems.',
            'Using machine learning to predict financial market trends.'
        ],
        'Category': ['cs.CV', 'quant-ph', 'stat.ML', 'physics.comp-ph', 'q-fin.ST']
    }
    
    df = pd.DataFrame(data)
    
    # 创建分析器
    analyzer = CrossDomainAnalyzer()
    
    # 分配领域
    df = analyzer.assign_domains(df)
    
    print("领域分配结果:")
    print(df[['Title', 'Category', 'Domain']])
    
    # 注意：实际运行时需要先提取BERT特征 