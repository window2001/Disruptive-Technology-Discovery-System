"""
增强版颠覆性技术检测模块
基于BERT特征和跨领域分析的颠覆性技术识别
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Union, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import logging
import re
import json
from collections import Counter
from tqdm import tqdm
import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from PIL import Image, ImageDraw, ImageFont

# 导入自定义模块
from bert_feature_extraction import BERTFeatureExtractor
from cross_domain_analyzer import CrossDomainAnalyzer
from disruptive_tech_detection import TextPreprocessor

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EnhancedDisruptiveTechDetector:
    """增强版颠覆性技术检测器"""
    
    def __init__(self):
        """初始化增强版颠覆性技术检测器"""
        # 创建BERT特征提取器
        self.bert_extractor = None  # 延迟初始化，避免不必要的内存占用
        
        # 创建跨领域分析器
        self.cross_domain_analyzer = CrossDomainAnalyzer()
        
        # 创建文本预处理器
        self.text_preprocessor = TextPreprocessor()
        
        # 创建输出目录
        os.makedirs('static/outputs/disruptive', exist_ok=True)
        os.makedirs('static/outputs/figures', exist_ok=True)
    
    def _lazy_init_bert(self):
        """延迟初始化BERT模型"""
        if self.bert_extractor is None:
            logger.info("初始化BERT特征提取器...")
            try:
                # 首先尝试正常加载
                self.bert_extractor = BERTFeatureExtractor()
            except Exception as e:
                logger.warning(f"BERT模型加载失败: {str(e)}，将使用离线模式")
                # 如果失败，使用离线模式
                self.bert_extractor = BERTFeatureExtractor(offline_mode=True)
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        预处理数据
        
        参数:
            df (pd.DataFrame): 输入数据框
            
        返回:
            pd.DataFrame: 处理后的数据框
        """
        # 复制数据框
        df_processed = df.copy()
        
        # 文本预处理
        text_columns = ['Title', 'Summary']
        for col in text_columns:
            if col in df.columns:
                df_processed[f'{col}_processed'] = df[col].apply(self.text_preprocessor.preprocess)
        
        # 确保有年份列
        if 'Year' not in df_processed.columns and 'Published' in df_processed.columns:
            try:
                df_processed['Year'] = pd.to_datetime(df_processed['Published']).dt.year
            except Exception as e:
                logger.warning(f"无法从Published列提取年份: {str(e)}")
                # 尝试从字符串中提取年份
                def extract_year(date_str):
                    if not isinstance(date_str, str):
                        return None
                    match = re.search(r'20\d{2}|19\d{2}', date_str)
                    return int(match.group(0)) if match else None
                
                df_processed['Year'] = df_processed['Published'].apply(extract_year)
        
        # 分配领域
        if 'Domain' not in df_processed.columns:
            logger.info("数据框中缺少Domain列，尝试分配学科领域")
            if 'Category' in df_processed.columns:
                # 使用Category列分配领域
                logger.info("使用Category列分配领域")
                df_processed = self.cross_domain_analyzer.assign_domains(df_processed)
            else:
                # 如果没有Category列，尝试从文本内容提取领域
                logger.info("尝试从文本内容提取领域")
                # 预定义的学科领域关键词映射
                domain_keywords = {
                    "计算机科学": ["computer science", "machine learning", "deep learning", "neural network", 
                                "artificial intelligence", "ai ", "algorithm", "programming", "software", 
                                "data science", "nlp", "natural language", "computer vision", "cv "],
                    "物理学": ["physics", "quantum", "particle", "relativity", "mechanics", "thermodynamics"],
                    "数学": ["mathematics", "algebra", "geometry", "calculus", "theorem", "mathematical"],
                    "生物学": ["biology", "genomics", "cell", "molecular", "organism", "protein"],
                    "医学": ["medical", "medicine", "disease", "health", "clinical", "patient", "doctor"],
                    "化学": ["chemistry", "chemical", "molecule", "compound", "reaction", "bond"],
                    "工程学": ["engineering", "system", "design", "control", "mechanical", "electrical"],
                    "经济学": ["economics", "economic", "market", "finance", "monetary", "investment"],
                    "社会学": ["sociology", "social", "society", "community", "cultural"],
                    "心理学": ["psychology", "cognitive", "behavior", "mental", "emotion"],
                    "地球科学": ["geology", "earth", "climate", "geographical", "atmosphere"]
                }
                
                # 确定要使用的内容列
                content_col = None
                if 'Summary' in df_processed.columns and df_processed['Summary'].notna().sum() > 0:
                    content_col = 'Summary'
                elif 'Title' in df_processed.columns:
                    content_col = 'Title'
                else:
                    # 尝试使用处理后的列
                    if 'Summary_processed' in df_processed.columns:
                        content_col = 'Summary_processed'
                    elif 'Title_processed' in df_processed.columns:
                        content_col = 'Title_processed'
                    else:
                        logger.warning("找不到合适的文本列用于领域分配")
                        df_processed['Domain'] = "未知"
                        return df_processed
                
                # 为每个文档分配领域
                domains = []
                for text in df_processed[content_col].fillna(''):
                    if not isinstance(text, str):
                        domains.append("未知")
                        continue
                        
                    text = text.lower()
                    found_domain = False
                    for domain, keywords in domain_keywords.items():
                        for keyword in keywords:
                            if keyword in text:
                                domains.append(domain)
                                found_domain = True
                                break
                        if found_domain:
                            break
                    
                    if not found_domain:
                        domains.append("计算机科学")  # 默认领域
                
                df_processed['Domain'] = domains
                logger.info(f"已从文本内容分配领域，共 {len(set(domains))} 个不同领域")
        
        return df_processed
    
    def extract_bert_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        提取BERT特征
        
        参数:
            df (pd.DataFrame): 输入数据框
            
        返回:
            pd.DataFrame: 添加了BERT特征的数据框
        """
        # 延迟初始化BERT
        self._lazy_init_bert()
        
        # 提取特征
        return self.bert_extractor.extract_paper_features(df)
    
    def calculate_term_growth_rates(self, 
                                   df: pd.DataFrame, 
                                   time_column: str = 'Year',
                                   text_column: str = 'Title_processed') -> Dict[str, Dict[str, Any]]:
        """
        计算术语增长率
        
        参数:
            df (pd.DataFrame): 输入数据框
            time_column (str): 时间列名
            text_column (str): 文本列名
            
        返回:
            Dict[str, Dict[str, Any]]: 术语增长率字典
        """
        if time_column not in df.columns:
            raise ValueError(f"数据框中缺少时间列 '{time_column}'")
            
        if text_column not in df.columns:
            raise ValueError(f"数据框中缺少文本列 '{text_column}'")
        
        # 按年份分组
        year_groups = df.groupby(time_column)
        
        # 获取年份列表并排序
        years = sorted(df[time_column].unique())
        if len(years) < 2:
            logger.warning("数据中只有一个年份，无法计算增长率")
            return {}
        
        # 计算每年的术语频率
        year_term_freq = {}
        all_terms = set()
        
        for year, group in year_groups:
            # 合并该年份的所有文本
            text = ' '.join(group[text_column].fillna(''))
            
            # 分词
            terms = text.split()
            
            # 计算词频
            term_freq = Counter(terms)
            
            # 存储结果
            year_term_freq[year] = term_freq
            all_terms.update(term_freq.keys())
        
        # 计算增长率
        term_growth = {}
        
        for term in all_terms:
            # 获取该术语在每年的频率
            freq_by_year = {year: year_term_freq[year].get(term, 0) for year in years}
            
            # 计算总频率
            total_freq = sum(freq_by_year.values())
            
            # 如果总频率太低，跳过
            if total_freq < 3:
                continue
            
            # 计算增长率
            growth_rates = []
            for i in range(1, len(years)):
                prev_freq = max(1, freq_by_year[years[i-1]])  # 避免除以零
                curr_freq = freq_by_year[years[i]]
                growth_rate = (curr_freq - prev_freq) / prev_freq
                growth_rates.append(growth_rate)
            
            # 计算平均增长率
            avg_growth_rate = np.mean(growth_rates) if growth_rates else 0
            
            # 计算最近增长率（最后两年）
            recent_growth_rate = growth_rates[-1] if growth_rates else 0
            
            # 存储结果
            term_growth[term] = {
                'term': term,
                'freq_by_year': freq_by_year,
                'total_freq': total_freq,
                'avg_growth_rate': avg_growth_rate,
                'recent_growth_rate': recent_growth_rate,
                'growth_score': recent_growth_rate * np.log1p(total_freq)  # 增长得分
            }
        
        return term_growth
    
    def calculate_term_novelty(self, 
                              df: pd.DataFrame,
                              text_column: str = 'Title_processed') -> Dict[str, Dict[str, Any]]:
        """
        计算术语新颖性
        
        参数:
            df (pd.DataFrame): 输入数据框
            text_column (str): 文本列名
            
        返回:
            Dict[str, Dict[str, Any]]: 术语新颖性字典
        """
        if text_column not in df.columns:
            raise ValueError(f"数据框中缺少文本列 '{text_column}'")
        
        # 创建TF-IDF向量化器
        vectorizer = TfidfVectorizer(min_df=3, max_df=0.9)
        
        # 转换文本
        X = vectorizer.fit_transform(df[text_column].fillna(''))
        
        # 获取特征名称（术语）
        feature_names = vectorizer.get_feature_names_out()
        
        # 计算每个术语的平均TF-IDF值
        tfidf_means = X.mean(axis=0).A1
        
        # 计算新颖性得分
        term_novelty = {}
        
        for idx, term in enumerate(feature_names):
            # 获取该术语的TF-IDF值
            tfidf_value = tfidf_means[idx]
            
            # 计算该术语出现的文档数
            doc_count = (X[:, idx] > 0).sum()
            
            # 存储结果
            term_novelty[term] = {
                'term': term,
                'tfidf_value': tfidf_value,
                'doc_count': int(doc_count),
                'novelty_score': tfidf_value * np.log1p(doc_count)  # 新颖性得分
            }
        
        return term_novelty
    
    def calculate_cross_domain_impact(self, 
                                     df: pd.DataFrame,
                                     text_column: str = 'Title_processed',
                                     domain_column: str = 'Domain') -> Dict[str, Dict[str, Any]]:
        """
        计算术语的跨领域影响
        
        参数:
            df (pd.DataFrame): 输入数据框
            text_column (str): 文本列名
            domain_column (str): 领域列名
            
        返回:
            Dict[str, Dict[str, Any]]: 术语跨领域影响字典
        """
        if text_column not in df.columns:
            raise ValueError(f"数据框中缺少文本列 '{text_column}'")
            
        # 检查是否有领域列，如果没有则自动分配
        df_processed = df.copy()
        if domain_column not in df_processed.columns:
            logger.info(f"数据框中缺少领域列 '{domain_column}'，自动分配领域")
            # 检查是否有Category列，如果有则使用它来分配领域
            if 'Category' in df_processed.columns:
                df_processed = self.cross_domain_analyzer.assign_domains(df_processed)
            else:
                # 如果没有Category列，尝试从文本内容提取领域
                logger.info("尝试从文本内容提取领域")
                # 预定义的学科领域关键词映射
                domain_keywords = {
                    "计算机科学": ["computer science", "machine learning", "deep learning", "neural network", 
                                "artificial intelligence", "ai ", "algorithm", "programming", "software", 
                                "data science", "nlp", "natural language", "computer vision", "cv "],
                    "物理学": ["physics", "quantum", "particle", "relativity", "mechanics", "thermodynamics"],
                    "数学": ["mathematics", "algebra", "geometry", "calculus", "theorem", "mathematical"],
                    "生物学": ["biology", "genomics", "cell", "molecular", "organism", "protein"],
                    "医学": ["medical", "medicine", "disease", "health", "clinical", "patient", "doctor"],
                    "化学": ["chemistry", "chemical", "molecule", "compound", "reaction", "bond"],
                    "工程学": ["engineering", "system", "design", "control", "mechanical", "electrical"],
                    "经济学": ["economics", "economic", "market", "finance", "monetary", "investment"],
                    "社会学": ["sociology", "social", "society", "community", "cultural"],
                    "心理学": ["psychology", "cognitive", "behavior", "mental", "emotion"],
                    "地球科学": ["geology", "earth", "climate", "geographical", "atmosphere"]
                }
                
                # 确定要使用的内容列
                content_col = None
                if 'Summary' in df_processed.columns and df_processed['Summary'].notna().sum() > 0:
                    content_col = 'Summary'
                elif 'Title' in df_processed.columns:
                    content_col = 'Title'
                else:
                    content_col = text_column
                
                # 为每个文档分配领域
                domains = []
                for text in df_processed[content_col].fillna(''):
                    if not isinstance(text, str):
                        domains.append("未知")
                        continue
                        
                    text = text.lower()
                    found_domain = False
                    for domain, keywords in domain_keywords.items():
                        for keyword in keywords:
                            if keyword in text:
                                domains.append(domain)
                                found_domain = True
                                break
                        if found_domain:
                            break
                    
                    if not found_domain:
                        domains.append("计算机科学")  # 默认领域
                
                df_processed[domain_column] = domains
                logger.info(f"已从文本内容分配领域，共 {len(set(domains))} 个不同领域")
        
        # 识别跨领域概念
        cross_domain_concepts = self.cross_domain_analyzer.identify_cross_domain_concepts(
            df_processed,
            text_col=text_column,
            domain_col=domain_column
        )
        
        # 转换为字典格式
        term_cross_domain = {}
        
        for concept in cross_domain_concepts:
            term = concept['concept']
            term_cross_domain[term] = {
                'term': term,
                'domains_count': concept['domains_count'],
                'total_frequency': concept['total_frequency'],
                'domain_frequencies': concept.get('domain_frequencies', {}),
                'cross_domain_score': concept['cross_domain_score']
            }
        
        return term_cross_domain
    
    def detect_disruptive_technologies(self, 
                                      df: pd.DataFrame,
                                      algorithm: str = 'comprehensive',
                                      top_n: int = 10,
                                      min_growth_rate: float = 0.2) -> List[Dict[str, Any]]:
        """
        检测颠覆性技术
        
        参数:
            df (pd.DataFrame): 输入数据框
            algorithm (str): 算法类型，可选 'comprehensive', 'growth_based', 'novelty_based', 'cross_domain'
            top_n (int): 返回结果数量
            min_growth_rate (float): 最小增长率阈值
            
        返回:
            List[Dict[str, Any]]: 颠覆性技术候选列表
        """
        # 预处理数据
        logger.info("预处理数据...")
        df_processed = self.preprocess_data(df)
        
        # 提取BERT特征（如果需要）
        if algorithm in ['comprehensive', 'cross_domain']:
            logger.info("提取BERT特征...")
            try:
                df_processed = self.extract_bert_features(df_processed)
            except Exception as e:
                logger.warning(f"BERT特征提取失败: {str(e)}，使用TF-IDF特征作为备用")
                # 如果BERT特征提取失败，使用简单的TF-IDF特征作为备用
                from sklearn.feature_extraction.text import TfidfVectorizer
                
                # 使用标题和摘要的组合作为文本特征
                text_col = 'Title_processed' if 'Title_processed' in df_processed.columns else 'Title'
                texts = df_processed[text_col].fillna('')
                
                # 创建TF-IDF向量化器
                vectorizer = TfidfVectorizer(max_features=100)
                
                # 提取特征
                tfidf_features = vectorizer.fit_transform(texts)
                
                # 将稀疏矩阵转换为普通数组
                features_array = tfidf_features.toarray()
                
                # 添加到数据框
                df_processed['bert_features'] = [features_array[i] for i in range(len(df_processed))]
                
                logger.info("已使用TF-IDF特征作为备用")
        
        # 计算术语增长率
        logger.info("计算术语增长率...")
        term_growth = self.calculate_term_growth_rates(df_processed)
        
        # 尝试获取领域信息
        domain_info = {}
        if 'Domain' in df_processed.columns:
            # 统计每个术语在不同领域的出现次数
            text_col = 'Title_processed' if 'Title_processed' in df_processed.columns else 'Title'
            domain_groups = df_processed.groupby('Domain')
            
            for domain, group in domain_groups:
                text = ' '.join(group[text_col].fillna(''))
                terms = text.split()
                term_counts = Counter(terms)
                
                for term, count in term_counts.items():
                    if term not in domain_info:
                        domain_info[term] = {}
                    domain_info[term][domain] = count
        
        # 根据算法类型选择不同的评分方法
        if algorithm == 'growth_based':
            # 仅基于增长率评分
            candidates = [
                {
                    'tech_id': f"tech_{i}",
                    'id': f"tech_{i}",  # 添加id字段
                    'term': data['term'],
                    'name': data['term'],  # 添加name字段
                    'growth_rate': data['recent_growth_rate'],
                    'total_frequency': data['total_freq'],
                    'score': data['growth_score'],
                    'freq_by_year': data['freq_by_year'],
                    'yearly_counts': data['freq_by_year'],  # 兼容两个字段名
                    'domains': list(domain_info.get(data['term'], {}).keys()) or ["未知领域"]  # 添加domains字段
                }
                for i, (term, data) in enumerate(term_growth.items())
                if data['recent_growth_rate'] >= min_growth_rate
            ]
            
        elif algorithm == 'novelty_based':
            # 计算术语新颖性
            logger.info("计算术语新颖性...")
            term_novelty = self.calculate_term_novelty(df_processed)
            
            # 基于新颖性评分
            candidates = [
                {
                    'tech_id': f"tech_{i}",
                    'id': f"tech_{i}",  # 添加id字段
                    'term': data['term'],
                    'name': data['term'],  # 添加name字段
                    'novelty': data['tfidf_value'],
                    'doc_count': data['doc_count'],
                    'score': data['novelty_score'],
                    'growth_rate': term_growth.get(data['term'], {}).get('recent_growth_rate', 0),
                    'yearly_counts': term_growth.get(data['term'], {}).get('freq_by_year', {}),  # 添加yearly_counts字段
                    'domains': list(domain_info.get(data['term'], {}).keys()) or ["未知领域"]  # 添加domains字段
                }
                for i, (term, data) in enumerate(term_novelty.items())
                if term in term_growth
            ]
            
        elif algorithm == 'cross_domain':
            # 计算跨领域影响
            logger.info("计算跨领域影响...")
            try:
                term_cross_domain = self.calculate_cross_domain_impact(df_processed)
                
                # 基于跨领域影响评分
                candidates = [
                    {
                        'tech_id': f"tech_{i}",
                        'id': f"tech_{i}",  # 添加id字段
                        'term': data['term'],
                        'name': data['term'],  # 添加name字段
                        'domains_count': data['domains_count'],
                        'total_frequency': data['total_frequency'],
                        'score': data['cross_domain_score'],
                        'growth_rate': term_growth.get(data['term'], {}).get('recent_growth_rate', 0),
                        'yearly_counts': term_growth.get(data['term'], {}).get('freq_by_year', {}),  # 添加yearly_counts字段
                        'domains': list(data.get('domain_frequencies', {}).keys()) or ["未知领域"]  # 添加domains字段
                    }
                    for i, (term, data) in enumerate(term_cross_domain.items())
                    if term in term_growth
                ]
            except Exception as e:
                logger.error(f"跨领域影响计算失败: {str(e)}，回退到基于增长率的算法")
                # 回退到基于增长率的算法
                candidates = [
                    {
                        'tech_id': f"tech_{i}",
                        'id': f"tech_{i}",  # 添加id字段
                        'term': data['term'],
                        'name': data['term'],  # 添加name字段
                        'growth_rate': data['recent_growth_rate'],
                        'total_frequency': data['total_freq'],
                        'score': data['growth_score'],
                        'yearly_counts': data['freq_by_year'],  # 添加yearly_counts字段
                        'domains': list(domain_info.get(data['term'], {}).keys()) or ["未知领域"]  # 添加domains字段
                    }
                    for i, (term, data) in enumerate(term_growth.items())
                    if data['recent_growth_rate'] >= min_growth_rate
                ]
            
        else:  # comprehensive
            # 计算术语新颖性
            logger.info("计算术语新颖性...")
            try:
                term_novelty = self.calculate_term_novelty(df_processed)
            except Exception as e:
                logger.warning(f"术语新颖性计算失败: {str(e)}，使用空字典")
                term_novelty = {}
            
            # 计算跨领域影响
            logger.info("计算跨领域影响...")
            try:
                term_cross_domain = self.calculate_cross_domain_impact(df_processed)
            except Exception as e:
                logger.warning(f"跨领域影响计算失败: {str(e)}，使用空字典")
                term_cross_domain = {}
            
            # 综合评分
            candidates = []
            
            for i, (term, growth_data) in enumerate(term_growth.items()):
                # 获取新颖性数据
                novelty_data = term_novelty.get(term, {
                    'novelty_score': 0,
                    'tfidf_value': 0,
                    'doc_count': 0
                })
                
                # 获取跨领域影响数据
                cross_domain_data = term_cross_domain.get(term, {
                    'cross_domain_score': 0,
                    'domains_count': 1,
                    'total_frequency': growth_data['total_freq'],
                    'domain_frequencies': {}
                })
                
                # 计算综合得分
                growth_score = growth_data['growth_score']
                novelty_score = novelty_data.get('novelty_score', 0)
                cross_domain_score = cross_domain_data.get('cross_domain_score', 0)
                
                # 归一化得分
                max_growth = 10  # 根据实际情况调整
                max_novelty = 5  # 根据实际情况调整
                max_cross_domain = 20  # 根据实际情况调整
                
                norm_growth = min(1.0, growth_score / max_growth)
                norm_novelty = min(1.0, novelty_score / max_novelty)
                norm_cross_domain = min(1.0, cross_domain_score / max_cross_domain)
                
                # 如果跨领域分析失败，调整权重
                if not term_cross_domain:
                    # 只使用增长率和新颖性
                    combined_score = 0.6 * norm_growth + 0.4 * norm_novelty
                else:
                    # 综合得分 (可以调整权重)
                    combined_score = (
                        0.4 * norm_growth + 
                        0.3 * norm_novelty + 
                        0.3 * norm_cross_domain
                    )
                
                # 获取领域信息
                domains = list(cross_domain_data.get('domain_frequencies', {}).keys())
                if not domains:
                    domains = list(domain_info.get(term, {}).keys())
                if not domains:
                    domains = ["未知领域"]
                
                # 只有增长率超过阈值的术语才考虑
                if growth_data['recent_growth_rate'] >= min_growth_rate:
                    candidates.append({
                        'tech_id': f"tech_{i}",
                        'id': f"tech_{i}",  # 添加id字段
                        'term': term,
                        'name': term,  # 添加name字段
                        'growth_rate': growth_data['recent_growth_rate'],
                        'novelty': novelty_data.get('tfidf_value', 0),
                        'domains_count': cross_domain_data.get('domains_count', 1),
                        'total_frequency': growth_data['total_freq'],
                        'score': combined_score,
                        'growth_score': norm_growth,
                        'novelty_score': norm_novelty,
                        'cross_domain_score': norm_cross_domain,
                        'yearly_counts': growth_data['freq_by_year'],
                        'domains': domains  # 添加domains字段
                    })
        
        # 按得分排序
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        # 确保每个候选技术都有必要的字段
        for candidate in candidates:
            # 确保有名称字段
            if 'name' not in candidate and 'term' in candidate:
                candidate['name'] = candidate['term']
                
            # 确保有ID字段
            if 'id' not in candidate and 'tech_id' in candidate:
                candidate['id'] = candidate['tech_id']
            elif 'id' not in candidate:
                candidate['id'] = f"tech_{candidates.index(candidate)}"
                
            # 确保有domains字段
            if 'domains' not in candidate or not candidate['domains']:
                candidate['domains'] = ["未知领域"]
                
            # 确保growth_rate是浮点数
            if 'growth_rate' in candidate and not isinstance(candidate['growth_rate'], (float, int)):
                try:
                    candidate['growth_rate'] = float(candidate['growth_rate'])
                except:
                    candidate['growth_rate'] = 0.0
        
        # 返回前N个结果
        return candidates[:top_n]
    
    def generate_visualizations(self, candidates: List[Dict[str, Any]]) -> Dict[str, str]:
        """
        为颠覆性技术候选生成可视化
        
        参数:
            candidates (List[Dict[str, Any]]): 颠覆性技术候选列表
            
        返回:
            Dict[str, str]: 可视化文件路径字典
        """
        # 检查是否有候选技术
        if not candidates or len(candidates) == 0:
            print("警告：没有候选技术可以生成可视化")
            return {
                "score_chart": "static/outputs/disruptive/default_score_chart.png",
                "growth_chart": "static/outputs/disruptive/default_growth_chart.png",
                "radar_chart": "static/outputs/disruptive/default_radar_chart.png"
            }
        
        # 设置全局字体参数以正确显示中文
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        plt.rcParams['savefig.dpi'] = 300  # 提高保存图片的DPI
        plt.rcParams['figure.autolayout'] = True  # 自动调整布局
        
        # 确保输出目录存在
        output_dir = 'static/outputs/disruptive'
        os.makedirs(output_dir, exist_ok=True)
        
        # 创建可视化
        vis_paths = {}
        
        # 1. 评分对比图
        try:
            score_chart_path = self._plot_score_comparison(candidates)
            if score_chart_path and os.path.exists(score_chart_path):
                vis_paths['score_chart'] = score_chart_path
                print(f"评分对比图已保存: {score_chart_path}")
            else:
                default_path = "static/outputs/disruptive/default_score_chart.png"
                vis_paths['score_chart'] = default_path
                self._generate_default_chart("score_chart")
                print(f"使用默认评分对比图: {default_path}")
        except Exception as e:
            print(f"生成评分对比图失败: {e}")
            default_path = "static/outputs/disruptive/default_score_chart.png"
            vis_paths['score_chart'] = default_path
            self._generate_default_chart("score_chart")
        
        # 2. 增长趋势图
        try:
            growth_chart_path = self._plot_growth_trends(candidates)
            if growth_chart_path and os.path.exists(growth_chart_path):
                vis_paths['growth_chart'] = growth_chart_path
                print(f"增长趋势图已保存: {growth_chart_path}")
            else:
                default_path = "static/outputs/disruptive/default_growth_chart.png"
                vis_paths['growth_chart'] = default_path
                self._generate_default_chart("growth_chart")
                print(f"使用默认增长趋势图: {default_path}")
        except Exception as e:
            print(f"生成增长趋势图失败: {e}")
            default_path = "static/outputs/disruptive/default_growth_chart.png"
            vis_paths['growth_chart'] = default_path
            self._generate_default_chart("growth_chart")
        
        # 3. 雷达图
        try:
            # 确保路径正确格式化
            radar_chart_path = 'static/outputs/disruptive/radar_chart.png'
            
            # 生成雷达图
            plt.figure(figsize=(10, 8))
            
            # 定义维度
            categories = ['综合评分', '增长率', '新颖性', '跨领域影响', '技术重要性']
            N = len(categories)
            
            # 为雷达图创建角度
            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            angles += angles[:1]  # 闭合雷达图
            
            # 绘制网格和标签
            ax = plt.subplot(111, polar=True)
            plt.xticks(angles[:-1], categories, fontsize=12)
            
            # 绘制前5个候选技术的雷达图
            for i, candidate in enumerate(candidates[:5]):
                # 生成该技术的评分
                values = [
                    candidate['score'] * 10,  # 综合评分
                    min(candidate['growth_rate'] * 20, 10),  # 增长率
                    candidate.get('novelty', 0.5) * 10,  # 新颖性
                    candidate.get('cross_domain_score', 0.5) * 10,  # 跨领域影响
                    candidate.get('topic_score', 0.5) * 10  # 技术重要性
                ]
                values += values[:1]  # 闭合雷达图
                
                # 绘制
                ax.plot(angles, values, linewidth=2, label=candidate['term'])
                ax.fill(angles, values, alpha=0.1)
            
            # 设置y轴范围
            ax.set_ylim(0, 10)
            
            # 添加图例
            plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
            
            plt.title('颠覆性技术评分维度分析', fontsize=15, y=1.1)
            plt.tight_layout()
            
            # 保存图表
            plt.savefig(radar_chart_path, bbox_inches='tight', facecolor='white')
            plt.close()
            
            # 检查文件是否保存成功
            if os.path.exists(radar_chart_path):
                vis_paths['radar_chart'] = radar_chart_path
                print(f"雷达图已保存: {radar_chart_path}")
            else:
                default_path = "static/outputs/disruptive/default_radar_chart.png"
                vis_paths['radar_chart'] = default_path
                self._generate_default_chart("radar_chart")
                print(f"使用默认雷达图: {default_path}")
        except Exception as e:
            print(f"生成雷达图失败: {e}")
            default_path = "static/outputs/disruptive/default_radar_chart.png"
            vis_paths['radar_chart'] = default_path
            self._generate_default_chart("radar_chart")
        
        return vis_paths
    
    def _generate_default_chart(self, chart_type):
        """生成默认图表，用于处理图表生成失败的情况"""
        # 确保输出目录存在
        output_dir = 'static/outputs/disruptive'
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置中文字体
        try:
            # 尝试使用多种中文字体，适配不同操作系统
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans', 'sans-serif']
            plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
            plt.rcParams['savefig.dpi'] = 300  # 提高保存图片的DPI
            plt.rcParams['figure.autolayout'] = True  # 自动调整布局
        except Exception as e:
            print(f"设置字体时出错: {e}")

        # 创建一个简单的图表
        plt.figure(figsize=(10, 6))
        
        # 使用基本ASCII字符而不是中文
        chart_type_name = {
            'score_chart': 'Score Chart',
            'growth_chart': 'Growth Chart',
            'radar_chart': 'Radar Chart'
        }.get(chart_type, chart_type)
        
        plt.text(0.5, 0.5, f'No data available for {chart_type_name}', 
                ha='center', va='center', fontsize=14)
        plt.axis('off')
        plt.tight_layout()
        
        # 保存图表
        chart_path = f'static/outputs/disruptive/default_{chart_type}.png'
        
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(chart_path), exist_ok=True)
            plt.savefig(chart_path, bbox_inches='tight', facecolor='white')
            plt.close()
            print(f"已生成默认图表: {chart_path}")
            
            # 检查文件是否成功生成
            if not os.path.exists(chart_path):
                print(f"警告: 默认图表文件创建失败: {chart_path}")
                
                # 尝试使用更基本的方法创建图片
                try:
                    # 创建一个简单的白色背景图像
                    img = Image.new('RGB', (800, 600), color='white')
                    d = ImageDraw.Draw(img)
                    
                    # 使用简单的默认字体
                    try:
                        font = ImageFont.truetype("arial.ttf", 30)
                    except:
                        font = ImageFont.load_default()
                    
                    # 绘制文本
                    d.text((400, 300), f"No data for {chart_type_name}", 
                           fill='black', font=font, anchor="mm")
                    
                    # 保存图像
                    img.save(chart_path)
                    print(f"使用PIL创建的默认图表: {chart_path}")
                except Exception as e:
                    print(f"使用PIL创建图像也失败: {e}")
        except Exception as e:
            print(f"保存默认图表时出错: {e}")
        
        return chart_path
    
    def _plot_score_comparison(self, candidates: List[Dict[str, Any]]) -> str:
        """绘制得分对比图"""
        # 选择前10个候选
        top_candidates = candidates[:10]
        
        # 提取数据
        terms = [c['term'] for c in top_candidates]
        growth_scores = [c.get('growth_score', 0) for c in top_candidates]
        novelty_scores = [c.get('novelty_score', 0) for c in top_candidates]
        cross_domain_scores = [c.get('cross_domain_score', 0) for c in top_candidates]
        
        # 创建图形
        plt.figure(figsize=(12, 8))
        
        # 设置条形图
        x = np.arange(len(terms))
        width = 0.25
        
        # 绘制三种得分的条形图
        plt.bar(x - width, growth_scores, width, label='增长得分', color='#ff9999')
        plt.bar(x, novelty_scores, width, label='新颖性得分', color='#66b3ff')
        plt.bar(x + width, cross_domain_scores, width, label='跨领域得分', color='#99ff99')
        
        # 添加标签和图例
        plt.xlabel('技术术语', fontsize=12)
        plt.ylabel('归一化得分', fontsize=12)
        plt.title('颠覆性技术候选得分对比', fontsize=16)
        plt.xticks(x, terms, rotation=45, ha='right')
        plt.legend()
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图像到一个固定的文件名，避免路径不一致问题
        output_path = 'static/outputs/disruptive/score_chart.png'
        plt.savefig(output_path, dpi=300)
        plt.close()
        
        return output_path
    
    def _plot_growth_trends(self, candidates: List[Dict[str, Any]]) -> str:
        """绘制增长趋势图"""
        # 选择前5个候选
        top_candidates = candidates[:5]
        
        # 创建图形
        plt.figure(figsize=(12, 8))
        
        # 绘制每个候选的增长趋势
        for i, candidate in enumerate(top_candidates):
            # 获取年度数据
            years = sorted(candidate.get('yearly_counts', {}).keys())
            counts = [candidate['yearly_counts'][year] for year in years]
            
            # 绘制线图
            plt.plot(years, counts, marker='o', linewidth=2, label=candidate['term'])
        
        # 添加标签和图例
        plt.xlabel('年份', fontsize=12)
        plt.ylabel('出现次数', fontsize=12)
        plt.title('颠覆性技术候选增长趋势', fontsize=16)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图像到一个固定的文件名，避免路径不一致问题
        output_path = 'static/outputs/disruptive/growth_chart.png'
        plt.savefig(output_path, dpi=300)
        plt.close()
        
        return output_path
    
    def _plot_domain_distribution(self, candidates: List[Dict[str, Any]]) -> str:
        """绘制领域分布图"""
        # 选择前10个候选
        top_candidates = candidates[:10]
        
        # 提取数据
        terms = [c['term'] for c in top_candidates]
        domains_counts = [c.get('domains_count', 0) for c in top_candidates]
        
        # 创建图形
        plt.figure(figsize=(12, 8))
        
        # 绘制水平条形图
        y_pos = np.arange(len(terms))
        plt.barh(y_pos, domains_counts, align='center', color='skyblue')
        plt.yticks(y_pos, terms)
        
        # 添加标签
        plt.xlabel('出现领域数', fontsize=12)
        plt.title('颠覆性技术候选领域分布', fontsize=16)
        
        # 为每个条形添加数值标签
        for i, v in enumerate(domains_counts):
            plt.text(v + 0.1, i, str(v), va='center')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图像
        output_path = f'static/outputs/figures/domain_distribution_{datetime.now().strftime("%Y%m%d%H%M%S")}.png'
        plt.savefig(output_path, dpi=300)
        plt.close()
        
        return output_path
    
    def generate_report(self, candidates: List[Dict[str, Any]], vis_paths: Dict[str, str] = None) -> str:
        """
        生成颠覆性技术分析报告
        
        参数:
            candidates (List[Dict[str, Any]]): 颠覆性技术候选列表
            vis_paths (Dict[str, str]): 可视化文件路径字典
            
        返回:
            str: 报告文件路径
        """
        # 生成报告内容
        report_lines = [
            "颠覆性技术分析报告".center(60, '='),
            f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"候选技术数量: {len(candidates)}",
            "\n[候选技术列表]"
        ]
        
        # 添加候选技术详情
        for i, candidate in enumerate(candidates):
            report_lines.append(f"\n{i+1}. {candidate['term']}")
            report_lines.append(f"   综合得分: {candidate['score']:.4f}")
            
            if 'growth_rate' in candidate:
                report_lines.append(f"   增长率: {candidate['growth_rate']:.2f}")
                
            if 'total_frequency' in candidate:
                report_lines.append(f"   总频率: {candidate['total_frequency']}")
                
            if 'domains_count' in candidate:
                report_lines.append(f"   出现领域数: {candidate['domains_count']}")
                
            if 'novelty' in candidate:
                report_lines.append(f"   新颖性: {candidate['novelty']:.4f}")
        
        # 添加可视化引用
        if vis_paths:
            report_lines.append("\n[可视化图表]")
            for name, path in vis_paths.items():
                report_lines.append(f"{name}: {path}")
        
        # 添加结论
        report_lines.append("\n[分析结论]")
        report_lines.append("基于文本分析和时间序列模型，以上技术术语被识别为潜在的颠覆性技术。")
        report_lines.append("这些技术在近期内展现出了较高的增长率、新颖性和跨领域应用潜力。")
        report_lines.append("建议进一步关注这些技术的发展趋势，评估其在相关领域的应用前景。")
        
        # 保存报告
        report_content = '\n'.join(report_lines)
        output_path = f'static/outputs/reports/disruptive_tech_report_{datetime.now().strftime("%Y%m%d%H%M%S")}.txt'
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        return output_path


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
        'Category': ['cs.CV', 'quant-ph', 'stat.ML', 'physics.comp-ph', 'q-fin.ST'],
        'Published': ['2020-01-01', '2021-02-15', '2022-03-20', '2022-05-10', '2023-01-05'],
        'Year': [2020, 2021, 2022, 2022, 2023]
    }
    
    df = pd.DataFrame(data)
    
    # 创建检测器
    detector = EnhancedDisruptiveTechDetector()
    
    # 检测颠覆性技术
    candidates = detector.detect_disruptive_technologies(df)
    
    print("颠覆性技术候选:")
    for candidate in candidates:
        print(f"{candidate['term']} - 得分: {candidate['score']:.4f}") 