"""
BERT特征提取模块
使用预训练的BERT模型从论文文本中提取语义特征
"""
import torch
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Union, Optional
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
import os
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class BERTFeatureExtractor:
    """BERT特征提取器"""
    
    def __init__(self, model_name: str = 'bert-base-uncased', device: str = None, offline_mode: bool = False):
        """
        初始化BERT特征提取器
        
        参数:
            model_name (str): 预训练模型名称
            device (str): 计算设备 ('cuda' 或 'cpu')
            offline_mode (bool): 是否使用离线模式
        """
        self.model_name = model_name
        self.offline_mode = offline_mode
        self.using_fallback = False
        
        # 自动检测设备
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        logger.info(f"使用设备: {self.device}")
        
        # 如果指定离线模式，直接使用备用方法
        if offline_mode:
            logger.info("使用离线模式，将使用TF-IDF作为备用特征提取方法")
            self._setup_fallback_extractor()
            return
            
        logger.info(f"加载BERT模型: {model_name}")
        
        try:
            # 加载分词器和模型
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(self.device)
            
            # 设置为评估模式
            self.model.eval()
            logger.info("BERT模型加载成功")
        except Exception as e:
            logger.error(f"模型加载失败: {str(e)}")
            # 如果加载失败，尝试使用更小的模型
            try:
                backup_model = 'distilbert-base-uncased'
                logger.info(f"尝试加载备用模型: {backup_model}")
                self.tokenizer = AutoTokenizer.from_pretrained(backup_model)
                self.model = AutoModel.from_pretrained(backup_model).to(self.device)
                self.model.eval()
                logger.info("备用模型加载成功")
            except Exception as e2:
                logger.error(f"备用模型加载也失败: {str(e2)}")
                logger.info("切换到离线模式，使用TF-IDF作为备用特征提取方法")
                self._setup_fallback_extractor()
    
    def _setup_fallback_extractor(self):
        """设置备用特征提取器（TF-IDF）"""
        self.using_fallback = True
        # 使用TF-IDF向量化器作为备用
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=768,  # 与BERT特征维度相同
            stop_words='english',
            ngram_range=(1, 2)  # 使用1-gram和2-gram
        )
        # 模拟BERT模型配置
        class ModelConfig:
            def __init__(self):
                self.hidden_size = 768
        
        self.model = type('', (), {})()
        self.model.config = ModelConfig()
        logger.info("已初始化TF-IDF备用特征提取器")
    
    def extract_features(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        """
        从文本列表中提取特征
        
        参数:
            texts (List[str]): 文本列表
            batch_size (int): 批处理大小
            
        返回:
            np.ndarray: 特征矩阵，形状为 (len(texts), embedding_dim)
        """
        # 如果使用备用方法，则使用TF-IDF
        if self.using_fallback:
            logger.info("使用TF-IDF提取特征")
            try:
                # 确保文本是字符串
                texts = [str(text) if text is not None else "" for text in texts]
                # 使用TF-IDF提取特征
                features = self.tfidf_vectorizer.fit_transform(texts).toarray()
                # 如果特征维度小于768，则填充
                if features.shape[1] < 768:
                    padding = np.zeros((features.shape[0], 768 - features.shape[1]))
                    features = np.hstack([features, padding])
                # 如果特征维度大于768，则截断
                elif features.shape[1] > 768:
                    features = features[:, :768]
                return features
            except Exception as e:
                logger.error(f"TF-IDF特征提取错误: {str(e)}")
                # 返回零向量
                return np.zeros((len(texts), 768))
        
        # 否则使用BERT提取特征
        features = []
        
        # 分批处理
        for i in tqdm(range(0, len(texts), batch_size), desc="提取BERT特征"):
            batch_texts = texts[i:i+batch_size]
            
            try:
                # 对文本进行编码
                encoded_input = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors='pt'
                ).to(self.device)
                
                # 不计算梯度
                with torch.no_grad():
                    # 获取模型输出
                    outputs = self.model(**encoded_input)
                    
                # 使用[CLS]标记的输出作为整个序列的表示
                batch_features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                features.append(batch_features)
                
            except Exception as e:
                logger.error(f"BERT特征提取错误: {str(e)}")
                # 如果处理失败，添加零向量
                batch_features = np.zeros((len(batch_texts), self.model.config.hidden_size))
                features.append(batch_features)
        
        # 合并所有批次的特征
        return np.vstack(features)
    
    def extract_paper_features(self, df: pd.DataFrame, text_columns: List[str] = ['Title', 'Summary']) -> pd.DataFrame:
        """
        从论文数据框中提取特征
        
        参数:
            df (pd.DataFrame): 论文数据框
            text_columns (List[str]): 要处理的文本列名列表
            
        返回:
            pd.DataFrame: 添加了特征的数据框
        """
        df_result = df.copy()
        
        # 合并文本列
        combined_texts = []
        for _, row in df.iterrows():
            text_parts = []
            for col in text_columns:
                if col in df.columns and pd.notna(row[col]):
                    text_parts.append(str(row[col]))
            combined_texts.append(' '.join(text_parts))
        
        # 提取特征
        features = self.extract_features(combined_texts)
        
        # 将特征添加到数据框
        df_result['bert_features'] = list(features)
        
        return df_result
    
    def calculate_similarity_matrix(self, features: np.ndarray) -> np.ndarray:
        """
        计算特征矩阵的相似度矩阵
        
        参数:
            features (np.ndarray): 特征矩阵
            
        返回:
            np.ndarray: 相似度矩阵
        """
        return cosine_similarity(features)
    
    def find_similar_papers(self, df: pd.DataFrame, query_idx: int, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        查找与指定论文最相似的论文
        
        参数:
            df (pd.DataFrame): 包含bert_features的论文数据框
            query_idx (int): 查询论文的索引
            top_k (int): 返回的相似论文数量
            
        返回:
            List[Dict[str, Any]]: 相似论文列表
        """
        if 'bert_features' not in df.columns:
            raise ValueError("数据框中缺少'bert_features'列，请先调用extract_paper_features")
        
        # 获取所有论文的特征
        features = np.vstack(df['bert_features'].tolist())
        
        # 计算相似度
        query_feature = features[query_idx].reshape(1, -1)
        similarities = cosine_similarity(query_feature, features)[0]
        
        # 获取最相似的论文索引（排除自身）
        similar_indices = np.argsort(similarities)[::-1][1:top_k+1]
        
        # 构建结果
        results = []
        for idx in similar_indices:
            paper = df.iloc[idx]
            results.append({
                'index': idx,
                'title': paper.get('Title', ''),
                'authors': paper.get('Authors', ''),
                'similarity': similarities[idx]
            })
        
        return results
    
    def cluster_papers(self, features: np.ndarray, n_clusters: int = 5) -> np.ndarray:
        """
        对论文特征进行聚类
        
        参数:
            features (np.ndarray): 特征矩阵
            n_clusters (int): 聚类数量
            
        返回:
            np.ndarray: 聚类标签
        """
        from sklearn.cluster import KMeans
        
        # 使用K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        return kmeans.fit_predict(features)
    
    def save_features(self, features: np.ndarray, filepath: str) -> None:
        """
        保存特征矩阵到文件
        
        参数:
            features (np.ndarray): 特征矩阵
            filepath (str): 输出文件路径
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, features)
        logger.info(f"特征已保存到: {filepath}")
    
    def load_features(self, filepath: str) -> np.ndarray:
        """
        从文件加载特征矩阵
        
        参数:
            filepath (str): 特征文件路径
            
        返回:
            np.ndarray: 特征矩阵
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"特征文件不存在: {filepath}")
        
        features = np.load(filepath)
        logger.info(f"从{filepath}加载了特征矩阵，形状: {features.shape}")
        return features


if __name__ == "__main__":
    # 测试代码
    extractor = BERTFeatureExtractor(offline_mode=True)
    test_texts = [
        "Attention is all you need for transformer models in natural language processing.",
        "Convolutional neural networks have revolutionized computer vision tasks.",
        "Reinforcement learning algorithms enable agents to learn from environment feedback."
    ]
    features = extractor.extract_features(test_texts)
    print(f"提取的特征形状: {features.shape}")
    
    similarity = extractor.calculate_similarity_matrix(features)
    print("相似度矩阵:")
    print(similarity) 