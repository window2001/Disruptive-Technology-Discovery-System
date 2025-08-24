"""
论文检索核心模块
封装了原有Paper_Retrieval_System.py的功能，使其可以被其他模块导入使用
"""
import urllib.request
import xml.etree.ElementTree as ET
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple


class ArxivSearcher:
    """arXiv论文检索器"""
    
    def __init__(self):
        # 领域分类
        self._categories = {
            "计算机科学": ["cs.AI", "cs.CV", "cs.LG", "cs.NE", "cs.CL"],
            "物理学": ["physics.cond-mat", "hep-th", "quant-ph", "astro-ph"],
            "数学": ["math.AC", "math.AG", "stat.ML", "math.ST"],
            "定量生物学": ["q-bio.BM", "q-bio.GN", "q-bio.QM"],
            "定量金融": ["q-fin.CP", "q-fin.EC", "q-fin.RM"],
            "统计学": ["stat.AP", "stat.CO", "stat.TH"],
            "电气工程": ["eess.SP", "eess.SY"],
            "经济学": ["econ.EM", "econ.TH"],
            "文学": ["lit.authors", "lit.genre"],
            "哲学": ["philosophy.ethics", "philosophy.logic"],
            "历史学": ["history.world", "history.us"],
            "社会学": ["soc Netzwerk", "soc.kulturelle  Praxis"],
            "语言学": ["linguistics.syntax", "linguistics.phonology"]
        }
    
    @classmethod
    def get_categories(cls) -> Dict[str, List[str]]:
        """获取所有可用的学科分类"""
        return {
            "计算机科学": ["cs.AI", "cs.CV", "cs.LG", "cs.NE", "cs.CL"],
            "物理学": ["physics.cond-mat", "hep-th", "quant-ph", "astro-ph"],
            "数学": ["math.AC", "math.AG", "stat.ML", "math.ST"],
            "定量生物学": ["q-bio.BM", "q-bio.GN", "q-bio.QM"],
            "定量金融": ["q-fin.CP", "q-fin.EC", "q-fin.RM"],
            "统计学": ["stat.AP", "stat.CO", "stat.TH"],
            "电气工程": ["eess.SP", "eess.SY"],
            "经济学": ["econ.EM", "econ.TH"],
            "文学": ["lit.authors", "lit.genre"],
            "哲学": ["philosophy.ethics", "philosophy.logic"],
            "历史学": ["history.world", "history.us"],
            "社会学": ["soc Netzwerk", "soc.kulturelle  Praxis"],
            "语言学": ["linguistics.syntax", "linguistics.phonology"]
        }
    
    def search(self, main_category: str, sub_category: str, num_results: int = 10) -> pd.DataFrame:
        """
        执行arXiv论文检索
        
        参数:
            main_category (str): 主领域
            sub_category (str): 子领域
            num_results (int): 返回的结果数量
            
        返回:
            pd.DataFrame: 检索结果数据框
        """
        query_parts = []
        
        # 构建查询参数
        if main_category != "none" and sub_category != "none":
            # 检查子类别是否属于主类别
            is_cross_domain = True
            if main_category in self._categories:
                if sub_category in self._categories[main_category]:
                    is_cross_domain = False
            
            if is_cross_domain:
                # 跨领域检索：同时使用主领域和子领域
                main_parts = self._categories.get(main_category, [])
                query_parts.extend(main_parts)
                query_parts.append(sub_category)
            else:
                # 同领域检索：只使用子领域
                query_parts.append(sub_category)
        elif main_category != "none":
            # 只选择了主领域
            query_parts.extend(self._categories.get(main_category, []))
        elif sub_category != "none":
            # 只选择了子领域
            query_parts.append(sub_category)
        
        if not query_parts:
            query = "*"
        else:
            query = "+OR+".join([f"cat:{cat}" for cat in query_parts])
        
        # 构建API URL
        url = f"http://export.arxiv.org/api/query?search_query={query}&start=0&max_results={num_results}"
        
        # 发送请求并获取数据
        try:
            with urllib.request.urlopen(url) as response:
                data = response.read().decode('utf-8')
            
            return self._parse_results(data)
        except Exception as e:
            raise RuntimeError(f"检索失败: {str(e)}")
    
    def _parse_results(self, xml_data: str) -> pd.DataFrame:
        """
        解析arXiv API返回的XML数据
        
        参数:
            xml_data (str): XML格式的响应数据
            
        返回:
            pd.DataFrame: 解析后的数据框
        """
        root = ET.fromstring(xml_data)
        ns = {'atom': 'http://www.w3.org/2005/Atom'}
        
        metadata = []
        
        # 解析XML数据
        for entry in root.findall('atom:entry', ns):
            title = entry.find('atom:title', ns).text.strip()
            authors = [author.find('atom:name', ns).text
                      for author in entry.findall('atom:author', ns)]
            published = entry.find('atom:published', ns).text
            summary = entry.find('atom:summary', ns).text.strip()
            url = entry.find('atom:id', ns).text
            
            # 提取DOI（如果存在）
            doi_element = entry.find('atom:doi', ns)
            doi = doi_element.text if doi_element is not None else "N/A"
            
            # 添加到结果列表
            metadata.append({
                "Title": title,
                "Authors": "; ".join(authors),
                "Published": published,
                "DOI": doi,
                "Summary": summary,
                "URL": url
            })
        
        # 转换为DataFrame
        return pd.DataFrame(metadata)


if __name__ == "__main__":
    # 测试代码
    searcher = ArxivSearcher()
    results = searcher.search("计算机科学", "cs.AI", 5)
    print(results.head()) 