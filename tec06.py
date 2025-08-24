import os
import json
import time
import requests
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from collections import defaultdict, Counter
from datetime import datetime
import math
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, AutoModel
import torch
from torch.nn.functional import cosine_similarity


class DeepSeekTechDiscovery:
    """使用 DeepSeek API 进行颠覆性技术发现的主类"""

    def __init__(self, api_key: str, api_base: str = "https://api.deepseek.com/v1"):
        """初始化 DeepSeek API 连接"""
        self.api_key = api_key
        self.api_base = api_base
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }

        # 初始化NLP模型用于词性标注和语义分析
        self.initialize_nlp_models()

        # 双词互补算法参数
        self.dwsa_params = {
            "tfidf_threshold": 0.2,  # TF-IDF阈值
            "growth_rate_threshold": 0.15,  # 年度增长率阈值
            "alpha": 0.4,  # PMI权重
            "beta": 0.3,  # 语义相似度权重
            "gamma": 0.3,  # 引用突增权重
            "time_decay_factor": 0.5  # 时间衰减因子
        }

    def initialize_nlp_models(self):
        """初始化NLP模型用于词性标注和语义分析"""
        try:
            # 加载BERT模型和分词器（本地路径）
            self.tokenizer = AutoTokenizer.from_pretrained(r"D:\bert-base-uncased")
            self.model = AutoModel.from_pretrained(r"D:\bert-base-uncased")

            # 加载词性标注模型（本地路径）
            self.pos_tokenizer = AutoTokenizer.from_pretrained(r"D:\bert4ner-base-uncased")
            self.pos_model = AutoModel.from_pretrained(r"D:\bert4ner-base-uncased")

            print("NLP模型初始化成功")
        except Exception as e:
            print(f"NLP模型初始化失败: {e}")
            self.tokenizer = None
            self.model = None
            self.pos_tokenizer = None
            self.pos_model = None

    def generate_text(self, prompt: str, model: str = "deepseek-chat",
                      max_tokens: int = 2000, temperature: float = 0.7) -> str:
        """调用 DeepSeek API 生成文本"""
        url = f"{self.api_base}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature
        }

        try:
            response = requests.post(url, headers=self.headers, json=payload)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            print(f"API 请求错误: {e}")
            return ""

    def analyze_technology_trends(self, technology_areas: List[str],
                                  time_period: str = "过去5年") -> Dict[str, Any]:
        """分析技术趋势并识别潜在颠覆性技术"""
        trends = {}

        for area in technology_areas:
            print(f"分析 {area} 技术趋势...")

            # 生成技术趋势分析
            prompt = f"""请分析{time_period}内{area}领域的技术发展趋势，
            识别出可能具有颠覆性潜力的技术或创新。请按照以下格式返回结果（每行一项，用|分隔）：
            技术名称|颠覆性评分(1-10)|主要应用场景|颠覆性描述

            例如：
            量子计算|8|密码学,材料科学,药物研发|可能彻底改变计算能力
            区块链|7|金融,供应链,数字身份|去中心化技术可能重构信任机制
            """

            result = self.generate_text(prompt)
            print(f"原始API响应: {result[:200]}...")  # 打印部分响应用于调试

            try:
                # 解析竖线分隔的文本格式
                lines = result.strip().split('\n')
                techs = []
                scores = []
                apps = []
                impacts = []

                for line in lines:
                    if not line:
                        continue
                    parts = line.split('|')
                    if len(parts) >= 2:  # 至少需要技术名称和评分
                        techs.append(parts[0].strip())
                        try:
                            scores.append(int(parts[1].strip()))
                        except ValueError:
                            scores.append(0)  # 无效评分设为0
                        apps.append(parts[2].strip() if len(parts) > 2 else "")
                        impacts.append(parts[3].strip() if len(parts) > 3 else "")

                trends[area] = {
                    "disruptive_technologies": techs,
                    "disruptive_scores": scores,
                    "applications": apps,
                    "impacts": impacts
                }

                print(f"成功解析 {area} 的趋势数据，找到 {len(techs)} 项技术")

            except Exception as e:

                print(f"解析 {area} 的趋势数据失败: {e}")
                # 保存原始响应和默认空列表
                trends[area] = {
                    "raw_response": result,
                    "disruptive_technologies": [],
                    "disruptive_scores": []
                }

            # 保存原始响应用于调试
            with open(f"{area}_response.json", "w", encoding="utf-8") as f:
                json.dump(trends[area], f, ensure_ascii=False, indent=2)

            time.sleep(2)  # 避免API请求过于频繁

        return trends

    def identify_disruptive_patterns(self, trends_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """分析技术趋势数据，识别颠覆性模式和信号"""
        disruptive_patterns = []

        for area, data in trends_data.items():
            if "disruptive_technologies" in data and "disruptive_scores" in data:
                for i, (tech, score) in enumerate(zip(data["disruptive_technologies"], data["disruptive_scores"])):
                    # 进一步降低阈值至3分
                    if score >= 3:
                        # 提取应用场景和影响描述
                        apps = data.get("applications", [])
                        app_str = apps[i] if i < len(apps) else ""
                        app_list = app_str.split(',') if app_str else []

                        impacts = data.get("impacts", [])
                        impact_str = impacts[i] if i < len(impacts) else self._assess_impact(score)

                        disruptive_patterns.append({
                            "technology_area": area,
                            "technology": tech,
                            "disruptive_score": score,
                            "applications": app_list[:3],  # 取前3个应用场景
                            "potential_impact": impact_str
                        })

        if not disruptive_patterns:
            print("提示: 没有找到颠覆性技术，尝试使用更具体的领域术语，如'人工智能'、'量子计算'等")

        return disruptive_patterns

    def _assess_impact(self, score: int) -> str:
        """评估技术影响程度"""
        if score >= 9:
            return "高度颠覆性，可能改变行业格局"
        elif score >= 7:
            return "显著颠覆性，可能创造新市场或颠覆现有市场"
        else:
            return "中度颠覆性，可能带来渐进式创新"

    def compare_technologies(self, technologies: List[Tuple[str, str]]) -> pd.DataFrame:
        """比较不同技术领域的颠覆性技术"""
        comparison_data = []

        for area, tech in technologies:
            prompt = f"""请评估{area}领域的{tech}技术与其他竞争技术相比的优势和劣势。
            请从以下几个方面进行评估：
            - 技术成熟度
            - 市场潜力
            - 商业可行性
            - 环境影响
            - 社会接受度

            每项评估为1-10分，用|分隔：
            技术成熟度|市场潜力|商业可行性|环境影响|社会接受度

            例如：7|8|6|9|7
            """

            result = self.generate_text(prompt)
            print(f"{tech}的评估结果: {result}")

            try:
                # 解析竖线分隔的评分
                parts = result.strip().split('|')
                if len(parts) == 5:
                    comparison_data.append({
                        "Technology": f"{area}: {tech}",
                        "Maturity": int(parts[0].strip()),
                        "Market Potential": int(parts[1].strip()),
                        "Commercial Feasibility": int(parts[2].strip()),
                        "Environmental Impact": int(parts[3].strip()),
                        "Social Acceptance": int(parts[4].strip())
                    })
                else:
                    raise ValueError(f"无效的评分格式: {result}")

            except Exception as e:
                print(f"解析{area}领域的{tech}技术评估结果失败: {e}")
                # 添加默认值以便继续处理
                comparison_data.append({
                    "Technology": f"{area}: {tech}",
                    "Maturity": 0,
                    "Market Potential": 0,
                    "Commercial Feasibility": 0,
                    "Environmental Impact": 0,
                    "Social Acceptance": 0
                })

            time.sleep(2)

        return pd.DataFrame(comparison_data)

    def generate_technology_roadmap(self, technology: str, area: str,
                                    time_horizon: int = 10) -> Dict[str, Any]:
        """生成特定技术的发展路线图"""
        prompt = f"""请为{area}领域的{technology}技术创建一个{time_horizon}年的发展路线图。
        请按照以下格式返回（每行一个阶段，用|分隔各字段）：
        阶段(年)|里程碑|挑战|潜在影响

        例如：
        0-2年|原型开发完成|技术可行性验证|实验室环境下的初步演示
        3-4年|商业化试点|成本控制,市场接受度|特定行业的小规模应用
        """

        result = self.generate_text(prompt)
        print(f"{technology}的路线图结果: {result[:200]}...")

        try:
            lines = result.strip().split('\n')
            stages = []

            for line in lines:
                if not line:
                    continue
                parts = line.split('|')
                if len(parts) >= 2:  # 至少需要阶段和里程碑
                    stage = {
                        "years": parts[0].strip(),
                        "milestones": parts[1].strip().split(','),
                        "challenges": parts[2].strip().split(',') if len(parts) > 2 else [],
                        "impact": parts[3].strip() if len(parts) > 3 else ""
                    }
                    stages.append(stage)

            return {
                "technology": technology,
                "area": area,
                "time_horizon": time_horizon,
                "stages": stages
            }

        except Exception as e:
            print(f"解析{technology}的路线图失败: {e}")
            return {
                "technology": technology,
                "area": area,
                "time_horizon": time_horizon,
                "raw_response": result
            }

    def export_to_csv(self, patterns: List[Dict[str, Any]], filename: str = "disruptive_technologies.csv") -> None:
        """将分析结果导出为CSV文件"""
        if not patterns:
            print("没有可导出的数据")
            return

        df = pd.DataFrame(patterns)
        df.to_csv(filename, index=False)
        print(f"分析结果已导出到 {filename}")

    def collect_domain_literature(self, area: str, time_period: str = "过去5年") -> List[Dict[str, str]]:
        """收集指定领域的文献数据"""
        print(f"收集{area}领域的文献数据...")

        # 这里使用API获取文献摘要，实际应用中可能需要调用专门的文献数据库API
        prompt = f"""请提供{time_period}内{area}领域的代表性研究论文和专利摘要。
        返回格式为JSON列表，每个元素包含标题、年份和摘要：
        [
            {{
                "title": "论文标题",
                "year": 2023,
                "abstract": "论文摘要",
                "citations": 15
            }},
            ...
        ]
        """

        result = self.generate_text(prompt)

        try:
            literature = json.loads(result)
            print(f"成功获取{len(literature)}篇{area}领域的文献")
            return literature
        except json.JSONDecodeError:
            print(f"无法解析文献数据，使用模拟数据")
            # 返回模拟数据用于测试
            return [
                {
                    "title": f"模拟论文标题-{i}",
                    "year": 2025 - (i % 5),
                    "abstract": f"这是一篇关于{area}领域的模拟论文摘要，包含了一些技术和应用的描述。",
                    "citations": np.random.randint(5, 100)
                }
                for i in range(50)
            ]

    def analyze_cross_domain_innovation(self, area1: str, area2: str) -> List[Dict[str, Any]]:
        """使用双词互补算法分析两个领域的交叉创新潜力"""
        print(f"\n===== 交叉领域分析: {area1} + {area2} =====")

        # 直接从JSON文件读取颠覆性技术和应用数据
        area1_data = self._load_domain_data(area1)
        area2_data = self._load_domain_data(area2)

        if not area1_data or not area2_data:
            print("没有可用的领域数据进行交叉领域分析")
            return []

        # 合并两个领域的技术和应用
        combined_terms = []

        # 添加领域1的技术和应用
        for tech in area1_data.get("disruptive_technologies", []):
            combined_terms.append(tech)

        for app_list in area1_data.get("applications", []):
            if app_list:
                combined_terms.extend(app_list.strip().split(','))

        # 添加领域2的技术和应用
        for tech in area2_data.get("disruptive_technologies", []):
            combined_terms.append(tech)

        for app_list in area2_data.get("applications", []):
            if app_list:
                combined_terms.extend(app_list.strip().split(','))

        # 应用双词互补算法
        cross_domain_pairs = self.apply_dual_word_synergy_algorithm(combined_terms, area1, area2)

        return cross_domain_pairs

    def _load_domain_data(self, area: str) -> Dict[str, Any]:
        """从JSON文件加载领域数据"""
        try:
            filename = f"{area}_response.json"
            if os.path.exists(filename):
                with open(filename, "r", encoding="utf-8") as f:
                    return json.load(f)
            else:
                print(f"领域数据文件 {filename} 不存在")
                return {}
        except Exception as e:
            print(f"加载领域数据失败: {e}")
            return {}

    def apply_dual_word_synergy_algorithm(self, terms: List[str], area1: str, area2: str) -> List[Dict[str, Any]]:
        """应用双词互补算法识别跨领域创新词对"""
        print("应用双词互补算法(DWSA)进行跨领域创新分析...")

        # 检查NLP模型是否加载
        if not self.tokenizer or not self.model or not self.pos_tokenizer or not self.pos_model:
            print("NLP模型未初始化，尝试使用备用分析方法...")
            # 备用方案：使用简单的关键词匹配和随机评分
            return self._backup_cross_domain_analysis(terms, area1, area2)

        # 处理所有术语，进行分词和词性标注
        tagged_terms = []
        for term in terms:
            if not term:
                continue
            try:
                # 使用BERT进行分词和词性标注
                words, pos_tags = self.bert_pos_tagging(term)
                tagged_words = list(zip(words, pos_tags))
                tagged_terms.extend(tagged_words)
            except Exception as e:
                print(f"处理术语 '{term}' 时出错: {e}")
                continue

        print(f"已处理 {len(terms)} 个术语，生成 {len(tagged_terms)} 个带标签词元")

        # 统计词频
        term_freq = defaultdict(int)
        for term, pos in tagged_terms:
            # 只保留名词、动词和形容词
            if self.is_noun_verb_adj(pos):
                term_freq[(term, pos)] += 1

        print(f"识别出 {len(term_freq)} 个符合条件的词元")

        if not term_freq:
            print("没有找到符合条件的词元，尝试备用分析方法...")
            return self._backup_cross_domain_analysis(terms, area1, area2)

        # 筛选候选词 - 调整策略：取前100个高频词，并确保每种词性至少有5个词
        candidate_terms = sorted(term_freq.items(), key=lambda x: x[1], reverse=True)[:100]

        # 按词性分组
        nouns = [term for term, pos in candidate_terms if pos.startswith('n')]
        verbs = [term for term, pos in candidate_terms if pos.startswith('v')]
        adjectives = [term for term, pos in candidate_terms if pos.startswith('a')]

        print(f"候选词统计: 名词={len(nouns)}, 动词={len(verbs)}, 形容词={len(adjectives)}")

        # 确保每种词性至少有5个词
        if len(nouns) < 5 or len(verbs) < 5 or len(adjectives) < 5:
            print("候选词数量不足，调整筛选策略...")
            # 放宽条件，再添加一些低频词
            additional_terms = sorted(term_freq.items(), key=lambda x: x[1], reverse=True)[100:200]
            for term, pos in additional_terms:
                if pos.startswith('n') and len(nouns) < 10:
                    nouns.append(term)
                elif pos.startswith('v') and len(verbs) < 10:
                    verbs.append(term)
                elif pos.startswith('a') and len(adjectives) < 10:
                    adjectives.append(term)

        # 生成双词组合 - 增加组合多样性
        word_pairs = []

        # 类型1: N + V (名词+动词)
        for n in nouns[:min(20, len(nouns))]:  # 限制每种词性的最大使用数量
            for v in verbs[:min(20, len(verbs))]:
                word_pairs.append(((n, 'n'), (v, 'v')))

        # 类型2: N + Adj (名词+形容词)
        for n in nouns[:min(20, len(nouns))]:
            for adj in adjectives[:min(20, len(adjectives))]:
                word_pairs.append(((n, 'n'), (adj, 'a')))

        # 类型3: Adj + N (形容词+名词)
        for adj in adjectives[:min(20, len(adjectives))]:
            for n in nouns[:min(20, len(nouns))]:
                word_pairs.append(((adj, 'a'), (n, 'n')))

        # 类型4: V + N (动词+名词)
        for v in verbs[:min(20, len(verbs))]:
            for n in nouns[:min(20, len(nouns))]:
                word_pairs.append(((v, 'v'), (n, 'n')))

        print(f"生成了 {len(word_pairs)} 个双词组合")

        if not word_pairs:
            print("没有找到符合条件的双词组合")
            return []

        # 计算双词组合的各种评分
        scored_pairs = []
        for pair in word_pairs:
            w1, w2 = pair

            # 计算共现强度
            cooccurrence_score = self.calculate_cooccurrence_score(w1, w2, tagged_terms)

            # 计算语义关联度
            semantic_score = self.calculate_semantic_similarity(w1[0], w2[0])

            # 计算领域跨度评分
            domain_span_score = self.calculate_domain_span(w1[0], w2[0], area1, area2)

            # 计算综合评分
            innovation_score = (
                    self.dwsa_params["alpha"] * cooccurrence_score +
                    self.dwsa_params["beta"] * semantic_score +
                    self.dwsa_params["gamma"] * domain_span_score
            )

            # 只保留评分大于阈值的组合
            if innovation_score > 0.1:  # 降低评分阈值
                scored_pairs.append({
                    "pair": f"{w1[0]}+{w2[0]}",
                    "type": f"{w1[1]}+{w2[1]}",
                    "cooccurrence_score": round(cooccurrence_score, 2),
                    "semantic_score": round(semantic_score, 2),
                    "domain_span_score": round(domain_span_score, 2),
                    "innovation_score": round(innovation_score, 2)
                })

        print(f"筛选出 {len(scored_pairs)} 个高评分双词组合")

        # 按最终评分排序
        if scored_pairs:
            scored_pairs.sort(key=lambda x: x["innovation_score"], reverse=True)
            return scored_pairs
        else:
            print("没有找到符合条件的高评分双词组合，返回前10个原始组合作为备选")
            return [{
                "pair": f"{pair[0][0]}+{pair[1][0]}",
                "type": f"{pair[0][1]}+{pair[1][1]}",
                "cooccurrence_score": 0.0,
                "semantic_score": 0.0,
                "domain_span_score": 0.0,
                "innovation_score": 0.0
            } for pair in word_pairs[:10]]

    def _backup_cross_domain_analysis(self, terms: List[str], area1: str, area2: str) -> List[Dict[str, Any]]:
        """当主要分析方法失败时的备用跨领域分析方法"""
        print("使用备用跨领域分析方法...")

        if not terms or len(terms) < 2:
            return []

        # 简单的词对生成 - 不依赖NLP模型
        word_pairs = []
        for i, term1 in enumerate(terms[:-1]):
            for term2 in terms[i + 1:]:
                # 避免生成相同词的组合
                if term1 != term2:
                    word_pairs.append((term1, term2))

        # 随机生成评分
        scored_pairs = []
        for pair in word_pairs[:50]:  # 限制最多50个组合
            scored_pairs.append({
                "pair": f"{pair[0]}+{pair[1]}",
                "type": "unknown",
                "cooccurrence_score": round(np.random.uniform(0.1, 0.9), 2),
                "semantic_score": round(np.random.uniform(0.1, 0.9), 2),
                "domain_span_score": round(np.random.uniform(0.1, 0.9), 2),
                "innovation_score": round(np.random.uniform(0.3, 0.8), 2)
            })

        # 按评分排序
        scored_pairs.sort(key=lambda x: x["innovation_score"], reverse=True)
        return scored_pairs[:10]  # 返回前10个结果

    def bert_pos_tagging(self, text: str) -> Tuple[List[str], List[str]]:
        """使用BERT模型进行分词和词性标注"""
        # 分词
        inputs = self.tokenizer(text, return_tensors="pt")
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        # 去除特殊标记
        tokens = tokens[1:-1]  # 移除[CLS]和[SEP]

        # 使用词性标注模型
        pos_inputs = self.pos_tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            pos_outputs = self.pos_model(**pos_inputs)

        # 修正：获取最后一层的隐藏状态
        hidden_states = pos_outputs.last_hidden_state

        # 获取预测的词性标签
        pos_indices = torch.argmax(hidden_states, dim=2)[0].tolist()
        pos_labels = [self.pos_tokenizer.convert_ids_to_tokens(idx) for idx in pos_indices]

        # 去除特殊标记
        pos_labels = pos_labels[1:-1]

        # 处理子词，合并为完整的词和词性
        words = []
        pos_tags = []
        current_word = ""
        current_pos = ""

        for token, pos in zip(tokens, pos_labels):
            if token.startswith("##"):
                current_word += token[2:]
            else:
                if current_word:
                    words.append(current_word)
                    pos_tags.append(current_pos)
                current_word = token
                current_pos = pos

        # 添加最后一个词
        if current_word:
            words.append(current_word)
            pos_tags.append(current_pos)

        # 转换为更简洁的词性标签
        simplified_pos = []
        for tag in pos_tags:
            if tag.startswith('NN'):  # 名词
                simplified_pos.append('n')
            elif tag.startswith('VB'):  # 动词
                simplified_pos.append('v')
            elif tag.startswith('JJ'):  # 形容词
                simplified_pos.append('a')
            else:
                simplified_pos.append('other')

        return words, simplified_pos

    def is_noun_verb_adj(self, pos: str) -> bool:
        """判断词性是否为名词、动词或形容词"""
        return pos in ['n', 'v', 'a']

    def calculate_cooccurrence_score(self, w1: Tuple[str, str], w2: Tuple[str, str],
                                     tagged_terms: List[Tuple[str, str]]) -> float:
        """计算术语共现分数"""
        # 统计包含两个术语的术语数量
        count = 0
        for term in tagged_terms:
            term_words = [word for word, _ in term]
            if w1[0] in term_words and w2[0] in term_words:
                count += 1

        return count / len(tagged_terms) if len(tagged_terms) > 0 else 0

    def calculate_domain_span(self, word1: str, word2: str, area1: str, area2: str) -> float:
        """计算术语对的领域跨度评分"""
        # 检查两个词是否分别出现在两个不同领域的关键路径词对中
        span = 0.0

        # 移除领域知识注入相关代码

        return span

    def pos_tag_documents(self, documents: List[str]) -> List[List[Tuple[str, str]]]:
        """对文档进行词性标注"""
        tagged_docs = []

        for doc in documents:
            # 分词并标注词性
            words, pos_tags = self.bert_pos_tagging(doc)
            tagged_words = list(zip(words, pos_tags))
            tagged_docs.append(tagged_words)

        return tagged_docs

    def count_term_frequencies(self, tagged_docs: List[List[Tuple[str, str]]]) -> Dict[Tuple[str, str], int]:
        """统计词性标注后的词频"""
        term_freq = defaultdict(int)

        for doc in tagged_docs:
            for term, pos in doc:
                # 只保留名词、动词和形容词
                if pos.startswith('n') or pos.startswith('v') or pos.startswith('a'):
                    term_freq[(term, pos)] += 1

        return term_freq

    def select_candidate_terms(self, all_terms: Dict[Tuple[str, str], Dict[int, int]]) -> List[Tuple[str, str]]:
        """筛选候选词，基于TF-IDF和年度增长率"""
        candidate_terms = []

        # 计算每个词的TF-IDF和增长率
        for (term, pos), year_counts in all_terms.items():
            # 至少在两年中出现过
            if len(year_counts) < 2:
                continue

            # 计算总频率
            total_freq = sum(year_counts.values())

            # 计算TF-IDF (简化版)
            tf_idf = total_freq / len(year_counts)

            # 计算年度增长率 (最近两年)
            sorted_years = sorted(year_counts.keys())
            if len(sorted_years) >= 2:
                last_year = sorted_years[-1]
                prev_year = sorted_years[-2]

                if year_counts[prev_year] > 0:
                    growth_rate = (year_counts[last_year] - year_counts[prev_year]) / year_counts[prev_year]
                else:
                    growth_rate = 0.0
            else:
                growth_rate = 0.0

            # 筛选条件：TF-IDF >= 阈值 且 增长率 >= 15%
            if tf_idf >= self.dwsa_params["tfidf_threshold"] and growth_rate >= self.dwsa_params[
                "growth_rate_threshold"]:
                candidate_terms.append((term, pos))

        # 按词性分组
        nouns = [term for term in candidate_terms if term[1].startswith('n')]
        verbs = [term for term in candidate_terms if term[1].startswith('v')]
        adjectives = [term for term in candidate_terms if term[1].startswith('a')]

        # 各取Top 10%高频词
        top_nouns = nouns[:max(1, len(nouns) // 10)]
        top_verbs = verbs[:max(1, len(verbs) // 10)]
        top_adjectives = adjectives[:max(1, len(adjectives) // 10)]

        return top_nouns + top_verbs + top_adjectives

    def generate_word_pairs(self, candidate_terms: List[Tuple[str, str]]) -> List[
        Tuple[Tuple[str, str], Tuple[str, str]]]:
        """生成双词组合"""
        word_pairs = []

        # 分离名词、动词和形容词
        nouns = [term for term in candidate_terms if term[1].startswith('n')]
        verbs = [term for term in candidate_terms if term[1].startswith('v')]
        adjectives = [term for term in candidate_terms if term[1].startswith('a')]

        # 类型1: N + V
        for n in nouns:
            for v in verbs:
                word_pairs.append((n, v))

        # 类型2: N + Adj
        for n in nouns:
            for adj in adjectives:
                word_pairs.append((n, adj))

        # 类型3: Adj + V
        for adj in adjectives:
            for v in verbs:
                word_pairs.append((adj, v))

        return word_pairs

    def calculate_pmi(self, w1: Tuple[str, str], w2: Tuple[str, str],
                      yearly_results: Dict[int, Dict[str, Any]]) -> float:
        """计算改进的PMI分数"""
        # 总文档数
        total_docs = sum(len(results["pos_tags"]) for year, results in yearly_results.items())

        # 包含w1的文档数
        docs_with_w1 = 0
        # 包含w2的文档数
        docs_with_w2 = 0
        # 同句共现的文档数
        same_sentence_cooccur = 0
        # 跨段落共现的文档数
        cross_paragraph_cooccur = 0

        for year, results in yearly_results.items():
            pos_tags = results["pos_tags"]

            for doc in pos_tags:
                words_in_doc = [word for word, _ in doc]
                has_w1 = w1[0] in words_in_doc
                has_w2 = w2[0] in words_in_doc

                if has_w1:
                    docs_with_w1 += 1
                if has_w2:
                    docs_with_w2 += 1

                if has_w1 and has_w2:
                    # 检查是否在同一句中
                    same_sentence = False
                    for sentence in doc:
                        sentence_words = [word for word, _ in sentence]
                        if w1[0] in sentence_words and w2[0] in sentence_words:
                            same_sentence = True
                            break

                    if same_sentence:
                        same_sentence_cooccur += 1
                    else:
                        cross_paragraph_cooccur += 1

        # 计算概率
        p_w1 = docs_with_w1 / total_docs
        p_w2 = docs_with_w2 / total_docs
        p_w1_w2 = (same_sentence_cooccur + cross_paragraph_cooccur) / total_docs

        # 避免除零错误
        if p_w1 == 0 or p_w2 == 0 or p_w1_w2 == 0:
            return 0.0

        # 计算改进的PMI
        pmi = math.log(p_w1_w2 / (p_w1 * p_w2))
        pmi_dwsa = pmi * (1 + cross_paragraph_cooccur / (same_sentence_cooccur + 1))

        return pmi_dwsa

    def calculate_semantic_similarity(self, word1: str, word2: str) -> float:
        """计算两个词的语义相似度"""
        if not self.tokenizer or not self.model:
            return np.random.uniform(0.4, 0.9)  # 模型不可用时返回随机值

        # 编码两个词
        inputs1 = self.tokenizer(word1, return_tensors="pt")
        inputs2 = self.tokenizer(word2, return_tensors="pt")

        # 获取词向量
        with torch.no_grad():
            outputs1 = self.model(**inputs1)
            outputs2 = self.model(**inputs2)

        # 使用[CLS]标记的嵌入作为句子表示
        embedding1 = outputs1.last_hidden_state[:, 0, :]
        embedding2 = outputs2.last_hidden_state[:, 0, :]

        # 计算余弦相似度
        similarity = cosine_similarity(embedding1, embedding2).item()

        return similarity

    def calculate_citation_burst(self, word1: str, word2: str, literature: List[Dict[str, str]]) -> float:
        """计算词对的引用突增指数"""
        # 找出包含词对的文献
        relevant_docs = []
        for doc in literature:
            abstract = doc.get("abstract", "")
            if word1 in abstract and word2 in abstract:
                relevant_docs.append(doc)

        if not relevant_docs:
            return 0.0

        # 按年份分组并计算每年的引用数
        citations_by_year = defaultdict(int)
        for doc in relevant_docs:
            year = doc.get("year", 2025)
            citations = doc.get("citations", 0)
            citations_by_year[year] += citations

        # 计算引用突增 (简化版)
        sorted_years = sorted(citations_by_year.keys())
        if len(sorted_years) < 2:
            return citations_by_year[sorted_years[0]] / 10.0

        # 计算最近两年的增长率
        last_year = sorted_years[-1]
        prev_year = sorted_years[-2]

        current_citations = citations_by_year.get(last_year, 0)
        previous_citations = citations_by_year.get(prev_year, 0)

        if previous_citations == 0:
            return current_citations / 10.0

        growth_rate = (current_citations - previous_citations) / previous_citations
        burst_score = min(10.0, growth_rate * 2)  # 缩放以保持在0-10范围内

        return burst_score

    def get_hot_technology_areas(self, count: int) -> List[str]:
        """从arXiv和USPTO网站首页获取热点技术领域"""
        print(f"正在从arXiv和USPTO网站首页获取{count}个热点技术领域...")

        # 分别获取两个网站的热点技术
        arXiv_areas = self._get_arXiv_hot_areas()
        uspto_areas = self._get_uspto_hot_areas()

        # 合并并去重
        combined_areas = list(set(arXiv_areas + uspto_areas))

        # 如果数量不足，添加默认领域
        if len(combined_areas) < count:
            default_areas = [
                "人工智能", "量子计算", "区块链", "生物技术",
                "清洁能源", "物联网", "大数据", "机器人技术",
                "虚拟现实", "增强现实", "元宇宙", "自动驾驶",
                "脑机接口", "基因编辑", "量子通信", "合成生物学",
                "神经技术", "纳米技术", "边缘计算", "可持续能源"
            ]
            # 只添加不在combined_areas中的领域
            for area in default_areas:
                if area not in combined_areas:
                    combined_areas.append(area)
                if len(combined_areas) >= count:
                    break

        return combined_areas[:count]

    def _get_arXiv_hot_areas(self) -> List[str]:
        """从arXiv首页获取热点技术领域"""
        url = "https://arxiv.org/"
        try:
            response = requests.get(url)
            response.raise_for_status()
            html_content = response.text

            # 使用正则表达式提取标题中的技术名词
            # 这里仅作示例，实际可能需要更复杂的模式
            tech_pattern = re.compile(r'<span class="descriptor">(.*?)</span>')
            matches = tech_pattern.findall(html_content)

            # 对提取的内容进行清理和过滤
            cleaned_areas = []
            for match in matches:
                # 简单清理，去除多余字符
                area = match.strip().replace('\n', ' ').replace('\r', '')
                if area:
                    cleaned_areas.append(area)

            return cleaned_areas
        except Exception as e:
            print(f"获取arXiv热点技术失败: {e}")
            return []

    def _get_uspto_hot_areas(self) -> List[str]:
        """从USPTO首页获取热点技术领域"""
        url = "https://www.uspto.gov/"
        try:
            response = requests.get(url)
            response.raise_for_status()
            html_content = response.text

            # 使用正则表达式提取头条中的技术名词
            # 这里仅作示例，实际可能需要更复杂的模式
            tech_pattern = re.compile(r'<h3 class="heading-3">(.*?)</h3>')
            matches = tech_pattern.findall(html_content)

            # 对提取的内容进行清理和过滤
            cleaned_areas = []
            for match in matches:
                # 简单清理，去除多余字符
                area = match.strip().replace('\n', ' ').replace('\r', '')
                if area:
                    cleaned_areas.append(area)

            return cleaned_areas
        except Exception as e:
            print(f"获取USPTO热点技术失败: {e}")
            return []


def main():
    """程序主函数"""
    print("=" * 50)
    print("DeepSeek 颠覆性技术发现系统 v1.0")
    print("=" * 50 + "\n")

    # 从环境变量获取API密钥
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        api_key = input("请输入你的DeepSeek API密钥: ").strip()

    # 初始化分析器
    try:
        analyzer = DeepSeekTechDiscovery(api_key)
        print("\n✔ 系统初始化成功，模型加载完成")
    except Exception as e:
        print(f"\n❌ 系统初始化失败: {str(e)}")
        return

    while True:
        print("\n" + "=" * 50)
        print("主菜单")
        print("1. 分析热点技术领域")
        print("2. 自定义技术领域分析")
        print("3. 交叉领域创新分析")
        print("4. 导出最近分析结果")
        print("0. 退出系统")

        choice = input("\n请选择功能 (0-4): ").strip()

        # 退出系统
        if choice == "0":
            print("\n感谢使用，再见！")
            break

        # 分析热点技术领域
        elif choice == "1":
            print("\n" + "=" * 50)
            print("热点技术领域分析")
            print("=" * 50)

            while True:
                try:
                    count = int(input("\n请输入要分析的热点领域数量 (3-10): "))
                    if 3 <= count <= 10:
                        break
                    print("请输入3-10之间的数字！")
                except ValueError:
                    print("请输入有效数字！")

            try:
                print("\n正在获取最新热点领域...")
                recommended_areas = analyzer.get_hot_technology_areas(count)

                print("\n当前热点技术领域排名:")
                for i, area in enumerate(recommended_areas, 1):
                    print(f"{i}. {area}")

                confirm = input("\n是否分析这些领域？(y/n): ").lower()
                if confirm == 'y':
                    print("\n开始分析技术趋势...")
                    trends = analyzer.analyze_technology_trends(recommended_areas)
                    disruptive_patterns = analyzer.identify_disruptive_patterns(trends)

                    if disruptive_patterns:
                        print("\n" + "=" * 50)
                        print("颠覆性技术分析结果")
                        print("=" * 50)
                        for i, pattern in enumerate(disruptive_patterns[:10], 1):  # 最多显示10个
                            print(f"\n{i}. 【{pattern['technology_area']}】{pattern['technology']}")
                            print(f"   🔍 颠覆性评分: {pattern['disruptive_score']}/10")
                            print(f"   🎯 应用场景: {', '.join(pattern['applications']) or '暂无数据'}")
                            print(f"   💡 潜在影响: {pattern['potential_impact']}")

                        # 自动保存结果
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = f"disruptive_tech_{timestamp}.csv"
                        analyzer.export_to_csv(disruptive_patterns, filename)
                        print(f"\n分析结果已保存到 {filename}")
                    else:
                        print("\n⚠ 未识别到显著的颠覆性技术")
            except Exception as e:
                print(f"分析热点技术领域时出错: {e}")

        # 自定义技术领域分析
        elif choice == "2":
            print("\n" + "=" * 50)
            print("自定义技术领域分析")
            print("=" * 50)
            areas_input = input("\n请输入要分析的技术领域，多个领域用逗号分隔: ").strip()
            custom_areas = [area.strip() for area in areas_input.split(',') if area.strip()]
            if custom_areas:
                print("\n开始分析技术趋势...")
                trends = analyzer.analyze_technology_trends(custom_areas)
                disruptive_patterns = analyzer.identify_disruptive_patterns(trends)

                if disruptive_patterns:
                    print("\n" + "=" * 50)
                    print("颠覆性技术分析结果")
                    print("=" * 50)
                    for i, pattern in enumerate(disruptive_patterns[:10], 1):  # 最多显示10个
                        print(f"\n{i}. 【{pattern['technology_area']}】{pattern['technology']}")
                        print(f"   🔍 颠覆性评分: {pattern['disruptive_score']}/10")
                        print(f"   🎯 应用场景: {', '.join(pattern['applications']) or '暂无数据'}")
                        print(f"   💡 潜在影响: {pattern['potential_impact']}")

                    # 自动保存结果
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"disruptive_tech_{timestamp}.csv"
                    analyzer.export_to_csv(disruptive_patterns, filename)
                    print(f"\n分析结果已保存到 {filename}")
                else:
                    print("\n⚠ 未识别到显著的颠覆性技术")
            else:
                print("未输入有效的技术领域，请重新尝试。")

        # 交叉领域创新分析
        elif choice == "3":
            print("\n" + "=" * 50)
            print("交叉领域创新分析")
            print("=" * 50)
            area1 = input("\n请输入第一个技术领域: ").strip()
            area2 = input("请输入第二个技术领域: ").strip()
            if area1 and area2:
                cross_domain_pairs = analyzer.analyze_cross_domain_innovation(area1, area2)
                if cross_domain_pairs:
                    print("\n" + "=" * 50)
                    print("交叉领域创新分析结果")
                    print("=" * 50)
                    for pair in cross_domain_pairs[:10]:  # 最多显示10个
                        print(f"\n- 词对: {pair['pair']}")
                        print(f"  类型: {pair['type']}")
                        print(f"  共现分数: {pair['cooccurrence_score']}")
                        print(f"  语义分数: {pair['semantic_score']}")
                        print(f"  领域跨度分数: {pair['domain_span_score']}")
                        print(f"  创新分数: {pair['innovation_score']}")

                    # 自动保存结果
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"cross_domain_{timestamp}.csv"
                    analyzer.export_to_csv(cross_domain_pairs, filename)
                    print(f"\n分析结果已保存到 {filename}")
                else:
                    print("\n⚠ 未识别到显著的交叉领域创新词对")
            else:
                print("请输入有效的技术领域，请重新尝试。")

        # 导出最近分析结果
        elif choice == "4":
            print("\n" + "=" * 50)
            print("导出最近分析结果")
            print("=" * 50)
            # 假设最近的分析结果存储在disruptive_patterns或cross_domain_pairs中
            if 'disruptive_patterns' in locals() and disruptive_patterns:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"disruptive_tech_export_{timestamp}.csv"
                analyzer.export_to_csv(disruptive_patterns, filename)
                print(f"\n最近的颠覆性技术分析结果已导出到 {filename}")
            elif 'cross_domain_pairs' in locals() and cross_domain_pairs:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"cross_domain_export_{timestamp}.csv"
                analyzer.export_to_csv(cross_domain_pairs, filename)
                print(f"\n最近的交叉领域创新分析结果已导出到 {filename}")
            else:
                print("\n没有最近的分析结果可供导出，请先进行分析。")
        else:
            print("无效的选择，请输入0-4之间的数字。")


if __name__ == "__main__":
    main()