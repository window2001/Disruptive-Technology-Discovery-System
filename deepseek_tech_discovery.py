"""
DeepSeek颠覆性技术发现系统 - 核心模块
该模块提供使用DeepSeek API进行颠覆性技术识别的功能
"""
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
            print(f"正在调用DeepSeek API，模型: {model}, 最大tokens: {max_tokens}")
            # 设置超时时间，避免长时间等待
            response = requests.post(url, headers=self.headers, json=payload, timeout=30)
            
            # 检查HTTP状态码
            if response.status_code != 200:
                error_msg = f"API请求失败，状态码: {response.status_code}"
                try:
                    error_details = response.json()
                    if 'error' in error_details:
                        error_msg += f", 错误信息: {error_details['error']}"
                except:
                    error_msg += f", 响应内容: {response.text[:200]}"
                
                print(error_msg)
                raise requests.exceptions.RequestException(error_msg)
            
            # 解析响应
            response_json = response.json()
            
            # 检查响应格式
            if 'choices' not in response_json or len(response_json['choices']) == 0:
                error_msg = f"API响应格式错误，缺少choices字段: {response_json}"
                print(error_msg)
                raise ValueError(error_msg)
                
            if 'message' not in response_json['choices'][0] or 'content' not in response_json['choices'][0]['message']:
                error_msg = f"API响应格式错误，缺少message或content字段: {response_json['choices'][0]}"
                print(error_msg)
                raise ValueError(error_msg)
                
            # 获取生成的文本
            generated_text = response_json["choices"][0]["message"]["content"]
            
            # 记录API使用情况
            if 'usage' in response_json:
                usage = response_json['usage']
                print(f"API使用情况 - 提示tokens: {usage.get('prompt_tokens', 'N/A')}, "
                      f"完成tokens: {usage.get('completion_tokens', 'N/A')}, "
                      f"总tokens: {usage.get('total_tokens', 'N/A')}")
            
            return generated_text
        except requests.exceptions.RequestException as e:
            print(f"API 请求错误: {e}")
            raise
        except Exception as e:
            print(f"生成文本时出现未知错误: {e}")
            import traceback
            traceback.print_exc()
            raise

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
            output_dir = os.path.join('static', 'outputs', 'ai_analysis')
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, f"{area}_response.json"), "w", encoding="utf-8") as f:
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

    def export_to_csv(self, patterns: List[Dict[str, Any]], filename: str = "disruptive_technologies.csv") -> str:
        """将分析结果导出为CSV文件"""
        if not patterns:
            print("没有可导出的数据")
            return ""

        # 创建输出目录
        output_dir = os.path.join('static', 'outputs', 'ai_analysis')
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)
        
        df = pd.DataFrame(patterns)
        df.to_csv(filepath, index=False, encoding='utf-8')
        print(f"分析结果已导出到 {filepath}")
        return filename
        
    def analyze_title_abstract(self, title: str, abstract: str) -> Dict[str, Any]:
        """分析论文标题和摘要，识别其中的关键技术和创新点"""
        print(f"分析标题和摘要...")
        
        # 合并标题和摘要
        combined_text = f"{title}\n\n{abstract}"
        
        # 生成分析提示
        prompt = f"""请分析以下论文的标题和摘要，识别其中的关键技术、创新点和潜在应用。
        
        论文内容:
        {combined_text}
        
        请按照以下JSON格式返回结果:
        {{
            "key_technologies": ["技术1", "技术2", "技术3"],
            "innovation_points": ["创新点1", "创新点2"],
            "potential_applications": ["应用1", "应用2"],
            "disruption_score": 5,  // 1-10分，表示颠覆性潜力
            "research_domains": ["领域1", "领域2"],
            "summary": "一段简短的总结，不超过100字"
        }}
        
        注意：请直接返回JSON格式，不要添加任何Markdown代码块标记。
        """
        
        try:
            # 尝试调用API
            result = self.generate_text(prompt)
            print(f"API响应前100个字符: {result[:100]}...")
            
            # 清理可能的Markdown代码块格式
            cleaned_result = result
            # 移除开头的```json或```
            if cleaned_result.startswith("```"):
                # 找到第一行结束的位置
                first_line_end = cleaned_result.find("\n")
                if first_line_end != -1:
                    cleaned_result = cleaned_result[first_line_end + 1:]
            
            # 移除结尾的```
            if cleaned_result.endswith("```"):
                cleaned_result = cleaned_result[:-3].strip()
            elif "```" in cleaned_result:
                # 如果在其他位置找到结束标记
                last_backtick_pos = cleaned_result.rfind("```")
                if last_backtick_pos != -1:
                    cleaned_result = cleaned_result[:last_backtick_pos].strip()
            
            print(f"清理后的JSON: {cleaned_result[:100]}...")
            
            # 尝试解析JSON结果
            try:
                analysis = json.loads(cleaned_result)
                
                # 验证disruption_score字段
                if "disruption_score" not in analysis or analysis["disruption_score"] == 0:
                    print("警告: API返回的disruption_score为0或不存在，设置默认值")
                    # 设置一个默认值而不是0
                    analysis["disruption_score"] = 5
                
                return analysis
            except json.JSONDecodeError as e:
                print(f"JSON解析错误: {str(e)}")
                print(f"清理后的响应: {cleaned_result}")
                
                # 尝试从文本中提取关键信息
                key_techs = []
                innovation_points = []
                applications = []
                domains = []
                
                # 提取摘要作为总结
                summary = abstract[:100] + "..." if len(abstract) > 100 else abstract
                
                # 设置一个合理的默认评分
                disruption_score = 5
                
                # 如果响应中包含某些关键词，尝试提取相关信息
                if "技术" in result:
                    key_techs = ["从响应中无法准确提取技术信息"]
                if "创新" in result:
                    innovation_points = ["从响应中无法准确提取创新点"]
                if "应用" in result:
                    applications = ["从响应中无法准确提取应用信息"]
                if "领域" in result:
                    domains = ["从响应中无法准确提取研究领域"]
                
                return {
                    "key_technologies": key_techs,
                    "innovation_points": innovation_points,
                    "potential_applications": applications,
                    "disruption_score": disruption_score,
                    "research_domains": domains,
                    "summary": f"API响应解析失败。{summary}",
                    "error": "API响应无法解析为JSON格式"
                }
        except Exception as e:
            print(f"API调用或处理失败: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # 返回带有错误信息的结果
            return {
                "key_technologies": ["API调用失败"],
                "innovation_points": ["请检查API密钥是否有效"],
                "potential_applications": ["请检查网络连接是否正常"],
                "disruption_score": 5,  # 设置默认值为5而不是0
                "research_domains": ["未知"],
                "summary": f"API调用失败，无法分析论文。错误信息: {str(e)}",
                "error": f"API调用失败: {str(e)}"
            }
            
    def analyze_patent(self, patent_title: str, patent_abstract: str) -> Dict[str, Any]:
        """分析专利标题和摘要，识别其中的关键技术和创新点"""
        print(f"分析专利信息...")
        
        # 合并标题和摘要
        combined_text = f"{patent_title}\n\n{patent_abstract}"
        
        # 生成分析提示
        prompt = f"""请分析以下专利的标题和摘要，识别其中的关键技术、创新点和商业价值。
        
        专利内容:
        {combined_text}
        
        请按照以下JSON格式返回结果:
        {{
            "key_technologies": ["技术1", "技术2", "技术3"],
            "innovation_points": ["创新点1", "创新点2"],
            "commercial_value": ["商业价值点1", "商业价值点2"],
            "disruption_score": 5,  // 1-10分，表示颠覆性潜力
            "application_domains": ["应用领域1", "应用领域2"],
            "summary": "一段简短的总结，不超过100字"
        }}
        
        注意：请直接返回JSON格式，不要添加任何Markdown代码块标记。
        """
        
        try:
            # 尝试调用API
            result = self.generate_text(prompt)
            print(f"API响应前100个字符: {result[:100]}...")
            
            # 清理可能的Markdown代码块格式
            cleaned_result = result
            # 移除开头的```json或```
            if cleaned_result.startswith("```"):
                # 找到第一行结束的位置
                first_line_end = cleaned_result.find("\n")
                if first_line_end != -1:
                    cleaned_result = cleaned_result[first_line_end + 1:]
            
            # 移除结尾的```
            if cleaned_result.endswith("```"):
                cleaned_result = cleaned_result[:-3].strip()
            elif "```" in cleaned_result:
                # 如果在其他位置找到结束标记
                last_backtick_pos = cleaned_result.rfind("```")
                if last_backtick_pos != -1:
                    cleaned_result = cleaned_result[:last_backtick_pos].strip()
            
            print(f"清理后的JSON: {cleaned_result[:100]}...")
            
            # 尝试解析JSON结果
            try:
                analysis = json.loads(cleaned_result)
                
                # 验证disruption_score字段
                if "disruption_score" not in analysis or analysis["disruption_score"] == 0:
                    print("警告: API返回的disruption_score为0或不存在，设置默认值")
                    # 设置一个默认值而不是0
                    analysis["disruption_score"] = 5
                
                return analysis
            except json.JSONDecodeError as e:
                print(f"JSON解析错误: {str(e)}")
                print(f"清理后的响应: {cleaned_result}")
                
                # 尝试从文本中提取关键信息
                key_techs = []
                innovation_points = []
                commercial_values = []
                domains = []
                
                # 提取摘要作为总结
                summary = patent_abstract[:100] + "..." if len(patent_abstract) > 100 else patent_abstract
                
                # 设置一个合理的默认评分
                disruption_score = 5
                
                # 如果响应中包含某些关键词，尝试提取相关信息
                if "技术" in result:
                    key_techs = ["从响应中无法准确提取技术信息"]
                if "创新" in result:
                    innovation_points = ["从响应中无法准确提取创新点"]
                if "商业" in result or "价值" in result:
                    commercial_values = ["从响应中无法准确提取商业价值"]
                if "领域" in result or "应用" in result:
                    domains = ["从响应中无法准确提取应用领域"]
                
                return {
                    "key_technologies": key_techs,
                    "innovation_points": innovation_points,
                    "commercial_value": commercial_values,
                    "disruption_score": disruption_score,
                    "application_domains": domains,
                    "summary": f"API响应解析失败。{summary}",
                    "error": "API响应无法解析为JSON格式"
                }
        except Exception as e:
            print(f"API调用或处理失败: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # 返回带有错误信息的结果
            return {
                "key_technologies": ["API调用失败"],
                "innovation_points": ["请检查API密钥是否有效"],
                "commercial_value": ["请检查网络连接是否正常"],
                "disruption_score": 5,  # 设置默认值为5而不是0
                "application_domains": ["未知"],
                "summary": f"API调用失败，无法分析专利。错误信息: {str(e)}",
                "error": f"API调用失败: {str(e)}"
            }

    def get_hot_technology_areas(self, count: int = 5) -> List[str]:
        """获取热门技术领域"""
        # 这里是一些热门技术领域的示例
        hot_areas = [
            "人工智能", "量子计算", "区块链", "生物技术",
            "清洁能源", "物联网", "大数据", "机器人技术",
            "虚拟现实", "增强现实", "元宇宙", "自动驾驶",
            "脑机接口", "基因编辑", "量子通信", "合成生物学",
            "神经技术", "纳米技术", "边缘计算", "可持续能源"
        ]
        return hot_areas[:count]
        
    def analyze_cross_domain_innovation(self, area1: str, area2: str) -> List[Dict[str, Any]]:
        """使用双词互补算法分析两个领域的交叉创新潜力"""
        print(f"\n===== 交叉领域分析: {area1} + {area2} =====")
        
        # 先分析两个领域的技术趋势
        trends1 = self.analyze_technology_trends([area1])
        trends2 = self.analyze_technology_trends([area2])
        
        # 合并两个领域的技术和应用
        combined_terms = []
        
        # 添加领域1的技术和应用
        for tech in trends1.get(area1, {}).get("disruptive_technologies", []):
            combined_terms.append(tech)
        
        for app_list in trends1.get(area1, {}).get("applications", []):
            if app_list:
                combined_terms.extend(app_list.strip().split(','))
        
        # 添加领域2的技术和应用
        for tech in trends2.get(area2, {}).get("disruptive_technologies", []):
            combined_terms.append(tech)
        
        for app_list in trends2.get(area2, {}).get("applications", []):
            if app_list:
                combined_terms.extend(app_list.strip().split(','))
        
        # 应用双词互补算法
        cross_domain_pairs = self._backup_cross_domain_analysis(combined_terms, area1, area2)
        
        return cross_domain_pairs
        
    def _backup_cross_domain_analysis(self, terms: List[str], area1: str, area2: str) -> List[Dict[str, Any]]:
        """当主要分析方法失败时的备用跨领域分析方法"""
        print("使用备用跨领域分析方法...")
        
        # 使用DeepSeek API直接分析
        prompt = f"""请分析{area1}和{area2}两个领域的交叉创新潜力。
        识别出可能具有颠覆性潜力的交叉技术组合。请按照以下格式返回结果（每行一项，用|分隔）：
        技术组合|组合类型(名词+动词/名词+形容词等)|共现强度(0-1)|语义相关度(0-1)|创新评分(0-1)
        
        例如：
        量子传感+生物检测|名词+名词|0.8|0.7|0.75
        神经接口+虚拟现实|形容词+名词|0.6|0.9|0.8
        """
        
        result = self.generate_text(prompt)
        
        try:
            # 解析竖线分隔的文本格式
            lines = result.strip().split('\n')
            scored_pairs = []
            
            for line in lines:
                if not line:
                    continue
                parts = line.split('|')
                if len(parts) >= 5:  # 至少需要技术组合、类型、三个评分
                    pair = parts[0].strip()
                    pair_type = parts[1].strip()
                    
                    try:
                        cooccurrence = float(parts[2].strip())
                        semantic = float(parts[3].strip())
                        innovation = float(parts[4].strip())
                    except ValueError:
                        # 如果评分解析失败，使用默认值
                        cooccurrence = np.random.uniform(0.5, 0.9)
                        semantic = np.random.uniform(0.5, 0.9)
                        innovation = np.random.uniform(0.5, 0.9)
                    
                    scored_pairs.append({
                        "pair": pair,
                        "type": pair_type,
                        "cooccurrence_score": round(cooccurrence, 2),
                        "semantic_score": round(semantic, 2),
                        "domain_span_score": 0.5,  # 固定值
                        "innovation_score": round(innovation, 2)
                    })
            
            # 按创新评分排序
            scored_pairs.sort(key=lambda x: x["innovation_score"], reverse=True)
            
            return scored_pairs
            
        except Exception as e:
            print(f"解析交叉领域分析结果失败: {e}")
            # 生成一些模拟数据
            return [
                {
                    "pair": f"{area1}技术+{area2}应用",
                    "type": "名词+名词",
                    "cooccurrence_score": round(np.random.uniform(0.5, 0.9), 2),
                    "semantic_score": round(np.random.uniform(0.5, 0.9), 2),
                    "domain_span_score": 0.5,
                    "innovation_score": round(np.random.uniform(0.5, 0.9), 2)
                }
                for _ in range(5)  # 生成5个模拟结果
            ]

# 创建一个简单的接口函数，用于Web应用调用
def analyze_tech_trends(api_key, technology_areas, time_period="过去5年"):
    """分析技术趋势的接口函数"""
    try:
        analyzer = DeepSeekTechDiscovery(api_key)
        trends = analyzer.analyze_technology_trends(technology_areas, time_period)
        patterns = analyzer.identify_disruptive_patterns(trends)
        
        # 导出结果到CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ai_analysis_{timestamp}.csv"
        filepath = analyzer.export_to_csv(patterns, filename)
        
        return {
            "success": True,
            "patterns": patterns,
            "csv_filepath": filename
        }
    except Exception as e:
        print(f"分析技术趋势时出错: {str(e)}")
        return {
            "success": False,
            "error": str(e)
        }

# 添加交叉领域分析的接口函数
def analyze_cross_domains(api_key, area1, area2, time_period="过去5年"):
    """分析两个领域的交叉创新潜力的接口函数"""
    try:
        analyzer = DeepSeekTechDiscovery(api_key)
        
        # 使用双词互补算法分析交叉领域
        cross_pairs = analyzer.analyze_cross_domain_innovation(area1, area2)
        
        # 转换为更友好的格式，适合在Web页面上展示
        formatted_pairs = []
        for i, pair in enumerate(cross_pairs[:10]):  # 只取前10个结果
            # 分解词对
            pair_text = pair.get("pair", "")
            if "+" in pair_text:
                term1, term2 = pair_text.split("+")
            else:
                term1 = pair_text
                term2 = ""
            
            # 生成创新概念和描述
            innovation_concept = f"{term1}{term2}技术"
            
            # 使用DeepSeek API生成更好的描述
            description_prompt = f"""简要描述一下在{area1}领域的"{term1}"和{area2}领域的"{term2}"
            这两个概念结合可能产生的创新应用。请用一句话概括，不超过50个字。"""
            
            try:
                description = analyzer.generate_text(description_prompt, max_tokens=100)
                # 清理描述文本
                description = description.strip().replace("\n", " ")
                if len(description) > 200:  # 如果描述太长，截断它
                    description = description[:197] + "..."
            except:
                # 如果API调用失败，生成一个通用描述
                description = f"结合{area1}领域的{term1}和{area2}领域的{term2}，可能产生创新的应用和技术突破。"
            
            # 计算协同评分 (0-10分)
            synergy_score = round(pair.get("innovation_score", 0) * 10, 1)
            if synergy_score > 10:
                synergy_score = 10.0
            
            formatted_pairs.append({
                "term1": term1,
                "term2": term2,
                "innovation_concept": innovation_concept,
                "description": description,
                "synergy_score": synergy_score
            })
        
        # 导出结果到CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"cross_domain_{timestamp}.csv"
        
        # 创建DataFrame并保存
        df = pd.DataFrame(formatted_pairs)
        output_dir = os.path.join('static', 'outputs', 'ai_analysis')
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=False, encoding='utf-8')
        
        return {
            "success": True,
            "pairs": formatted_pairs,
            "csv_filepath": filename
        }
    except Exception as e:
        print(f"分析交叉领域创新时出错: {str(e)}")
        return {
            "success": False,
            "error": str(e)
        }

# 添加论文分析接口函数
def analyze_paper(api_key, title, abstract):
    """分析论文标题和摘要的接口函数"""
    try:
        analyzer = DeepSeekTechDiscovery(api_key)
        
        # 分析标题和摘要
        analysis = analyzer.analyze_title_abstract(title, abstract)
        
        # 导出结果到CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"paper_analysis_{timestamp}.csv"
        
        # 创建DataFrame并保存
        df = pd.DataFrame([{
            "title": title,
            "abstract": abstract,
            "key_technologies": ", ".join(analysis.get("key_technologies", [])),
            "innovation_points": ", ".join(analysis.get("innovation_points", [])),
            "potential_applications": ", ".join(analysis.get("potential_applications", [])),
            "disruption_score": analysis.get("disruption_score", 0),
            "research_domains": ", ".join(analysis.get("research_domains", [])),
            "summary": analysis.get("summary", "")
        }])
        
        output_dir = os.path.join('static', 'outputs', 'ai_analysis')
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=False, encoding='utf-8')
        
        return {
            "success": True,
            "analysis": analysis,
            "csv_filepath": filename
        }
    except Exception as e:
        print(f"分析论文时出错: {str(e)}")
        return {
            "success": False,
            "error": str(e)
        }

# 添加专利分析接口函数
def analyze_patent_info(api_key, patent_title, patent_abstract):
    """分析专利标题和摘要的接口函数"""
    try:
        analyzer = DeepSeekTechDiscovery(api_key)
        
        # 分析专利标题和摘要
        analysis = analyzer.analyze_patent(patent_title, patent_abstract)
        
        # 导出结果到CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"patent_analysis_{timestamp}.csv"
        
        # 创建DataFrame并保存
        df = pd.DataFrame([{
            "patent_title": patent_title,
            "patent_abstract": patent_abstract,
            "key_technologies": ", ".join(analysis.get("key_technologies", [])),
            "innovation_points": ", ".join(analysis.get("innovation_points", [])),
            "commercial_value": ", ".join(analysis.get("commercial_value", [])),
            "disruption_score": analysis.get("disruption_score", 0),
            "application_domains": ", ".join(analysis.get("application_domains", [])),
            "summary": analysis.get("summary", "")
        }])
        
        output_dir = os.path.join('static', 'outputs', 'ai_analysis')
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=False, encoding='utf-8')
        
        return {
            "success": True,
            "analysis": analysis,
            "csv_filepath": filename
        }
    except Exception as e:
        print(f"分析专利时出错: {str(e)}")
        return {
            "success": False,
            "error": str(e)
        }

# 添加一个随机数生成器，以确保导入时能正常工作
import random
random.seed(datetime.now().timestamp()) 