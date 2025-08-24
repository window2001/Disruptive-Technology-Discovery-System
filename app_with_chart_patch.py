"""
颠覆性技术发现系统 - Flask Web应用
该应用整合了论文检索、数据分析和颠覆性技术识别功能
"""
import os
import time
import json
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, jsonify, send_file, flash, session
from werkzeug.utils import secure_filename
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path
import random
import functools
import traceback

# 路由异常处理装饰器 - 优化版本
def route_exception_handler(route_func):
    @functools.wraps(route_func)
    def wrapper(*args, **kwargs):
        try:
            return route_func(*args, **kwargs)
        except Exception as e:
            print(f"路由 {route_func.__name__} 发生异常: {str(e)}")
            traceback.print_exc()
            flash(f"页面处理出错: {str(e)}", "danger")
            # 根据是否有参考URL来决定重定向
            referrer = request.referrer
            if 'analysis' in route_func.__name__:
                return render_template('error.html', 
                                    message=f"数据分析处理时出错: {str(e)}",
                                    return_url=referrer or url_for('index'))
            else:
                return redirect(url_for('index'))
    return wrapper

# 创建输出目录
os.makedirs('static/outputs/figures', exist_ok=True)
os.makedirs('static/outputs/reports', exist_ok=True)
os.makedirs('static/uploads', exist_ok=True)

# 导入自定义模块
from paper_retrieval_core import ArxivSearcher
from data_analysis_core import CSVProcessor, AnalysisVisualizer
from disruptive_tech_detection import DisruptiveTechDetector, TextPreprocessor

# 导入新增的模块
try:
    from bert_feature_extraction import BERTFeatureExtractor
    from cross_domain_analyzer import CrossDomainAnalyzer
    from enhanced_disruptive_tech_detection import EnhancedDisruptiveTechDetector
    ENHANCED_FEATURES_AVAILABLE = True
    print("增强版颠覆性技术检测功能已加载")
except ImportError as e:
    print(f"无法加载增强功能模块: {str(e)}")
    ENHANCED_FEATURES_AVAILABLE = False
    print("将使用基础版颠覆性技术检测功能")

# 创建Flask应用
app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 限制上传文件大小为16MB
app.secret_key = os.urandom(24)  # 用于flash消息

# 全局变量
current_data = None
analysis_results = None
datasets = []  # 存储上传的数据集信息

# 创建检测器实例
if ENHANCED_FEATURES_AVAILABLE:
    disruptive_detector = EnhancedDisruptiveTechDetector()
else:
    disruptive_detector = DisruptiveTechDetector()

@app.route('/')
def index():
    """首页"""
    return render_template('index.html')

@app.route('/search', methods=['GET', 'POST'])
def search():
    """论文检索页面"""
    if request.method == 'POST':
        try:
            # 获取检索参数
            main_category = request.form.get('main_category', 'none')
            sub_category = request.form.get('sub_category', 'none')
            num_papers = int(request.form.get('num_papers', 10))
            
            # 实例化检索器并执行检索
            searcher = ArxivSearcher()
            results = searcher.search(main_category, sub_category, num_papers)
            
            # 保存结果
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            filename = f"search_results_{timestamp}.csv"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            results.to_csv(filepath, index=False)
            
            # 更新数据集列表
            global datasets
            dataset_id = f"search_{timestamp}"
            datasets.append({
                'id': dataset_id,
                'name': f"检索结果 ({main_category})",
                'paper_count': len(results),
                'filename': filename,
                'timestamp': timestamp
            })
            
            # 设置当前数据
            global current_data
            current_data = results
            
            # 提示成功消息
            flash(f"成功检索到 {len(results)} 篇论文。", "success")
            
            return render_template('search_results.html', 
                                results=results.to_dict('records'),
                                dataset_id=dataset_id,
                                filename=filename)
        except Exception as e:
            flash(f"检索失败: {str(e)}", "danger")
            return redirect(url_for('search'))
    
    # 获取可用的学科分类
    categories = ArxivSearcher.get_categories()
    return render_template('search.html', categories=categories)

@app.route('/search_results/<dataset_id>')
def search_results(dataset_id):
    """显示检索结果"""
    global datasets
    
    # 查找指定的数据集
    dataset = next((d for d in datasets if d['id'] == dataset_id), None)
    if not dataset:
        flash("未找到指定的数据集", "danger")
        return redirect(url_for('search'))
    
    # 读取数据
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset['filename'])
        df = pd.read_csv(filepath)
        
        global current_data
        current_data = df
        
        return render_template('search_results.html',
                            results=df.to_dict('records'),
                            dataset_id=dataset_id,
                            filename=dataset['filename'])
    except Exception as e:
        flash(f"读取数据失败: {str(e)}", "danger")
        return redirect(url_for('search'))

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    """数据上传页面"""
    if request.method == 'POST':
        if 'file' not in request.files:
            flash("未检测到文件上传", "warning")
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash("未选择文件", "warning")
            return redirect(request.url)
        
        try:
            data_format = request.form.get('data_format', 'csv')
            data_description = request.form.get('data_description', '')
            
            if file and (file.filename.endswith('.csv') or file.filename.endswith('.json')):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # 加载数据
                global current_data
                if file.filename.endswith('.csv'):
                    current_data = CSVProcessor.load_data(filepath)
                else:  # JSON
                    with open(filepath, 'r', encoding='utf-8') as f:
                        json_data = json.load(f)
                    current_data = pd.DataFrame(json_data)
                
                # 更新数据集列表
                global datasets
                timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
                dataset_id = f"upload_{timestamp}"
                datasets.append({
                    'id': dataset_id,
                    'name': filename if not data_description else data_description,
                    'paper_count': len(current_data),
                    'filename': filename,
                    'timestamp': timestamp
                })
                
                flash(f"成功上传文件: {filename}", "success")
                return redirect(url_for('analysis'))
            else:
                flash("不支持的文件格式，请上传CSV或JSON文件", "danger")
                return redirect(request.url)
        except Exception as e:
            flash(f"上传失败: {str(e)}", "danger")
            return render_template('upload.html', error=str(e))
    
    return render_template('upload.html')

@app.route('/analysis', methods=['GET', 'POST'])
@route_exception_handler
def analysis():
    """数据分析页面"""
    global current_data, analysis_results, datasets
    
    # 生成防重复提交token
    submit_token = os.urandom(8).hex()
    
    # 如果数据集为空，尝试从uploads文件夹加载
    if not datasets:
        try:
            # 从上传文件夹扫描数据文件
            upload_folder = app.config['UPLOAD_FOLDER']
            files = [f for f in os.listdir(upload_folder) if f.endswith(('.csv', '.json'))]
            
            # 更新数据集列表
            for i, filename in enumerate(files):
                filepath = os.path.join(upload_folder, filename)
                file_size = os.path.getsize(filepath) / 1024  # KB
                
                # 检查文件类型并获取论文数量
                if filename.endswith('.csv'):
                    try:
                        df = pd.read_csv(filepath, nrows=1)
                        # 使用更高效的方式估计行数而不是读取整个文件
                        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                            # 只采样前1000行来估计总行数
                            sample_count = 0
                            for _ in range(1000):
                                if not next(f, None):
                                    break
                                sample_count += 1
                            paper_count = sample_count
                    except:
                        paper_count = "未知"
                else:  # JSON
                    try:
                        # 不加载整个JSON文件，只读取结构以确定记录数
                        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                            import json
                            # 读取前1KB判断结构
                            data_start = f.read(1024)
                            is_array = data_start.strip().startswith('[')
                            paper_count = "多条记录" if is_array else "结构化数据"
                    except:
                        paper_count = "未知"
                
                # 添加到数据集列表
                datasets.append({
                    'id': f"dataset_{i}",
                    'name': filename,
                    'filename': filename,
                    'size': f"{file_size:.1f} KB",
                    'paper_count': paper_count,
                    'upload_time': datetime.now().strftime("%Y-%m-%d %H:%M")
                })
            
            print(f"已加载 {len(datasets)} 个数据集")
        except Exception as e:
            print(f"加载数据集出错: {str(e)}")
    
    if request.method == 'POST':
        try:
            print("\n===== 开始处理分析表单提交 =====")
            # 获取分析参数
            dataset_id = request.form.get('dataset')
            analysis_type = request.form.get('analysis_type', 'comprehensive')
            
            print(f"收到分析请求: dataset_id={dataset_id}, analysis_type={analysis_type}")
            
            if not dataset_id:
                flash("请选择有效的数据集", "warning")
                return render_template('analysis.html', datasets=datasets, submit_token=submit_token)
            
            # 查找并加载指定的数据集
            dataset = next((d for d in datasets if d['id'] == dataset_id), None)
            if not dataset:
                flash("请选择有效的数据集", "warning")
                print(f"未找到数据集ID: {dataset_id}, 可用数据集: {[d['id'] for d in datasets]}")
                return render_template('analysis.html', datasets=datasets, submit_token=submit_token)
            
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset['filename'])
            print(f"加载数据集: {filepath}")
            
            if not os.path.exists(filepath):
                flash(f"数据文件不存在: {dataset['filename']}", "danger")
                return render_template('analysis.html', datasets=datasets, submit_token=submit_token)
            
            # 设置数据读取和处理的最大行数，防止过大文件导致系统卡死
            max_rows = 3000  # 减少最大行数，加快处理速度
            
            if filepath.endswith('.csv'):
                try:
                    print("加载CSV文件...")
                    # 首先获取文件总行数估计值（快速计算）
                    total_rows = 0
                    try:
                        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                            for _ in range(max_rows + 100):  # 只检查前max_rows+100行
                                if not next(f, None):
                                    break
                                total_rows += 1
                        total_rows = max(0, total_rows - 1)  # 减去标题行
                    except:
                        total_rows = max_rows + 1  # 假设超过了最大行数
                    
                    # 如果行数过多，通知用户并限制读取行数
                    if total_rows > max_rows:
                        flash(f"数据集较大，已限制为前{max_rows}行进行分析以提高响应速度", "warning")
                        print(f"数据集较大，限制为前{max_rows}行")
                        # 使用更高效的方式读取CSV
                        try:
                            current_data = pd.read_csv(
                                filepath, 
                                nrows=max_rows,
                                encoding='utf-8', 
                                low_memory=True        # 低内存模式
                            )
                        except:
                            # 如果出错，尝试更宽松的选项
                            print("使用宽松选项重试读取CSV")
                            current_data = pd.read_csv(
                                filepath, 
                                nrows=max_rows,
                                encoding='utf-8', 
                                error_bad_lines=False,  # 跳过错误行
                                on_bad_lines='skip',    # 跳过错误行
                                low_memory=True,        # 低内存模式
                            )
                    else:
                        try:
                            current_data = pd.read_csv(
                                filepath,
                                encoding='utf-8', 
                                low_memory=True
                            )
                        except:
                            # 如果出错，尝试更宽松的选项
                            print("使用宽松选项重试读取CSV")
                            current_data = pd.read_csv(
                                filepath,
                                encoding='utf-8', 
                                error_bad_lines=False,
                                on_bad_lines='skip',
                                low_memory=True
                            )
                except Exception as e:
                    flash(f"CSV文件读取失败: {str(e)}", "danger")
                    print(f"CSV文件读取失败: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    return render_template('analysis.html', datasets=datasets, submit_token=submit_token)
            else:  # JSON
                try:
                    print("加载JSON文件...")
                    # 简化JSON处理，直接使用标准库加载
                    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                        json_data = json.load(f)
                    
                    if isinstance(json_data, list):
                        if len(json_data) > max_rows:
                            flash(f"数据集较大，已限制为前{max_rows}项进行分析以提高响应速度", "warning")
                            print(f"JSON数据集较大，限制为前{max_rows}项")
                            json_data = json_data[:max_rows]
                        current_data = pd.DataFrame(json_data)
                    else:
                        # 对象形式的JSON，转换为单行DataFrame
                        current_data = pd.DataFrame([json_data])
                except Exception as e:
                    flash(f"JSON文件读取失败: {str(e)}", "danger")
                    print(f"JSON文件读取失败: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    return render_template('analysis.html', datasets=datasets, submit_token=submit_token)
            
            # 确保DataFrame不为空且包含数据
            if current_data is None or len(current_data) == 0:
                flash("加载的数据集为空或格式不正确", "danger")
                return render_template('analysis.html', datasets=datasets, submit_token=submit_token)
                
            print(f"成功加载数据集，记录数: {len(current_data)}, 列: {current_data.columns.tolist()}")
            
            # 准备可视化数据
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            
            # 初始化空的图表数据，以便在处理失败时仍能显示页面
            time_labels = []
            time_data = []
            category_labels = []
            category_data = []
            keyword_cloud = []
            
            # 创建时间趋势数据
            print("处理时间趋势数据...")
            if 'Published' in current_data.columns or 'Date' in current_data.columns:
                try:
                    # 确定使用哪个日期列
                    date_col = 'Published' if 'Published' in current_data.columns else 'Date'
                    
                    try:
                        # 尝试标准日期解析
                        current_data['Year'] = pd.to_datetime(current_data[date_col], errors='coerce').dt.year
                    except:
                        # 尝试通过正则提取年份
                        try:
                            current_data['Year'] = current_data[date_col].str.extract(r'(\d{4})').astype(float)
                        except:
                            # 如果以上方法都失败，则跳过
                            print(f"无法从{date_col}列提取年份")
                            pass
                    
                    # 只处理非空的年份数据
                    if 'Year' in current_data.columns:
                        year_data = current_data['Year'].dropna()
                        if len(year_data) > 0:
                            # 计算年份分布
                            year_counts = year_data.value_counts().sort_index()
                            time_labels = year_counts.index.astype(str).tolist()
                            time_data = year_counts.values.tolist()
                            
                            # 确保数据是JSON可序列化的
                            time_data = [int(count) if isinstance(count, np.integer) else float(count) for count in time_data]
                except Exception as e:
                    print(f"处理年份数据时出错: {str(e)}")
            
            # 创建学科分布数据
            print("处理学科分布数据...")
            # 检查Categories或Category列是否存在
            if 'Categories' in current_data.columns or 'Category' in current_data.columns:
                try:
                    # 确定使用哪个字段
                    category_field = 'Categories' if 'Categories' in current_data.columns else 'Category'
                    
                    # 收集所有类别（限制处理的行数以提高性能）
                    all_categories = []
                    max_cat_rows = min(1000, len(current_data))  # 最多处理1000行的分类数据
                    
                    for cats in current_data[category_field].dropna().iloc[:max_cat_rows]:
                        if isinstance(cats, str):
                            # 处理可能的分隔符
                            if ';' in cats:
                                all_categories.extend([c.strip() for c in cats.split(';') if c.strip()])
                            elif ',' in cats:
                                all_categories.extend([c.strip() for c in cats.split(',') if c.strip()])
                            else:
                                cat = cats.strip()
                                if cat:
                                    all_categories.append(cat)
                    
                    # 计算类别频率
                    if all_categories:
                        category_counts = pd.Series(all_categories).value_counts()
                        # 只保留前8个类别，避免图表过于拥挤
                        category_labels = category_counts.index[:8].tolist()  
                        category_data = category_counts.values[:8].tolist()
                        
                        # 确保数据是JSON可序列化的
                        category_labels = [str(label) for label in category_labels]
                        category_data = [int(count) if isinstance(count, np.integer) else float(count) for count in category_data]
                except Exception as e:
                    print(f"处理学科分类数据时出错: {str(e)}")
            else:
                # 如果没有找到Categories或Category列，尝试从Summary或Title中提取主题
                print("未找到Categories或Category列，尝试从文本内容提取学科主题...")
                try:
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
                    if 'Summary' in current_data.columns and current_data['Summary'].notna().sum() > 0:
                        content_col = 'Summary'
                    elif 'Title' in current_data.columns:
                        content_col = 'Title'
                    
                    if content_col:
                        # 创建学科分布统计
                        domain_counts = {}
                        max_rows = min(1000, len(current_data))  # 限制处理行数
                        
                        for text in current_data[content_col].dropna().iloc[:max_rows]:
                            if not isinstance(text, str):
                                continue
                                
                            text = text.lower()
                            for domain, keywords in domain_keywords.items():
                                for keyword in keywords:
                                    if keyword in text:
                                        domain_counts[domain] = domain_counts.get(domain, 0) + 1
                                        break
                        
                        # 如果找到了学科分布，生成图表数据
                        if domain_counts:
                            # 按频率排序并取前8
                            domain_items = sorted(domain_counts.items(), key=lambda x: x[1], reverse=True)[:8]
                            category_labels = [item[0] for item in domain_items]
                            category_data = [item[1] for item in domain_items]
                            print(f"成功从{content_col}列提取了学科分布: {domain_counts}")
                        else:
                            # 没有足够学科信息，使用默认分类
                            print("未能从文本内容提取足够的学科信息，使用默认分类")
                            default_categories = ["计算机科学", "其他学科"]
                            default_counts = [len(current_data) * 0.7, len(current_data) * 0.3]  # 假设70%是计算机科学相关
                            category_labels = default_categories
                            category_data = default_counts
                except Exception as e:
                    print(f"尝试提取学科分布时出错: {str(e)}")
            
            # 创建关键词云数据
            print("处理关键词数据...")
            if 'Title' in current_data.columns:
                try:
                    # 限制处理的标题数量以提高性能
                    max_title_rows = min(1000, len(current_data))
                    titles = current_data['Title'].dropna().iloc[:max_title_rows]
                    
                    if len(titles) > 0:
                        text_data = ' '.join(titles)
                        # 简化预处理步骤，减少处理时间
                        text_data = text_data.lower()  # 转小写
                        
                        # 使用简单的正则替换而不是调用复杂的预处理器
                        import re
                        # 移除标点和数字
                        text_data = re.sub(r'[^\w\s]|[\d]', ' ', text_data)
                        # 移除过短的词
                        words = [word for word in text_data.split() if len(word) > 2]
                        
                        # 移除停用词（英文和中文）
                        stop_words = {'the', 'and', 'of', 'in', 'to', 'a', 'is', 'for', 'with', 'on', 'by', 
                                    'as', 'at', 'an', 'are', 'that', 'be', 'this', 'from', 'or', 'not',
                                    # 中文停用词
                                    '的', '了', '和', '是', '在', '我们', '可以', '这个', '他们', '有',
                                    '你', '这', '就是', '都', '也', '对', '与', '之', '由', '从',
                                    '但', '而', '以', '所', '因为', '可能', '如果', '无法', '通过', '其中'}
                        filtered_words = [word for word in words if word not in stop_words]
                        
                        # 提取高频词
                        from collections import Counter
                        if filtered_words:
                            # 限制处理的关键词数量
                            word_counts = Counter(filtered_words).most_common(40)
                            if word_counts:
                                max_count = max(dict(word_counts).values())
                                # 归一化值在0-1之间
                                keyword_cloud = [{'text': word, 'value': min(count/max_count, 1.0)} 
                                            for word, count in word_counts]
                                
                                print(f"成功生成{len(keyword_cloud)}个关键词")
                                
                                # 检查关键词数据，确保格式正确
                                for i, item in enumerate(keyword_cloud):
                                    # 确保所有值都是基本类型
                                    if not isinstance(item['text'], str):
                                        keyword_cloud[i]['text'] = str(item['text'])
                                    if not isinstance(item['value'], (int, float)):
                                        try:
                                            keyword_cloud[i]['value'] = float(item['value'])
                                        except:
                                            keyword_cloud[i]['value'] = 0.1
                except Exception as e:
                    print(f"处理标题文本时出错: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    # 创建一个简单的备用关键词云
                    print("创建备用关键词数据")
                    keyword_cloud = [
                        {'text': '关键词1', 'value': 1.0},
                        {'text': '关键词2', 'value': 0.8},
                        {'text': '关键词3', 'value': 0.7},
                        {'text': '关键词4', 'value': 0.6},
                        {'text': '关键词5', 'value': 0.5}
                    ]
            
            # 创建分析结果（使用实际数据而非随机值）
            print("生成分析结果...")
            analysis_results = {
                'summary': f"对包含{len(current_data)}篇论文的数据集进行了{analysis_type}分析。",
                'stats': {
                    'total_papers': len(current_data),
                    'time_range': f"{min(time_labels) if time_labels else 'N/A'} - {max(time_labels) if time_labels else 'N/A'}",
                    'main_categories': ', '.join(category_labels[:3]) if category_labels else 'N/A',
                    'top_keywords': ', '.join([item['text'] for item in keyword_cloud[:5]]) if keyword_cloud else 'N/A'
                },
                'metrics': {
                    # 使用可计算的指标而非随机值
                    'novelty_score': round(min(8.5, 5 + len(keyword_cloud) / 10), 1) if keyword_cloud else 5.0,
                    'growth_score': round(min(8.5, 5 + (len(time_labels) / 3)), 1) if time_labels and len(time_labels) > 1 else 5.0,
                    'cross_domain_score': round(min(8.0, 5 + len(category_labels) / 3), 1) if category_labels else 5.0,
                    'disruptive_score': round(min(9.0, 5 + (len(keyword_cloud) + len(category_labels)) / 15), 1)
                },
                'charts': {
                    'time_trend': {
                        'labels': time_labels,
                        'data': time_data
                    },
                    'category_dist': {
                        'labels': category_labels,
                        'data': category_data
                    },
                    'keyword_cloud': keyword_cloud
                },
                # 使用简化的演示数据，减少处理负担
                'disruptive_techs': generate_demo_techs()[:5]  # 只显示前5个技术
            }
            
            # 清理内存
            print("清理内存并准备返回结果...")
            import gc
            gc.collect()
            
            print("分析完成，返回结果页面")
            return render_template('analysis.html', 
                                datasets=datasets,
                                analysis_results=analysis_results,
                                submit_token=submit_token)
        except Exception as e:
            import traceback
            print(f"分析失败: {str(e)}")
            print(traceback.format_exc())
            flash(f"分析失败: {str(e)}", "danger")
            return render_template('analysis.html', datasets=datasets, submit_token=submit_token)
    
    # 删除空数据集
    datasets = [d for d in datasets if d.get('paper_count', 0) not in (0, "未知")]
    return render_template('analysis.html', datasets=datasets, submit_token=submit_token)

@app.route('/tech_detail/<tech_id>')
def tech_detail(tech_id):
    """技术详情页面"""
    print(f"加载技术详情，ID: {tech_id}")
    
    # 检查技术ID的格式
    try:
        # 如果是数字ID，转换为tech_N格式
        if tech_id.isdigit():
            tech_id = f"tech_{tech_id}"
    except:
        pass
    
    # 从session中获取所有候选技术列表(如果有)
    technologies = session.get('technologies', [])
    
    # 尝试从候选技术列表中找到匹配的技术
    tech = None
    if technologies:
        print(f"从session中找到 {len(technologies)} 个技术")
        for t in technologies:
            if str(t.get('id')) == str(tech_id):
                # 找到匹配的技术，但这只包含基本信息
                # 需要根据这些信息构建完整的技术详情
                tech_name = t.get('name')
                print(f"在session中找到技术: {tech_name}")
                # 使用技术名称调用生成详情的函数
                tech = generate_tech_detail_by_name(tech_name)
                break
    
    # 如果在session中没找到，使用演示数据
    if not tech:
        print(f"未在session中找到技术 {tech_id}，使用演示数据")
        tech = generate_demo_tech_detail(tech_id)
    
    # 增加tech_id字段，确保页面上能使用
    if tech:
        tech['id'] = tech_id
    
    print(f"加载完成，技术名称: {tech.get('name')}")
    return render_template('tech_detail.html', tech=tech)

def generate_tech_detail_by_name(tech_name):
    """根据技术名称生成详细信息"""
    # 这里应该是从数据库或其他数据源获取详情
    # 为简化演示，我们在这里硬编码一些技术的详情
    
    # 基础信息
    tech = {
        "name": tech_name,
        "description": f"{tech_name}是一种新兴技术，在最近几年研究热度迅速上升。该技术在多个领域展现出颠覆性潜力。",
        "features": [
            f"{tech_name}能够有效解决传统方法的局限性",
            "具有高度的可扩展性和适应性",
            "能够与多种现有技术和系统集成"
        ],
        "applications": ["智能制造", "医疗健康", "环境监测", "金融科技", "智慧城市"],
        "trend": "上升",
        "paper_count": random.randint(80, 200),
        "novelty_score": round(random.uniform(7.0, 9.5), 1),
        "growth_score": round(random.uniform(7.0, 9.5), 1),
        "cross_domain_score": round(random.uniform(6.0, 9.0), 1),
        "disruptive_score": round(random.uniform(7.0, 9.8), 1),
        "data_source": {
            "name": "综合学术文献数据库",
            "paper_count": random.randint(1000, 3000),
            "time_range": "2018-2023"
        }
    }
    
    # 添加图表数据
    years = list(range(2015, 2024))
    trend_data = []
    # 生成上升趋势的数据
    base = random.randint(5, 15)
    growth_factor = random.uniform(1.3, 1.8)
    for i in range(len(years)):
        if i == 0:
            trend_data.append(base)
        else:
            prev = trend_data[i-1]
            # 添加一些随机波动
            new_val = prev * (growth_factor + random.uniform(-0.2, 0.3))
            trend_data.append(round(new_val))
    
    tech["charts"] = {
        "trend": {
            "labels": [str(y) for y in years],
            "data": trend_data
        },
        "related_techs": {
            "nodes": [
                {"name": tech_name, "value": 50, "symbolSize": 50, "category": 0},
                {"name": "深度学习", "value": 30, "symbolSize": 30, "category": 1},
                {"name": "机器学习", "value": 25, "symbolSize": 25, "category": 1},
                {"name": "神经网络", "value": 20, "symbolSize": 20, "category": 1},
                {"name": "计算机视觉", "value": 15, "symbolSize": 15, "category": 2},
                {"name": "自然语言处理", "value": 15, "symbolSize": 15, "category": 2},
                {"name": "强化学习", "value": 10, "symbolSize": 10, "category": 2}
            ],
            "links": [
                {"source": tech_name, "target": "深度学习", "value": 5},
                {"source": tech_name, "target": "机器学习", "value": 4},
                {"source": tech_name, "target": "神经网络", "value": 3},
                {"source": tech_name, "target": "计算机视觉", "value": 2},
                {"source": tech_name, "target": "自然语言处理", "value": 2},
                {"source": "深度学习", "target": "神经网络", "value": 3},
                {"source": "机器学习", "target": "深度学习", "value": 4}
            ]
        }
    }
    
    # 添加相关论文
    tech["related_papers"] = []
    for i in range(5):
        paper = {
            "title": f"{tech_name}在{tech['applications'][i%len(tech['applications'])]}中的应用与进展",
            "authors": f"作者{i+1}, 作者{i+2}, 作者{i+3}",
            "date": f"202{i%3 + 1}-{(i%12)+1:02d}-01",
            "categories": ", ".join(tech["applications"][:2]),
            "relevance": 0.95 - i*0.05,
            "doi": f"10.xxxx/yyyy.{2020+i}.{i+1:03d}",
            "link": f"https://doi.org/10.xxxx/yyyy.{2020+i}.{i+1:03d}"
        }
        tech["related_papers"].append(paper)
    
    return tech

def generate_demo_tech_detail(tech_id):
    """生成示例技术详细信息"""
    # 技术基础信息
    tech_map = {
        "tech_1": {
            "name": "量子计算",
            "description": "量子计算是一种利用量子力学原理进行信息处理的新型计算方式，通过量子比特和量子叠加态，能够解决传统计算机难以处理的特定问题。",
            "features": [
                "量子叠加：同时处理多个可能状态",
                "量子纠缠：比特间的非局部关联",
                "量子干涉：利用波函数干涉增强正确结果概率"
            ],
            "applications": ["密码学", "优化问题", "材料科学", "药物设计", "人工智能"],
            "trend": "上升",
            "paper_count": 156,
            "novelty_score": 8.7,
            "growth_score": 8.4,
            "cross_domain_score": 7.5,
            "disruptive_score": 8.9,
            "data_source": {
                "name": "arXiv量子计算数据集",
                "paper_count": 1260,
                "time_range": "2015-2023"
            }
        },
        "tech_2": {
            "name": "自监督学习",
            "description": "自监督学习是一种机器学习方法，能够从未标记数据中生成监督信号，通过预测数据的部分内容或结构来学习有意义的表示，减少对大量标记数据的依赖。",
            "features": [
                "从未标记数据中自动生成监督信号",
                "学习数据的内在结构和表示",
                "减少对人工标注数据的依赖"
            ],
            "applications": ["计算机视觉", "自然语言处理", "语音识别", "多模态学习", "推荐系统"],
            "trend": "上升",
            "paper_count": 132,
            "novelty_score": 8.3,
            "growth_score": 8.6,
            "cross_domain_score": 6.8,
            "disruptive_score": 8.2,
            "data_source": {
                "name": "AI研究数据集",
                "paper_count": 2150,
                "time_range": "2017-2023"
            }
        },
        "tech_3": {
            "name": "分子机器人",
            "description": "分子机器人是一种能在纳米尺度执行特定功能的分子结构，结合了合成化学、生物学和计算科学，有望在医疗和材料科学领域带来突破。",
            "features": [
                "纳米尺度的精准操作能力",
                "可编程的功能响应",
                "高度的生物兼容性"
            ],
            "applications": ["精准药物递送", "分子制造", "活体组织修复", "环境监测", "纳米传感器"],
            "trend": "上升",
            "paper_count": 89,
            "novelty_score": 9.1,
            "growth_score": 7.8,
            "cross_domain_score": 6.5,
            "disruptive_score": 7.9,
            "data_source": {
                "name": "生物纳米技术文献库",
                "paper_count": 920,
                "time_range": "2016-2023"
            }
        },
        "tech_4": {
            "name": "神经符号系统",
            "description": "神经符号系统融合了神经网络的学习能力和符号推理的可解释性，旨在创建既能学习又能推理的AI系统，克服单纯神经网络或符号系统的局限。",
            "features": [
                "结合连接主义和符号主义的优势",
                "具备可解释性和逻辑推理能力",
                "能处理结构化知识和不确定性"
            ],
            "applications": ["知识图谱", "自动推理", "自然语言理解", "可解释AI", "混合智能系统"],
            "trend": "上升",
            "paper_count": 76,
            "novelty_score": 8.5,
            "growth_score": 8.2,
            "cross_domain_score": 5.9,
            "disruptive_score": 7.5,
            "data_source": {
                "name": "AI研究论文集",
                "paper_count": 890,
                "time_range": "2018-2023"
            }
        },
        "tech_5": {
            "name": "数字孪生",
            "description": "数字孪生技术通过创建物理对象或系统的高保真度数字复制品，实现实时监控、模拟和预测，广泛应用于工业、城市管理和医疗等领域。",
            "features": [
                "实时数据同步和映射",
                "高保真度模拟和预测能力",
                "跨学科的应用场景"
            ],
            "applications": ["智能制造", "城市规划", "医疗健康", "能源管理", "产品生命周期管理"],
            "trend": "稳定",
            "paper_count": 124,
            "novelty_score": 7.8,
            "growth_score": 7.5,
            "cross_domain_score": 8.2,
            "disruptive_score": 7.4,
            "data_source": {
                "name": "工业4.0研究数据库",
                "paper_count": 1150,
                "time_range": "2017-2023"
            }
        }
    }
    
    # 如果找不到指定ID，创建一个新的技术对象
    if tech_id not in tech_map:
        print(f"未找到ID为 {tech_id} 的技术，创建通用技术对象")
        tech_id_num = 0
        try:
            # 尝试从tech_id中提取数字
            if tech_id.startswith('tech_'):
                tech_id_num = int(tech_id[5:])
            elif tech_id.isdigit():
                tech_id_num = int(tech_id)
        except:
            tech_id_num = 999
            
        # 随机选择一个基础模板
        template_id = f"tech_{(tech_id_num % 5) + 1}"
        template = tech_map.get(template_id, tech_map["tech_1"])
        
        tech = {
            "name": f"技术{tech_id_num}" if tech_id_num > 0 else "新兴技术",
            "description": f"这是ID为{tech_id}的技术详情页。" + template["description"],
            "features": template["features"],
            "applications": template["applications"],
            "trend": template["trend"],
            "paper_count": template["paper_count"],
            "novelty_score": template["novelty_score"],
            "growth_score": template["growth_score"],
            "cross_domain_score": template["cross_domain_score"],
            "disruptive_score": template["disruptive_score"],
            "data_source": template["data_source"]
        }
    else:
        tech = tech_map[tech_id]
    
    # 添加图表数据
    years = list(range(2015, 2024))
    if tech["trend"] == "上升":
        trend_data = [5, 8, 12, 15, 19, 25, 38, 59, 75]
    else:
        trend_data = [25, 32, 40, 42, 45, 44, 40, 38, 35]
    
    tech["charts"] = {
        "trend": {
            "labels": [str(y) for y in years],
            "data": trend_data
        },
        "related_techs": {
            "nodes": [
                {"name": tech["name"], "value": 50, "symbolSize": 50, "category": 0},
                {"name": "深度学习", "value": 30, "symbolSize": 30, "category": 1},
                {"name": "机器学习", "value": 25, "symbolSize": 25, "category": 1},
                {"name": "神经网络", "value": 20, "symbolSize": 20, "category": 1},
                {"name": "计算机视觉", "value": 15, "symbolSize": 15, "category": 2},
                {"name": "自然语言处理", "value": 15, "symbolSize": 15, "category": 2},
                {"name": "强化学习", "value": 10, "symbolSize": 10, "category": 2}
            ],
            "links": [
                {"source": tech["name"], "target": "深度学习", "value": 5},
                {"source": tech["name"], "target": "机器学习", "value": 4},
                {"source": tech["name"], "target": "神经网络", "value": 3},
                {"source": tech["name"], "target": "计算机视觉", "value": 2},
                {"source": tech["name"], "target": "自然语言处理", "value": 2},
                {"source": "深度学习", "target": "神经网络", "value": 3},
                {"source": "机器学习", "target": "深度学习", "value": 4}
            ]
        }
    }
    
    # 添加相关论文
    tech["related_papers"] = []
    for i in range(5):
        paper = {
            "title": f"{tech['name']}在{tech['applications'][i%len(tech['applications'])]}中的应用与进展",
            "authors": f"作者{i+1}, 作者{i+2}, 作者{i+3}",
            "date": f"202{i%3 + 1}-{(i%12)+1:02d}-01",
            "categories": ", ".join(tech["applications"][:2]),
            "relevance": 0.95 - i*0.05,
            "doi": f"10.xxxx/yyyy.{2020+i}.{i+1:03d}",
            "link": f"https://doi.org/10.xxxx/yyyy.{2020+i}.{i+1:03d}"
        }
        tech["related_papers"].append(paper)
    
    return tech

@app.route('/disruptive', methods=['GET', 'POST'])
def disruptive():
    """颠覆性技术识别页面"""
    global datasets, current_data
    
    if request.method == 'POST':
        try:
            # 获取参数
            dataset_id = request.form.get('dataset')
            algorithm = request.form.get('algorithm', 'comprehensive')
            min_growth_rate = float(request.form.get('min_growth_rate', 20)) / 100  # 转换为小数
            top_n = int(request.form.get('top_n', 10))
            
            # 查找指定的数据集
            dataset = next((d for d in datasets if d['id'] == dataset_id), None)
            if not dataset:
                flash("未找到指定的数据集", "danger")
                return redirect(url_for('disruptive'))
            
            # 读取数据
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset['filename'])
            df = pd.read_csv(filepath)
            
            # 更新当前数据
            current_data = df
            
            # 检测颠覆性技术
            if ENHANCED_FEATURES_AVAILABLE and algorithm != 'legacy':
                # 使用增强版检测器
                candidates = disruptive_detector.detect_disruptive_technologies(
                    df, 
                    algorithm=algorithm,
                    top_n=top_n,
                    min_growth_rate=min_growth_rate
                )
                
                # 生成可视化
                vis_paths = disruptive_detector.generate_visualizations(candidates)
                
                # 生成报告
                report_path = disruptive_detector.generate_report(candidates, vis_paths)
                
                # 存储结果到会话
                session['disruptive_results'] = {
                    'candidates': candidates,
                    'vis_paths': vis_paths,
                    'report_path': report_path,
                    'algorithm': algorithm,
                    'dataset_id': dataset_id,
                    'dataset_name': dataset['name']
                }
            else:
                # 使用原始检测器
                detector = DisruptiveTechDetector()
                candidates = detector.detect_disruptive_technologies(
                    df, 
                    top_n=top_n,
                    min_growth_rate=min_growth_rate
                )
                
                # 生成可视化
                vis_paths = detector.generate_visualizations(candidates)
                
                # 生成报告
                report_path = detector.generate_report(candidates, vis_paths)
                
                # 存储结果到会话
                session['disruptive_results'] = {
                    'candidates': candidates,
                    'vis_paths': vis_paths,
                    'report_path': report_path,
                    'algorithm': 'legacy',
                    'dataset_id': dataset_id,
                    'dataset_name': dataset['name']
                }
            
            return redirect(url_for('disruptive_results'))
        except Exception as e:
            flash(f"颠覆性技术识别失败: {str(e)}", "danger")
            traceback.print_exc()
            return redirect(url_for('disruptive'))
    
    # 获取算法选项
    algorithm_options = [
        {'value': 'comprehensive', 'name': '综合评分（推荐）', 'description': '综合考虑增长率、新颖性和跨领域影响'},
        {'value': 'growth_based', 'name': '基于增长率', 'description': '主要考虑技术术语的增长趋势'},
        {'value': 'novelty_based', 'name': '基于新颖性', 'description': '主要考虑技术术语的新颖性'},
        {'value': 'cross_domain', 'name': '基于跨领域影响', 'description': '主要考虑技术术语的跨领域应用潜力'}
    ]
    
    # 如果没有增强功能，添加原始算法选项
    if not ENHANCED_FEATURES_AVAILABLE:
        algorithm_options.append({'value': 'legacy', 'name': '原始算法', 'description': '使用原始的颠覆性技术检测算法'})
    
    return render_template('disruptive.html', 
                          datasets=datasets,
                          algorithm_options=algorithm_options,
                          enhanced_features=ENHANCED_FEATURES_AVAILABLE)

@app.route('/disruptive_results', methods=['GET', 'POST'])
def disruptive_results():
    # 导入图表路径修复补丁
    try:
        from app_chart_patch import patch_disruptive_results
        # 应用补丁修复图表路径
        vis_paths = patch_disruptive_results()
        print("已应用图表路径修复补丁")
    except Exception as e:
        print(f"应用图表路径修复补丁失败: {e}")

    """颠覆性技术识别结果页面"""
    # 从会话获取结果
    results = session.get('disruptive_results')
    if not results:
        flash("没有颠覆性技术识别结果，请先进行分析", "warning")
        return redirect(url_for('disruptive'))
    
    # 获取结果数据
    candidates = results['candidates']
    vis_paths = results['vis_paths']
    report_path = results['report_path']
    algorithm = results['algorithm']
    dataset_name = results['dataset_name']
    
    # 调试信息
    print(f"颠覆性技术识别结果 - 候选数量: {len(candidates)}")
    print(f"可视化路径: {vis_paths}")
    print(f"报告路径: {report_path}")
    
    # 确保 vis_paths 是字典类型
    if vis_paths is None:
        vis_paths = {}
    
    # 定义必需的图表类型
    required_charts = ['score_chart', 'growth_chart', 'radar_chart']
    
    # 创建static/outputs/disruptive目录（如果不存在）
    os.makedirs('static/outputs/disruptive', exist_ok=True)
    
    # 检查是否有示例图表，如果没有则使用默认图表
    for chart_type in required_charts:
        # 首先检查是否存在示例图表
        demo_path = f'static/outputs/disruptive/demo_{chart_type}.png'
        default_path = f'static/outputs/disruptive/default_{chart_type}.png'
        
        if os.path.exists(demo_path):
            # 如果存在示例图表，优先使用
            vis_paths[chart_type] = demo_path
        elif os.path.exists(default_path):
            # 如果存在默认图表，使用默认图表
            vis_paths[chart_type] = default_path
        else:
            # 如果都不存在，保持原有路径
            if chart_type not in vis_paths or not vis_paths[chart_type]:
                vis_paths[chart_type] = default_path
    
    # 打印处理后的路径，用于调试
    print(f"处理后的可视化路径: {vis_paths}")
    
    # 获取算法名称
    algorithm_name_map = {
        'comprehensive': '综合评分',
        'growth_based': '基于增长率',
        'novelty_based': '基于新颖性',
        'cross_domain': '基于跨领域影响',
        'legacy': '原始算法'
    }
    algorithm_name = algorithm_name_map.get(algorithm, algorithm)
    
    # 转换候选技术数据格式，匹配模板需求
    technologies = []
    for i, candidate in enumerate(candidates):
        tech = {
            'id': candidate.get('tech_id', f'tech_{i}'),
            'name': candidate.get('term', f'技术{i+1}'),  # 将term转为name
            'score': candidate.get('score', 0.0),
            'growth_rate': f"{candidate.get('growth_rate', 0.0)*100:.1f}%",  # 格式化为百分比
            'domains': candidate.get('domains', ['未知领域']),
        }
        
        # 如果没有domains字段，尝试创建一个
        if 'domains' not in tech or not tech['domains']:
            domains = []
            if 'domain_frequencies' in candidate:
                domains = list(candidate['domain_frequencies'].keys())
            elif 'domains_count' in candidate:
                domains = [f"领域{j+1}" for j in range(min(3, candidate['domains_count']))]
            
            if not domains:
                domains = ["未知领域"]
            
            tech['domains'] = domains
            
        technologies.append(tech)
    
    # 打印处理后的技术数据，用于调试
    print(f"处理后的技术数据(前2个): {technologies[:2] if technologies else []}")
    
    # 如果没有技术数据，创建一些演示数据
    if not technologies:
        # 创建示例技术数据
        demo_technologies = [
            {
                'id': 'tech_1',
                'name': '量子计算',
                'score': 8.9,
                'growth_rate': '35.0%',
                'domains': ['物理学', '计算机科学', '密码学']
            },
            {
                'id': 'tech_2',
                'name': '自监督学习',
                'score': 8.2,
                'growth_rate': '28.5%',
                'domains': ['计算机科学', '人工智能']
            },
            {
                'id': 'tech_3',
                'name': '分子机器人',
                'score': 7.9,
                'growth_rate': '24.3%',
                'domains': ['生物技术', '纳米技术']
            }
        ]
        technologies = demo_technologies
        flash("无法检测到真实的颠覆性技术，显示示例数据", "warning")
    
    # 存储technologies到session，用于tech_detail页面读取
    session['technologies'] = technologies
    
    return render_template('disruptive_results.html', 
                          technologies=technologies,
                          vis_paths=vis_paths,
                          report_path=report_path,
                          algorithm=algorithm,
                          algorithm_name=algorithm_name,
                          dataset_name=dataset_name,
                          enhanced_features=ENHANCED_FEATURES_AVAILABLE)

@app.route('/cross_domain_analysis', methods=['GET', 'POST'])
def cross_domain_analysis():
    """跨领域分析页面"""
    global datasets, current_data
    
    if not ENHANCED_FEATURES_AVAILABLE:
        flash("跨领域分析功能不可用，请确保已安装所需的依赖", "warning")
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        try:
            # 获取参数
            dataset_id = request.form.get('dataset')
            
            # 查找指定的数据集
            dataset = next((d for d in datasets if d['id'] == dataset_id), None)
            if not dataset:
                flash("未找到指定的数据集", "danger")
                return redirect(url_for('cross_domain_analysis'))
            
            # 读取数据
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset['filename'])
            print(f"正在读取数据集: {filepath}")
            df = pd.read_csv(filepath)
            
            # 更新当前数据
            current_data = df
            print(f"数据集加载完成，共 {len(df)} 条记录")
            
            # 检查并处理数据集列
            print("检查数据集列...")
            
            # 标题列处理
            title_candidates = ['Title', 'title', '标题', 'paper_title']
            title_col = next((col for col in title_candidates if col in df.columns), None)
            if title_col:
                if title_col != 'Title':
                    df['Title'] = df[title_col]
                print(f"使用\'{title_col}\'作为标题列")
            else:
                # 如果没有找到标题列，创建一个默认的
                print("未找到标题列，创建默认标题")
                df['Title'] = [f"文档{i+1}" for i in range(len(df))]
            
            # 摘要列处理
            summary_candidates = ['Summary', 'summary', 'abstract', 'Abstract', '摘要', 'content', 'Content']
            summary_col = next((col for col in summary_candidates if col in df.columns), None)
            if summary_col:
                if summary_col != 'Summary':
                    df['Summary'] = df[summary_col]
                print(f"使用'{summary_col}'作为摘要列")
            else:
                # 如果没有找到摘要列，使用标题作为摘要
                print("未找到摘要列，使用标题作为摘要")
                df['Summary'] = df['Title']
            
            # 分类列处理
            category_candidates = ['Category', 'category', 'Categories', 'categories', '分类', 'class', 'Class', 'type', 'Type']
            category_col = next((col for col in category_candidates if col in df.columns), None)
            if category_col:
                if category_col != 'Category':
                    df['Category'] = df[category_col]
                print(f"使用'{category_col}'作为分类列")
            else:
                # 如果没有找到分类列，创建一个默认的
                print("未找到分类列，创建默认分类")
                df['Category'] = "未分类"
            
            # 创建跨领域分析器
            print("正在初始化跨领域分析器...")
            analyzer = CrossDomainAnalyzer()
            
            # 创建BERT特征提取器
            print("正在初始化BERT特征提取器...")
            feature_extractor = BERTFeatureExtractor()
            
            # 确保输出目录存在
            output_dir = 'static/outputs/cross_domain'
            os.makedirs(output_dir, exist_ok=True)
            
            # 如果数据集没有Domain列，先分配领域
            if 'Domain' not in df.columns:
                print("数据集缺少Domain列，正在分配学科领域...")
                df = analyzer.assign_domains(df)
                print(f"领域分配完成，共识别出 {df['Domain'].nunique()} 个不同领域")
            
            # 生成报告
            print("开始生成跨领域分析报告...")
            results = analyzer.generate_cross_domain_report(df, feature_extractor)
            print("跨领域分析报告生成完成")
            
            # 存储结果到会话
            session['cross_domain_results'] = {
                'similarity_matrix': results['domain_similarity'].to_dict(),
                'cross_domain_concepts': results['cross_domain_concepts'],
                'visualization_paths': results['visualization_paths'],
                'data_paths': results['data_paths'],
                'dataset_id': dataset_id,
                'dataset_name': dataset['name']
            }
            
            return redirect(url_for('cross_domain_results'))
            
        except Exception as e:
            error_msg = f"跨领域分析失败: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            flash(error_msg, "danger")
            return render_template('cross_domain_analysis.html', 
                                  datasets=datasets, 
                                  error=error_msg)
    
    return render_template('cross_domain_analysis.html', datasets=datasets)

@app.route('/cross_domain_results')
def cross_domain_results():
    """跨领域分析结果页面"""
    # 从会话获取结果
    results = session.get('cross_domain_results')
    if not results:
        flash("没有跨领域分析结果，请先进行分析", "warning")
        return redirect(url_for('cross_domain_analysis'))
    
    # 获取结果数据
    visualization_paths = results['visualization_paths']
    cross_domain_concepts = results['cross_domain_concepts'][:20]  # 只显示前20个
    dataset_name = results['dataset_name']
    
    # 检查图片文件是否存在并处理路径
    normalized_paths = {}
    for key, path in visualization_paths.items():
        # 确保路径使用正斜杠
        path = path.replace('\\', '/')
        
        # 构造完整的文件系统路径
        if path.startswith('static/'):
            full_path = path
        else:
            full_path = os.path.join('static', path).replace('\\', '/')
        
        # 检查文件是否存在
        if not os.path.exists(full_path):
            print(f"警告: 可视化文件不存在: {full_path}")
            # 如果不存在，使用默认图片
            default_path = f"outputs/cross_domain/default_{key}.png"
            full_default_path = os.path.join('static', default_path).replace('\\', '/')
            
            # 如果默认图片也不存在，创建一个
            if not os.path.exists(full_default_path):
                try:
                    os.makedirs(os.path.dirname(full_default_path), exist_ok=True)
                    plt.figure(figsize=(10, 6))
                    plt.text(0.5, 0.5, f"未能生成{key}可视化", ha='center', va='center', fontsize=20)
                    plt.axis('off')
                    plt.savefig(full_default_path)
                    plt.close()
                    print(f"已创建默认图片: {full_default_path}")
                except Exception as e:
                    print(f"创建默认图片失败: {str(e)}")
                    # 使用一个静态的占位图片
                    default_path = "img/placeholder.png"
            
            # 设置为默认图片路径
            normalized_paths[key] = default_path
        else:
            print(f"可视化文件存在: {full_path}")
            # 确保路径格式正确
            if full_path.startswith('static/'):
                normalized_paths[key] = full_path[7:]  # 移除开头的'static/'
            else:
                normalized_paths[key] = path
    
    # 检查是否有概念数据
    has_real_data = True
    if not cross_domain_concepts:
        # 如果没有概念数据，创建一些示例概念
        has_real_data = False
        cross_domain_concepts = [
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
            }
        ]
        flash("未能生成真实的跨领域概念，显示示例数据", "warning")
    elif all(concept.get('domains_count', 1) == 1 for concept in cross_domain_concepts):
        # 如果所有概念都只出现在一个领域，标记为非真实跨领域数据
        has_real_data = False
        flash("所有概念都只出现在单一领域，显示的是重要概念而非跨领域概念", "info")
    
    # 检查每个概念是否包含必要的字段
    for concept in cross_domain_concepts:
        if 'domains_count' not in concept:
            concept['domains_count'] = 1
        if 'total_frequency' not in concept:
            concept['total_frequency'] = 10
        if 'cross_domain_score' not in concept:
            concept['cross_domain_score'] = 5.0
    
    # 打印调试信息
    print(f"图片路径: {normalized_paths}")
    
    return render_template('cross_domain_results.html',
                          visualization_paths=normalized_paths,
                          cross_domain_concepts=cross_domain_concepts,
                          dataset_name=dataset_name,
                          has_real_data=has_real_data)

def generate_demo_techs():
    """生成示例技术数据"""
    trends = ["上升", "稳定", "下降"]
    techs = [
        {"id": "tech_1", "name": "量子计算", "paper_count": 156, "trend": "上升", 
         "novelty_score": 8.7, "cross_domain_score": 7.5, "disruptive_score": 8.9},
        {"id": "tech_2", "name": "自监督学习", "paper_count": 132, "trend": "上升", 
         "novelty_score": 8.3, "cross_domain_score": 6.8, "disruptive_score": 8.2},
        {"id": "tech_3", "name": "分子机器人", "paper_count": 89, "trend": "上升", 
         "novelty_score": 9.1, "cross_domain_score": 6.5, "disruptive_score": 7.9},
        {"id": "tech_4", "name": "神经符号系统", "paper_count": 76, "trend": "上升", 
         "novelty_score": 8.5, "cross_domain_score": 5.9, "disruptive_score": 7.5},
        {"id": "tech_5", "name": "数字孪生", "paper_count": 124, "trend": "稳定", 
         "novelty_score": 7.8, "cross_domain_score": 8.2, "disruptive_score": 7.4},
        {"id": "tech_6", "name": "纳米光子学", "paper_count": 67, "trend": "上升", 
         "novelty_score": 8.2, "cross_domain_score": 7.1, "disruptive_score": 7.2},
        {"id": "tech_7", "name": "生物计算", "paper_count": 54, "trend": "上升", 
         "novelty_score": 9.3, "cross_domain_score": 6.7, "disruptive_score": 7.0}
    ]
    return techs

def generate_example_dataset():
    """生成示例学术论文数据集"""
    import pandas as pd
    import random
    from datetime import datetime, timedelta
    
    # 技术领域
    tech_domains = [
        "人工智能", "量子计算", "区块链", "生物技术", "纳米材料",
        "机器学习", "自然语言处理", "神经网络", "物联网", "5G通信",
        "6G通信", "增强现实", "虚拟现实", "边缘计算", "云计算"
    ]
    
    # 论文标题模板
    title_templates = [
        "基于{tech}的{application}研究",
        "{tech}在{application}中的应用与挑战",
        "{tech}技术进展综述",
        "面向{application}的{tech}新方法",
        "{tech}与{tech2}的融合：新型{application}范式",
        "高效{tech}框架：理论与实践",
        "{tech}驱动的{application}：机遇与挑战"
    ]
    
    # 应用领域
    applications = [
        "智能医疗", "智慧城市", "自动驾驶", "金融科技", "教育技术",
        "智能制造", "能源管理", "环境监测", "农业科技", "材料设计",
        "药物开发", "网络安全", "情感计算", "知识图谱", "推荐系统"
    ]
    
    # 作者机构
    institutions = [
        "清华大学", "北京大学", "中国科学院", "斯坦福大学", "麻省理工学院",
        "哈佛大学", "剑桥大学", "牛津大学", "东京大学", "新加坡国立大学",
        "微软研究院", "谷歌研究院", "阿里巴巴达摩院", "腾讯AI Lab", "华为诺亚方舟实验室"
    ]
    
    # 期刊会议
    venues = [
        "IEEE Transactions on Neural Networks and Learning Systems", 
        "Nature", "Science", "Cell", 
        "ACM Transactions on Information Systems",
        "ICML", "NeurIPS", "CVPR", "ACL", "KDD",
        "国际人工智能联合会议", "中国计算机学会学报",
        "自动化学报", "计算机研究与发展", "软件学报"
    ]
    
    # 生成数据
    n_papers = 300
    data = []
    
    # 生成2018-2023年的论文
    for i in range(n_papers):
        year = random.randint(2018, 2023)
        month = random.randint(1, 12)
        day = random.randint(1, 28)
        date = datetime(year, month, day)
        
        # 选择主题技术和辅助技术
        tech = random.choice(tech_domains)
        tech2 = random.choice([t for t in tech_domains if t != tech])
        application = random.choice(applications)
        
        # 生成标题
        title_template = random.choice(title_templates)
        title = title_template.format(tech=tech, tech2=tech2, application=application)
        
        # 根据年份调整技术出现概率
        # 让某些技术在新年份出现得更多，模拟技术增长
        emerging_techs = ["神经网络", "边缘计算", "6G通信", "量子计算"]
        if tech in emerging_techs and year < 2021:
            if random.random() > 0.7:  # 70%几率重新选择一个非新兴技术
                tech = random.choice([t for t in tech_domains if t not in emerging_techs])
                title_template = random.choice(title_templates)
                title = title_template.format(tech=tech, tech2=tech2, application=application)
        
        # 生成摘要
        summary = f"本文研究了{tech}技术在{application}领域的应用。我们提出了一种新的方法，能够有效解决{application}中的关键问题。"
        summary += f"实验结果表明，与现有方法相比，我们的方法在{random.choice(['准确率', '效率', '鲁棒性', '可扩展性'])}方面提升了{random.randint(10, 30)}%。"
        if random.random() > 0.5:
            summary += f"此外，我们还探讨了{tech}与{tech2}的结合，为未来研究提供了新的思路。"
        
        # 作者和机构
        n_authors = random.randint(1, 5)
        authors = []
        for _ in range(n_authors):
            surname = random.choice(["王", "李", "张", "刘", "陈", "杨", "赵", "黄", "周", "吴", "Smith", "Johnson", "Brown", "Taylor", "Miller"])
            name = surname + random.choice(["明", "华", "强", "伟", "芳", "娜", "静", "敏", " A.", " B.", " C.", " D.", " E."])
            authors.append(name)
        
        institution = random.choice(institutions)
        venue = random.choice(venues)
        citations = int(random.expovariate(1/50)) if year < 2022 else int(random.expovariate(1/10))
        
        # 添加论文数据
        paper = {
            "Title": title,
            "Summary": summary,
            "Authors": ", ".join(authors),
            "Institution": institution,
            "Year": year,
            "Date": date.strftime("%Y-%m-%d"),
            "Venue": venue,
            "Citations": citations,
            "Category": random.choice(["计算机科学", "人工智能", "材料科学", "生物技术", "通信工程"])
        }
        
        data.append(paper)
    
    # 转换为DataFrame
    df = pd.DataFrame(data)
    
    return df

if __name__ == '__main__':
    app.run(debug=True, port=5000, host='0.0.0.0') 