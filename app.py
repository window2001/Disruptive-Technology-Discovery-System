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
import re
import uuid

# 设置中文字体，解决中文乱码问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS', 'DejaVu Sans']  # 优先使用的中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.family'] = 'sans-serif'  # 使用无衬线字体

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
    from deepseek_tech_discovery import DeepSeekTechDiscovery, analyze_tech_trends, analyze_cross_domains, analyze_paper, analyze_patent_info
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

# 确保AI分析输出目录存在
os.makedirs('static/outputs/ai_analysis', exist_ok=True)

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
            results_df = searcher.search(main_category, sub_category, num_papers)
            
            # 确保摘要列存在且不为空
            if 'Summary' in results_df.columns:
                # 检查摘要是否为空
                empty_summaries = results_df['Summary'].isna().sum()
                if empty_summaries > 0:
                    print(f"警告: 检测到 {empty_summaries} 条记录的摘要为空")
                    # 对于摘要为空的记录，使用标题作为摘要
                    results_df.loc[results_df['Summary'].isna(), 'Summary'] = results_df.loc[results_df['Summary'].isna(), 'Title']
            else:
                print("警告: 检索结果中缺少摘要列")
                results_df['Summary'] = results_df['Title']  # 使用标题作为摘要
            
            # 保存结果
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            filename = f"search_results_{timestamp}.csv"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            results_df.to_csv(filepath, index=False)
            
            # 更新数据集列表
            global datasets
            # 构建数据集名称，包含跨领域信息
            dataset_name = f"检索结果"
            if main_category != "none" and sub_category != "none":
                # 检查子类别是否属于主类别
                is_cross_domain = True
                if main_category in searcher._categories:
                    if sub_category in searcher._categories[main_category]:
                        is_cross_domain = False
                
                if is_cross_domain:
                    dataset_name = f"跨领域检索 ({main_category} + {sub_category})"
                else:
                    dataset_name = f"检索结果 ({main_category}: {sub_category})"
            elif main_category != "none":
                dataset_name = f"检索结果 ({main_category})"
            elif sub_category != "none":
                dataset_name = f"检索结果 ({sub_category})"
            
            dataset_id = f"search_{timestamp}"
            datasets.append({
                'id': dataset_id,
                'name': dataset_name,
                'paper_count': len(results_df),
                'filename': filename,
                'timestamp': timestamp
            })
            
            # 设置当前数据
            global current_data
            current_data = results_df
            
            # 确保数据可以被JSON序列化
            results = results_df.to_dict('records')
            # 处理可能的非JSON序列化值
            for result in results:
                for key, value in result.items():
                    if isinstance(value, (np.integer, np.floating)):
                        result[key] = float(value)
                    elif isinstance(value, np.ndarray):
                        result[key] = value.tolist()
                    elif pd.isna(value):
                        result[key] = None
            
            # 提示成功消息
            flash(f"成功检索到 {len(results)} 篇论文。", "success")
            
            return render_template('search_results.html', 
                                results=results,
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
        
        # 确保数据可以被JSON序列化
        results = df.to_dict('records')
        # 处理可能的非JSON序列化值
        for result in results:
            for key, value in result.items():
                if isinstance(value, (np.integer, np.floating)):
                    result[key] = float(value)
                elif isinstance(value, np.ndarray):
                    result[key] = value.tolist()
                elif pd.isna(value):
                    result[key] = None
        
        return render_template('search_results.html',
                            results=results,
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
                            print("未能从文本内容提取足够的学科信息，无法生成学科分布图表")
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
                    # 无法创建关键词云
                    print("无法创建关键词云")
                    keyword_cloud = []
            
            # 创建分析结果（使用实际数据而非随机值）
            print("生成分析结果...")
            
            # 计算真实的指标
            novelty_score = 0.0
            growth_score = 0.0
            cross_domain_score = 0.0
            disruptive_score = 0.0
            
            # 基于关键词多样性计算新颖性
            if keyword_cloud:
                unique_keywords = len(keyword_cloud)
                # 关键词越多，新颖性越高
                novelty_score = min(9.0, 5.0 + unique_keywords / 20)
            
            # 基于时间趋势计算增长分数
            if time_labels and len(time_labels) > 1 and time_data and len(time_data) > 1:
                # 计算年均增长率
                first_year_idx = 0
                last_year_idx = len(time_data) - 1
                first_count = time_data[first_year_idx]
                last_count = time_data[last_year_idx]
                
                if first_count > 0:
                    years_diff = max(1, float(time_labels[last_year_idx]) - float(time_labels[first_year_idx]))
                    growth_rate = (last_count / first_count) ** (1 / years_diff) - 1
                    growth_score = min(9.0, 5.0 + growth_rate * 10)
            
            # 基于学科分布计算跨领域分数
            if category_labels:
                cross_domain_score = min(8.5, 5.0 + len(category_labels) / 4)
            
            # 计算综合颠覆性得分
            disruptive_score = (novelty_score * 0.4 + growth_score * 0.3 + cross_domain_score * 0.3)
            
            # 生成可视化图表
            output_dir = 'static/outputs/figures'
            os.makedirs(output_dir, exist_ok=True)
            
            # 初始化图表路径
            time_trend_path = ''
            category_dist_path = ''
            citation_network_path = ''
            
            # 根据分析类型决定生成哪些图表
            print(f"根据分析类型 '{analysis_type}' 生成相应图表...")
            
            # 时间趋势图 - 对于time_trend和comprehensive类型，或者当特别需要时间趋势数据时
            if analysis_type in ['time_trend', 'comprehensive'] and time_labels and time_data and len(time_labels) > 0 and len(time_data) > 0:
                try:
                    plt.figure(figsize=(10, 6))
                    plt.bar(time_labels, time_data, color='skyblue')
                    plt.xlabel('年份')
                    plt.ylabel('论文数量')
                    plt.title('论文发表时间趋势')
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    time_trend_path = f'{output_dir}/time_trend_{timestamp}.png'
                    plt.savefig(time_trend_path)
                    plt.close()
                    print(f"时间趋势图已生成: {time_trend_path}")
                except Exception as e:
                    print(f"生成时间趋势图失败: {str(e)}")
            
            # 学科分布图 - 对于category_dist和comprehensive类型，或者当特别需要学科分布数据时
            if analysis_type in ['category_dist', 'comprehensive'] and category_labels and category_data and len(category_labels) > 0 and len(category_data) > 0:
                try:
                    plt.figure(figsize=(10, 6))
                    plt.bar(category_labels, category_data, color='lightgreen')
                    plt.xlabel('学科领域')
                    plt.ylabel('论文数量')
                    plt.title('论文学科分布')
                    plt.xticks(rotation=45, ha='right')
                    plt.tight_layout()
                    category_dist_path = f'{output_dir}/category_dist_{timestamp}.png'
                    plt.savefig(category_dist_path)
                    plt.close()
                    print(f"学科分布图已生成: {category_dist_path}")
                except Exception as e:
                    print(f"生成学科分布图失败: {str(e)}")
            
            # 引用网络图 - 仅对citation_network类型
            if analysis_type == 'citation_network':
                try:
                    # 检查是否有引用数据
                    has_citation_data = False
                    for col in current_data.columns:
                        if 'citation' in col.lower() or 'reference' in col.lower() or 'cited' in col.lower():
                            has_citation_data = True
                            break
                    
                    if has_citation_data:
                        plt.figure(figsize=(10, 8))
                        plt.text(0.5, 0.5, "正在生成引用网络分析...", ha='center', va='center', fontsize=14)
                        plt.axis('off')
                        citation_network_path = f'{output_dir}/citation_network_{timestamp}.png'
                        plt.savefig(citation_network_path)
                        plt.close()
                        print(f"引用网络图已生成: {citation_network_path}")
                    else:
                        plt.figure(figsize=(10, 8))
                        plt.text(0.5, 0.5, "无法生成引用网络图：数据中缺少引用信息", ha='center', va='center', fontsize=14)
                        plt.axis('off')
                        citation_network_path = f'{output_dir}/citation_network_na_{timestamp}.png'
                        plt.savefig(citation_network_path)
                        plt.close()
                        print("无法生成引用网络图：数据中缺少引用信息")
                except Exception as e:
                    print(f"生成引用网络图失败: {str(e)}")
            
            # 准备分析结果对象，根据分析类型调整内容
            analysis_results = {
                'summary': f"对包含{len(current_data)}篇论文的数据集进行了{analysis_type}分析。",
                'stats': {
                    'total_papers': len(current_data),
                    'time_range': f"{min(time_labels) if time_labels else 'N/A'} - {max(time_labels) if time_labels else 'N/A'}",
                    'main_categories': ', '.join(category_labels[:3]) if category_labels else 'N/A',
                    'top_keywords': ', '.join([item['text'] for item in keyword_cloud[:5]]) if keyword_cloud else 'N/A'
                },
                'metrics': {
                    'novelty_score': round(novelty_score, 1),
                    'growth_score': round(growth_score, 1),
                    'cross_domain_score': round(cross_domain_score, 1),
                    'disruptive_score': round(disruptive_score, 1)
                },
                'charts': {
                    'time_trend': {
                        'labels': time_labels,
                        'data': time_data,
                        'image_path': time_trend_path,
                        'visible': analysis_type in ['time_trend', 'comprehensive']
                    },
                    'category_dist': {
                        'labels': category_labels,
                        'data': category_data,
                        'image_path': category_dist_path,
                        'visible': analysis_type in ['category_dist', 'comprehensive']
                    },
                    'keyword_cloud': keyword_cloud,
                    'keyword_visible': analysis_type in ['keyword_freq', 'comprehensive'],
                    'citation_network': {
                        'image_path': citation_network_path,
                        'visible': analysis_type == 'citation_network'
                    }
                },
                'analysis_type': analysis_type,
                # 使用真实数据生成颠覆性技术
                'disruptive_techs': get_real_disruptive_techs(current_data, 5)
            }
            
            # 清理内存
            print("清理内存并准备返回结果...")
            import gc
            gc.collect()
            
            # 确保分析结果可以被JSON序列化
            analysis_results = ensure_json_serializable(analysis_results)
            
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
    
    # 如果在session中没找到，返回错误信息
    if not tech:
        print(f"未在session中找到技术 {tech_id}")
        flash("未找到指定的技术详情，请先进行颠覆性技术识别", "warning")
        return redirect(url_for('disruptive'))
    
    # 增加tech_id字段，确保页面上能使用
    if tech:
        tech['id'] = tech_id
    
    print(f"加载完成，技术名称: {tech.get('name')}")
    return render_template('tech_detail.html', tech=tech)

def generate_tech_detail_by_name(tech_name):
    """根据技术名称生成详细信息"""
    # 这里应该是从数据库或其他数据源获取详情
    # 为简化演示，我们在这里提供一个基本的结构，但不使用随机数据
    
    # 基础信息
    tech = {
        "name": tech_name,
        "description": f"{tech_name}是一种需要进一步研究的技术。请上传或检索更多相关的真实数据以获得详细分析。",
        "features": [
            "系统现在仅使用真实数据进行分析",
            "请上传更多数据以获得完整的技术详情",
            "技术详情需要基于真实数据分析得出"
        ],
        "applications": ["需要更多真实数据"],
        "trend": "未知（需要更多数据）",
        "paper_count": 0,
        "novelty_score": 0.0,
        "growth_score": 0.0,
        "cross_domain_score": 0.0,
        "disruptive_score": 0.0,
        "data_source": {
            "name": "未指定数据源",
            "paper_count": 0,
            "time_range": "未知"
        }
    }
    
    # 添加图表数据
    tech["charts"] = {
        "trend": {
            "labels": [],
            "data": []
        },
        "related_techs": {
            "nodes": [
                {"name": tech_name, "value": 50, "symbolSize": 50, "category": 0}
            ],
            "links": []
        }
    }
    
    # 添加相关论文
    tech["related_papers"] = [{
        "title": "请上传或检索真实的学术论文数据",
        "authors": "系统提示",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "categories": "系统消息",
        "relevance": 1.0,
        "doi": "",
        "link": ""
    }]
    
    return tech

@app.route('/disruptive', methods=['GET', 'POST'])
def disruptive():
    """颠覆性技术识别页面"""
    global datasets
    
    # 如果数据集为空，尝试从uploads文件夹加载
    if not datasets:
        try:
            # 从上传文件夹扫描数据文件
            upload_folder = app.config['UPLOAD_FOLDER']
            files = [f for f in os.listdir(upload_folder) if f.endswith(('.csv', '.json', '.xlsx', '.xls'))]
            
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
                elif filename.endswith(('.xlsx', '.xls')):
                    try:
                        df = pd.read_excel(filepath, nrows=1)
                        paper_count = len(pd.read_excel(filepath))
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
        # 检查是否是选择数据集的提交
        if 'dataset' in request.form:
            dataset_id = request.form.get('dataset')
            # 获取用户选择的算法类型
            algorithm_type = request.form.get('algorithm_type', 'comprehensive')
            
            # 查找指定的数据集
            dataset = next((d for d in datasets if d['id'] == dataset_id), None)
            if not dataset:
                flash("未找到指定的数据集", "danger")
                return render_template('disruptive.html', datasets=datasets)
            
            # 读取数据
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset['filename'])
            
            # 获取数据集ID
            dataset_id = str(uuid.uuid4())
            session['current_dataset'] = dataset_id
            session['current_dataset_path'] = filepath
            session['current_dataset_name'] = dataset['name']
            
            # 尝试检测颠覆性技术
            candidates = []
            vis_paths = {}
            report_path = ""
            
            try:
                # 尝试使用增强的检测器（如果可用）
                if 'enhanced_detector' in globals() and callable(globals()['enhanced_detector']):
                    print(f"使用增强的颠覆性技术检测器，算法类型: {algorithm_type}")
                    candidates, vis_paths, report_path = globals()['enhanced_detector'](filepath, dataset_id, algorithm_type)
                else:
                    # 使用原始检测器
                    print(f"使用原始颠覆性技术检测器，算法类型: {algorithm_type}")
                    candidates, vis_paths, report_path = detect_disruptive_techs(filepath, dataset_id, algorithm_type)
                
                # 如果没有检测到技术，尝试使用简化的检测函数
                if not candidates:
                    print(f"未检测到颠覆性技术，尝试使用简化的检测函数，算法类型: {algorithm_type}")
                    candidates = get_real_disruptive_techs(filepath, 10, algorithm_type)
                    
                    # 如果简化检测成功，格式化候选项并创建默认的可视化路径
                    if candidates:
                        # 格式化候选项
                        for i, tech in enumerate(candidates):
                            if 'id' not in tech:
                                tech['id'] = f"tech_{i+1}"
                                
                        # 创建默认的可视化路径
                        vis_paths = {
                            'disruptive_scores': '',
                            'growth_rates': '',
                            'radar_chart': ''
                        }
                        
                        # 生成简单的报告
                        report_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{dataset_id}_report.html")
                        with open(report_path, 'w', encoding='utf-8') as f:
                            f.write(f"<h1>颠覆性技术分析报告</h1><p>数据集: {dataset['name']}</p><p>算法类型: {algorithm_type}</p><p>检测到 {len(candidates)} 个潜在颠覆性技术</p>")
            except Exception as e:
                print(f"颠覆性技术检测失败: {str(e)}")
                flash(f"颠覆性技术检测失败: {str(e)}", 'danger')
                candidates = []
                
            # 如果没有检测到技术，显示警告信息
            if not candidates:
                flash("未检测到任何颠覆性技术，请尝试上传包含更多技术信息的数据集", "warning")
            else:
                # 保存结果到session
                session['disruptive_techs'] = ensure_json_serializable(candidates)
                session['vis_paths'] = vis_paths
                session['report_path'] = report_path
                
                # 创建disruptive_results会话数据
                session['disruptive_results'] = {
                    'candidates': ensure_json_serializable(candidates),
                    'vis_paths': vis_paths,
                    'report_path': report_path,
                    'algorithm': algorithm_type,
                    'dataset_id': dataset_id,
                    'dataset_name': dataset['name']
                }
                
                # 重定向到结果页面
                return redirect(url_for('disruptive_results'))
        
        # 处理文件上传
        elif 'file' in request.files:
            file = request.files['file']
            # 获取用户选择的算法类型
            algorithm_type = request.form.get('algorithm_type', 'comprehensive')
            
            if file.filename == '':
                flash('未选择文件', 'warning')
                return redirect(request.url)
                
            if file and allowed_file(file.filename):
                # 保存文件
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # 获取数据集ID
                dataset_id = str(uuid.uuid4())
                session['current_dataset'] = dataset_id
                session['current_dataset_path'] = filepath
                session['current_dataset_name'] = filename
                
                # 添加到数据集列表
                file_size = os.path.getsize(filepath) / 1024  # KB
                datasets.append({
                    'id': f"dataset_{len(datasets)}",
                    'name': filename,
                    'filename': filename,
                    'size': f"{file_size:.1f} KB",
                    'paper_count': "新上传",
                    'upload_time': datetime.now().strftime("%Y-%m-%d %H:%M")
                })
                
                # 尝试检测颠覆性技术
                candidates = []
                vis_paths = {}
                report_path = ""
                
                try:
                    # 尝试使用增强的检测器（如果可用）
                    if 'enhanced_detector' in globals() and callable(globals()['enhanced_detector']):
                        print(f"使用增强的颠覆性技术检测器，算法类型: {algorithm_type}")
                        candidates, vis_paths, report_path = globals()['enhanced_detector'](filepath, dataset_id, algorithm_type)
                    else:
                        # 使用原始检测器
                        print(f"使用原始颠覆性技术检测器，算法类型: {algorithm_type}")
                        candidates, vis_paths, report_path = detect_disruptive_techs(filepath, dataset_id, algorithm_type)
                    
                    # 如果没有检测到技术，尝试使用简化的检测函数
                    if not candidates:
                        print(f"未检测到颠覆性技术，尝试使用简化的检测函数，算法类型: {algorithm_type}")
                        candidates = get_real_disruptive_techs(filepath, 10, algorithm_type)
                        
                        # 如果简化检测成功，格式化候选项并创建默认的可视化路径
                        if candidates:
                            # 格式化候选项
                            for i, tech in enumerate(candidates):
                                if 'id' not in tech:
                                    tech['id'] = f"tech_{i+1}"
                                    
                            # 创建默认的可视化路径
                            vis_paths = {
                                'disruptive_scores': '',
                                'growth_rates': '',
                                'radar_chart': ''
                            }
                            
                            # 生成简单的报告
                            report_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{dataset_id}_report.html")
                            with open(report_path, 'w', encoding='utf-8') as f:
                                f.write(f"<h1>颠覆性技术分析报告</h1><p>数据集: {filename}</p><p>算法类型: {algorithm_type}</p><p>检测到 {len(candidates)} 个潜在颠覆性技术</p>")
                except Exception as e:
                    print(f"颠覆性技术检测失败: {str(e)}")
                    flash(f"颠覆性技术检测失败: {str(e)}", 'danger')
                    candidates = []
                    
                # 如果没有检测到技术，显示警告信息
                if not candidates:
                    flash("未检测到任何颠覆性技术，请尝试上传包含更多技术信息的数据集", "warning")
                else:
                    # 保存结果到session
                    session['disruptive_techs'] = ensure_json_serializable(candidates)
                    session['vis_paths'] = vis_paths
                    session['report_path'] = report_path
                    
                    # 创建disruptive_results会话数据
                    session['disruptive_results'] = {
                        'candidates': ensure_json_serializable(candidates),
                        'vis_paths': vis_paths,
                        'report_path': report_path,
                        'algorithm': algorithm_type,
                        'dataset_id': dataset_id,
                        'dataset_name': filename
                    }
                    
                    # 重定向到结果页面
                    return redirect(url_for('disruptive_results'))
                    
            else:
                flash('不支持的文件类型', 'warning')
    
    # 获取可用的示例数据集
    example_datasets = get_example_datasets()
    
    return render_template('disruptive.html', datasets=datasets, example_datasets=example_datasets)

@app.route('/disruptive_results', methods=['GET', 'POST'])
def disruptive_results():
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
    dataset_id = results.get('dataset_id')
    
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
        
        # 检查当前路径是否有效
        current_path = vis_paths.get(chart_type, '')
        if current_path and os.path.exists(current_path):
            # 当前路径有效，继续使用
            continue
        elif os.path.exists(demo_path):
            # 如果存在演示图表，优先使用
            vis_paths[chart_type] = demo_path
        elif os.path.exists(default_path):
            # 如果存在默认图表，使用默认图表
            vis_paths[chart_type] = default_path
        else:
            # 如果都不存在，尝试生成默认图表
            try:
                # 确保目录存在
                os.makedirs('static/outputs/disruptive', exist_ok=True)
                
                # 创建一个简单的默认图表
                plt.figure(figsize=(10, 6))
                plt.text(0.5, 0.5, f"请上传真实数据生成图表", ha='center', va='center', fontsize=14)
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(default_path)
                plt.close()
                
                vis_paths[chart_type] = default_path
                print(f"已创建默认图表: {default_path}")
            except Exception as e:
                print(f"创建默认图表失败: {str(e)}")
                vis_paths[chart_type] = ''
    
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
    
    # 如果没有技术数据，尝试使用真实数据分析而不是模拟数据
    if not technologies and dataset_id:
        try:
            # 查找指定的数据集
            dataset = next((d for d in datasets if d['id'] == dataset_id), None)
            if dataset:
                # 读取数据
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset['filename'])
                if os.path.exists(filepath):
                    df = pd.read_csv(filepath)
                    
                    # 使用简化的颠覆性技术检测
                    real_techs = get_real_disruptive_techs(df, 5)
                    
                    # 转换为technologies格式
                    technologies = []
                    for i, tech in enumerate(real_techs):
                        technologies.append({
                            'id': tech['id'],
                            'name': tech['name'],
                            'score': tech['disruptive_score'],
                            'growth_rate': f"{tech.get('growth_rate', 0.3)*100:.1f}%" if 'growth_rate' in tech else '30.0%',
                            'domains': ['计算机科学', '人工智能'] if i % 2 == 0 else ['材料科学', '物理学']
                        })
                    
                    # 生成真实的可视化图表
                    try:
                        print("生成真实可视化图表...")
                        # 确保输出目录存在
                        os.makedirs('static/outputs/disruptive', exist_ok=True)
                        
                        # 1. 生成技术得分图表
                        plt.figure(figsize=(10, 6))
                        tech_names = [tech['name'] for tech in real_techs[:10]]  # 最多显示前10个
                        tech_scores = [tech['disruptive_score'] for tech in real_techs[:10]]
                        
                        # 创建水平条形图
                        y_pos = np.arange(len(tech_names))
                        plt.barh(y_pos, tech_scores, color='skyblue')
                        plt.yticks(y_pos, tech_names)
                        plt.xlabel('颠覆性得分')
                        plt.title('颠覆性技术得分排名')
                        plt.tight_layout()
                        score_chart_path = 'static/outputs/disruptive/real_score_chart.png'
                        plt.savefig(score_chart_path)
                        plt.close()
                        
                        # 2. 生成增长率图表
                        plt.figure(figsize=(10, 6))
                        tech_names = [tech['name'] for tech in real_techs[:10]]
                        growth_rates = [tech.get('growth_rate', 0.3) * 100 for tech in real_techs[:10]]
                        
                        plt.barh(y_pos, growth_rates, color='lightgreen')
                        plt.yticks(y_pos, tech_names)
                        plt.xlabel('增长率 (%)')
                        plt.title('技术增长率分析')
                        plt.tight_layout()
                        growth_chart_path = 'static/outputs/disruptive/real_growth_chart.png'
                        plt.savefig(growth_chart_path)
                        plt.close()
                        
                        # 3. 生成雷达图
                        plt.figure(figsize=(8, 8))
                        # 选择前5个技术
                        top_techs = real_techs[:5]
                        
                        # 根据算法类型调整雷达图的维度标签
                        if algorithm_type == 'growth_based':
                            categories = ['技术潜力', '增长趋势', '增长速率', '市场前景', '影响范围']
                        elif algorithm_type == 'novelty_based':
                            categories = ['创新性', '新颖程度', '独特性', '技术前沿性', '研究热度']
                        elif algorithm_type == 'cross_domain':
                            categories = ['跨领域性', '应用广度', '领域融合', '知识迁移', '学科交叉']
                        else:  # comprehensive
                            categories = ['颠覆性', '新颖性', '增长潜力', '跨领域性', '影响力']
                        
                        N = len(categories)
                        
                        # 计算角度
                        angles = [n / float(N) * 2 * np.pi for n in range(N)]
                        angles += angles[:1]  # 闭合雷达图
                        
                        # 初始化雷达图
                        ax = plt.subplot(111, polar=True)
                        
                        # 设置角度标签位置
                        ax.set_theta_offset(np.pi / 2)  # 从顶部开始
                        ax.set_theta_direction(-1)  # 顺时针
                        
                        # 设置雷达图的角度刻度
                        plt.xticks(angles[:-1], categories)
                        
                        # 设置y轴的范围
                        ax.set_ylim(0, 10)
                        
                        # 绘制每个技术的雷达图
                        for i, tech in enumerate(top_techs):
                            # 使用真实数据计算各维度评分
                            disruptive_score = tech['disruptive_score']
                            novelty_score = tech.get('novelty_score', disruptive_score * 0.9)
                            growth_rate = min(10, tech.get('growth_rate', 0) * 10)  # 将增长率缩放到0-10范围
                            cross_domain_score = tech.get('cross_domain_score', disruptive_score * 0.8)
                            impact_score = min(10, tech.get('paper_count', 0) / 10 + disruptive_score * 0.5)
                            
                            # 准备数据
                            values = [
                                disruptive_score,
                                novelty_score,
                                growth_rate,
                                cross_domain_score,
                                impact_score
                            ]
                            values = [max(0, min(10, v)) for v in values]  # 确保值在0-10范围内
                            values += values[:1]  # 闭合雷达图
                            
                            # 根据算法类型选择不同的颜色方案
                            if algorithm_type == 'growth_based':
                                line_color = plt.cm.Greens(0.7 + i * 0.05)
                                fill_color = plt.cm.Greens(0.6 + i * 0.05)
                                fill_alpha = 0.15
                            elif algorithm_type == 'novelty_based':
                                line_color = plt.cm.Blues(0.7 + i * 0.05)
                                fill_color = plt.cm.Blues(0.6 + i * 0.05)
                                fill_alpha = 0.15
                            elif algorithm_type == 'cross_domain':
                                line_color = plt.cm.Oranges(0.7 + i * 0.05)
                                fill_color = plt.cm.Oranges(0.6 + i * 0.05)
                                fill_alpha = 0.15
                            else:  # comprehensive
                                line_color = plt.cm.tab10(i % 10)
                                fill_color = plt.cm.tab10(i % 10)
                                fill_alpha = 0.1
                            
                            # 绘制线条
                            ax.plot(angles, values, linewidth=2, linestyle='solid', label=tech['name'], color=line_color)
                            # 填充区域
                            ax.fill(angles, values, alpha=fill_alpha, color=fill_color)
                        
                        # 添加图例
                        if algorithm_type == 'cross_domain':
                            plt.legend(loc='upper right', bbox_to_anchor=(0.15, 0.15), frameon=True, fontsize=9)
                        else:
                            plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), frameon=True, fontsize=9)
                        
                        # 根据算法类型设置不同的标题样式
                        if algorithm_type == 'growth_based':
                            plt.title('技术增长潜力多维度评估', fontsize=14, fontweight='bold', color='darkgreen', pad=15)
                            # 添加轻微的绿色背景
                            ax.set_facecolor('#f0fff0')
                        elif algorithm_type == 'novelty_based':
                            plt.title('技术新颖性多维度评估', fontsize=14, fontweight='bold', color='darkblue', pad=15)
                            # 添加轻微的蓝色背景
                            ax.set_facecolor('#f0f8ff')
                        elif algorithm_type == 'cross_domain':
                            plt.title('技术跨领域影响多维度评估', fontsize=14, fontweight='bold', color='darkorange', pad=15)
                            # 添加轻微的橙色背景
                            ax.set_facecolor('#fff5eb')
                        else:  # comprehensive
                            plt.title('技术综合维度评估', fontsize=14, fontweight='bold', pad=15)
                            # 添加轻微的灰色背景
                            ax.set_facecolor('#f9f9f9')
                        
                        radar_chart_path = f'{output_dir}/radar_chart.png'
                        plt.savefig(radar_chart_path)
                        plt.close()
                        vis_paths['radar_chart'] = radar_chart_path
                        
                        # 设置可视化路径
                        vis_paths = {
                            'score_chart': score_chart_path,
                            'growth_chart': growth_chart_path,
                            'radar_chart': radar_chart_path
                        }
                        
                        print("真实可视化图表生成完成")
                    except Exception as viz_error:
                        print(f"生成可视化图表失败: {str(viz_error)}")
                        traceback.print_exc()
                        # 使用默认图表
                        vis_paths = {
                            'score_chart': 'static/outputs/disruptive/default_score_chart.png',
                            'growth_chart': 'static/outputs/disruptive/default_growth_chart.png',
                            'radar_chart': 'static/outputs/disruptive/default_radar_chart.png'
                        }
        except Exception as e:
            print(f"尝试生成真实颠覆性技术数据失败: {str(e)}")
            traceback.print_exc()
    
    # 如果没有检测到技术数据，提示用户上传更多数据或选择不同的数据集
    if not technologies:
        flash("未能从当前数据集中检测到颠覆性技术。请尝试上传更多数据或选择包含更多技术相关内容的数据集。", "warning")
        # 返回到颠覆性技术识别页面
        return redirect(url_for('disruptive'))
    
    # 确保technologies可以被JSON序列化
    technologies = ensure_json_serializable(technologies)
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
            
            # 确保数据可以被JSON序列化
            similarity_matrix = ensure_json_serializable(results['domain_similarity'].to_dict())
            cross_domain_concepts = ensure_json_serializable(results['cross_domain_concepts'])
            visualization_paths = ensure_json_serializable(results['visualization_paths'])
            data_paths = ensure_json_serializable(results['data_paths'])
            
            # 存储结果到会话
            session['cross_domain_results'] = {
                'similarity_matrix': similarity_matrix,
                'cross_domain_concepts': cross_domain_concepts,
                'visualization_paths': visualization_paths,
                'data_paths': data_paths,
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
        # 如果没有概念数据，返回到分析页面
        has_real_data = False
        flash("未能检测到跨领域概念。请尝试使用包含更多领域内容的数据集。", "warning")
        return redirect(url_for('cross_domain_analysis'))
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
    
    # 确保cross_domain_concepts是可序列化的
    cross_domain_concepts = ensure_json_serializable(cross_domain_concepts)
    
    return render_template('cross_domain_results.html',
                          visualization_paths=normalized_paths,
                          cross_domain_concepts=cross_domain_concepts,
                          dataset_name=dataset_name,
                          has_real_data=has_real_data)

def generate_example_dataset():
    """提示用户系统现在只使用真实数据"""
    import pandas as pd
    
    # 创建一个空的DataFrame，只包含必要的列
    df = pd.DataFrame(columns=[
        "Title", "Summary", "Authors", "Institution", "Year", 
        "Date", "Venue", "Citations", "Category"
    ])
    
    # 添加一条提示信息
    df.loc[0] = {
        "Title": "系统现在仅支持真实数据分析",
        "Summary": "为了提供更准确的分析结果，系统已移除所有模拟数据。请上传或检索真实的学术论文数据进行分析。",
        "Authors": "系统管理员",
        "Institution": "数据分析系统",
        "Year": datetime.now().year,
        "Date": datetime.now().strftime("%Y-%m-%d"),
        "Venue": "系统公告",
        "Citations": 0,
        "Category": "系统消息"
    }
    
    return df

def get_real_disruptive_techs(df, top_n=5, algorithm_type='comprehensive'):
    """
    使用真实的颠覆性技术检测算法分析数据，不使用任何模拟数据
    
    参数:
        df (pd.DataFrame): 输入数据框
        top_n (int): 返回结果数量
        algorithm_type (str): 算法类型，可选值为 'comprehensive', 'growth_based', 'novelty_based', 'cross_domain'
        
    返回:
        List[Dict]: 颠覆性技术列表
    """
    try:
        print(f"开始真实颠覆性技术检测，算法类型: {algorithm_type}...")
        
        # 如果数据集太大，取样以提高性能
        if len(df) > 500:
            print(f"数据集较大({len(df)}行)，取样500行进行分析")
            df = df.sample(500)
        
        # 提取文本列
        title_column = None
        summary_column = None
        
        # 先查找标题列
        for col_name in ['Title', 'title', '标题']:
            if col_name in df.columns:
                title_column = col_name
                break
        
        # 再查找摘要列
        for col_name in ['Summary', 'summary', 'Abstract', 'abstract', '摘要']:
            if col_name in df.columns:
                summary_column = col_name
                break
        
        if not title_column and not summary_column:
            print("未找到有效的文本列，无法进行分析")
            return []
        
        # 提取年份列
        year_column = None
        for col_name in ['Year', 'year', 'Date', 'date', 'Published', 'published']:
            if col_name in df.columns:
                year_column = col_name
                break
        
        # 技术提取逻辑
        # 1. 提取所有单词和短语，优先使用标题+摘要的组合
        all_words = []
        
        # 创建一个组合文本列，将标题和摘要合并（如果两者都存在）
        if title_column and summary_column:
            print(f"使用标题和摘要列进行分析: {title_column}, {summary_column}")
            # 检查摘要列是否有足够的非空值
            non_empty_summaries = df[summary_column].notna().sum()
            if non_empty_summaries > len(df) * 0.3:  # 如果至少30%的记录有摘要
                print(f"发现{non_empty_summaries}条记录有摘要内容，将同时使用标题和摘要进行分析")
                for i, row in df.iterrows():
                    title = str(row[title_column]) if pd.notna(row[title_column]) else ""
                    summary = str(row[summary_column]) if pd.notna(row[summary_column]) else ""
                    combined_text = title + " " + summary
                    
                    # 清理和分词
                    combined_text = combined_text.lower()
                    combined_text = re.sub(r'[^\w\s]', ' ', combined_text)
                    words = combined_text.split()
                    # 过滤短词
                    words = [w for w in words if len(w) > 3]
                    all_words.extend(words)
            else:
                print(f"摘要列中只有{non_empty_summaries}条非空记录，将主要使用标题列进行分析")
                for text in df[title_column].dropna():
                    if isinstance(text, str):
                        # 清理和分词
                        text = text.lower()
                        text = re.sub(r'[^\w\s]', ' ', text)
                        words = text.split()
                        # 过滤短词
                        words = [w for w in words if len(w) > 3]
                        all_words.extend(words)
        elif title_column:
            print(f"仅使用标题列进行分析: {title_column}")
            for text in df[title_column].dropna():
                if isinstance(text, str):
                    # 清理和分词
                    text = text.lower()
                    text = re.sub(r'[^\w\s]', ' ', text)
                    words = text.split()
                    # 过滤短词
                    words = [w for w in words if len(w) > 3]
                    all_words.extend(words)
        elif summary_column:
            print(f"仅使用摘要列进行分析: {summary_column}")
            for text in df[summary_column].dropna():
                if isinstance(text, str):
                    # 清理和分词
                    text = text.lower()
                    text = re.sub(r'[^\w\s]', ' ', text)
                    words = text.split()
                    # 过滤短词
                    words = [w for w in words if len(w) > 3]
                    all_words.extend(words)
        
        # 2. 统计词频
        from collections import Counter
        word_counts = Counter(all_words)
        
        # 3. 选择频率最高的词作为候选技术
        # 根据算法类型，可能需要更多候选词来确保找到足够符合特定标准的技术
        if algorithm_type == 'growth_based':
            candidate_multiplier = 5  # 需要更多候选词来找到高增长率的技术
        elif algorithm_type == 'novelty_based':
            candidate_multiplier = 6  # 需要更多候选词来找到新颖的技术
        elif algorithm_type == 'cross_domain':
            candidate_multiplier = 7  # 需要更多候选词来找到跨领域的技术
        else:  # comprehensive
            candidate_multiplier = 4
            
        top_words = word_counts.most_common(top_n * candidate_multiplier)
        
        # 4. 计算真实增长率
        growth_rates = {}
        if year_column and year_column in df.columns:
            try:
                # 尝试转换年份列
                if year_column in ['Date', 'date', 'Published', 'published']:
                    df['Year'] = pd.to_datetime(df[year_column], errors='coerce').dt.year
                    year_column = 'Year'
                
                # 按年份分组
                years = sorted(df[year_column].dropna().unique())
                if len(years) > 1:
                    # 计算每个词在每年的频率
                    word_year_freq = {}
                    for year in years:
                        # 使用组合文本（标题+摘要）如果可能
                        if title_column and summary_column:
                            year_df = df[df[year_column] == year]
                            year_texts = []
                            for i, row in year_df.iterrows():
                                title = str(row[title_column]) if pd.notna(row[title_column]) else ""
                                summary = str(row[summary_column]) if pd.notna(row[summary_column]) else ""
                                year_texts.append(title + " " + summary)
                            year_texts = ' '.join(year_texts)
                        elif title_column:
                            year_texts = ' '.join(df[df[year_column] == year][title_column].dropna().astype(str))
                        else:
                            year_texts = ' '.join(df[df[year_column] == year][summary_column].dropna().astype(str))
                        
                        year_texts = year_texts.lower()
                        year_texts = re.sub(r'[^\w\s]', ' ', year_texts)
                        
                        for word, _ in top_words:
                            if word not in word_year_freq:
                                word_year_freq[word] = {}
                            # 计算词在该年的频率
                            word_year_freq[word][year] = year_texts.count(word)
                    
                    # 计算增长率
                    for word in word_year_freq:
                        years_with_freq = [y for y in years if word_year_freq[word].get(y, 0) > 0]
                        if len(years_with_freq) > 1:
                            first_year = min(years_with_freq)
                            last_year = max(years_with_freq)
                            first_freq = max(1, word_year_freq[word].get(first_year, 1))
                            last_freq = max(1, word_year_freq[word].get(last_year, 1))
                            
                            # 计算年均增长率
                            years_diff = max(1, last_year - first_year)
                            growth_rate = (last_freq / first_freq) ** (1 / years_diff) - 1
                            growth_rates[word] = min(1.0, max(0.0, growth_rate))
            except Exception as e:
                print(f"增长率计算失败: {str(e)}")
        
        # 5. 计算跨领域指标
        cross_domain_scores = {}
        if 'Categories' in df.columns or 'Category' in df.columns:
            cat_col = 'Categories' if 'Categories' in df.columns else 'Category'
            categories = df[cat_col].dropna().unique()
            
            if len(categories) > 1:
                for word, _ in top_words:
                    word_in_categories = 0
                    for category in categories:
                        # 使用组合文本（标题+摘要）如果可能
                        if title_column and summary_column:
                            category_df = df[df[cat_col] == category]
                            category_texts = []
                            for i, row in category_df.iterrows():
                                title = str(row[title_column]) if pd.notna(row[title_column]) else ""
                                summary = str(row[summary_column]) if pd.notna(row[summary_column]) else ""
                                category_texts.append(title + " " + summary)
                            category_text = ' '.join(category_texts).lower()
                        elif title_column:
                            category_text = ' '.join(df[df[cat_col] == category][title_column].dropna().astype(str)).lower()
                        else:
                            category_text = ' '.join(df[df[cat_col] == category][summary_column].dropna().astype(str)).lower()
                        
                        if word in category_text:
                            word_in_categories += 1
                    
                    # 计算跨领域得分
                    cross_domain_ratio = word_in_categories / len(categories)
                    cross_domain_scores[word] = min(1.0, cross_domain_ratio * 1.5)
        
        # 6. 计算新颖性指标
        novelty_scores = {}
        total_words = sum(dict(word_counts).values())
        for word, freq in top_words:
            # 基于词频与总词数的比例计算新颖性
            frequency_ratio = freq / total_words
            novelty_scores[word] = min(1.0, (1 - frequency_ratio) * 5)
        
        # 7. 根据不同算法类型计算综合评分，权重差异更明显
        techs = []
        for i, (word, freq) in enumerate(top_words):
            # 获取各项指标，如果没有则使用默认值
            growth_rate = growth_rates.get(word, 0.2)
            novelty_score = novelty_scores.get(word, 0.5)
            cross_domain_score = cross_domain_scores.get(word, 0.3)
            
            # 根据算法类型调整评分权重，使差异更明显
            if algorithm_type == 'growth_based':
                # 基于增长率的算法，增长率权重更高
                disruptive_score = min(0.98, growth_rate * 0.7 + novelty_score * 0.15 + cross_domain_score * 0.15)
                # 增加增长率的影响
                growth_rate = min(1.0, growth_rate * 1.5)
                print(f"技术 {word} 使用增长率导向算法，评分: {disruptive_score:.2f}, 增长率: {growth_rate:.2f}")
            elif algorithm_type == 'novelty_based':
                # 基于新颖性的算法，新颖性权重更高
                disruptive_score = min(0.98, growth_rate * 0.15 + novelty_score * 0.7 + cross_domain_score * 0.15)
                # 增加新颖性的影响
                novelty_score = min(1.0, novelty_score * 1.5)
                print(f"技术 {word} 使用新颖性导向算法，评分: {disruptive_score:.2f}, 新颖性: {novelty_score:.2f}")
            elif algorithm_type == 'cross_domain':
                # 基于跨领域的算法，跨领域权重更高
                disruptive_score = min(0.98, growth_rate * 0.15 + novelty_score * 0.15 + cross_domain_score * 0.7)
                # 增加跨领域性的影响
                cross_domain_score = min(1.0, cross_domain_score * 1.5)
                print(f"技术 {word} 使用跨领域导向算法，评分: {disruptive_score:.2f}, 跨领域性: {cross_domain_score:.2f}")
            else:  # comprehensive
                # 综合算法，平衡权重
                disruptive_score = min(0.98, growth_rate * 0.4 + novelty_score * 0.3 + cross_domain_score * 0.3)
                print(f"技术 {word} 使用综合算法，评分: {disruptive_score:.2f}")
            
            # 根据实际数据确定趋势
            if growth_rate > 0.3:
                trend = "上升"
            elif growth_rate > 0.1:
                trend = "稳定"
            else:
                trend = "下降"
            
            tech = {
                "id": f"tech_{i}",
                "name": word,
                "paper_count": freq,
                "trend": trend,
                "growth_rate": growth_rate,
                "novelty_score": round(novelty_score * 10, 1),
                "cross_domain_score": round(cross_domain_score * 10, 1),
                "disruptive_score": round(disruptive_score * 10, 1)
            }
            techs.append(tech)
        
        # 根据算法类型排序
        if algorithm_type == 'growth_based':
            techs.sort(key=lambda x: x['growth_rate'], reverse=True)
        elif algorithm_type == 'novelty_based':
            techs.sort(key=lambda x: x['novelty_score'], reverse=True)
        elif algorithm_type == 'cross_domain':
            techs.sort(key=lambda x: x['cross_domain_score'], reverse=True)
        else:  # comprehensive
            techs.sort(key=lambda x: x['disruptive_score'], reverse=True)
        
        # 确保返回的数据是可序列化的
        techs = ensure_json_serializable(techs[:top_n])
        return techs
    except Exception as e:
        import traceback
        print(f"颠覆性技术检测失败: {str(e)}")
        print(traceback.format_exc())
        # 出错时返回空列表
        return []

def ensure_json_serializable(obj):
    """确保对象可以被JSON序列化，转换NumPy类型为Python原生类型"""
    if isinstance(obj, dict):
        return {ensure_json_serializable(k): ensure_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [ensure_json_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(ensure_json_serializable(item) for item in obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return ensure_json_serializable(obj.tolist())
    elif isinstance(obj, (np.bool_)):
        return bool(obj)
    else:
        return obj

def get_example_datasets():
    """获取示例数据集列表"""
    example_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'examples')
    datasets = []
    
    # 确保示例目录存在
    if not os.path.exists(example_dir):
        os.makedirs(example_dir, exist_ok=True)
        print(f"创建示例数据目录: {example_dir}")
    
    # 查找示例数据集文件
    for filename in os.listdir(example_dir):
        if filename.endswith('.csv') or filename.endswith('.xlsx'):
            file_path = os.path.join(example_dir, filename)
            
            # 获取文件大小和修改时间
            file_size = os.path.getsize(file_path)
            mod_time = os.path.getmtime(file_path)
            
            # 尝试读取文件的前几行以获取数据集信息
            try:
                if filename.endswith('.csv'):
                    df = pd.read_csv(file_path, nrows=5)
                else:
                    df = pd.read_excel(file_path, nrows=5)
                
                # 获取列数和行数
                row_count = len(pd.read_csv(file_path) if filename.endswith('.csv') else pd.read_excel(file_path))
                col_count = len(df.columns)
                
                # 创建数据集信息
                dataset = {
                    'id': f"example_{len(datasets) + 1}",
                    'name': filename.split('.')[0],
                    'filename': os.path.join('examples', filename),
                    'description': f"包含 {row_count} 条记录，{col_count} 个字段",
                    'size': f"{file_size / 1024:.1f} KB",
                    'date': datetime.fromtimestamp(mod_time).strftime('%Y-%m-%d'),
                    'type': filename.split('.')[-1].upper()
                }
                datasets.append(dataset)
            except Exception as e:
                print(f"读取示例数据集 {filename} 失败: {str(e)}")
    
    return datasets

def detect_disruptive_techs(filepath, dataset_id, algorithm_type='comprehensive'):
    """
    检测颠覆性技术
    
    参数:
        filepath (str): 数据文件路径
        dataset_id (str): 数据集ID
        algorithm_type (str): 算法类型，可选值为 'comprehensive', 'growth_based', 'novelty_based', 'cross_domain'
        
    返回:
        tuple: (candidates, vis_paths, report_path)
    """
    print(f"使用原始检测器分析数据集: {filepath}，算法类型: {algorithm_type}")
    
    try:
        # 读取数据
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        elif filepath.endswith('.xlsx'):
            df = pd.read_excel(filepath)
        else:
            raise ValueError("不支持的文件格式，请提供CSV或Excel文件")
        
        # 使用真实数据检测颠覆性技术
        candidates = get_real_disruptive_techs(df, 10, algorithm_type)  # 获取前10个技术
        
        if not candidates:
            print("未检测到颠覆性技术")
            return [], {}, ""
        
        # 为检测到的技术创建可视化
        vis_paths = {}
        output_dir = 'static/outputs/disruptive'
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            # 1. 生成技术得分图表
            plt.figure(figsize=(10, 6))
            tech_names = [tech['name'] for tech in candidates[:10]]  # 最多显示前10个
            
            # 根据算法类型选择不同的评分指标
            if algorithm_type == 'growth_based':
                tech_scores = [tech['growth_rate'] * 10 for tech in candidates[:10]]
                title = '技术增长率排名'
                xlabel = '增长率指数'
                color = 'lightgreen'
            elif algorithm_type == 'novelty_based':
                tech_scores = [tech['novelty_score'] for tech in candidates[:10]]
                title = '技术新颖性排名'
                xlabel = '新颖性指数'
                color = 'skyblue'
            elif algorithm_type == 'cross_domain':
                tech_scores = [tech['cross_domain_score'] for tech in candidates[:10]]
                title = '技术跨领域影响排名'
                xlabel = '跨领域指数'
                color = 'lightsalmon'
            else:  # comprehensive
                tech_scores = [tech['disruptive_score'] for tech in candidates[:10]]
                title = '颠覆性技术综合评分排名'
                xlabel = '颠覆性得分'
                color = 'skyblue'
            
            # 创建水平条形图
            y_pos = np.arange(len(tech_names))
            plt.barh(y_pos, tech_scores, color=color)
            plt.yticks(y_pos, tech_names)
            plt.xlabel(xlabel)
            plt.title(title)
            plt.tight_layout()
            score_chart_path = f'{output_dir}/score_chart.png'
            plt.savefig(score_chart_path)
            plt.close()
            vis_paths['score_chart'] = score_chart_path
            
            # 2. 生成增长率图表
            plt.figure(figsize=(10, 6))
            growth_rates = [tech.get('growth_rate', 0.3) * 100 for tech in candidates[:10]]
            
            plt.barh(y_pos, growth_rates, color='lightgreen')
            plt.yticks(y_pos, tech_names)
            plt.xlabel('增长率 (%)')
            plt.title('技术增长率分析')
            plt.tight_layout()
            growth_chart_path = f'{output_dir}/growth_chart.png'
            plt.savefig(growth_chart_path)
            plt.close()
            vis_paths['growth_chart'] = growth_chart_path
            
            # 3. 生成雷达图
            plt.figure(figsize=(8, 8))
            # 选择前5个技术
            top_techs = candidates[:5]
            
            # 根据算法类型调整雷达图的维度标签
            if algorithm_type == 'growth_based':
                categories = ['技术潜力', '增长趋势', '增长速率', '市场前景', '影响范围']
            elif algorithm_type == 'novelty_based':
                categories = ['创新性', '新颖程度', '独特性', '技术前沿性', '研究热度']
            elif algorithm_type == 'cross_domain':
                categories = ['跨领域性', '应用广度', '领域融合', '知识迁移', '学科交叉']
            else:  # comprehensive
                categories = ['颠覆性', '新颖性', '增长潜力', '跨领域性', '影响力']
            
            N = len(categories)
            
            # 计算角度
            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            angles += angles[:1]  # 闭合雷达图
            
            # 初始化雷达图
            ax = plt.subplot(111, polar=True)
            
            # 设置角度标签位置
            ax.set_theta_offset(np.pi / 2)  # 从顶部开始
            ax.set_theta_direction(-1)  # 顺时针
            
            # 设置雷达图的角度刻度
            plt.xticks(angles[:-1], categories)
            
            # 设置y轴的范围
            ax.set_ylim(0, 10)
            
            # 绘制每个技术的雷达图
            for i, tech in enumerate(top_techs):
                # 根据算法类型调整各维度的权重，增强算法类型的影响
                if algorithm_type == 'growth_based':
                    # 增长率导向，突出增长潜力
                    disruptive_score = tech['disruptive_score'] * 0.7
                    novelty_score = tech.get('novelty_score', disruptive_score * 0.6) * 0.7
                    growth_rate = min(10, tech.get('growth_rate', 0) * 20)  # 增长率权重更高
                    cross_domain_score = tech.get('cross_domain_score', disruptive_score * 0.5) * 0.6
                    impact_score = min(10, tech.get('paper_count', 0) / 10 + disruptive_score * 0.3)
                elif algorithm_type == 'novelty_based':
                    # 新颖性导向，突出新颖性
                    disruptive_score = tech['disruptive_score'] * 0.7
                    novelty_score = tech.get('novelty_score', disruptive_score * 1.5) * 1.8  # 新颖性权重更高
                    growth_rate = min(10, tech.get('growth_rate', 0) * 7) * 0.6
                    cross_domain_score = tech.get('cross_domain_score', disruptive_score * 0.6) * 0.6
                    impact_score = min(10, tech.get('paper_count', 0) / 10 + disruptive_score * 0.3)
                elif algorithm_type == 'cross_domain':
                    # 跨领域导向，突出跨领域性
                    disruptive_score = tech['disruptive_score'] * 0.7
                    novelty_score = tech.get('novelty_score', disruptive_score * 0.6) * 0.6
                    growth_rate = min(10, tech.get('growth_rate', 0) * 7) * 0.6
                    cross_domain_score = tech.get('cross_domain_score', disruptive_score * 1.5) * 2.0  # 跨领域权重更高
                    impact_score = min(10, tech.get('paper_count', 0) / 10 + disruptive_score * 0.4)
                else:  # comprehensive
                    # 综合算法，平衡权重
                    disruptive_score = tech['disruptive_score']
                    novelty_score = tech.get('novelty_score', disruptive_score * 0.9)
                    growth_rate = min(10, tech.get('growth_rate', 0) * 10)
                    cross_domain_score = tech.get('cross_domain_score', disruptive_score * 0.8)
                    impact_score = min(10, tech.get('paper_count', 0) / 10 + disruptive_score * 0.5)
                
                # 准备数据
                values = [
                    disruptive_score,
                    novelty_score,
                    growth_rate,
                    cross_domain_score,
                    impact_score
                ]
                values = [max(0, min(10, v)) for v in values]  # 确保值在0-10范围内
                values += values[:1]  # 闭合雷达图
                
                # 根据算法类型选择不同的颜色方案
                if algorithm_type == 'growth_based':
                    line_color = plt.cm.Greens(0.7 + i * 0.05)
                    fill_color = plt.cm.Greens(0.6 + i * 0.05)
                    fill_alpha = 0.15
                elif algorithm_type == 'novelty_based':
                    line_color = plt.cm.Blues(0.7 + i * 0.05)
                    fill_color = plt.cm.Blues(0.6 + i * 0.05)
                    fill_alpha = 0.15
                elif algorithm_type == 'cross_domain':
                    line_color = plt.cm.Oranges(0.7 + i * 0.05)
                    fill_color = plt.cm.Oranges(0.6 + i * 0.05)
                    fill_alpha = 0.15
                else:  # comprehensive
                    line_color = plt.cm.tab10(i % 10)
                    fill_color = plt.cm.tab10(i % 10)
                    fill_alpha = 0.1
                
                # 绘制线条
                ax.plot(angles, values, linewidth=2, linestyle='solid', label=tech['name'], color=line_color)
                # 填充区域
                ax.fill(angles, values, alpha=fill_alpha, color=fill_color)
            
            # 添加图例
            if algorithm_type == 'cross_domain':
                plt.legend(loc='upper right', bbox_to_anchor=(0.15, 0.15), frameon=True, fontsize=9)
            else:
                plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), frameon=True, fontsize=9)
            
            # 根据算法类型设置不同的标题样式
            if algorithm_type == 'growth_based':
                plt.title('技术增长潜力多维度评估', fontsize=14, fontweight='bold', color='darkgreen', pad=15)
                # 添加轻微的绿色背景
                ax.set_facecolor('#f0fff0')
            elif algorithm_type == 'novelty_based':
                plt.title('技术新颖性多维度评估', fontsize=14, fontweight='bold', color='darkblue', pad=15)
                # 添加轻微的蓝色背景
                ax.set_facecolor('#f0f8ff')
            elif algorithm_type == 'cross_domain':
                plt.title('技术跨领域影响多维度评估', fontsize=14, fontweight='bold', color='darkorange', pad=15)
                # 添加轻微的橙色背景
                ax.set_facecolor('#fff5eb')
            else:  # comprehensive
                plt.title('技术综合维度评估', fontsize=14, fontweight='bold', pad=15)
                # 添加轻微的灰色背景
                ax.set_facecolor('#f9f9f9')
            
            radar_chart_path = f'{output_dir}/radar_chart.png'
            plt.savefig(radar_chart_path)
            plt.close()
            vis_paths['radar_chart'] = radar_chart_path
            
        except Exception as viz_error:
            print(f"生成可视化图表失败: {str(viz_error)}")
            traceback.print_exc()
            # 创建空的可视化路径字典
            vis_paths = {
                'score_chart': '',
                'growth_chart': '',
                'radar_chart': ''
            }
        
        # 生成简单的报告
        report_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{dataset_id}_report.html")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"<h1>颠覆性技术分析报告</h1><p>数据集ID: {dataset_id}</p><p>算法类型: {algorithm_type}</p><p>检测到 {len(candidates)} 个潜在颠覆性技术</p>")
            f.write("<ul>")
            for tech in candidates[:10]:
                if algorithm_type == 'growth_based':
                    f.write(f"<li>{tech['name']} - 增长率指数: {tech['growth_rate']*10:.1f}</li>")
                elif algorithm_type == 'novelty_based':
                    f.write(f"<li>{tech['name']} - 新颖性指数: {tech['novelty_score']}</li>")
                elif algorithm_type == 'cross_domain':
                    f.write(f"<li>{tech['name']} - 跨领域指数: {tech['cross_domain_score']}</li>")
                else:  # comprehensive
                    f.write(f"<li>{tech['name']} - 颠覆性得分: {tech['disruptive_score']}</li>")
            f.write("</ul>")
        
        # 转换candidates格式以匹配预期的输出
        formatted_candidates = []
        for tech in candidates:
            # 从数据中提取领域信息
            domains = []
            if 'Category' in df.columns:
                # 提取与该技术相关的文档的类别
                tech_docs = df[df['Title'].str.contains(tech['name'], case=False, na=False)]
                if not tech_docs.empty and 'Category' in tech_docs.columns:
                    domains = tech_docs['Category'].dropna().unique().tolist()[:3]  # 最多取3个领域
            
            # 如果没有找到领域信息，尝试从其他列中提取
            if not domains and 'Categories' in df.columns:
                tech_docs = df[df['Title'].str.contains(tech['name'], case=False, na=False)]
                if not tech_docs.empty:
                    domains = tech_docs['Categories'].dropna().unique().tolist()[:3]
            
            # 如果仍然没有找到领域信息，使用默认值
            if not domains:
                domains = ["未知领域"]
            
            formatted_candidates.append({
                'tech_id': tech['id'],
                'term': tech['name'],
                'score': tech['disruptive_score'] / 10.0,  # 归一化到0-1
                'growth_rate': tech.get('growth_rate', 0.0),
                'novelty_score': tech.get('novelty_score', 0.0) / 10.0,
                'cross_domain_score': tech.get('cross_domain_score', 0.0) / 10.0,
                'domains': domains,
                'domains_count': len(domains)
            })
        
        return formatted_candidates, vis_paths, report_path
        
    except Exception as e:
        print(f"颠覆性技术检测失败: {str(e)}")
        traceback.print_exc()
        return [], {}, ""

def allowed_file(filename):
    """检查文件类型是否允许上传"""
    ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls', 'json'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/ai_analysis', methods=['GET', 'POST'])
@route_exception_handler
def ai_analysis():
    """AI分析页面"""
    # 从会话中获取API密钥（如果有）
    api_key = session.get('api_key', '')
    
    # 如果没有会话中的API密钥，尝试使用环境变量或默认值
    if not api_key:
        api_key = os.environ.get('DEEPSEEK_API_KEY', '')
    
    return render_template('ai_analysis.html', api_key=api_key)

@app.route('/ai_analysis_submit', methods=['POST'])
@route_exception_handler
def ai_analysis_submit():
    """处理AI分析表单提交"""
    api_key = request.form.get('api_key', '')
    analysis_type = request.form.get('analysis_type', 'hot')
    time_period = request.form.get('time_period', '过去5年')
    
    # 存储API密钥到会话中，以便下次使用
    session['api_key'] = api_key
    
    # 根据分析类型获取技术领域
    if analysis_type == 'hot':
        # 获取热门技术领域数量
        hot_areas_count = int(request.form.get('hot_areas_count', 5))
        
        # 创建分析器实例
        analyzer = DeepSeekTechDiscovery(api_key)
        technology_areas = analyzer.get_hot_technology_areas(hot_areas_count)
    else:
        # 获取自定义技术领域
        custom_areas_json = request.form.get('custom_areas', '[]')
        try:
            technology_areas = json.loads(custom_areas_json)
        except json.JSONDecodeError:
            technology_areas = []
            
        if not technology_areas:
            flash('请至少添加一个技术领域', 'danger')
            return redirect(url_for('ai_analysis'))
    
    # 执行分析
    result = analyze_tech_trends(api_key, technology_areas, time_period)
    
    if result['success']:
        flash('分析完成！', 'success')
        return render_template('ai_analysis.html', 
                              api_key=api_key, 
                              results=result['patterns'],
                              csv_filepath=result['csv_filepath'])
    else:
        flash(f'分析失败: {result["error"]}', 'danger')
        return redirect(url_for('ai_analysis'))

@app.route('/ai_cross_domain', methods=['GET', 'POST'])
@route_exception_handler
def ai_cross_domain():
    """AI交叉领域分析页面"""
    # 从会话中获取API密钥（如果有）
    api_key = session.get('api_key', '')
    
    # 如果没有会话中的API密钥，尝试使用环境变量或默认值
    if not api_key:
        api_key = os.environ.get('DEEPSEEK_API_KEY', '')
    
    return render_template('ai_cross_domain.html', api_key=api_key)

@app.route('/ai_cross_domain_submit', methods=['POST'])
@route_exception_handler
def ai_cross_domain_submit():
    """处理AI交叉领域分析表单提交"""
    api_key = request.form.get('api_key', '')
    area1 = request.form.get('area1', '')
    area2 = request.form.get('area2', '')
    time_period = request.form.get('time_period', '过去5年')
    
    # 存储API密钥到会话中，以便下次使用
    session['api_key'] = api_key
    
    # 验证输入
    if not area1 or not area2:
        flash('请输入两个技术领域进行交叉分析', 'danger')
        return redirect(url_for('ai_cross_domain'))
    
    # 执行分析
    result = analyze_cross_domains(api_key, area1, area2, time_period)
    
    if result['success']:
        flash('交叉领域分析完成！', 'success')
        return render_template('ai_cross_domain.html', 
                              api_key=api_key, 
                              area1=area1,
                              area2=area2,
                              results=result['pairs'],
                              csv_filepath=result['csv_filepath'])
    else:
        flash(f'分析失败: {result["error"]}', 'danger')
        return redirect(url_for('ai_cross_domain'))

@app.route('/ai_paper_analysis', methods=['GET', 'POST'])
@route_exception_handler
def ai_paper_analysis():
    """AI论文分析页面"""
    # 从会话中获取API密钥（如果有）
    api_key = session.get('api_key', '')
    
    # 如果没有会话中的API密钥，尝试使用环境变量或默认值
    if not api_key:
        api_key = os.environ.get('DEEPSEEK_API_KEY', '')
    
    return render_template('ai_paper_analysis.html', api_key=api_key)

@app.route('/ai_paper_analysis_submit', methods=['POST'])
@route_exception_handler
def ai_paper_analysis_submit():
    """处理AI论文分析表单提交"""
    api_key = request.form.get('api_key', '')
    title = request.form.get('paper_title', '')
    abstract = request.form.get('paper_abstract', '')
    
    # 存储API密钥到会话中，以便下次使用
    session['api_key'] = api_key
    
    # 验证输入
    if not title or not abstract:
        flash('请输入论文标题和摘要', 'danger')
        return redirect(url_for('ai_paper_analysis'))
    
    # 执行分析
    result = analyze_paper(api_key, title, abstract)
    
    if result['success']:
        # 检查是否有错误信息
        if 'analysis' in result and 'error' in result['analysis']:
            # 显示警告但仍然展示结果
            flash(f'分析过程中出现问题: {result["analysis"]["error"]}，但仍然返回了部分结果', 'warning')
        else:
            flash('论文分析完成！', 'success')
        
        return render_template('ai_paper_analysis.html', 
                              api_key=api_key,
                              title=title,
                              abstract=abstract,
                              analysis=result['analysis'],
                              csv_filepath=result['csv_filepath'])
    else:
        flash(f'分析失败: {result["error"]}', 'danger')
        return redirect(url_for('ai_paper_analysis'))

@app.route('/ai_patent_analysis', methods=['GET', 'POST'])
@route_exception_handler
def ai_patent_analysis():
    """AI专利分析页面"""
    # 从会话中获取API密钥（如果有）
    api_key = session.get('api_key', '')
    
    # 如果没有会话中的API密钥，尝试使用环境变量或默认值
    if not api_key:
        api_key = os.environ.get('DEEPSEEK_API_KEY', '')
    
    return render_template('ai_patent_analysis.html', api_key=api_key)

@app.route('/ai_patent_analysis_submit', methods=['POST'])
@route_exception_handler
def ai_patent_analysis_submit():
    """处理AI专利分析表单提交"""
    api_key = request.form.get('api_key', '')
    patent_title = request.form.get('patent_title', '')
    patent_abstract = request.form.get('patent_abstract', '')
    
    # 存储API密钥到会话中，以便下次使用
    session['api_key'] = api_key
    
    # 验证输入
    if not patent_title or not patent_abstract:
        flash('请输入专利标题和摘要', 'danger')
        return redirect(url_for('ai_patent_analysis'))
    
    # 执行分析
    result = analyze_patent_info(api_key, patent_title, patent_abstract)
    
    if result['success']:
        # 检查是否有错误信息
        if 'analysis' in result and 'error' in result['analysis']:
            # 显示警告但仍然展示结果
            flash(f'分析过程中出现问题: {result["analysis"]["error"]}，但仍然返回了部分结果', 'warning')
        else:
            flash('专利分析完成！', 'success')
        
        return render_template('ai_patent_analysis.html', 
                              api_key=api_key,
                              patent_title=patent_title,
                              patent_abstract=patent_abstract,
                              analysis=result['analysis'],
                              csv_filepath=result['csv_filepath'])
    else:
        flash(f'分析失败: {result["error"]}', 'danger')
        return redirect(url_for('ai_patent_analysis'))

@app.route('/download_ai_analysis/<filename>')
def download_ai_analysis(filename):
    """下载AI分析报告"""
    filepath = os.path.join('static', 'outputs', 'ai_analysis', filename)
    
    if not os.path.exists(filepath):
        flash('文件不存在', 'danger')
        return redirect(url_for('ai_analysis'))
    
    return send_file(filepath, 
                    mimetype='text/csv',
                    as_attachment=True,
                    download_name=f'颠覆性技术分析报告_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')

if __name__ == '__main__':
    app.run(debug=True, port=5000, host='0.0.0.0') 