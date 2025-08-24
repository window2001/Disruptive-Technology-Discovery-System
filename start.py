"""
颠覆性技术发现系统启动脚本
自动下载NLTK数据并启动Flask应用
"""
import os
import sys
import subprocess

def check_dependencies():
    """检查依赖是否已安装"""
    try:
        import flask
        import pandas
        import numpy
        import matplotlib
        import seaborn
        import sklearn
        import nltk
        import tqdm
        
        # 尝试导入可选依赖
        try:
            import torch
            import transformers
            enhanced_features = True
        except ImportError:
            print("警告: 未检测到torch或transformers库，将禁用增强功能")
            enhanced_features = False
            
        return True, enhanced_features
    except ImportError as e:
        print(f"错误: 缺少必要的依赖: {str(e)}")
        return False, False

def install_dependencies():
    """安装依赖"""
    print("正在安装依赖...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("依赖安装完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"依赖安装失败: {str(e)}")
        return False

def download_nltk_data():
    """下载NLTK数据"""
    print("正在下载NLTK数据...")
    try:
        # 直接导入函数而不是模块
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from download_nltk_data import download_nltk_resources
        download_nltk_resources()
        return True
    except Exception as e:
        print(f"NLTK数据下载失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def start_app():
    """启动Flask应用"""
    print("正在启动颠覆性技术发现系统...")
    try:
        from app import app
        app.run(debug=True)
        return True
    except Exception as e:
        print(f"应用启动失败: {str(e)}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("颠覆性技术发现系统启动程序".center(58))
    print("=" * 60)
    
    # 检查依赖
    deps_ok, enhanced = check_dependencies()
    
    if not deps_ok:
        print("尝试安装依赖...")
        deps_ok = install_dependencies()
        
    if deps_ok:
        # 下载NLTK数据
        nltk_ok = download_nltk_data()
        
        if nltk_ok:
            # 启动应用
            start_app()
        else:
            print("NLTK数据准备失败，无法启动应用")
    else:
        print("依赖检查失败，无法启动应用")
        print("请手动安装依赖: pip install -r requirements.txt") 