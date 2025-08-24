"""
NLTK数据下载脚本
用于下载系统所需的NLTK资源
"""
import nltk
import os
import sys
import ssl
import shutil
from datetime import datetime
import zipfile

# 配置SSL上下文（解决NLTK下载问题）
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

def download_nltk_resources():
    """下载NLTK所需的资源"""
    # 确保使用全局导入的os模块
    global os, sys, shutil
    
    # 检查标记文件是否存在
    nltk_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nltk_data')
    marker_file = os.path.join(nltk_data_dir, 'nltk_resources_downloaded.txt')
    
    if os.path.exists(marker_file):
        print("NLTK资源已经下载过，跳过下载步骤")
        return
        
    resources = ['punkt', 'stopwords', 'wordnet', 'omw-1.4']
    download_success = True
    
    for resource in resources:
        try:
            resource_path = 'tokenizers' if resource == 'punkt' else 'corpora'
            nltk.data.find(f'{resource_path}/{resource}')
            print(f"NLTK资源 '{resource}' 已存在")
        except (LookupError, zipfile.BadZipFile):
            print(f"正在下载NLTK资源 '{resource}'...")
            try:
                nltk.download(resource, download_dir=nltk_data_dir)
                print(f"NLTK资源 '{resource}' 下载完成")
            except Exception as e:
                print(f"NLTK资源 '{resource}' 下载失败: {str(e)}")
                download_success = False
    
    # 特殊处理punkt_tab资源
    try:
        # 检查punkt_tab是否存在
        try:
            nltk.data.find('tokenizers/punkt_tab')
            print("punkt_tab 资源已存在")
        except LookupError:
            # 如果punkt_tab不存在，但punkt存在，则创建软链接或复制
            try:
                punkt_dir = os.path.join(nltk_data_dir, 'tokenizers', 'punkt')
                punkt_tab_dir = os.path.join(nltk_data_dir, 'tokenizers', 'punkt_tab')
                
                if os.path.exists(punkt_dir) and not os.path.exists(punkt_tab_dir):
                    os.makedirs(os.path.dirname(punkt_tab_dir), exist_ok=True)
                    
                    # 在Windows上复制目录
                    if sys.platform.startswith('win'):
                        shutil.copytree(punkt_dir, punkt_tab_dir)
                    # 在Unix系统上创建符号链接
                    else:
                        os.symlink(punkt_dir, punkt_tab_dir)
                    
                    print("已创建punkt_tab资源（基于punkt）")
                else:
                    print("无法创建punkt_tab资源：punkt资源不存在或punkt_tab已存在")
            except Exception as e:
                print(f"创建punkt_tab资源失败: {str(e)}")
                download_success = False
    except Exception as e:
        print(f"处理punkt_tab资源时出错: {str(e)}")
        download_success = False
        
    # 如果所有资源下载成功，创建标记文件
    if download_success:
        try:
            os.makedirs(os.path.dirname(marker_file), exist_ok=True)
            with open(marker_file, 'w') as f:
                f.write(f"NLTK resources downloaded successfully at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("已创建NLTK资源下载标记文件")
        except Exception as e:
            print(f"创建标记文件失败: {str(e)}")

if __name__ == "__main__":
    print("开始下载NLTK资源...")
    download_nltk_resources()
    print("NLTK资源下载完成") 