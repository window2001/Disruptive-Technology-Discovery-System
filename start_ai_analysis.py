"""
颠覆性技术发现系统 - AI分析启动脚本
该脚本设置DeepSeek API密钥并启动Web应用
"""
import os
import sys
import subprocess
import pathlib

# 获取当前脚本所在目录
current_dir = pathlib.Path(__file__).parent.absolute()

# 设置API密钥
os.environ['DEEPSEEK_API_KEY'] = 'sk-4215bbad25544286b953fe0bd8113a38'

# 打印欢迎信息
print("=" * 60)
print("  颠覆性技术发现系统 - DeepSeek AI 分析模块")
print("=" * 60)
print("\n已设置DeepSeek API密钥")
print("启动Web应用...\n")

# 启动Flask应用
try:
    # 确保工作目录正确
    os.chdir(current_dir)
    app_path = os.path.join(current_dir, "app.py")
    subprocess.run([sys.executable, app_path])
except KeyboardInterrupt:
    print("\n应用已停止")
except Exception as e:
    print(f"\n启动应用时出错: {str(e)}")
    sys.exit(1) 