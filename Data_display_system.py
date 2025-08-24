# 对应 数据展示02.py
# 好用数据基础展示2.0版本
"""
学术分析系统 v4.1 
主要修正点：
1. 合并重复的 AnalysisVisualizer 类 
2. 完善类型提示和参数校验 
3. 增强异常处理机制 
4. 优化可视化预测逻辑 
5. 修复文件路径生成问题 
"""
import matplotlib.pyplot  as plt
import pandas as pd
from scipy.signal  import savgol_filter
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext
import pandas as pd
import matplotlib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from statsmodels.sandbox.regression.sympy_diff import df
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from typing import Optional, Tuple, List
from wordcloud import WordCloud
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageTk
import os

# 配置中文字体（确保系统存在该字体）
matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 初始化目录结构 
Path("outputs/reports").mkdir(parents=True, exist_ok=True)
Path("outputs/figures").mkdir(parents=True, exist_ok=True)


class CSVProcessor:
    @staticmethod
    def load_data(filepath: str) -> pd.DataFrame:
        """增强型数据加载器"""
        try:
            df = pd.read_csv(
                filepath,
                dtype={'DOI': 'string', 'Summary': 'string'},
                parse_dates=['Published'],
                date_parser=lambda x: pd.to_datetime(x, errors='coerce', utc=True),
                engine='python'
            )

            # 数据完整性校验 
            required_cols = {'Title', 'Authors', 'Published'}
            missing = required_cols - set(df.columns)
            if missing:
                raise ValueError(f"缺失关键字段: {missing}")

            # 数据增强 
            df['Year'] = df['Published'].dt.year
            df['Author_List'] = df['Authors'].str.split(';   ')
            df['Author_Count'] = df['Author_List'].apply(len)
            df['Title_Length'] = df['Title'].str.len()

            return df.dropna(subset=['Published']).reset_index(drop=True)
        except Exception as e:
            raise RuntimeError(f"数据加载失败: {str(e)}")


class AnalysisVisualizer:
    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe
        self._prepare_data()

    def _prepare_data(self) -> None:
        """数据预处理管道"""
        # 生成年度统计 
        self.year_stats = self.df.groupby('Year').agg(
            Papers=('Title', 'count'),
            Avg_Authors=('Author_Count', 'mean')
        ).reset_index().sort_values('Year')

        # 生成作者统计 
        self.top_authors = self.df['Author_List'].explode().value_counts().head(10)

    def _generate_forecast(self, model_type: str = 'linear', forecast_years: int = 3) -> pd.DataFrame:
        """生成预测数据（私有方法）"""
        X = self.year_stats['Year'].values.reshape(-1, 1)
        y = self.year_stats['Papers'].values

        model_map = {
            'linear': self._linear_model,
            'exponential': self._exponential_model,
            'moving_avg': self._moving_avg_model
        }

        if model_type not in model_map:
            raise ValueError(f"不支持的模型类型: {model_type}")

        pred, error_margin = model_map[model_type](X, y, forecast_years)

        return pd.DataFrame({
            'Year': range(self.year_stats['Year'].max() + 1,
                          self.year_stats['Year'].max() + forecast_years + 1),
            'Predicted_Papers': pred,
            'Lower_Bound': pred - error_margin,
            'Upper_Bound': pred + error_margin
        })

    def _linear_model(self, X: np.ndarray, y: np.ndarray, forecast_years: int) -> Tuple[np.ndarray, float]:
        """线性回归模型"""
        model = LinearRegression()
        model.fit(X, y)
        future_X = np.array([[self.year_stats['Year'].max() + i]
                             for i in range(1, forecast_years + 1)])
        return model.predict(future_X), y.std() * 0.5  # 简化误差计算

    def _exponential_model(self, X: np.ndarray, y: np.ndarray, forecast_years: int) -> Tuple[np.ndarray, float]:
        """指数平滑模型"""
        model = ExponentialSmoothing(y, trend='add', seasonal='add', seasonal_periods=3).fit()
        return model.forecast(forecast_years), y.std() * 0.5

    def _moving_avg_model(self, X: np.ndarray, y: np.ndarray, forecast_years: int) -> Tuple[np.ndarray, float]:
        """移动平均模型"""
        window = min(3, len(y))
        moving_avg = np.convolve(y, np.ones(window) / window, 'valid')
        return np.full(forecast_years, moving_avg[-1]), y.std() * 0.5

    def generate_report(self, filename: str) -> str:
        """生成分析报告"""
        report = [
            "学术论文分析报告".center(40, '='),
            f"分析范围: {self.df['Year'].min()}  - {self.df['Year'].max()}",
            "\n[基础统计]",
            f"总论文数: {len(self.df):,}",
            f"作者总数: {self.df['Author_List'].explode().nunique():,}",
            f"篇均作者数: {self.df['Author_Count'].mean():.1f}",
            "\n[年度趋势]",
            self.year_stats.to_string(index=False),
            "\n[高产作者]",
            self.top_authors.to_string()
        ]

        report_path = f"outputs/reports/{filename}"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(report))
        return report_path

    def visualize_all(self, prefix: str, forecast_type: Optional[str] = None) -> str:
        """生成全套可视化"""
        self._plot_trend(prefix, forecast_type)
        self._plot_authors(prefix)
        self._plot_wordcloud(prefix)
        return "outputs/figures"

    def _plot_trend(self, prefix: str, forecast_type: Optional[str] = None) -> None:
        """绘制趋势图（含可选预测）"""
        plt.figure(figsize=(14, 7))
        ax = sns.lineplot(
            x='Year', y='Papers',
            data=self.year_stats,
            marker='o', markersize=10,
            linewidth=3, color='#2c7bb6',
            label='实际数据'
        )

        # 添加预测模块 
        if forecast_type:
            try:
                forecast_df = self._generate_forecast(model_type=forecast_type)
                sns.lineplot(
                    x='Year', y='Predicted_Papers',
                    data=forecast_df, ax=ax,
                    linestyle='--', linewidth=2,
                    color='#d7191c',
                    label=f'{forecast_type}预测'
                )
            except Exception as e:
                print(f"预测失败: {str(e)}")

        # 图表装饰 
        ax.set_title(" 学术论文发展趋势分析", fontsize=16, pad=20)
        ax.set_xlabel(" 年份", fontsize=12)
        ax.set_ylabel(" 论文数量", fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(loc='upper left')

        self._save_plot(prefix, 'trend')

    def _plot_authors(self, prefix: str) -> None:
        """绘制作者分布图"""
        plt.figure(figsize=(10, 8))
        sns.barplot(x=self.top_authors.values, y=self.top_authors.index, palette='viridis')
        plt.title(" 高产作者TOP10", fontsize=14)
        plt.xlabel(" 论文数量", fontsize=12)
        plt.ylabel(" 作者姓名", fontsize=12)
        self._save_plot(prefix, 'authors')

    def _plot_wordcloud(self, prefix: str) -> None:
        """生成词云图"""
        text = ' '.join(self.df['Summary'].dropna())
        if len(text) < 10:
            return

        wc = WordCloud(width=1600, height=900, background_color='white').generate(text)
        plt.figure(figsize=(16, 9))
        plt.imshow(wc)
        plt.axis('off')
        self._save_plot(prefix, 'wordcloud')

    def _save_plot(self, prefix: str, plot_type: str) -> None:
        """统一保存图表"""
        timestamp = datetime.now().strftime("%Y%m%d%H%M")
        path = f"outputs/figures/{prefix}_{plot_type}_{timestamp}.png"
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()


class ReportViewer(tk.Toplevel):
    """报告浏览器（优化版）"""

    def __init__(self, master, report_path: str, figure_dir: str):
        super().__init__(master)
        self.title(" 分析报告浏览器")
        self.geometry("1200x800")
        self.report_content = self._load_report(report_path)
        self.figure_files = self._find_figures(figure_dir, os.path.basename(report_path).split('_')[0])
        self.current_page = 0
        self._create_widgets()
        self._update_content()

    def _load_report(self, path: str) -> str:
        """加载报告内容"""
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()

    def _find_figures(self, dir_path: str, prefix: str) -> List[str]:
        """查找相关图表文件"""
        return sorted([
            f for f in os.listdir(dir_path)
            if f.startswith(prefix) and f.endswith('.png')
        ])

    def _create_widgets(self) -> None:
        """构建界面组件"""
        main_frame = ttk.Frame(self)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # 导航控制栏 
        nav_frame = ttk.Frame(main_frame)
        self.prev_btn = ttk.Button(nav_frame, text="← 上一页", command=self.prev_page)
        self.next_btn = ttk.Button(nav_frame, text="下一页 →", command=self.next_page)
        self.page_label = ttk.Label(nav_frame, text="")
        self.prev_btn.pack(side='left')
        self.next_btn.pack(side='left', padx=5)
        self.page_label.pack(side='left')
        nav_frame.pack(fill='x', pady=5)

        # 内容展示区 
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill='both', expand=True)

        # 报告文本区 
        text_frame = ttk.Frame(content_frame, width=400)
        self.text_area = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD)
        self.text_area.pack(fill='both', expand=True)
        text_frame.pack(side='left', fill='both')

        # 图表展示区 
        img_frame = ttk.Frame(content_frame)
        self.img_label = ttk.Label(img_frame)
        self.img_label.pack(fill='both', expand=True)
        img_frame.pack(side='left', fill='both', expand=True)

        # 绑定键盘事件 
        self.bind("<Left>", lambda e: self.prev_page())
        self.bind("<Right>", lambda e: self.next_page())

    def _update_content(self) -> None:
        """更新显示内容"""
        # 更新文本报告 
        self.text_area.delete(1.0, tk.END)
        self.text_area.insert(tk.END, self.report_content)

        # 更新图表显示 
        if self.figure_files:
            img_path = os.path.join("outputs/figures", self.figure_files[self.current_page])
            img = Image.open(img_path)
            img.thumbnail((800, 600))
            self.tk_img = ImageTk.PhotoImage(img)
            self.img_label.config(image=self.tk_img)

            # 更新状态栏
        total = len(self.figure_files)
        status = f"图表 {self.current_page + 1}/{total}" if total > 0 else "无可用图表"
        self.page_label.config(text=status)
        self.prev_btn['state'] = 'disabled' if self.current_page == 0 else 'normal'
        self.next_btn['state'] = 'disabled' if self.current_page >= total - 1 else 'normal'

    def next_page(self) -> None:
        """下一页"""
        if self.current_page < len(self.figure_files) - 1:
            self.current_page += 1
            self._update_content()

    def prev_page(self) -> None:
        """上一页"""
        if self.current_page > 0:
            self.current_page -= 1
            self._update_content()


class AcademicAnalyzerApp(tk.Tk):
    """主应用程序"""

    def __init__(self):
        super().__init__()
        self.title(" 学术分析系统 v4.1")
        self.geometry("800x600")
        self.df = None
        self._create_widgets()

    def _create_widgets(self) -> None:
        """构建界面组件"""
        main_frame = ttk.Frame(self)
        main_frame.pack(fill='both', expand=True, padx=20, pady=20)

        # 文件操作区 
        file_frame = ttk.LabelFrame(main_frame, text="数据操作")
        ttk.Button(file_frame, text="选择CSV文件", command=self.load_file).pack(side='left')
        self.file_label = ttk.Label(file_frame, text="未选择文件")
        self.file_label.pack(side='left', padx=10)
        file_frame.pack(fill='x')

        # 分析控制区 
        ctrl_frame = ttk.Frame(main_frame)
        ttk.Label(ctrl_frame, text="输出前缀:").pack(side='left')
        self.prefix_entry = ttk.Entry(ctrl_frame, width=20)
        self.prefix_entry.insert(0, "analysis_")
        self.prefix_entry.pack(side='left')
        ttk.Button(ctrl_frame, text="开始分析", command=self.run_analysis).pack(side='left', padx=5)
        ctrl_frame.pack(pady=10)

        # 状态栏 
        self.status = ttk.Label(main_frame, relief='sunken')
        self.status.pack(fill='x', pady=5)

    def load_file(self) -> None:
        """加载数据文件"""
        path = filedialog.askopenfilename(
            title="选择CSV文件",
            filetypes=[("CSV文件", "*.csv")],
            initialdir="."
        )
        if path:
            try:
                self.df = CSVProcessor.load_data(path)
                self.file_label.config(text=f" 已加载: {Path(path).name}")
                self.status.config(text=f" 成功加载 {len(self.df):,}  条记录")
            except Exception as e:
                messagebox.showerror(" 错误", str(e))

    def run_analysis(self) -> None:
        """执行分析流程"""
        if self.df is None:
            messagebox.showwarning(" 警告", "请先选择数据文件")
            return

        prefix = self.prefix_entry.get().strip() or "analysis_"
        visualizer = AnalysisVisualizer(self.df)

        try:
            self.status.config(text=" 正在生成报告...")
            report_path = visualizer.generate_report(f"{prefix}report.txt")

            self.status.config(text=" 正在生成可视化图表...")
            figure_dir = visualizer.visualize_all(prefix, forecast_type='linear')

            self.after(1000, lambda: ReportViewer(self, report_path, figure_dir))
            self.status.config(text=" 分析完成")
        except Exception as e:
            messagebox.showerror(" 分析错误", str(e))
            self.status.config(text=" 分析失败")


# [!+] 新增配置区 ========================
PLOT_CONFIG = {
    'actual_color': '#2c7bb6',  # 主色系配置
    'pred_color': '#d7191c',  # 对比色系
    'smooth_method': 'savgol',  # 可选：rolling/ewm/savgol
    'smooth_params': {'window_length': 11, 'polyorder': 3}
}
# ======================================

# 数据生成与预处理（保持原逻辑）
dates = pd.date_range('2025-01-01', periods=100, freq='D')
actual = np.sin(np.linspace(0, 4 * np.pi, 100)) + np.random.normal(0, 0.2, 100)
pred = 0.8 * actual + np.random.normal(0, 0.15, 100)


# [!+] 新增平滑处理工厂函数 ================
def smooth_series(data, method, params):
    if method == 'savgol':
        return savgol_filter(data, params['window_length'], params['polyorder'])
    elif method == 'rolling':
        return pd.Series(data).rolling(params['window']).mean()
    elif method == 'ewm':
        return pd.Series(data).ewm(alpha=params['alpha']).mean()
    return data


actual_smooth = smooth_series(actual, PLOT_CONFIG['smooth_method'], PLOT_CONFIG['smooth_params'])
pred_smooth = smooth_series(pred, PLOT_CONFIG['smooth_method'], PLOT_CONFIG['smooth_params'])


# ======================================

# [!+] 新增双轴绘图系统 ===================
def create_dual_axis_plot():
    fig, host = plt.subplots(figsize=(12, 6))
    par = host.twinx()

    # 主坐标轴设置
    host.set_xlabel("Date  Sequence", fontsize=12)
    host.set_ylabel("Actual  Values", color=PLOT_CONFIG['actual_color'])
    host.tick_params(axis='y', colors=PLOT_CONFIG['actual_color'])

    # 副坐标轴设置
    par.set_ylabel("Predicted  Values", color=PLOT_CONFIG['pred_color'])
    par.tick_params(axis='y', colors=PLOT_CONFIG['pred_color'])

    return fig, host, par


fig, host, par = create_dual_axis_plot()
# ======================================

# [!+] 新增分层绘图逻辑 ===================
plot_layers = [
    # 原始数据层 (半透明)
    (host, dates, actual, {'color': PLOT_CONFIG['actual_color'], 'alpha': 0.3, 'linewidth': 1.2}),
    (par, dates, pred, {'color': PLOT_CONFIG['pred_color'], 'alpha': 0.3, 'linewidth': 1.2}),

    # 平滑数据层 (强调线型)
    (host, dates, actual_smooth, {'color': PLOT_CONFIG['actual_color'], 'linestyle': '--', 'linewidth': 2.5}),
    (par, dates, pred_smooth, {'color': PLOT_CONFIG['pred_color'], 'linestyle': '-.', 'linewidth': 2.5}),
]

for ax, x, y, style in plot_layers:
    ax.plot(x, y, **style, label='_nolegend_')  # 禁用自动图例

# 智能图例生成
legend_elements = [
    plt.Line2D([0], [0], color=PLOT_CONFIG['actual_color'], lw=2, label='Actual'),
    plt.Line2D([0], [0], color=PLOT_CONFIG['pred_color'], lw=2, label='Predicted'),
    plt.Line2D([0], [0], color='gray', linestyle='--', lw=2, label='Smoothed'),
]
host.legend(handles=legend_elements, loc='upper right')
# ======================================

plt.tight_layout()
plt.show()
if __name__ == "__main__":
    app = AcademicAnalyzerApp()
    app.mainloop() 