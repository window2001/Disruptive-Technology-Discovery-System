"""
数据分析核心模块
封装了原有Data_display_system.py的功能，使其可以被其他模块导入使用
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from typing import Optional, Tuple, List, Dict, Any, Union
from wordcloud import WordCloud
from pathlib import Path
from datetime import datetime
import os


class CSVProcessor:
    """CSV数据处理器"""
    
    @staticmethod
    def load_data(filepath: str) -> pd.DataFrame:
        """
        加载并预处理CSV数据
        
        参数:
            filepath (str): CSV文件路径
            
        返回:
            pd.DataFrame: 处理后的数据框
        """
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
            df['Author_List'] = df['Authors'].str.split(';')
            df['Author_Count'] = df['Author_List'].apply(lambda x: len(x) if isinstance(x, list) else 1)
            df['Title_Length'] = df['Title'].str.len()

            return df.dropna(subset=['Published']).reset_index(drop=True)
        except Exception as e:
            raise RuntimeError(f"数据加载失败: {str(e)}")


class AnalysisVisualizer:
    """分析可视化器"""
    
    def __init__(self, dataframe: pd.DataFrame):
        """
        初始化分析可视化器
        
        参数:
            dataframe (pd.DataFrame): 要分析的数据框
        """
        self.df = dataframe
        self._prepare_data()
        
        # 确保输出目录存在
        os.makedirs('static/outputs/reports', exist_ok=True)
        os.makedirs('static/outputs/figures', exist_ok=True)

    def _prepare_data(self) -> None:
        """数据预处理管道"""
        # 生成年度统计
        self.year_stats = self.df.groupby('Year').agg(
            Papers=('Title', 'count'),
            Avg_Authors=('Author_Count', 'mean')
        ).reset_index().sort_values('Year')

        # 生成作者统计
        author_counts = {}
        for authors in self.df['Author_List']:
            if isinstance(authors, list):
                for author in authors:
                    author = author.strip()
                    if author:
                        author_counts[author] = author_counts.get(author, 0) + 1
        
        self.top_authors = pd.Series(author_counts).sort_values(ascending=False).head(10)

    def _generate_forecast(self, model_type: str = 'linear', forecast_years: int = 3) -> pd.DataFrame:
        """
        生成预测数据
        
        参数:
            model_type (str): 预测模型类型，可选 'linear', 'exponential', 'moving_avg'
            forecast_years (int): 预测的年数
            
        返回:
            pd.DataFrame: 预测结果数据框
        """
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
        if len(X) < 2:  # 至少需要2个数据点
            # 如果数据不足，使用简单预测（保持最后一个值）
            return np.array([y[-1]] * forecast_years), y.std() if len(y) > 1 else 0
            
        model = LinearRegression()
        model.fit(X, y)
        future_X = np.array([[self.year_stats['Year'].max() + i]
                             for i in range(1, forecast_years + 1)])
        return model.predict(future_X), y.std() * 0.5  # 简化误差计算

    def _exponential_model(self, X: np.ndarray, y: np.ndarray, forecast_years: int) -> Tuple[np.ndarray, float]:
        """指数平滑模型"""
        if len(y) < 4:  # 指数平滑模型需要更多数据
            return self._linear_model(X, y, forecast_years)
            
        try:
            # 确保数据是正的（指数模型要求）
            if np.any(y <= 0):
                y = y + abs(min(y)) + 1  # 将所有值转为正
                
            model = ExponentialSmoothing(
                y, 
                trend='add', 
                seasonal='add' if len(y) >= 6 else None,
                seasonal_periods=min(3, len(y) // 2) if len(y) >= 6 else None
            ).fit()
            return model.forecast(forecast_years), y.std() * 0.5
        except Exception as e:
            print(f"指数平滑模型错误: {str(e)}")
            # 出错时回退到线性模型
            return self._linear_model(X, y, forecast_years)

    def _moving_avg_model(self, X: np.ndarray, y: np.ndarray, forecast_years: int) -> Tuple[np.ndarray, float]:
        """移动平均模型"""
        if len(y) < 2:
            return np.array([y[0]] * forecast_years), 0
            
        window = min(3, len(y))
        # 使用卷积计算移动平均
        weights = np.ones(window) / window
        if len(y) < window:
            moving_avg = y.mean()
        else:
            # 计算有效的移动平均值
            moving_avg = np.convolve(y, weights, 'valid')[-1]
        
        return np.full(forecast_years, moving_avg), y.std() * 0.5

    def generate_report(self, filename: str) -> str:
        """
        生成分析报告
        
        参数:
            filename (str): 输出文件名
            
        返回:
            str: 报告文件路径
        """
        report = [
            "学术论文分析报告".center(40, '='),
            f"分析范围: {self.df['Year'].min() if not pd.isna(self.df['Year'].min()) else 'N/A'}  - {self.df['Year'].max() if not pd.isna(self.df['Year'].max()) else 'N/A'}",
            "\n[基础统计]",
            f"总论文数: {len(self.df):,}",
            f"作者总数: {len(self.top_authors):,}",
            f"篇均作者数: {self.df['Author_Count'].mean():.1f}",
            "\n[年度趋势]",
            self.year_stats.to_string(index=False),
            "\n[高产作者]",
            self.top_authors.to_string()
        ]

        report_path = f"static/outputs/reports/{filename}"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(report))
        return report_path

    def visualize_all(self, prefix: str, forecast_type: Optional[str] = None) -> str:
        """
        生成全套可视化
        
        参数:
            prefix (str): 输出文件名前缀
            forecast_type (str, optional): 预测模型类型
            
        返回:
            str: 图表输出目录
        """
        self._plot_trend(prefix, forecast_type)
        self._plot_authors(prefix)
        self._plot_wordcloud(prefix)
        return "static/outputs/figures"

    def _plot_trend(self, prefix: str, forecast_type: Optional[str] = None) -> None:
        """
        绘制趋势图
        
        参数:
            prefix (str): 输出文件名前缀
            forecast_type (str, optional): 预测模型类型
        """
        plt.figure(figsize=(14, 7))
        ax = sns.lineplot(
            x='Year', y='Papers',
            data=self.year_stats,
            marker='o', markersize=10,
            linewidth=3, color='#2c7bb6',
            label='实际数据'
        )

        # 添加预测模块
        if forecast_type and len(self.year_stats) >= 2:
            try:
                forecast_df = self._generate_forecast(model_type=forecast_type)
                sns.lineplot(
                    x='Year', y='Predicted_Papers',
                    data=forecast_df, ax=ax,
                    linestyle='--', linewidth=2,
                    color='#d7191c',
                    label=f'{forecast_type}预测'
                )
                
                # 添加预测区间
                plt.fill_between(
                    forecast_df['Year'], 
                    forecast_df['Lower_Bound'],
                    forecast_df['Upper_Bound'],
                    color='#d7191c', alpha=0.2
                )
            except Exception as e:
                print(f"预测失败: {str(e)}")

        # 图表装饰
        ax.set_title("学术论文发展趋势分析", fontsize=16, pad=20)
        ax.set_xlabel("年份", fontsize=12)
        ax.set_ylabel("论文数量", fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(loc='upper left')

        self._save_plot(prefix, 'trend')

    def _plot_authors(self, prefix: str) -> None:
        """
        绘制作者分布图
        
        参数:
            prefix (str): 输出文件名前缀
        """
        plt.figure(figsize=(10, 8))
        if not self.top_authors.empty:
            sns.barplot(x=self.top_authors.values, y=self.top_authors.index, palette='viridis')
            plt.title("高产作者TOP10", fontsize=14)
            plt.xlabel("论文数量", fontsize=12)
            plt.ylabel("作者姓名", fontsize=12)
        else:
            plt.title("没有足够的作者数据", fontsize=14)
        
        self._save_plot(prefix, 'authors')

    def _plot_wordcloud(self, prefix: str) -> None:
        """
        生成词云图
        
        参数:
            prefix (str): 输出文件名前缀
        """
        if 'Summary' not in self.df.columns:
            # 如果没有摘要字段，使用标题
            text = ' '.join(self.df['Title'].dropna())
        else:
            text = ' '.join(self.df['Summary'].dropna())
            
        if len(text) < 10:
            # 文本太短，生成空白图
            plt.figure(figsize=(16, 9))
            plt.text(0.5, 0.5, '文本数据不足以生成词云', 
                    horizontalalignment='center', verticalalignment='center', fontsize=20)
            plt.axis('off')
        else:
            # 生成词云
            wc = WordCloud(
                width=1600, height=900, 
                background_color='white',
                max_words=200,
                max_font_size=150,
                random_state=42
            ).generate(text)
            
            plt.figure(figsize=(16, 9))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            
        self._save_plot(prefix, 'wordcloud')

    def _save_plot(self, prefix: str, plot_type: str) -> None:
        """
        保存图表
        
        参数:
            prefix (str): 输出文件名前缀
            plot_type (str): 图表类型
        """
        timestamp = datetime.now().strftime("%Y%m%d%H%M")
        path = f"static/outputs/figures/{prefix}_{plot_type}_{timestamp}.png"
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()


if __name__ == "__main__":
    # 测试代码
    import pandas as pd
    
    # 创建示例数据
    data = {
        'Title': ['文章1', '文章2', '文章3'],
        'Authors': ['作者A; 作者B', '作者C', '作者A; 作者D'],
        'Published': ['2020-01-01', '2020-02-01', '2021-01-01'],
        'Summary': ['摘要1 关键词 分析', '摘要2 技术 创新', '摘要3 方法 应用']
    }
    
    df = pd.DataFrame(data)
    df['Published'] = pd.to_datetime(df['Published'])
    
    # 处理数据
    processor = CSVProcessor()
    df_processed = processor.load_data(df)
    
    # 创建可视化
    visualizer = AnalysisVisualizer(df_processed)
    report_path = visualizer.generate_report('test_report.txt')
    figure_dir = visualizer.visualize_all('test_', 'linear')
    
    print(f"报告路径: {report_path}")
    print(f"图表目录: {figure_dir}") 