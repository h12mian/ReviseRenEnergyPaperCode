"""
超参数优化结果分析报告生成器
分析优化前后的性能差异并生成详细报告
"""

import pandas as pd
import numpy as np
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class OptimizationReportGenerator:
    def __init__(self, output_dir='review_out_v4'):
        self.output_dir = output_dir
        self.report_dir = f'{output_dir}/optimization_report'
        os.makedirs(self.report_dir, exist_ok=True)
    
    def load_optimization_results(self):
        """加载优化结果"""
        try:
            with open(f'{self.output_dir}/optimization/optimized_model_params.json', 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
    
    def load_performance_data(self):
        """加载性能数据"""
        try:
            return pd.read_csv(f'{self.output_dir}/model_comparison/all_four_models_performance_summary.csv')
        except FileNotFoundError:
            return pd.DataFrame()
    
    def compare_with_baseline(self, performance_df):
        """对比优化前后性能"""
        if performance_df.empty:
            return None
        
        # 计算改进百分比
        comparison_results = []
        
        for coating in ['A', 'B', 'C']:
            for variant in ['Full', 'Reduced']:
                for model in ['LGBM', 'RF', 'XGBoost', 'SVR']:
                    test_data = performance_df[
                        (performance_df['CoatingType'] == coating) &
                        (performance_df['ModelVariant'] == variant) &
                        (performance_df['Model'] == model) &
                        (performance_df['Set'] == 'Test')
                    ]
                    
                    if not test_data.empty:
                        row = test_data.iloc[0]
                        comparison_results.append({
                            'CoatingType': coating,
                            'ModelVariant': variant,
                            'Model': model,
                            'RMSE': row['RMSE_Power'],
                            'R2': row['R2_Power'],
                            'MAE': row['MAE_Power'],
                            'Training_Time': row['Training_Time']
                        })
        
        return pd.DataFrame(comparison_results)
    
    def generate_performance_comparison_plot(self, comparison_df):
        """生成性能对比图表"""
        if comparison_df is None or comparison_df.empty:
            return
        
        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('超参数优化后模型性能分析', fontsize=16)
        
        # RMSE对比
        pivot_rmse = comparison_df.pivot_table(
            values='RMSE', 
            index=['CoatingType', 'ModelVariant'], 
            columns='Model'
        )
        
        sns.heatmap(pivot_rmse, annot=True, fmt='.3f', cmap='RdYlBu_r', 
                   ax=axes[0,0], cbar_kws={'label': 'RMSE'})
        axes[0,0].set_title('RMSE 性能热力图')
        
        # R²对比
        pivot_r2 = comparison_df.pivot_table(
            values='R2', 
            index=['CoatingType', 'ModelVariant'], 
            columns='Model'
        )
        
        sns.heatmap(pivot_r2, annot=True, fmt='.3f', cmap='RdYlBu', 
                   ax=axes[0,1], cbar_kws={'label': 'R²'})
        axes[0,1].set_title('R² 性能热力图')
        
        # 按模型的平均性能
        model_avg = comparison_df.groupby('Model')[['RMSE', 'R2', 'MAE']].mean()
        
        model_avg['RMSE'].plot(kind='bar', ax=axes[1,0], color='lightcoral')
        axes[1,0].set_title('各模型平均 RMSE')
        axes[1,0].set_ylabel('RMSE')
        axes[1,0].tick_params(axis='x', rotation=45)
        
        model_avg['R2'].plot(kind='bar', ax=axes[1,1], color='lightblue')
        axes[1,1].set_title('各模型平均 R²')
        axes[1,1].set_ylabel('R²')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{self.report_dir}/performance_comparison.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_optimization_summary(self, optimized_params, comparison_df):
        """生成优化总结"""
        summary = {
            'optimization_timestamp': datetime.now().isoformat(),
            'total_optimized_configs': len(optimized_params),
            'optimized_models': list(set([key.split('_')[0] for key in optimized_params.keys()])),
            'optimized_coatings': list(set([key.split('_')[1] for key in optimized_params.keys()])),
            'optimized_feature_sets': list(set([key.split('_')[2] for key in optimized_params.keys()])),
        }
        
        if comparison_df is not None and not comparison_df.empty:
            # 最佳性能模型
            best_rmse = comparison_df.loc[comparison_df['RMSE'].idxmin()]
            best_r2 = comparison_df.loc[comparison_df['R2'].idxmax()]
            
            summary.update({
                'best_rmse_model': {
                    'model': best_rmse['Model'],
                    'coating': best_rmse['CoatingType'],
                    'variant': best_rmse['ModelVariant'],
                    'rmse': float(best_rmse['RMSE']),
                    'r2': float(best_rmse['R2'])
                },
                'best_r2_model': {
                    'model': best_r2['Model'],
                    'coating': best_r2['CoatingType'],
                    'variant': best_r2['ModelVariant'],
                    'rmse': float(best_r2['RMSE']),
                    'r2': float(best_r2['R2'])
                },
                'average_performance': {
                    'rmse_mean': float(comparison_df['RMSE'].mean()),
                    'rmse_std': float(comparison_df['RMSE'].std()),
                    'r2_mean': float(comparison_df['R2'].mean()),
                    'r2_std': float(comparison_df['R2'].std()),
                }
            })
        
        return summary
    
    def save_optimized_params_readable(self, optimized_params):
        """保存可读的参数文件"""
        readable_params = {}
        
        for key, params in optimized_params.items():
            parts = key.split('_')
            model_name = parts[0]
            coating_type = parts[1]
            feature_set = parts[2]
            
            if model_name not in readable_params:
                readable_params[model_name] = {}
            if coating_type not in readable_params[model_name]:
                readable_params[model_name][coating_type] = {}
            
            readable_params[model_name][coating_type][feature_set] = params
        
        with open(f'{self.report_dir}/optimized_params_readable.json', 'w') as f:
            json.dump(readable_params, f, indent=2, ensure_ascii=False)
    
    def generate_html_report(self, summary, comparison_df):
        """生成HTML报告"""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>超参数优化报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                .metric {{ background-color: #e8f4f8; padding: 10px; margin: 5px; border-radius: 3px; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .best {{ background-color: #d4edda; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>智能超参数优化系统 - 性能报告</h1>
                <p>生成时间: {summary['optimization_timestamp']}</p>
            </div>
            
            <div class="section">
                <h2>优化总览</h2>
                <div class="metric">总优化配置数: {summary['total_optimized_configs']}</div>
                <div class="metric">优化模型: {', '.join(summary['optimized_models'])}</div>
                <div class="metric">优化涂层: {', '.join(summary['optimized_coatings'])}</div>
                <div class="metric">特征集: {', '.join(summary['optimized_feature_sets'])}</div>
            </div>
        """
        
        if comparison_df is not None and not comparison_df.empty:
            html_content += f"""
            <div class="section">
                <h2>最佳性能模型</h2>
                <div class="metric best">
                    <strong>最低 RMSE:</strong> {summary['best_rmse_model']['model']} 
                    (Type{summary['best_rmse_model']['coating']}, {summary['best_rmse_model']['variant']})
                    - RMSE: {summary['best_rmse_model']['rmse']:.4f}, R²: {summary['best_rmse_model']['r2']:.4f}
                </div>
                <div class="metric best">
                    <strong>最高 R²:</strong> {summary['best_r2_model']['model']} 
                    (Type{summary['best_r2_model']['coating']}, {summary['best_r2_model']['variant']})
                    - RMSE: {summary['best_r2_model']['rmse']:.4f}, R²: {summary['best_r2_model']['r2']:.4f}
                </div>
            </div>
            
            <div class="section">
                <h2>平均性能指标</h2>
                <div class="metric">平均 RMSE: {summary['average_performance']['rmse_mean']:.4f} ± {summary['average_performance']['rmse_std']:.4f}</div>
                <div class="metric">平均 R²: {summary['average_performance']['r2_mean']:.4f} ± {summary['average_performance']['r2_std']:.4f}</div>
            </div>
            
            <div class="section">
                <h2>详细性能表</h2>
                <table>
                    <tr>
                        <th>涂层</th><th>模型</th><th>变体</th><th>RMSE</th><th>R²</th><th>MAE</th><th>训练时间(s)</th>
                    </tr>
            """
            
            for _, row in comparison_df.iterrows():
                html_content += f"""
                    <tr>
                        <td>{row['CoatingType']}</td>
                        <td>{row['Model']}</td>
                        <td>{row['ModelVariant']}</td>
                        <td>{row['RMSE']:.4f}</td>
                        <td>{row['R2']:.4f}</td>
                        <td>{row['MAE']:.4f}</td>
                        <td>{row['Training_Time']:.2f}</td>
                    </tr>
                """
            
            html_content += """
                </table>
            </div>
            """
        
        html_content += """
        </body>
        </html>
        """
        
        with open(f'{self.report_dir}/optimization_report.html', 'w', encoding='utf-8') as f:
            f.write(html_content)
    
    def generate_report(self):
        """生成完整报告"""
        print("生成超参数优化报告...")
        
        # 加载数据
        optimized_params = self.load_optimization_results()
        performance_df = self.load_performance_data()
        
        if not optimized_params:
            print("未找到优化参数，跳过报告生成")
            return
        
        # 分析性能
        comparison_df = self.compare_with_baseline(performance_df)
        
        # 生成图表
        self.generate_performance_comparison_plot(comparison_df)
        
        # 生成总结
        summary = self.generate_optimization_summary(optimized_params, comparison_df)
        
        # 保存可读参数
        self.save_optimized_params_readable(optimized_params)
        
        # 生成HTML报告
        self.generate_html_report(summary, comparison_df)
        
        # 保存总结JSON
        with open(f'{self.report_dir}/optimization_summary.json', 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"[SUCCESS] 优化报告已生成：{self.report_dir}/")
        print(f"  - HTML报告: optimization_report.html")
        print(f"  - 性能对比图: performance_comparison.png") 
        print(f"  - 优化总结: optimization_summary.json")
        print(f"  - 可读参数: optimized_params_readable.json")

if __name__ == "__main__":
    generator = OptimizationReportGenerator()
    generator.generate_report()
