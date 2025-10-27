"""
独立PDP分析脚本 - 优化版本
从主分析脚本中分离出来，专门用于部分依赖图(PDP)分析
包含性能优化：数据采样、并行计算、进度监控
"""

import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import numpy as np
import os
import time
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.inspection import partial_dependence, PartialDependenceDisplay
from sklearn.model_selection import train_test_split
import warnings
from multiprocessing import Pool, cpu_count
from functools import partial
import pickle
from tqdm import tqdm
from datetime import datetime

warnings.filterwarnings('ignore')

# 设置字体以正确显示中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# PDP分析配置
PDP_CONFIG = {
    'sample_size': 100000,
    'grid_resolution_1d': 20,
    'grid_resolution_2d': 15,
    'use_parallel': True,
    'n_jobs': 6,
    'cache_models': True,
    'show_progress': True,
}

# 涂层特定的PDP分析特征配置
PDP_FEATURES_CONFIG = {
    'B': {
        'features_1d': ['effective_radiation_transmittance', 'contact_angle', 'precipitation_sum (mm)'],
        'features_2d': [('precipitation_sum (mm)', 'contact_angle')]
    },
    'C': {
        'features_1d': ['effective_radiation_transmittance', 'contact_angle', 'precipitation_sum (mm)'],
        'features_2d': [('precipitation_sum (mm)', 'contact_angle')]
    }
}

# 起始日期常量
TYPE_A_START_DATE = '2021/7/9'
TYPE_B_START_DATE = '2021/9/19'
TYPE_C_START_DATE = '2021/9/27'
MIN_CONTROL_POWER_THRESHOLD = 5.0

# 涂层时间范围配置
coating_time_ranges = {
    'A': {
        'train_start': '2021/7/9', 'train_end': '2022/7/8',
        'test_start': '2022/7/9', 'test_end': '2022/10/7'
    },
    'B': {
        'train_start': '2021/9/19', 'train_end': '2022/9/18',
        'test_start': '2022/9/19', 'test_end': '2022/12/18'
    },
    'C': {
        'train_start': '2021/9/27', 'train_end': '2022/9/26',
        'test_start': '2022/9/27', 'test_end': '2022/12/26'
    }
}

# LightGBM优化参数
optimized_lgbm_params = {
    'A': {
        'objective': 'rmse',
        'verbose': -1,
        'random_state': 42,
        'learning_rate': 0.0299816694120633,
        'max_depth': 12,
        'num_leaves': 18,
        'min_child_samples': 23,
        'subsample': 0.522613644455269,
        'colsample_bytree': 0.6626651653816322,
        'reg_alpha': 0.388677289689482,
        'reg_lambda': 0.2713490317738959,
        'n_estimators': 2504
    },
    'B': {
        'objective': 'rmse',
        'verbose': -1,
        'random_state': 42,
        'learning_rate': 0.03,
        'max_depth': 8,
        'num_leaves': 50,
        'min_child_samples': 30,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.3,
        'reg_lambda': 0.3,
        'n_estimators': 2000
    },
    'C': {
        'objective': 'rmse',
        'verbose': -1,
        'random_state': 42,
        'learning_rate': 0.03,
        'max_depth': 8,
        'num_leaves': 50,
        'min_child_samples': 30,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.3,
        'reg_lambda': 0.3,
        'n_estimators': 2000
    }
}

def create_output_directories():
    """创建输出目录"""
    os.makedirs('review_out_v1', exist_ok=True)
    os.makedirs('review_out_v1/plots', exist_ok=True)
    os.makedirs('review_out_v1/data', exist_ok=True)
    os.makedirs('review_out_v1/models', exist_ok=True)
    print("PDP分析输出目录创建完成")

def load_and_preprocess_data():
    """加载和预处理数据"""
    print("开始加载和预处理数据...")
    
    # 读取预生成的材料特性表格
    try:
        material_props_table = pd.read_csv('material_properties_table.csv')
        print('成功读取材料特性表格')
    except FileNotFoundError:
        print('找不到材料特性表格文件，请先运行 generate_material_properties_table.py')
        return None, None
    
    # 转换为字典以加速查找
    material_props_dict = {}
    for _, row in material_props_table.iterrows():
        day = int(row['Day'])
        material_props_dict[day] = {
            'A': {'contact_angle': row['TypeA_contact_angle'], 'transmittance': row['TypeA_transmittance']},
            'B': {'contact_angle': row['TypeB_contact_angle'], 'transmittance': row['TypeB_transmittance']},
            'C': {'contact_angle': row['TypeC_contact_angle'], 'transmittance': row['TypeC_transmittance']}
        }
    
    # 读取合并的每日数据
    try:
        combined_df = pd.read_csv('open-meteo-28.86N118.73E101m-daily.csv')
        print(f'成功读取气象和发电量数据，共 {len(combined_df)} 行')
    except FileNotFoundError:
        print('找不到数据文件')
        return None, None
    
    # 处理时间戳列
    combined_df['Timestamp'] = pd.to_datetime(combined_df['Date'], format='%Y/%m/%d')
    
    # 识别特征列
    weather_feature_names = combined_df.columns[1:15].tolist()
    
    # 数据重塑为长格式
    all_dfs_long = []
    for type_code in ['A', 'B', 'C']:
        current_power_col_name = f'Type{type_code}_power'
        current_control_col_name = f'Type{type_code}_control_power'
        
        if current_power_col_name not in combined_df.columns or current_control_col_name not in combined_df.columns:
            continue
            
        temp_df = combined_df[['Timestamp', current_power_col_name, current_control_col_name]].copy()
        temp_df.rename(columns={current_power_col_name: 'Power', 
                               current_control_col_name: 'Control_Power'}, inplace=True)
        temp_df['CoatingType'] = type_code
        all_dfs_long.append(temp_df)
    
    power_data_long = pd.concat(all_dfs_long, ignore_index=True)
    weather_df = combined_df[['Timestamp'] + weather_feature_names].copy()
    merged_df = power_data_long.merge(weather_df, on='Timestamp', how='inner')
    
    # 添加涂层特性
    print('添加动态涂层特性...')
    
    # 预计算起始日期
    type_starts = {
        'A': pd.to_datetime(TYPE_A_START_DATE),
        'B': pd.to_datetime(TYPE_B_START_DATE),
        'C': pd.to_datetime(TYPE_C_START_DATE)
    }
    
    def calculate_days(date_str, coating_type):
        date = pd.to_datetime(date_str)
        start_date = type_starts[coating_type]
        days = (date - start_date).days
        return max(0, days)
    
    def get_coating_properties(day, coating_type):
        day = min(max(0, day), 730)
        if day in material_props_dict:
            return material_props_dict[day][coating_type]
        closest_day = min(material_props_dict.keys(), key=lambda x: abs(x - day))
        return material_props_dict[closest_day][coating_type]
    
    merged_df['days_since_start'] = merged_df.apply(
        lambda row: calculate_days(row['Timestamp'], row['CoatingType']), axis=1)
    
    merged_df['contact_angle'] = 0.0
    merged_df['transmittance'] = 0.0
    
    for coating_type in ['A', 'B', 'C']:
        mask = merged_df['CoatingType'] == coating_type
        if not mask.any():
            continue
        
        subset = merged_df[mask]
        for day in subset['days_since_start'].unique():
            props = get_coating_properties(day, coating_type)
            day_mask = (merged_df['CoatingType'] == coating_type) & (merged_df['days_since_start'] == day)
            merged_df.loc[day_mask, 'contact_angle'] = props['contact_angle']
            merged_df.loc[day_mask, 'transmittance'] = props['transmittance']
    
    # 涂层类型编码
    merged_df['CoatingTypeEncoded'] = merged_df['CoatingType'].map({'A': 0, 'B': 1, 'C': 2})
    
    # 添加周期性时间特征
    merged_df['Timestamp'] = pd.to_datetime(merged_df['Timestamp'])
    merged_df['day'] = merged_df['Timestamp'].dt.day
    merged_df['month'] = merged_df['Timestamp'].dt.month
    merged_df['year'] = merged_df['Timestamp'].dt.year
    merged_df['days_in_month'] = merged_df['Timestamp'].dt.days_in_month
    
    merged_df['day_sin'] = np.sin(2 * np.pi * merged_df['day'] / merged_df['days_in_month'])
    merged_df['day_cos'] = np.cos(2 * np.pi * merged_df['day'] / merged_df['days_in_month'])
    merged_df['month_sin'] = np.sin(2 * np.pi * merged_df['month'] / 12)
    merged_df['month_cos'] = np.cos(2 * np.pi * merged_df['month'] / 12)
    merged_df['week_of_year'] = merged_df['Timestamp'].dt.isocalendar().week.astype(int)
    merged_df['week_sin'] = np.sin(2 * np.pi * merged_df['week_of_year'] / 52)
    merged_df['week_cos'] = np.cos(2 * np.pi * merged_df['week_of_year'] / 52)
    
    merged_df.drop(columns=['days_in_month', 'day', 'month', 'week_of_year'], inplace=True, errors='ignore')
    
    # 添加天气与材料交互特征
    merged_df['effective_radiation_transmittance'] = merged_df['shortwave_radiation_sum (MJ/m²)'] * merged_df['transmittance']
    merged_df['sunshine_eff_transmittance'] = merged_df['sunshine_duration (s)'] * merged_df['transmittance']
    merged_df['humidity_contact_interaction'] = merged_df['relative_humidity_2m_mean (%)'] * merged_df['contact_angle']
    merged_df['precipitation_contact_interaction'] = merged_df['precipitation_sum (mm)'] * merged_df['contact_angle']
    merged_df['rain_contact_interaction'] = merged_df['rain_sum (mm)'] * merged_df['contact_angle']
    merged_df['leaf_wetness_contact_interaction'] = merged_df['leaf_wetness_probability_mean (%)'] * merged_df['contact_angle']
    merged_df['cloud_transmittance_interaction'] = merged_df['cloud_cover_mean (%)'] * merged_df['transmittance']
    merged_df['temp_transmittance_interaction'] = merged_df['temperature_2m_mean (°C)'] * merged_df['transmittance']
    merged_df['temp_contact_angle_interaction'] = merged_df['temperature_2m_mean (°C)'] * merged_df['contact_angle']
    
    # 添加天气与老化交互特征
    merged_df['temp_aging'] = merged_df['temperature_2m_mean (°C)'] * merged_df['days_since_start']
    merged_df['radiation_aging'] = merged_df['shortwave_radiation_sum (MJ/m²)'] * merged_df['days_since_start']
    merged_df['precipitation_hours_aging'] = merged_df['precipitation_hours (h)'] * merged_df['days_since_start']
    merged_df['wind_speed_aging'] = merged_df['wind_speed_10m_mean (km/h)'] * merged_df['days_since_start']
    
    # 过滤数据
    merged_df = merged_df[merged_df['Power'] > 1].reset_index(drop=True)
    merged_df = merged_df[merged_df['Control_Power'] >= MIN_CONTROL_POWER_THRESHOLD].reset_index(drop=True)
    
    print("数据预处理完成")
    return merged_df, weather_feature_names

def add_lagged_features(type_df):
    """添加滞后特征"""
    print('添加滞后特征...')
    type_df.sort_values(by='Timestamp', inplace=True)
    
    # 添加多个滞后天数的特征
    for lag in [1, 2, 3]:
        type_df[f'previous_{lag}day_power'] = type_df['Power'].shift(lag)
        type_df[f'previous_{lag}day_radiation'] = type_df['shortwave_radiation_sum (MJ/m²)'].shift(lag)
        epsilon = 1e-6
        type_df[f'previous_{lag}day_power_radiation_ratio'] = (
            type_df[f'previous_{lag}day_power'] / (type_df[f'previous_{lag}day_radiation'] + epsilon))
    
    # 新增温度滞后特征
    type_df['previous_day_temperature'] = type_df['temperature_2m_mean (°C)'].shift(1)
    
    # 新增功率变化率特征
    epsilon = 1e-6
    type_df['power_change_rate'] = (type_df['Power'] - type_df['previous_1day_power']) / (type_df['previous_1day_power'] + epsilon)
    type_df['radiation_change_rate'] = (type_df['shortwave_radiation_sum (MJ/m²)'] - type_df['previous_1day_radiation']) / (type_df['previous_1day_radiation'] + epsilon)
    
    # 新增移动平均特征
    type_df['power_3day_ma'] = type_df['Power'].rolling(window=3).mean()
    type_df['radiation_3day_ma'] = type_df['shortwave_radiation_sum (MJ/m²)'].rolling(window=3).mean()
    
    # 新增高阶交互特征
    type_df['radiation_temp_interaction'] = type_df['shortwave_radiation_sum (MJ/m²)'] * type_df['temperature_2m_mean (°C)']
    type_df['radiation_squared'] = type_df['shortwave_radiation_sum (MJ/m²)'] ** 2
    
    # 填充NaN值
    lag_columns = [col for col in type_df.columns if 'previous' in col or 'ma' in col or 'change_rate' in col]
    type_df[lag_columns] = type_df[lag_columns].fillna(0)
    
    return type_df

def prepare_features(weather_feature_names):
    """准备特征列表"""
    base_features = weather_feature_names + ['year']
    material_features = [
        'CoatingTypeEncoded', 'days_since_start', 'contact_angle', 'transmittance',
        'effective_radiation_transmittance', 'sunshine_eff_transmittance', 
        'humidity_contact_interaction', 'precipitation_contact_interaction', 
        'rain_contact_interaction', 'leaf_wetness_contact_interaction',
        'cloud_transmittance_interaction', 'temp_transmittance_interaction', 
        'temp_contact_angle_interaction', 'temp_aging', 'radiation_aging', 
        'precipitation_hours_aging', 'wind_speed_aging'
    ]
    periodic_time_features = ['day_sin', 'day_cos', 'month_sin', 'month_cos', 'week_sin', 'week_cos']
    
    lagged_features = [
        'previous_1day_power', 'previous_2day_power', 'previous_3day_power',
        'previous_1day_radiation', 'previous_2day_radiation', 'previous_3day_radiation',
        'previous_1day_power_radiation_ratio', 'previous_2day_power_radiation_ratio', 'previous_3day_power_radiation_ratio',
        'previous_day_temperature', 'power_change_rate', 'radiation_change_rate',
        'power_3day_ma', 'radiation_3day_ma', 'radiation_temp_interaction', 'radiation_squared'
    ]
    
    full_feature_columns = sorted(list(set(base_features + material_features + periodic_time_features + lagged_features)))
    return full_feature_columns

def train_lightgbm_model(X_train, y_train, X_test, y_test, coating_type):
    """训练LightGBM模型"""
    print(f"训练LightGBM模型 - Type{coating_type}")
    
    params = optimized_lgbm_params[coating_type].copy()
    if 'objective' in params:
        del params['objective']
    if 'verbose' in params:
        del params['verbose']
    
    from lightgbm import LGBMRegressor
    model = LGBMRegressor(**params)
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        callbacks=[lgb.early_stopping(stopping_rounds=100)],
        categorical_feature=['weather_code (wmo code)', 'CoatingTypeEncoded']
    )
    
    return model

def stratified_sample(X_train, y_train, sample_size):
    """分层采样以保持数据分布"""
    if len(X_train) <= sample_size:
        return X_train, y_train
    
    # 基于目标变量进行分层采样
    _, X_sampled, _, y_sampled = train_test_split(
        X_train, y_train, 
        test_size=sample_size, 
        random_state=42,
        stratify=pd.qcut(y_train, q=5, duplicates='drop')  # 按五分位数分层
    )
    
    print(f"采样完成: {len(X_train)} -> {len(X_sampled)} 样本")
    return X_sampled, y_sampled

def compute_1d_pdp_single(args):
    """计算单个1D PDP的辅助函数（用于并行计算）"""
    model, X_sample, feature, grid_resolution = args
    try:
        feature_idx = X_sample.columns.get_loc(feature)
        pdp_result = partial_dependence(
            model, X_sample, [feature_idx], 
            kind="average", grid_resolution=grid_resolution
        )
        return feature, pdp_result
    except Exception as e:
        print(f"计算1D PDP失败 - 特征 {feature}: {str(e)}")
        return feature, None

def compute_2d_pdp_single(args):
    """计算单个2D PDP的辅助函数（用于并行计算）"""
    model, X_sample, feature_pair, grid_resolution = args
    try:
        feat1, feat2 = feature_pair
        idx1 = X_sample.columns.get_loc(feat1)
        idx2 = X_sample.columns.get_loc(feat2)
        pdp_result = partial_dependence(
            model, X_sample, [(idx1, idx2)], 
            kind="average", grid_resolution=grid_resolution
        )
        return feature_pair, pdp_result
    except Exception as e:
        print(f"计算2D PDP失败 - 特征对 {feature_pair}: {str(e)}")
        return feature_pair, None

def plot_and_export_pdp_optimized(model, X_train, features_1d, features_2d, coating_type, run_timestamp):
    """优化的PDP分析函数"""
    print(f"开始优化PDP分析 - Type{coating_type}")
    
    # 数据采样
    X_sample, _ = stratified_sample(X_train, X_train.iloc[:, 0], PDP_CONFIG['sample_size'])
    
    results = {}
    pdp_1d_results = {}  # 用于存储1D PDP结果，以便后续合并绘图
    
    # --- 1D PDP 分析 ---
    if features_1d:
        print(f"计算1D PDP，特征: {features_1d}")
        
        if PDP_CONFIG['use_parallel'] and len(features_1d) > 1:
            # 并行计算
            with Pool(PDP_CONFIG['n_jobs']) as pool:
                args_list = [(model, X_sample, feature, PDP_CONFIG['grid_resolution_1d']) 
                           for feature in features_1d]
                
                if PDP_CONFIG['show_progress']:
                    pdp_results_1d = list(tqdm(
                        pool.imap(compute_1d_pdp_single, args_list),
                        total=len(features_1d),
                        desc="1D PDP计算"
                    ))
                else:
                    pdp_results_1d = pool.map(compute_1d_pdp_single, args_list)
        else:
            # 串行计算
            pdp_results_1d = []
            for feature in tqdm(features_1d, desc="1D PDP计算") if PDP_CONFIG['show_progress'] else features_1d:
                result = compute_1d_pdp_single((model, X_sample, feature, PDP_CONFIG['grid_resolution_1d']))
                pdp_results_1d.append(result)
        
        # 处理1D结果
        for feature, pdp_result in pdp_results_1d:
            if pdp_result is not None:
                results[f'1d_{feature}'] = pdp_result
                pdp_1d_results[feature] = pdp_result  # 存储1D PDP结果
                
                # 导出数据
                pdp_df = pd.DataFrame({
                    'feature_values': pdp_result['grid_values'][0],
                    'partial_dependence': pdp_result['average'][0]
                })
                clean_feature_name = feature.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
                output_path = f'review_out_v1/data/Type{coating_type}_lgbm_full_pdp_1d_{clean_feature_name}.csv'
                try:
                    pdp_df.to_csv(output_path, index=False, float_format='%.6f')
                    print(f"1D PDP数据已导出: {output_path}")
                except PermissionError:
                    print(f"警告: 无法写入文件 {output_path}。可能该文件正被其他程序占用。")
        
        # 绘制1D图像
        valid_1d_results = [(f, r) for f, r in pdp_results_1d if r is not None]
        if valid_1d_results:
            n_cols = 2
            n_rows = (len(valid_1d_results) + n_cols - 1) // n_cols
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 6 * n_rows), squeeze=False)
            
            for i, (feature, pdp_result) in enumerate(valid_1d_results):
                row, col = i // n_cols, i % n_cols
                ax = axes[row, col]
                
                ax.plot(pdp_result['grid_values'][0], pdp_result['average'][0], 
                       color='#007ACC', linewidth=3)
                ax.fill_between(pdp_result['grid_values'][0], pdp_result['average'][0],
                                ax.get_ylim()[0], color='#007ACC', alpha=0.1)
                ax.set_xlabel(feature, fontsize=12)
                ax.set_ylabel('部分依赖值', fontsize=12)
                ax.set_title(f'{feature}', fontsize=14)
                ax.grid(True, alpha=0.3)
            
            # 隐藏多余的子图
            for i in range(len(valid_1d_results), n_rows * n_cols):
                row, col = i // n_cols, i % n_cols
                axes[row, col].set_visible(False)
            
            fig.suptitle(f'Type{coating_type} LGBM 1D Partial Dependence', fontsize=16, fontweight='bold')
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            plot_path_1d = f'review_out_v1/plots/Type{coating_type}_lgbm_full_pdp_1d_plots_{run_timestamp}.png'
            plt.savefig(plot_path_1d, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"1D PDP图表已保存: {plot_path_1d}")
    
    # --- 2D PDP 分析 ---
    if features_2d:
        print(f"计算2D PDP，特征对: {features_2d}")
        
        if PDP_CONFIG['use_parallel'] and len(features_2d) > 1:
            # 并行计算
            with Pool(PDP_CONFIG['n_jobs']) as pool:
                args_list = [(model, X_sample, feature_pair, PDP_CONFIG['grid_resolution_2d']) 
                           for feature_pair in features_2d]
                
                if PDP_CONFIG['show_progress']:
                    pdp_results_2d = list(tqdm(
                        pool.imap(compute_2d_pdp_single, args_list),
                        total=len(features_2d),
                        desc="2D PDP计算"
                    ))
                else:
                    pdp_results_2d = pool.map(compute_2d_pdp_single, args_list)
        else:
            # 串行计算
            pdp_results_2d = []
            for feature_pair in tqdm(features_2d, desc="2D PDP计算") if PDP_CONFIG['show_progress'] else features_2d:
                result = compute_2d_pdp_single((model, X_sample, feature_pair, PDP_CONFIG['grid_resolution_2d']))
                pdp_results_2d.append(result)
        
        # 处理2D结果
        for feature_pair, pdp_result in pdp_results_2d:
            if pdp_result is not None:
                feat1, feat2 = feature_pair
                results[f'2d_{feat1}_{feat2}'] = pdp_result
                
                # 导出数据
                pdp_values = pdp_result['average'][0]
                grid_values = pdp_result['grid_values'][0]
                
                # 正确提取网格值
                if len(grid_values) == 2:
                    grid_feat1 = grid_values[0]
                    grid_feat2 = grid_values[1]
                else:
                    # 备用方案：如果结构不同，尝试直接访问
                    grid_feat1 = pdp_result['grid_values'][0]
                    grid_feat2 = pdp_result['grid_values'][1]
                
                # 确保grid_values是数组而不是标量
                if np.isscalar(grid_feat1):
                    grid_feat1 = [grid_feat1]
                if np.isscalar(grid_feat2):
                    grid_feat2 = [grid_feat2]
                
                # 检查维度匹配
                print(f"调试信息 - pdp_values形状: {pdp_values.shape}, grid_feat1长度: {len(grid_feat1)}, grid_feat2长度: {len(grid_feat2)}")
                
                try:
                    pdp_df = pd.DataFrame(pdp_values.T, index=grid_feat2, columns=grid_feat1)
                    pdp_df.index.name = feat2
                    pdp_df.columns.name = feat1
                    
                    clean_feat1 = feat1.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
                    clean_feat2 = feat2.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
                    output_path = f'review_out_v1/data/Type{coating_type}_lgbm_full_pdp_2d_{clean_feat1}_vs_{clean_feat2}.csv'
                    try:
                        pdp_df.to_csv(output_path, float_format='%.6f')
                        print(f"2D PDP数据已导出: {output_path}")
                    except PermissionError:
                        print(f"警告: 无法写入文件 {output_path}。可能该文件正被其他程序占用。")
                except ValueError as e:
                    print(f"创建DataFrame时出错: {e}")
                    # 使用备用方案：直接保存原始数据
                    backup_data = {
                        'pdp_values': pdp_values.tolist(),
                        'grid_feat1': grid_feat1.tolist() if hasattr(grid_feat1, 'tolist') else grid_feat1,
                        'grid_feat2': grid_feat2.tolist() if hasattr(grid_feat2, 'tolist') else grid_feat2,
                        'feature_names': [feat1, feat2]
                    }
                    import json
                    backup_path = f'review_out_v1/data/Type{coating_type}_lgbm_full_pdp_2d_{clean_feat1}_vs_{clean_feat2}_raw.json'
                    with open(backup_path, 'w') as f:
                        json.dump(backup_data, f, indent=2)
                    print(f"2D PDP原始数据已导出: {backup_path}")
        
        # 绘制2D图像
        valid_2d_results = [(fp, r) for fp, r in pdp_results_2d if r is not None]
        if valid_2d_results:
            n_cols = 1
            n_rows = len(valid_2d_results)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 8 * n_rows), squeeze=False)
            
            for i, (feature_pair, pdp_result) in enumerate(valid_2d_results):
                feat1, feat2 = feature_pair
                ax = axes[i, 0]
                
                pdp_values = pdp_result['average'][0]
                grid_values = pdp_result['grid_values'][0]
                
                # 正确提取网格值
                if len(grid_values) == 2:
                    grid_feat1 = grid_values[0]
                    grid_feat2 = grid_values[1]
                else:
                    # 备用方案：如果结构不同，尝试直接访问
                    grid_feat1 = pdp_result['grid_values'][0]
                    grid_feat2 = pdp_result['grid_values'][1]
                
                try:
                    im = ax.contourf(grid_feat1, grid_feat2, pdp_values.T, levels=20, cmap='viridis')
                    contour = ax.contour(grid_feat1, grid_feat2, pdp_values.T, levels=10, colors='white', linewidths=0.7)
                    ax.clabel(contour, inline=True, fontsize=10, fmt='%.2f')
                    fig.colorbar(im, ax=ax)

                    ax.set_xlabel(feat1, fontsize=14)
                    ax.set_ylabel(feat2, fontsize=14)
                    ax.set_title(f'{feat1} vs {feat2}', fontsize=16)
                except Exception as e:
                    print(f"绘制2D PDP图表时出错: {e}")
                    print(f"详细错误信息:")
                    import traceback
                    traceback.print_exc()
                    print(f"数据信息 - grid_feat1类型: {type(grid_feat1)}, grid_feat2类型: {type(grid_feat2)}, pdp_values类型: {type(pdp_values)}")
                    print(f"数据形状 - grid_feat1: {np.array(grid_feat1).shape}, grid_feat2: {np.array(grid_feat2).shape}, pdp_values: {pdp_values.shape}")
                    # 简单的散点图作为备用
                    ax.text(0.5, 0.5, f'绘图失败\n{feat1} vs {feat2}', 
                           ha='center', va='center', transform=ax.transAxes)
                    ax.set_xlabel(feat1, fontsize=12)
                    ax.set_ylabel(feat2, fontsize=12)
                    ax.set_title(f'{feat1} vs {feat2} (绘图失败)', fontsize=14)
            
            fig.suptitle(f'Type{coating_type} LGBM 2D Partial Dependence', fontsize=16, fontweight='bold')
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            plot_path_2d = f'review_out_v1/plots/Type{coating_type}_lgbm_full_pdp_2d_plots_{run_timestamp}.png'
            plt.savefig(plot_path_2d, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"2D PDP图表已保存: {plot_path_2d}")
    
    print(f"PDP分析完成 - Type{coating_type}")
    return results, pdp_1d_results

def save_model(model, coating_type):
    """保存训练好的模型"""
    if PDP_CONFIG['cache_models']:
        model_path = f'review_out_v1/models/lgbm_model_Type{coating_type}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"模型已保存: {model_path}")

def load_model(coating_type):
    """加载已保存的模型"""
    model_path = f'review_out_v1/models/lgbm_model_Type{coating_type}.pkl'
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"模型已加载: {model_path}")
        return model
    return None

def plot_combined_1d_pdp(all_coating_pdp_results, run_timestamp):
    """
    绘制合并的1D PDP图表，在同一个子图中展示不同涂层的PDP曲线
    
    参数:
        all_coating_pdp_results: 包含所有涂层PDP结果的字典
        run_timestamp: 运行时间戳，用于文件名
    """
    print("\n绘制合并的1D PDP图表...")
    
    # 确定所有涂层共有的特征
    common_features = set()
    for coating_type, pdp_results in all_coating_pdp_results.items():
        if not common_features:
            common_features = set(pdp_results.keys())
        else:
            common_features &= set(pdp_results.keys())
    
    if not common_features:
        print("没有找到所有涂层共有的特征，无法绘制合并图表")
        return
    
    # 为不同涂层设置不同的颜色和线型
    coating_styles = {
        'B': {'color': '#007ACC', 'linestyle': '-', 'label': 'Type B'},
        'C': {'color': '#CC0000', 'linestyle': '-', 'label': 'Type C'}
    }
    
    # 绘制合并的1D PDP图表
    n_cols = 2
    n_rows = (len(common_features) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10 * n_cols, 6 * n_rows), squeeze=False)
    
    for i, feature in enumerate(sorted(common_features)):
        row, col = i // n_cols, i % n_cols
        ax = axes[row, col]
        
        y_min, y_max = float('inf'), float('-inf')
        
        # 在同一个子图中绘制不同涂层的PDP曲线
        for coating_type, pdp_results in all_coating_pdp_results.items():
            if feature in pdp_results:
                pdp_result = pdp_results[feature]
                x_values = pdp_result['grid_values'][0]
                y_values = pdp_result['average'][0]
                
                style = coating_styles.get(coating_type, {'color': 'gray', 'linestyle': '-', 'label': f'Type {coating_type}'})
                
                ax.plot(x_values, y_values, 
                       color=style['color'], linestyle=style['linestyle'], 
                       linewidth=2.5, label=style['label'])
                
                # 更新y轴范围
                y_min = min(y_min, np.min(y_values))
                y_max = max(y_max, np.max(y_values))
        
        # 设置适当的y轴范围，添加一些边距
        y_range = y_max - y_min
        ax.set_ylim([y_min - 0.1 * y_range, y_max + 0.1 * y_range])
        
        ax.set_xlabel(feature, fontsize=12)
        ax.set_ylabel('部分依赖值', fontsize=12)
        ax.set_title(f'{feature}', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
    
    # 隐藏多余的子图
    for i in range(len(common_features), n_rows * n_cols):
        row, col = i // n_cols, i % n_cols
        axes[row, col].set_visible(False)
    
    fig.suptitle('涂层B和C的LGBM 1D部分依赖图对比', fontsize=16, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plot_path = f'review_out_v1/plots/Combined_TypeB_TypeC_lgbm_full_pdp_1d_plots_{run_timestamp}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"合并的1D PDP图表已保存: {plot_path}")
    
    # 导出合并的数据
    for feature in common_features:
        combined_data = {}
        for coating_type, pdp_results in all_coating_pdp_results.items():
            if feature in pdp_results:
                pdp_result = pdp_results[feature]
                combined_data[f'{coating_type}_x'] = pdp_result['grid_values'][0]
                combined_data[f'{coating_type}_y'] = pdp_result['average'][0]
        
        if combined_data:
            clean_feature_name = feature.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
            output_path = f'review_out_v1/data/Combined_TypeB_TypeC_lgbm_full_pdp_1d_{clean_feature_name}.csv'
            try:
                pd.DataFrame(combined_data).to_csv(output_path, index=False, float_format='%.6f')
                print(f"合并的1D PDP数据已导出: {output_path}")
            except Exception as e:
                print(f"导出合并数据时出错: {e}")

def main():
    """主函数"""
    print("=" * 60)
    print("独立PDP分析系统启动")
    print("=" * 60)
    
    start_time = time.time()
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 创建输出目录
    create_output_directories()
    
    # 加载和预处理数据
    merged_df, weather_feature_names = load_and_preprocess_data()
    if merged_df is None:
        print("数据加载失败，程序退出")
        return
    
    # 准备特征列表
    full_feature_columns = prepare_features(weather_feature_names)
    
    print(f"\n配置信息:")
    print(f"- 采样大小: {PDP_CONFIG['sample_size']}")
    print(f"- 1D网格分辨率: {PDP_CONFIG['grid_resolution_1d']}")
    print(f"- 2D网格分辨率: {PDP_CONFIG['grid_resolution_2d']}")
    print(f"- 并行计算: {PDP_CONFIG['use_parallel']}")
    print(f"- 进程数: {PDP_CONFIG['n_jobs']}")
    
    # 用于收集所有涂层的1D PDP结果
    all_coating_pdp_results = {}
    
    # 对每个涂层进行PDP分析
    for type_code in ['B', 'C']:  # 只分析B和C涂层
        if type_code not in PDP_FEATURES_CONFIG:
            continue
            
        print(f"\n{'='*50}")
        print(f"开始处理涂层Type{type_code}")
        print(f"{'='*50}")
        
        time_range = coating_time_ranges[type_code]
        
        # 准备当前涂层的数据
        type_df = merged_df[merged_df['CoatingType'] == type_code].copy()
        type_df = add_lagged_features(type_df)
        
        # 训练/测试集划分
        train_df = type_df[(type_df['Timestamp'] >= time_range['train_start']) & 
                          (type_df['Timestamp'] <= time_range['train_end'])].copy()
        test_df = type_df[(type_df['Timestamp'] >= time_range['test_start']) & 
                         (type_df['Timestamp'] <= time_range['test_end'])].copy()
        
        # 检查特征是否存在
        missing_features = [col for col in full_feature_columns if col not in train_df.columns]
        if missing_features:
            print(f"警告：以下特征在数据框中不存在: {missing_features}")
            feature_columns = [col for col in full_feature_columns if col in train_df.columns]
        else:
            feature_columns = full_feature_columns
        
        X_train = train_df[feature_columns]
        y_train = train_df['Power']
        X_test = test_df[feature_columns]
        y_test = test_df['Power'].reset_index(drop=True)
        
        print(f"Type{type_code} 特征数量: {len(feature_columns)}")
        print(f"Type{type_code} 训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
        
        # 尝试加载已保存的模型
        model = load_model(type_code) if PDP_CONFIG['cache_models'] else None
        
        if model is None:
            # 训练模型
            print(f"训练LightGBM模型 - Type{type_code}")
            model = train_lightgbm_model(X_train, y_train, X_test, y_test, type_code)
            
            # 保存模型
            save_model(model, type_code)
            
            # 评估模型
            y_pred = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            print(f"模型性能 - RMSE: {rmse:.4f}, R²: {r2:.4f}")
        else:
            print(f"使用已保存的模型 - Type{type_code}")
        
        # 执行PDP分析
        features_1d = PDP_FEATURES_CONFIG[type_code]['features_1d']
        features_2d = PDP_FEATURES_CONFIG[type_code]['features_2d']
        
        pdp_results, pdp_1d_results = plot_and_export_pdp_optimized(model, X_train, features_1d, features_2d, type_code, run_timestamp)
        
        # 收集当前涂层的1D PDP结果
        all_coating_pdp_results[type_code] = pdp_1d_results
        
        print(f"Type{type_code} PDP分析完成")
    
    # 绘制合并的1D PDP图表
    if len(all_coating_pdp_results) > 0:
        plot_combined_1d_pdp(all_coating_pdp_results, run_timestamp)
    
    # 总结
    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"\n{'='*60}")
    print("PDP分析全部完成！")
    print(f"总运行时间: {total_time:.2f} 秒 ({total_time/60:.1f} 分钟)")
    print(f"结果保存在 review_out_v1/ 目录中")
    print("包含以下内容：")
    print("- plots/: PDP图表")
    print("- data/: PDP数据CSV文件")
    print("- models/: 训练好的模型文件")
    print(f"{'='*60}")

if __name__ == "__main__":
    main() 
