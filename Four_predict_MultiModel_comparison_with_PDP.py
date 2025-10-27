"""
四模型光伏功率预测对比分析 - 带PDP分析功能版本
包含模型：LightGBM, Random Forest, XGBoost, SVR
基于原始三模型版本扩展，添加SVR支持
新增：可视化数据导出功能，支持独立图表生成
新增：部分依赖图(PDP)分析功能
"""

import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import numpy as np
import shap
import os
import time
import json
import pickle
import argparse
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.inspection import partial_dependence, PartialDependenceDisplay
from baselines.pvwatts import pvwatts_daily_ac

# 导入超参数优化系统
try:
    from hyperparameter_optimizer import ModelOptimizer, HYPEROPT_CONFIG, OptimizationProgress
    HYPEROPT_AVAILABLE = True
    print("超参数优化系统已加载")
except ImportError:
    HYPEROPT_AVAILABLE = False
    print("警告：超参数优化系统未找到，将使用默认参数")

# 导入数据导出器
try:
    from visualization_standalone.data_exporter import VisualizationDataExporter
    EXPORT_AVAILABLE = True
except ImportError:
    EXPORT_AVAILABLE = False
    print("警告：可视化数据导出器未找到，将跳过数据导出功能")

# 检查是否需要导出数据（通过环境变量控制）
EXPORT_VISUALIZATION_DATA = os.environ.get('EXPORT_VIS_DATA', 'false').lower() == 'true'
if EXPORT_VISUALIZATION_DATA and EXPORT_AVAILABLE:
    print("将在运行结束后导出可视化数据")

# 用于收集所有涂层的数据
all_models_dict = {}
all_results_dict = {}
all_data_dict = {}
all_importance_dict = {}

# 注意：这里只是创建文件的开头部分
# 实际使用时需要将原始文件的其余内容复制过来
# 并在适当位置添加数据收集和导出代码

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("警告：XGBoost未安装，将跳过XGBoost模型")

# SVR可用性检查
try:
    from sklearn.svm import SVR
    SVR_AVAILABLE = True
except ImportError:
    SVR_AVAILABLE = False
    print("警告：SVR未安装，将跳过SVR模型")

from scipy.stats import kendalltau
import warnings
warnings.filterwarnings('ignore')

# 记录开始时间
start_time = time.time()

# 创建输出目录 - 使用新的目录名
os.makedirs('review_out_v4', exist_ok=True)
os.makedirs('review_out_v4/shap_analysis', exist_ok=True)
os.makedirs('review_out_v4/feature_importance', exist_ok=True)
os.makedirs('review_out_v4/model_comparison', exist_ok=True)
os.makedirs('review_out_v4/linear_regression', exist_ok=True)
os.makedirs('review_out_v4/shap_heatmaps', exist_ok=True)
os.makedirs('review_out_v4/ratio_analysis', exist_ok=True)
os.makedirs('review_out_v4/baseline_comparison', exist_ok=True)
os.makedirs('review_out_v4/shap_data_export', exist_ok=True)  # 新增：SHAP数据导出目录
os.makedirs('review_out_v4/ratio_analysis/regime', exist_ok=True)
os.makedirs('review_out_v4/pdp_analysis', exist_ok=True)  # 新增：PDP分析目录
os.makedirs('review_out_v4/benchmarks', exist_ok=True)
os.makedirs('review_out_v4/benchmarks/pvwatts', exist_ok=True)
os.makedirs('review_out_v4/benchmarks/persistence', exist_ok=True)
os.makedirs('review_out_v4/benchmark_comparison', exist_ok=True)
os.makedirs('review_out_v4/feature_set_comparison', exist_ok=True)
os.makedirs('review_out_v4/models', exist_ok=True)
os.makedirs('review_out_v4/registry', exist_ok=True)
os.makedirs('review_out_v4/selection', exist_ok=True)

# 解析早期参数（冒烟模式/选择文件）
early_parser = argparse.ArgumentParser(add_help=False)
early_parser.add_argument('--smoke', action='store_true', help='启用冒烟模式：更少涂层、更短窗口、更少模型')
early_parser.add_argument('--selection-file', type=str, default=None)
early_parser.add_argument('--quick', action='store_true', help='极简超快模式：TypeB+LGBM+Reduced，非滚动，近端120/7天')
early_args, _ = early_parser.parse_known_args()
SMOKE_MODE = bool(early_args.smoke)
QUICK_MODE = bool(early_args.quick)

# 设置字体以正确显示中文
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

print("四模型对比分析系统初始化完成")
print(f"XGBoost可用: {XGBOOST_AVAILABLE}")
print(f"SVR可用: {SVR_AVAILABLE}")

# ===================== 全局配置 =====================
# 超参数优化配置
ENABLE_HYPERPARAMETER_OPTIMIZATION = True  # 是否启用超参数优化
OPTIMIZATION_MODE = 'smart'  # 优化模式: 'full', 'smart', 'fast'

ENABLE_ROBUST_LGBM_VARIANTS = True
ROBUST_LGBM_VARIANTS = [
    {
        'name': 'lgbm_huber',
        'objective': 'huber',
        'alpha': 0.7,  # Huber delta
        'display_name': 'LGBM-Huber'
    },
    {
        'name': 'lgbm_quantile',
        'objective': 'quantile',
        'alpha': 0.9,  # 90%分位
        'display_name': 'LGBM-Quantile'
    }
]
SHAP_SUPPORTED_MODELS = {'lgbm', 'rf', 'xgb', 'svr'}
RAIN_REGIME_BINS = [-float('inf'), 0.1, 12.0, float('inf')]
RAIN_REGIME_LABELS = ['≤0.1mm', '0.1–12mm', '≥12mm']
WCA_THRESHOLD = 17.2
REGIME_OUTPUT_DIR = 'review_out_v4/ratio_analysis/regime'


def format_model_label(model_key: str) -> str:
    """统一模型显示名称。"""
    mapping = {
        'lgbm': 'LGBM',
        'lgbm_huber': 'LGBM-Huber',
        'lgbm_quantile': 'LGBM-Quantile',
        'rf': 'Random Forest',
        'xgb': 'XGBoost',
        'svr': 'SVR',
        'pvwatts': 'PVWatts',
        'persistence': 'Persistence'
    }
    return mapping.get(model_key.lower(), model_key.upper())

# 添加起始日期常量
TYPE_A_START_DATE = '2021/10/1'   # Type A 起始日期
TYPE_B_START_DATE = '2021/10/1'  # Type B 起始日期
TYPE_C_START_DATE = '2021/10/1'  # Type C 起始日期
MIN_CONTROL_POWER_THRESHOLD = 5.0 # RPC计算的最小Control_Power阈值

# 站点与系统参数（用于PVWatts基准）
SITE_PARAMS = {"lat": 28.86, "tilt_deg": 23.0, "az_deg": 0.0, "albedo": 0.2}
SYSTEM_PARAMS = {"Pdc0_kW": 37.44, "Pac_nom_kW": 37.44, "inv_eff": 0.96, "system_losses": 0.14, "gamma_pdc": -0.0045, "NOCT": 45.0}

# 滚动起点评估配置
USE_WALK_FORWARD = True
ROLL_TRAIN_DAYS = 365
ROLL_TEST_DAYS = 30
ROLL_STEP_DAYS = 15

# 冒烟模式：减少工作量以快速冒烟验证
if SMOKE_MODE:
    print("[冒烟模式] 已启用：缩短滚动窗口，仅评估单涂层与单模型")
    USE_WALK_FORWARD = True
    ROLL_TRAIN_DAYS = 180
    ROLL_TEST_DAYS = 14
    ROLL_STEP_DAYS = 7
if QUICK_MODE:
    print("[极简超快模式] 已启用：TypeB + LGBM + Reduced，非滚动，近端120天训练/7天测试")
    USE_WALK_FORWARD = False

os.makedirs('review_out_v4/rolling_cv', exist_ok=True)

def generate_walk_forward_windows(df, train_days=365, test_days=30, step_days=15):
    """基于时间戳生成固定长度滚动窗口（不重叠测试集）。"""
    ts = pd.to_datetime(df['Timestamp'])
    min_date = ts.min().normalize()
    max_date = ts.max().normalize()
    windows = []
    cur_train_start = min_date
    one_day = pd.Timedelta(days=1)
    while True:
        train_end = cur_train_start + pd.Timedelta(days=train_days - 1)
        test_start = train_end + one_day
        test_end = test_start + pd.Timedelta(days=test_days - 1)
        if test_end > max_date:
            break
        windows.append({
            'train_start': cur_train_start.strftime('%Y/%m/%d'),
            'train_end': train_end.strftime('%Y/%m/%d'),
            'test_start': test_start.strftime('%Y/%m/%d'),
            'test_end': test_end.strftime('%Y/%m/%d')
        })
        cur_train_start = cur_train_start + pd.Timedelta(days=step_days)
    return windows

# 读取预生成的材料特性表格
try:
    material_props_table = pd.read_csv('material_properties_table.csv')
    print('成功读取材料特性表格')
except FileNotFoundError:
    print('找不到材料特性表格文件，请先运行 generate_material_properties_table.py')
    exit()

# 为了提高性能，将材料特性表格转换为字典以加速查找
material_props_dict = {}
for _, row in material_props_table.iterrows():
    day = int(row['Day'])
    material_props_dict[day] = {
        'A': {'contact_angle': row['TypeA_contact_angle'], 'transmittance': row['TypeA_transmittance']},
        'B': {'contact_angle': row['TypeB_contact_angle'], 'transmittance': row['TypeB_transmittance']},
        'C': {'contact_angle': row['TypeC_contact_angle'], 'transmittance': row['TypeC_transmittance']}
    }

# 预计算起始日期
type_a_start = pd.to_datetime(TYPE_A_START_DATE)
type_b_start = pd.to_datetime(TYPE_B_START_DATE)
type_c_start = pd.to_datetime(TYPE_C_START_DATE)

# 计算给定日期相对于涂层起始日期的天数
def calculate_days(date_str, coating_type):
    date = pd.to_datetime(date_str)
    if coating_type == 'A':
        start_date = type_a_start
    elif coating_type == 'B':
        start_date = type_b_start
    elif coating_type == 'C':
        start_date = type_c_start
    else:
        raise ValueError(f"未知的涂层类型: {coating_type}")
    
    days = (date - start_date).days
    return max(0, days)  # 确保天数不为负

# 获取特定天数的涂层特性值（优化版本）
def get_coating_properties(day, coating_type):
    # 确保天数在表格范围内
    day = min(max(0, day), 730)
    
    # 如果天数正好存在于字典中
    if day in material_props_dict:
        return material_props_dict[day][coating_type]
    
    # 找到最接近的天数
    closest_day = min(material_props_dict.keys(), key=lambda x: abs(x - day))
    return material_props_dict[closest_day][coating_type]

# 读取数据
try:
    # 读取合并的每日数据
    combined_df = pd.read_csv('open-meteo-28.86N118.73E101m-daily.csv')
    print(f'成功读取气象和发电量数据，共 {len(combined_df)} 行')
except FileNotFoundError:
    print('找不到数据文件')
    exit()

# 处理时间戳列
combined_df['Timestamp'] = pd.to_datetime(combined_df['Date'], format='%Y/%m/%d')

# 识别天气特征列和发电量列
weather_feature_names = combined_df.columns[1:15].tolist()  # 从第2列到第15列
power_columns = combined_df.columns[15:21].tolist()  # 从第16列到第21列

print('开始处理数据...')

# 将数据重塑为长格式
all_dfs_long = []
for type_code in ['A', 'B', 'C']:
    current_power_col_name = f'Type{type_code}_power'
    current_control_col_name = f'Type{type_code}_control_power'
    
    # 跳过不存在的列
    if current_power_col_name not in combined_df.columns or current_control_col_name not in combined_df.columns:
        continue
        
    temp_df = combined_df[['Timestamp', current_power_col_name, current_control_col_name]].copy()
    temp_df.rename(columns={current_power_col_name: 'Power', 
                           current_control_col_name: 'Control_Power'}, inplace=True)
    temp_df['CoatingType'] = type_code
    all_dfs_long.append(temp_df)
    print(f'处理Type{type_code}数据完成')

# 合并所有长格式数据
power_data_long = pd.concat(all_dfs_long, ignore_index=True)

# 创建一个只包含时间戳和天气特征的数据框
weather_df = combined_df[['Timestamp'] + weather_feature_names].copy()

# 将长格式的电力数据与天气数据合并
merged_df = power_data_long.merge(weather_df, on='Timestamp', how='inner')
print(f'合并数据完成，共 {len(merged_df)} 行')

# 添加天数和涂层特性
print('开始添加动态涂层特性...')
days_start_time = time.time()

# 预计算每个日期对应的天数
merged_df['days_since_start'] = merged_df.apply(
    lambda row: calculate_days(row['Timestamp'], row['CoatingType']), axis=1)

# 准备接收特性值的列
merged_df['contact_angle'] = 0.0
merged_df['transmittance'] = 0.0

# 按类型分组处理，提高性能
for coating_type in ['A', 'B', 'C']:
    mask = merged_df['CoatingType'] == coating_type
    if not mask.any():
        continue
        
    # 获取当前类型的所有行
    subset = merged_df[mask]
    
    # 为每个天数获取特性值
    for day in subset['days_since_start'].unique():
        props = get_coating_properties(day, coating_type)
        day_mask = (merged_df['CoatingType'] == coating_type) & (merged_df['days_since_start'] == day)
        
        merged_df.loc[day_mask, 'contact_angle'] = props['contact_angle']
        merged_df.loc[day_mask, 'transmittance'] = props['transmittance']
    
    print(f'处理Type{coating_type}涂层特性完成')

days_end_time = time.time()
print(f'添加动态涂层特性完成，耗时 {days_end_time - days_start_time:.2f} 秒')

# 涂层类型编码
merged_df['CoatingTypeEncoded'] = merged_df['CoatingType'].map({'A': 0, 'B': 1, 'C': 2})

# ===================== 新增特征工程 - 时间周期特征 =====================
print('开始添加周期性时间特征...')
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

# 移除中间列和原始日、月、周列
merged_df.drop(columns=['days_in_month', 'day', 'month', 'week_of_year'], inplace=True, errors='ignore')
print('添加周期性时间特征完成')

# ===================== 新增特征工程 - 天气与材料交互特征 =====================
print('开始添加天气与材料交互特征...')
merged_df['effective_radiation_transmittance'] = merged_df['shortwave_radiation_sum (MJ/m²)'] * merged_df['transmittance']
merged_df['sunshine_eff_transmittance'] = merged_df['sunshine_duration (s)'] * merged_df['transmittance']
merged_df['humidity_contact_interaction'] = merged_df['relative_humidity_2m_mean (%)'] * merged_df['contact_angle']
merged_df['precipitation_contact_interaction'] = merged_df['precipitation_sum (mm)'] * merged_df['contact_angle']
merged_df['rain_contact_interaction'] = merged_df['rain_sum (mm)'] * merged_df['contact_angle']
merged_df['leaf_wetness_contact_interaction'] = merged_df['leaf_wetness_probability_mean (%)'] * merged_df['contact_angle']
merged_df['cloud_transmittance_interaction'] = merged_df['cloud_cover_mean (%)'] * merged_df['transmittance']
merged_df['temp_transmittance_interaction'] = merged_df['temperature_2m_mean (°C)'] * merged_df['transmittance']
merged_df['temp_contact_angle_interaction'] = merged_df['temperature_2m_mean (°C)'] * merged_df['contact_angle']
print('添加天气与材料交互特征完成')

# ===================== 新增特征工程 - 天气与老化交互特征 =====================
print('开始添加天气与老化交互特征...')
merged_df['temp_aging'] = merged_df['temperature_2m_mean (°C)'] * merged_df['days_since_start']
merged_df['radiation_aging'] = merged_df['shortwave_radiation_sum (MJ/m²)'] * merged_df['days_since_start']
merged_df['precipitation_hours_aging'] = merged_df['precipitation_hours (h)'] * merged_df['days_since_start']
merged_df['wind_speed_aging'] = merged_df['wind_speed_10m_mean (km/h)'] * merged_df['days_since_start']
print('添加天气与老化交互特征完成')

# 过滤数据：只保留功率 > 1 的记录
merged_df = merged_df[merged_df['Power'] > 1].reset_index(drop=True)
# 根据Control_Power阈值进一步过滤数据
merged_df = merged_df[merged_df['Control_Power'] >= MIN_CONTROL_POWER_THRESHOLD].reset_index(drop=True)

# ===================== 定义各涂层的训练/测试区间 =====================
coating_time_ranges = {
    'A': {
        'train_start': '2021/10/1', 'train_end': '2022/9/30',
        'test_start': '2022/10/1', 'test_end': '2022/12/31'
    },
    'B': {
        'train_start': '2021/10/1', 'train_end': '2022/9/30',
        'test_start': '2022/10/1', 'test_end': '2022/12/31'
    },
    'C': {
        'train_start': '2021/10/1', 'train_end': '2022/9/30',
        'test_start': '2022/10/1', 'test_end': '2022/12/31'
    }
}

# ===================== 模型参数配置 =====================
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

# Random Forest参数
rf_params = {
    'n_estimators': 500,
    'max_depth': 15,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'random_state': 42,
    'n_jobs': -1,
    'oob_score': True
}

# XGBoost参数
xgb_params = {
    'objective': 'reg:squarederror',
    'random_state': 42,
    'learning_rate': 0.03,
    'max_depth': 8,
    'n_estimators': 2000,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.3,
    'reg_lambda': 0.3,
    'tree_method': 'hist',
    'eval_metric': 'rmse'
}

# SVR参数 - 新增
svr_params = {
    'kernel': 'rbf',
    'C': 100.0,
    'gamma': 'scale',
    'epsilon': 0.1,
    'cache_size': 200,
    'max_iter': -1
}

# ===================== 智能参数管理系统 =====================
class SmartParameterManager:
    def __init__(self):
        self.optimizer = ModelOptimizer() if HYPEROPT_AVAILABLE else None
        self.optimized_params_cache = {}
        self.optimization_progress = None
    
    def get_model_params(self, model_name, coating_type, feature_set, X_train=None, y_train=None, X_val=None, y_val=None):
        """获取模型参数 - 优化或默认"""
        
        # 生成参数缓存键
        param_key = f"{model_name}_{coating_type}_{feature_set}"
        
        # 检查是否启用优化且数据可用
        should_optimize = (
            ENABLE_HYPERPARAMETER_OPTIMIZATION and 
            HYPEROPT_AVAILABLE and 
            X_train is not None and 
            y_train is not None and 
            X_val is not None and 
            y_val is not None and
            param_key not in self.optimized_params_cache
        )
        
        if should_optimize:
            print(f"开始优化 {model_name} 参数 - Type{coating_type} ({feature_set})")
            
            try:
                if model_name == 'lgbm':
                    params = self.optimizer.optimize_lgbm(X_train, y_train, X_val, y_val, coating_type, feature_set)
                elif model_name == 'xgb':
                    params = self.optimizer.optimize_xgboost(X_train, y_train, X_val, y_val, coating_type, feature_set)
                elif model_name == 'rf':
                    params = self.optimizer.optimize_random_forest(X_train, y_train, X_val, y_val, coating_type, feature_set)
                elif model_name == 'svr':
                    params = self.optimizer.optimize_svr(X_train, y_train, X_val, y_val, coating_type, feature_set)
                else:
                    params = None
                
                if params:
                    self.optimized_params_cache[param_key] = params
                    print(f"✓ {model_name} 参数优化完成 - Type{coating_type} ({feature_set})")
                    return params
                    
            except Exception as e:
                print(f"优化失败，使用默认参数 - {model_name}: {str(e)}")
        
        # 返回默认参数
        return self._get_default_params(model_name, coating_type)
    
    def _get_default_params(self, model_name, coating_type):
        """获取默认参数"""
        if model_name == 'lgbm':
            return optimized_lgbm_params.get(coating_type, optimized_lgbm_params['B'])
        elif model_name == 'rf':
            return rf_params.copy()
        elif model_name == 'xgb':
            return xgb_params.copy()
        elif model_name == 'svr':
            return svr_params.copy()
        else:
            return {}
    
    def save_optimized_params(self):
        """保存优化的参数"""
        if self.optimized_params_cache and HYPEROPT_AVAILABLE:
            self.optimizer.save_optimization_results(
                self.optimized_params_cache, 
                "optimized_model_params.json"
            )
    
    def load_optimized_params(self):
        """加载已优化的参数"""
        if HYPEROPT_AVAILABLE:
            loaded_params = self.optimizer.load_optimization_results("optimized_model_params.json")
            if loaded_params:
                self.optimized_params_cache.update(loaded_params)
                print(f"已加载 {len(loaded_params)} 组优化参数")

# 创建全局参数管理器
param_manager = SmartParameterManager()

# 启动时加载已有的优化参数
if ENABLE_HYPERPARAMETER_OPTIMIZATION and HYPEROPT_AVAILABLE:
    param_manager.load_optimized_params()
    print("智能参数管理系统已初始化")

# ===================== 模型训练函数 =====================
def train_lightgbm_model(
    X_train,
    y_train,
    X_test,
    y_test,
    coating_type,
    categorical_features='auto',
    variant_name='lgbm',
    objective_config=None,
    feature_set='full'
):
    """训练LightGBM模型 - 支持鲁棒目标和智能参数优化"""
    print(f"训练LightGBM模型 - Type{coating_type} ({format_model_label(variant_name)})")
    
    # 使用智能参数管理器获取最优参数
    if variant_name == 'lgbm' and not objective_config:
        params = param_manager.get_model_params(
            'lgbm', coating_type, feature_set, X_train, y_train, X_test, y_test
        )
    else:
        # 对于鲁棒性变体，使用原有逻辑
        params = optimized_lgbm_params[coating_type].copy()
    
    params = params.copy()
    params.pop('verbose', None)
    
    # 为不同目标配置保留一份独立参数
    model_kwargs = params.copy()
    if objective_config:
        model_kwargs['objective'] = objective_config.get('objective', 'regression')
        if 'alpha' in objective_config:
            model_kwargs['alpha'] = objective_config['alpha']
    else:
        model_kwargs['objective'] = 'regression'
    
    # 创建LGBMRegressor对象
    from lightgbm import LGBMRegressor
    model = LGBMRegressor(**model_kwargs)
    
    # 训练模型，使用early stopping
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        callbacks=[lgb.early_stopping(stopping_rounds=100)],
        categorical_feature=categorical_features if categorical_features != 'auto' else None
    )
    
    return model

def train_random_forest_model(X_train, y_train, X_test, y_test, coating_type, feature_set='full'):
    """训练Random Forest模型 - 支持智能参数优化"""
    print(f"训练Random Forest模型 - Type{coating_type}")
    
    # 使用智能参数管理器获取最优参数
    params = param_manager.get_model_params(
        'rf', coating_type, feature_set, X_train, y_train, X_test, y_test
    )
    
    model = RandomForestRegressor(**params)
    model.fit(X_train, y_train)
    
    return model

def train_xgboost_model(X_train, y_train, X_test, y_test, coating_type, feature_set='full'):
    """训练XGBoost模型 - 支持智能参数优化"""
    print(f"训练XGBoost模型 - Type{coating_type}")
    
    if not XGBOOST_AVAILABLE:
        print("XGBoost不可用，跳过训练")
        return None
    
    # 使用智能参数管理器获取最优参数
    params = param_manager.get_model_params(
        'xgb', coating_type, feature_set, X_train, y_train, X_test, y_test
    )
    
    model = xgb.XGBRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False
    )
    
    return model

def train_svr_model(X_train, y_train, X_test, y_test, coating_type, feature_set='full'):
    """训练SVR模型 - 包含特征标准化和智能参数优化"""
    print(f"训练SVR模型 - Type{coating_type}")
    
    if not SVR_AVAILABLE:
        print("SVR不可用，跳过训练")
        return None
    
    try:
        # 创建标准化器
        scaler = StandardScaler()
        
        # 标准化训练数据
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 使用智能参数管理器获取最优参数
        params = param_manager.get_model_params(
            'svr', coating_type, feature_set, X_train, y_train, X_test, y_test
        )
        
        # 创建并训练SVR模型
        model = SVR(**params)
        model.fit(X_train_scaled, y_train)
        
        print(f"SVR模型训练完成 - Type{coating_type}")
        
        # 返回模型和标准化器的元组
        return (model, scaler)
        
    except Exception as e:
        print(f"SVR训练失败 - Type{coating_type}: {str(e)}")
        return None

# ===================== 导出函数 =====================
def export_lgbm_shap_data(shap_values, X_test, coating_type, model_variant):
    """
    导出LGBM模型在涂层B或C上的SHAP值数据到CSV文件
    
    参数:
        shap_values: LGBM模型的SHAP值
        X_test: 测试集特征数据
        coating_type: 涂层类型 ('B' 或 'C')
        model_variant: 模型变体/特征子集 ('full' 或 'reduced')
    """
    if coating_type not in ['B', 'C'] or shap_values is None:
        return
    
    try:
        # 创建导出目录
        os.makedirs('review_out_v4/shap_data_export', exist_ok=True)
        
        # 准备保存SHAP值的DataFrame
        shap_df = pd.DataFrame(shap_values, columns=X_test.columns)
        
        # 添加特征值
        for col in X_test.columns:
            shap_df[f'feature_value_{col}'] = X_test[col].values
        
        # 保存到CSV
        output_path = f'review_out_v4/shap_data_export/Type{coating_type}_lgbm_{model_variant}_shap_values.csv'
        shap_df.to_csv(output_path, index=False, float_format='%.6f')
        
        # 保存特征重要性
        shap_importance = np.abs(shap_values).mean(axis=0)
        importance_df = pd.DataFrame({
            'Feature': X_test.columns,
            'SHAP_Importance': shap_importance
        }).sort_values(by='SHAP_Importance', ascending=False)
        
        importance_path = f'review_out_v4/shap_data_export/Type{coating_type}_lgbm_{model_variant}_feature_importance.csv'
        importance_df.to_csv(importance_path, index=False, float_format='%.6f')
        
        print(f"LGBM Type{coating_type} ({model_variant}) SHAP数据已导出到 {output_path}")
        
    except Exception as e:
        print(f"SHAP数据导出失败 - LGBM Type{coating_type}: {str(e)}")

def export_lgbm_heatmap_data(shap_values, X_test, coating_type, model_variant):
    """
    导出LGBM模型在涂层B或C上的SHAP热力图数据到CSV文件
    
    参数:
        shap_values: LGBM模型的SHAP值
        X_test: 测试集特征数据
        coating_type: 涂层类型 ('B' 或 'C')
        model_variant: 模型变体/特征子集 ('full' 或 'reduced')
    """
    if coating_type not in ['B', 'C'] or shap_values is None:
        return
    
    try:
        # 创建导出目录
        os.makedirs('review_out_v4/shap_data_export', exist_ok=True)
        
        # 计算特征重要性并选择前15个特征
        shap_importance = np.abs(shap_values).mean(axis=0)
        top_features_idx = np.argsort(shap_importance)[-15:][::-1]
        top_features = X_test.columns[top_features_idx]
        
        # 选择代表性样本（最多50个）
        n_samples = min(50, shap_values.shape[0])
        sample_idx = np.linspace(0, shap_values.shape[0]-1, n_samples, dtype=int)
        
        # 提取热力图数据
        heatmap_data = shap_values[sample_idx][:, top_features_idx]
        
        # 创建热力图数据DataFrame
        heatmap_df = pd.DataFrame(heatmap_data, 
                                  columns=[f"{i}" for i in top_features])
        
        # 导出热力图数据
        output_path = f'review_out_v4/shap_data_export/Type{coating_type}_lgbm_{model_variant}_heatmap_data.csv'
        heatmap_df.to_csv(output_path, index=False, float_format='%.6f')
        
        # 保存特征名称映射
        feature_map_df = pd.DataFrame({
            'FeatureIndex': range(len(top_features)),
            'FeatureName': top_features
        })
        feature_map_path = f'review_out_v4/shap_data_export/Type{coating_type}_lgbm_{model_variant}_heatmap_features.csv'
        feature_map_df.to_csv(feature_map_path, index=False)
        
        print(f"LGBM Type{coating_type} ({model_variant}) 热力图数据已导出到 {output_path}")
        
    except Exception as e:
        print(f"热力图数据导出失败 - LGBM Type{coating_type}: {str(e)}")

# ===================== 优化的背景数据生成函数 =====================
def create_background_data(X_train, sample_size=50):
    """创建用于SHAP分析的背景数据集"""
    try:
        # 使用shap.kmeans进行采样
        background_data = shap.kmeans(X_train, sample_size)
        print(f"背景数据采样完成: {len(X_train)} -> {sample_size} 样本")
        return background_data
    except Exception as e:
        print(f"背景数据采样失败，使用原始数据: {str(e)}")
        return X_train.iloc[:sample_size] if len(X_train) > sample_size else X_train

# ===================== 优化的SHAP分析函数 =====================
def perform_shap_analysis(model, X_test, model_type, coating_type):
    """执行SHAP分析 - 支持SVR和性能优化"""
    print(f"执行SHAP分析 - {model_type} Type{coating_type}")
    
    if model is None:
        return None, None
    
    try:
        # 处理SVR模型的特殊情况
        if model_type == 'svr':
            svr_model, scaler = model
            
            # 标准化测试数据
            X_test_scaled = scaler.transform(X_test)
            X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test.columns)
            
            # 创建背景数据
            background_data = create_background_data(X_test_scaled_df, sample_size=30)
            
            # 创建KernelExplainer
            explainer = shap.KernelExplainer(svr_model.predict, background_data)
            
            # 计算SHAP值，使用较少的nsamples以提高速度
            print(f"计算SVR SHAP值 - 样本数: {len(X_test_scaled_df)}")
            shap_values = explainer.shap_values(X_test_scaled_df, nsamples=200)
            
            # 使用原始特征名
            feature_names = X_test.columns
            
        else:
            # 树模型使用TreeExplainer
            if model_type in ['rf', 'xgb'] or model_type.startswith('lgbm'):
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
                feature_names = X_test.columns
            else:
                raise ValueError(f"不支持的模型类型: {model_type}")
        
        # 计算特征重要性
        shap_importance = np.abs(shap_values).mean(axis=0)
        
        # 创建特征重要性DataFrame
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'SHAP_Importance': shap_importance
        }).sort_values(by='SHAP_Importance', ascending=False)
        
        print(f"SHAP分析完成 - {model_type} Type{coating_type}")
        return shap_values, importance_df
        
    except Exception as e:
        print(f"SHAP分析失败 - {model_type} Type{coating_type}: {str(e)}")
        return None, None

def generate_single_model_shap_plots(shap_values, X_test, model_type, coating_type, model_variant):
    """生成单个模型的SHAP图表"""
    
    if shap_values is None:
        return
    
    try:
        # SHAP Summary Plot (Bar)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test, show=False, plot_type="bar")
        plt.title(f'Type{coating_type} {model_type.upper()} ({model_variant.capitalize()}) SHAP 特征重要性', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'review_out_v4/shap_analysis/Type{coating_type}_{model_type}_{model_variant}_shap_summary.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        # SHAP Summary Plot (Dot)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test, show=False)
        plt.title(f'Type{coating_type} {model_type.upper()} ({model_variant.capitalize()}) SHAP 特征影响分布', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'review_out_v4/shap_analysis/Type{coating_type}_{model_type}_{model_variant}_shap_dot.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        # 新增：为LGBM模型导出B和C涂层的SHAP数据
        if model_type == 'lgbm' and coating_type in ['B', 'C']:
            export_lgbm_shap_data(shap_values, X_test, coating_type, model_variant)
        
        print(f"SHAP图表生成完成 - {model_type} Type{coating_type} ({model_variant})")
        
    except Exception as e:
        print(f"SHAP图表生成失败 - {model_type} Type{coating_type} ({model_variant}): {str(e)}")

def extract_feature_importance(model, model_type):
    """提取模型原生特征重要性"""
    if model is None:
        return None
        
    try:
        if model_type.startswith('lgbm'):
            return model.feature_importances_
        elif model_type == 'rf':
            return model.feature_importances_
        elif model_type == 'xgb':
            return model.feature_importances_
        elif model_type == 'svr':
            # SVR没有内置特征重要性，返回None，完全依赖SHAP
            return None
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
    except Exception as e:
        print(f"提取特征重要性失败 - {model_type}: {str(e)}")
        return None

# ===================== 模型评估函数 =====================
def evaluate_model(model, X_test, y_test, model_type):
    """评估模型性能 - 支持SVR"""
    
    if model is None:
        return None
    
    try:
        # 预测
        if model_type == 'lgbm':
            y_pred = model.predict(X_test)
        elif model_type == 'svr':
            # SVR需要使用标准化的数据进行预测
            svr_model, scaler = model
            X_test_scaled = scaler.transform(X_test)
            y_pred = svr_model.predict(X_test_scaled)
        else:
            y_pred = model.predict(X_test)
        
        # 计算评估指标
        errors = y_pred - y_test
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        me = np.mean(errors)
        
        return {
            'y_pred': y_pred,
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MBE': me,
            'R2': r2
        }
        
    except Exception as e:
        print(f"模型评估失败 - {model_type}: {str(e)}")
        return None

def evaluate_model_comprehensive(model, X_train, y_train, X_test, y_test, model_type):
    """全面评估模型性能 - 同时支持训练集和测试集"""
    
    if model is None:
        return None, None
    
    try:
        # 预测训练集
        if model_type == 'lgbm':
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
        elif model_type == 'svr':
            # SVR需要使用标准化的数据进行预测
            svr_model, scaler = model
            X_train_scaled = scaler.transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            y_train_pred = svr_model.predict(X_train_scaled)
            y_test_pred = svr_model.predict(X_test_scaled)
        else:
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
        
        # 计算训练集指标
        train_errors = y_train_pred - y_train
        # nRMSE_range = RMSE / (max(y_true) - min(y_true))
        train_range = float(np.max(y_train) - np.min(y_train)) if len(y_train) > 0 else np.nan
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        train_nrmse_range = (train_rmse / train_range) if (train_range and train_range != 0) else np.nan
        train_results = {
            'y_pred': y_train_pred,
            'MSE': mean_squared_error(y_train, y_train_pred),
            'RMSE': train_rmse,
            'MAE': mean_absolute_error(y_train, y_train_pred),
            'MBE': np.mean(train_errors),
            'R2': r2_score(y_train, y_train_pred),
            'nRMSE_range': train_nrmse_range
        }
        
        # 计算测试集指标
        test_errors = y_test_pred - y_test
        test_range = float(np.max(y_test) - np.min(y_test)) if len(y_test) > 0 else np.nan
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        test_nrmse_range = (test_rmse / test_range) if (test_range and test_range != 0) else np.nan
        test_results = {
            'y_pred': y_test_pred,
            'MSE': mean_squared_error(y_test, y_test_pred),
            'RMSE': test_rmse,
            'MAE': mean_absolute_error(y_test, y_test_pred),
            'MBE': np.mean(test_errors),
            'R2': r2_score(y_test, y_test_pred),
            'nRMSE_range': test_nrmse_range
        }
        
        return train_results, test_results
        
    except Exception as e:
        print(f"综合模型评估失败 - {model_type}: {str(e)}")
        return None, None

# ===================== 可视化函数 =====================
def plot_model_predictions(results_dict, y_test, coating_type, model_variant):
    """绘制多模型预测对比图 - 支持四个模型"""
    plt.figure(figsize=(15, 8))
    
    # 绘制实际值
    plt.plot(y_test.values, 'o-', label='实际值', color='black', linewidth=2, markersize=4)
    
    # 绘制各模型预测值
    display_order = ['lgbm', 'lgbm_huber', 'lgbm_quantile', 'rf', 'xgb', 'svr']
    colors = {
        'lgbm': '#1f77b4',
        'lgbm_huber': '#17becf',
        'lgbm_quantile': '#9467bd',
        'rf': '#2ca02c',
        'xgb': '#d62728',
        'svr': '#ff7f0e'
    }
    for model_name in display_order:
        result = results_dict.get(model_name)
        if result is not None:
            plt.plot(
                result['y_pred'],
                'o-',
                label=f'{format_model_label(model_name)}预测值',
                color=colors.get(model_name, 'gray'),
                alpha=0.7,
                markersize=3
            )
    
    plt.title(f'Type{coating_type} 四模型预测值与实际值对比 ({model_variant.capitalize()})', fontsize=14)
    plt.xlabel('样本索引', fontsize=12)
    plt.ylabel('Power (绝对功率)', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f'review_out_v4/model_comparison/Type{coating_type}_{model_variant}_four_model_prediction.png', 
                dpi=300, bbox_inches='tight')
    plt.close()

def plot_feature_importance_comparison(importance_results, coating_type, model_variant):
    """绘制特征重要性对比图 - 支持四个模型"""
    
    # 获取可用的模型（存在SHAP重要性）
    available_models = []
    for name, data in importance_results.items():
        if data is None:
            continue
        shap_df = data.get('shap_importance')
        if shap_df is not None:
            available_models.append(name)
    if not available_models:
        return
    
    # 获取前20个最重要的特征（基于SHAP平均重要性）
    all_features = set()
    for model_name in available_models:
        shap_df = importance_results[model_name]['shap_importance']
        all_features.update(shap_df['Feature'].head(20))
    
    if not all_features:
        return
    top_features = list(all_features)[:20]  # 限制为20个特征
    
    # 创建对比图
    n_models = len(available_models)
    fig, axes = plt.subplots(1, n_models, figsize=(7*n_models, 8))
    if n_models == 1:
        axes = [axes]
    
    # 颜色配置
    colors = {
        'lgbm': '#1f77b4',
        'lgbm_huber': '#17becf',
        'lgbm_quantile': '#9467bd',
        'rf': '#2ca02c',
        'xgb': '#d62728',
        'svr': '#ff7f0e'
    }
    
    for i, model_name in enumerate(available_models):
        shap_df = importance_results[model_name]['shap_importance']
        filtered_df = shap_df[shap_df['Feature'].isin(top_features)].head(20)
        axes[i].barh(
            filtered_df['Feature'],
            filtered_df['SHAP_Importance'],
            color=colors.get(model_name, 'gray'),
            alpha=0.7
        )
        axes[i].set_title(f'{format_model_label(model_name)} SHAP重要性', fontsize=12)
        axes[i].set_xlabel('SHAP重要性得分', fontsize=10)
    
    plt.suptitle(f'Type{coating_type} 四模型特征重要性对比 ({model_variant.capitalize()})', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'review_out_v4/feature_importance/Type{coating_type}_{model_variant}_four_model_shap_importance_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.close()

def plot_linear_regression_analysis(train_results, test_results, y_train, y_test, model_name, coating_type, model_variant):
    """生成训练集和测试集的线性回归散点图"""
    
    display_name = format_model_label(model_name)
    if train_results is None or test_results is None:
        print(f"跳过{display_name} Type{coating_type} ({model_variant})线性回归分析 - 缺少预测结果")
        return
    
    try:
        print(f"生成{display_name} Type{coating_type} ({model_variant})线性回归分析图...")
        
        # 创建2x1子图布局
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 训练集散点图
        y_train_pred = train_results['y_pred']
        ax1.scatter(y_train, y_train_pred, alpha=0.6, color='blue', s=30)
        
        # 计算拟合线
        min_val = min(min(y_train), min(y_train_pred))
        max_val = max(max(y_train), max(y_train_pred))
        
        # 1:1线（理想线）
        ax1.plot([min_val, max_val], [min_val, max_val], 'r-', linewidth=2, label='1:1线')
        
        # ±20%误差线
        ax1.plot([min_val, max_val], [min_val*0.8, max_val*0.8], 'g--', alpha=0.7, label='-20%')
        ax1.plot([min_val, max_val], [min_val*1.2, max_val*1.2], 'g--', alpha=0.7, label='+20%')
        
        # 线性拟合
        lr = LinearRegression()
        lr.fit(y_train.values.reshape(-1, 1), y_train_pred)
        fit_line = lr.predict(np.array([min_val, max_val]).reshape(-1, 1))
        ax1.plot([min_val, max_val], fit_line, 'orange', linewidth=2, label='拟合线')
        
        ax1.set_xlabel('实际值 (Experimental)', fontsize=12)
        ax1.set_ylabel('预测值 (Predicted)', fontsize=12)
        ax1.set_title(f'训练集 - {display_name} Type{coating_type} ({model_variant.capitalize()})', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 添加统计信息
        train_r2 = train_results['R2']
        train_rmse = train_results['RMSE']
        ax1.text(0.05, 0.95, f'R² = {train_r2:.4f}\nRMSE = {train_rmse:.4f}', 
                transform=ax1.transAxes, fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 测试集散点图
        y_test_pred = test_results['y_pred']
        ax2.scatter(y_test, y_test_pred, alpha=0.6, color='red', s=30)
        
        # 计算拟合线
        min_val_test = min(min(y_test), min(y_test_pred))
        max_val_test = max(max(y_test), max(y_test_pred))
        
        # 1:1线（理想线）
        ax2.plot([min_val_test, max_val_test], [min_val_test, max_val_test], 'r-', linewidth=2, label='1:1线')
        
        # ±20%误差线
        ax2.plot([min_val_test, max_val_test], [min_val_test*0.8, max_val_test*0.8], 'g--', alpha=0.7, label='-20%')
        ax2.plot([min_val_test, max_val_test], [min_val_test*1.2, max_val_test*1.2], 'g--', alpha=0.7, label='+20%')
        
        # 线性拟合
        lr_test = LinearRegression()
        lr_test.fit(y_test.values.reshape(-1, 1), y_test_pred)
        fit_line_test = lr_test.predict(np.array([min_val_test, max_val_test]).reshape(-1, 1))
        ax2.plot([min_val_test, max_val_test], fit_line_test, 'orange', linewidth=2, label='拟合线')
        
        ax2.set_xlabel('实际值 (Experimental)', fontsize=12)
        ax2.set_ylabel('预测值 (Predicted)', fontsize=12)
        ax2.set_title(f'测试集 - {display_name} Type{coating_type} ({model_variant.capitalize()})', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 添加统计信息
        test_r2 = test_results['R2']
        test_rmse = test_results['RMSE']
        ax2.text(0.05, 0.95, f'R² = {test_r2:.4f}\nRMSE = {test_rmse:.4f}', 
                transform=ax2.transAxes, fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(f'review_out_v4/linear_regression/Type{coating_type}_{model_name}_{model_variant}_linear_regression.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"线性回归分析图生成完成 - {display_name} Type{coating_type} ({model_variant})")
        
    except Exception as e:
        print(f"线性回归分析图生成失败 - {display_name} Type{coating_type} ({model_variant}): {str(e)}")

def plot_shap_heatmap(shap_values, X_test, model_name, coating_type, model_variant):
    """生成SHAP特征影响热力图"""
    
    display_name = format_model_label(model_name)
    if shap_values is None:
        print(f"跳过{display_name} Type{coating_type} ({model_variant}) SHAP热力图 - 缺少SHAP值")
        return
    
    try:
        print(f"生成{display_name} Type{coating_type} ({model_variant}) SHAP热力图...")
        
        # 计算特征重要性并选择前15个特征
        shap_importance = np.abs(shap_values).mean(axis=0)
        top_features_idx = np.argsort(shap_importance)[-15:][::-1]
        top_features = X_test.columns[top_features_idx]
        
        # 选择代表性样本（最多50个）
        n_samples = min(50, shap_values.shape[0])
        sample_idx = np.linspace(0, shap_values.shape[0]-1, n_samples, dtype=int)
        
        # 提取热力图数据
        heatmap_data = shap_values[sample_idx][:, top_features_idx]
        
        # 创建热力图
        plt.figure(figsize=(12, 10))
        
        # 使用seaborn创建热力图
        sns.heatmap(heatmap_data.T, 
                   xticklabels=[f'样本{i+1}' for i in range(n_samples)],
                   yticklabels=top_features,
                   cmap='RdBu_r', 
                   center=0,
                   cbar_kws={'label': 'SHAP值'})
        
        plt.title(f'Type{coating_type} {display_name} ({model_variant.capitalize()}) SHAP特征影响热力图', fontsize=14)
        plt.xlabel('样本', fontsize=12)
        plt.ylabel('特征', fontsize=12)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig(f'review_out_v4/shap_heatmaps/Type{coating_type}_{model_name}_{model_variant}_shap_heatmap.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        # 新增：为LGBM模型导出B和C涂层的热力图数据
        if model_name == 'lgbm' and coating_type in ['B', 'C']:
            export_lgbm_heatmap_data(shap_values, X_test, coating_type, model_variant)
            
        print(f"SHAP热力图生成完成 - {display_name} Type{coating_type} ({model_variant})")
    
    except Exception as e:
        print(f"SHAP热力图生成失败 - {display_name} Type{coating_type} ({model_variant}): {str(e)}")

def plot_prediction_ratio_histogram(train_results, test_results, y_train, y_test, model_name, coating_type, model_variant):
    """生成预测/实际比值分布直方图"""
    
    display_name = format_model_label(model_name)
    if train_results is None or test_results is None:
        print(f"跳过{display_name} Type{coating_type} ({model_variant})比值分析 - 缺少预测结果")
        return
    
    try:
        print(f"生成{display_name} Type{coating_type} ({model_variant})预测/实际比值分布图...")
        
        # 计算比值 ratio = y_predicted / y_actual
        train_ratio = train_results['y_pred'] / y_train.values
        test_ratio = test_results['y_pred'] / y_test.values
        
        # 创建2x1子图布局
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 设置比值区间
        bins = np.arange(0.5, 1.6, 0.05)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        
        # 训练集比值分布
        counts_train, _, _ = ax1.hist(train_ratio, bins=bins, alpha=0.7, color='green', 
                                     edgecolor='black', label='频次')
        ax1.set_xlabel('预测值/实际值比值', fontsize=12)
        ax1.set_ylabel('频次', fontsize=12, color='green')
        ax1.set_title(f'训练集 - {display_name} Type{coating_type} ({model_variant.capitalize()})', fontsize=14)
        ax1.tick_params(axis='y', labelcolor='green')
        ax1.grid(True, alpha=0.3)
        
        # 添加累积百分比曲线（右轴）
        ax1_twin = ax1.twinx()
        cumulative_train = np.cumsum(counts_train) / np.sum(counts_train) * 100
        ax1_twin.plot(bin_centers, cumulative_train, 'o-', color='orange', linewidth=2, 
                     markersize=4, label='累积百分比')
        ax1_twin.set_ylabel('累积百分比 (%)', fontsize=12, color='orange')
        ax1_twin.tick_params(axis='y', labelcolor='orange')
        ax1_twin.set_ylim(0, 100)
        
        # 添加统计信息
        train_mean = np.mean(train_ratio)
        train_std = np.std(train_ratio)
        ax1.axvline(train_mean, color='red', linestyle='--', linewidth=2, label=f'均值={train_mean:.3f}')
        ax1.text(0.02, 0.98, f'均值: {train_mean:.3f}\n标准差: {train_std:.3f}', 
                transform=ax1.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 测试集比值分布
        counts_test, _, _ = ax2.hist(test_ratio, bins=bins, alpha=0.7, color='green', 
                                    edgecolor='black', label='频次')
        ax2.set_xlabel('预测值/实际值比值', fontsize=12)
        ax2.set_ylabel('频次', fontsize=12, color='green')
        ax2.set_title(f'测试集 - {display_name} Type{coating_type} ({model_variant.capitalize()})', fontsize=14)
        ax2.tick_params(axis='y', labelcolor='green')
        ax2.grid(True, alpha=0.3)
        
        # 添加累积百分比曲线（右轴）
        ax2_twin = ax2.twinx()
        cumulative_test = np.cumsum(counts_test) / np.sum(counts_test) * 100
        ax2_twin.plot(bin_centers, cumulative_test, 'o-', color='orange', linewidth=2, 
                     markersize=4, label='累积百分比')
        ax2_twin.set_ylabel('累积百分比 (%)', fontsize=12, color='orange')
        ax2_twin.tick_params(axis='y', labelcolor='orange')
        ax2_twin.set_ylim(0, 100)
        
        # 添加统计信息
        test_mean = np.mean(test_ratio)
        test_std = np.std(test_ratio)
        ax2.axvline(test_mean, color='red', linestyle='--', linewidth=2, label=f'均值={test_mean:.3f}')
        ax2.text(0.02, 0.98, f'均值: {test_mean:.3f}\n标准差: {test_std:.3f}', 
                transform=ax2.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 添加理想比值线（1.0）
        ax1.axvline(1.0, color='black', linestyle='-', linewidth=1, alpha=0.7, label='理想比值=1.0')
        ax2.axvline(1.0, color='black', linestyle='-', linewidth=1, alpha=0.7, label='理想比值=1.0')
        
        # 添加图例
        ax1.legend(loc='upper right')
        ax2.legend(loc='upper right')
        
        plt.tight_layout()
        plt.savefig(f'review_out_v4/ratio_analysis/Type{coating_type}_{model_name}_{model_variant}_ratio_histogram.png', 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"预测/实际比值分布图生成完成 - {display_name} Type{coating_type} ({model_variant})")
    
    except Exception as e:
        print(f"预测/实际比值分布图生成失败 - {display_name} Type{coating_type} ({model_variant}): {str(e)}")


def _compute_basic_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """计算基础评估指标，用于分工况分析。"""
    if y_true.size == 0:
        return None
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mbe = float(np.mean(y_pred - y_true))
    try:
        r2 = float(r2_score(y_true, y_pred)) if np.std(y_true) > 1e-8 else np.nan
    except Exception:
        r2 = np.nan
    value_range = float(np.max(y_true) - np.min(y_true)) if y_true.size > 1 else np.nan
    nrmse_range = (rmse / value_range) if value_range and not np.isclose(value_range, 0.0) else np.nan
    return {
        'RMSE_Power': rmse,
        'MAE_Power': mae,
        'MBE_Power': mbe,
        'R2_Power': r2,
        'nRMSE_range': nrmse_range
    }


def generate_regime_error_analysis(y_true, y_pred, reference_df, model_name, coating_type, model_variant):
    """根据降雨/接触角工况生成误差统计与可视化。

    变更点：
    - 降雨分区：使用日降雨量 precipitation_sum (mm)（若缺失则回退 rain_sum (mm)），两档：Dry (<12mm), Wet (>=12mm)
    - 接触角分区：按涂层类型使用不同阈值，A:14.5, B:13.95, C:17.82；两档：Normal (<thr), Degraded (>=thr)
    - 仅在本函数内部定义分区与标签，不修改全局常量
    """
    try:
        ref_df = reference_df.reset_index(drop=True).copy()
        metrics_df = pd.DataFrame({
            'Actual': y_true.values if isinstance(y_true, pd.Series) else np.array(y_true),
            'Predicted': np.array(y_pred)
        })
        merged_df = pd.concat([metrics_df, ref_df], axis=1)
    except Exception as exc:
        print(f"分工况误差分析失败 - {model_name} Type{coating_type} ({model_variant}): {str(exc)}")
        return
    
    os.makedirs(REGIME_OUTPUT_DIR, exist_ok=True)
    rainfall_records = []
    contact_records = []

    # ---- 降雨分区（英文标签，优先 precipitation_sum (mm)） ----
    rain_feature = None
    if 'precipitation_sum (mm)' in merged_df.columns:
        rain_feature = 'precipitation_sum (mm)'
    elif 'rain_sum (mm)' in merged_df.columns:
        rain_feature = 'rain_sum (mm)'

    rain_bins = [-float('inf'), 12.0, float('inf')]
    rain_labels = ['Dry (<12mm)', 'Wet (>=12mm)']

    if rain_feature is not None:
        try:
            merged_df['RainRegime'] = pd.cut(
                merged_df[rain_feature], bins=rain_bins, labels=rain_labels
            )
            for label in rain_labels:
                subset = merged_df[merged_df['RainRegime'] == label]
                metrics = _compute_basic_metrics(subset['Actual'].values, subset['Predicted'].values)
                if metrics:
                    metrics['Regime'] = str(label)
                    metrics['Samples'] = int(len(subset))
                    rainfall_records.append(metrics)
        except Exception as e:
            print(f"降雨分区计算失败（使用列: {rain_feature}）: {str(e)}")
    else:
        print("警告：未找到日降雨量列 'precipitation_sum (mm)' 或 'rain_sum (mm)'，跳过降雨分区分析")

    # ---- 接触角分区（英文标签，阈值因涂层而异） ----
    threshold_map = {'A': 14.5, 'B': 13.95, 'C': 17.82}
    local_thr = threshold_map.get(str(coating_type), 17.82)
    contact_labels = [f'Normal (<{local_thr}deg)', f'Degraded (>={local_thr}deg)']

    if 'contact_angle' in merged_df.columns and merged_df['contact_angle'].notna().any():
        try:
            merged_df['ContactRegime'] = pd.cut(
                merged_df['contact_angle'],
                bins=[-float('inf'), float(local_thr), float('inf')],
                labels=contact_labels
            )
            for label in contact_labels:
                subset = merged_df[merged_df['ContactRegime'] == label]
                metrics = _compute_basic_metrics(subset['Actual'].values, subset['Predicted'].values)
                if metrics:
                    metrics['Regime'] = str(label)
                    metrics['Samples'] = int(len(subset))
                    contact_records.append(metrics)
        except Exception as e:
            print(f"接触角分区计算失败（阈值: {local_thr}）: {str(e)}")
    
    # 导出CSV
    if rainfall_records:
        rainfall_df = pd.DataFrame(rainfall_records)
        rainfall_df = rainfall_df[['Regime', 'Samples', 'RMSE_Power', 'nRMSE_range', 'MAE_Power', 'MBE_Power', 'R2_Power']]
        rainfall_path = os.path.join(
            REGIME_OUTPUT_DIR, f'Type{coating_type}_{model_name}_{model_variant}_rainfall_metrics.csv')
        rainfall_df.to_csv(rainfall_path, index=False, float_format='%.4f')
    
    if contact_records:
        contact_df = pd.DataFrame(contact_records)
        contact_df = contact_df[['Regime', 'Samples', 'RMSE_Power', 'nRMSE_range', 'MAE_Power', 'MBE_Power', 'R2_Power']]
        contact_path = os.path.join(
            REGIME_OUTPUT_DIR, f'Type{coating_type}_{model_name}_{model_variant}_contact_angle_metrics.csv')
        contact_df.to_csv(contact_path, index=False, float_format='%.4f')
    
    # 生成柱状图
    if rainfall_records or contact_records:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes = axes.flatten()
        if rainfall_records:
            sns.barplot(
                data=pd.DataFrame(rainfall_records),
                x='Regime',
                y='nRMSE_range',
                ax=axes[0],
                color='#1f77b4'
            )
            axes[0].set_title('按降雨工况的nRMSE范围值', fontsize=12)
            axes[0].set_xlabel('降雨工况')
            axes[0].set_ylabel('nRMSE_range')
            axes[0].grid(True, linestyle='--', alpha=0.4)
        else:
            axes[0].set_visible(False)
        
        if contact_records:
            sns.barplot(
                data=pd.DataFrame(contact_records),
                x='Regime',
                y='nRMSE_range',
                ax=axes[1],
                color='#ff7f0e'
            )
            axes[1].set_title('按接触角工况的nRMSE范围值', fontsize=12)
            axes[1].set_xlabel('接触角工况')
            axes[1].set_ylabel('nRMSE_range')
            axes[1].grid(True, linestyle='--', alpha=0.4)
        else:
            axes[1].set_visible(False)
        
        plt.suptitle(f'Type{coating_type} {format_model_label(model_name)} ({model_variant.capitalize()}) 分工况误差', fontsize=14)
        plt.tight_layout()
        bar_path = os.path.join(
            REGIME_OUTPUT_DIR, f'Type{coating_type}_{model_name}_{model_variant}_regime_error_bars.png')
        plt.savefig(bar_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    # 生成降雨-接触角二维热力图
    if rainfall_records and contact_records and merged_df[['RainRegime', 'ContactRegime']].notna().any().all():
        heatmap_matrix = np.full((len(rain_labels), len(contact_labels)), np.nan, dtype=float)
        for i, rain_label in enumerate(rain_labels):
            for j, contact_label in enumerate(contact_labels):
                mask = (merged_df['RainRegime'] == rain_label) & (merged_df['ContactRegime'] == contact_label)
                subset = merged_df[mask]
                metrics = _compute_basic_metrics(subset['Actual'].values, subset['Predicted'].values)
                if metrics:
                    heatmap_matrix[i, j] = metrics['nRMSE_range']
        heatmap_df = pd.DataFrame(heatmap_matrix, index=rain_labels, columns=contact_labels)
        heatmap_path_csv = os.path.join(
            REGIME_OUTPUT_DIR, f'Type{coating_type}_{model_name}_{model_variant}_regime_heatmap.csv')
        heatmap_df.to_csv(heatmap_path_csv, float_format='%.4f')
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            heatmap_df,
            annot=True,
            fmt='.3f',
            cmap='YlOrRd',
            cbar_kws={'label': 'nRMSE_range'}
        )
        plt.title(f'Type{coating_type} {format_model_label(model_name)} ({model_variant.capitalize()}) 降雨×接触角工况 nRMSE_range', fontsize=13)
        plt.xlabel('接触角工况')
        plt.ylabel('降雨工况')
        plt.tight_layout()
        heatmap_path = os.path.join(
            REGIME_OUTPUT_DIR, f'Type{coating_type}_{model_name}_{model_variant}_regime_heatmap.png')
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.close()
def generate_comprehensive_analysis(train_results, test_results, model_name, type_code, y_train, y_test, shap_values, X_test, model_variant):
    """一次性生成所有分析图表"""
    
    display_name = format_model_label(model_name)

    if train_results is None or test_results is None:
        print(f"跳过{display_name} Type{type_code} ({model_variant})综合分析 - 模型为空或评估失败")
        return
    
    try:
        print(f"\n===== 开始{display_name} Type{type_code} ({model_variant.capitalize()})综合分析 =====")
        
        # 1. 结果已经传入，无需再次评估
        
        # 2. 生成线性回归散点图
        plot_linear_regression_analysis(train_results, test_results, y_train, y_test, model_name, type_code, model_variant)
        
        # 3. 生成SHAP热力图
        plot_shap_heatmap(shap_values, X_test, model_name, type_code, model_variant)
        
        # 4. 生成预测/实际比值分布图
        plot_prediction_ratio_histogram(train_results, test_results, y_train, y_test, model_name, type_code, model_variant)
        
        print(f"===== {display_name} Type{type_code} ({model_variant.capitalize()})综合分析完成 =====\n")
    
    except Exception as e:
        print(f"综合分析失败 - {display_name} Type{type_code} ({model_variant}): {str(e)}")

def plot_baseline_comparison(all_metrics_df, coating_type):
    """生成完整特征与精简特征的性能对比图"""
    
    df = all_metrics_df[(all_metrics_df['CoatingType'] == coating_type) & (all_metrics_df['Set'] == 'Test')]
    if df.empty:
        print(f"没有足够的数据为Type{coating_type}生成基线对比图")
        return

    metrics_to_plot = ['RMSE_Power', 'R2_Power', 'MAE_Power']
    n_metrics = len(metrics_to_plot)
    
    fig, axes = plt.subplots(1, n_metrics, figsize=(8 * n_metrics, 6), sharey=False)
    fig.suptitle(f'Type{coating_type}: 完整特征 vs. 精简特征性能对比 (测试集)', fontsize=16)

    for i, metric in enumerate(metrics_to_plot):
        sns.barplot(data=df, x='Model', y=metric, hue='ModelVariant', ax=axes[i], palette=['#1f77b4', '#ff7f0e'])
        axes[i].set_title(metric, fontsize=12)
        axes[i].set_xlabel('模型', fontsize=10)
        axes[i].set_ylabel('数值', fontsize=10)
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    # 兼容写入旧目录，同时写入新目录
    plt.savefig(f'review_out_v4/feature_set_comparison/Type{coating_type}_feature_set_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'review_out_v4/baseline_comparison/Type{coating_type}_baseline_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"为Type{coating_type}生成了特征子集对比图")

def plot_benchmark_comparison(all_metrics_df, coating_type):
    """生成基准模型（PVWatts、Persistence）与机器学习模型的性能对比图（测试集）。"""
    df = all_metrics_df[(all_metrics_df['CoatingType'] == coating_type) & (all_metrics_df['Set'] == 'Test')].copy()
    if df.empty:
        print(f"没有足够的数据为Type{coating_type}生成基准对比图")
        return

    # 仅选择关心的模型，优先显示
    preferred_order = [
        format_model_label('pvwatts'),
        format_model_label('persistence'),
        format_model_label('lgbm'),
        format_model_label('lgbm_huber'),
        format_model_label('lgbm_quantile'),
        format_model_label('rf'),
        format_model_label('xgb'),
        format_model_label('svr')
    ]
    order_models = [m for m in preferred_order if (df['Model'] == m).any()]
    df['Model'] = pd.Categorical(df['Model'], categories=order_models, ordered=True)

    metrics_to_plot = ['RMSE_Power', 'R2_Power', 'nRMSE_range']
    n_metrics = len(metrics_to_plot)
    fig, axes = plt.subplots(1, n_metrics, figsize=(8 * n_metrics, 6), sharey=False)
    fig.suptitle(f'Type{coating_type}: 基准模型与ML模型性能对比 (测试集)', fontsize=16)

    for i, metric in enumerate(metrics_to_plot):
        sns.barplot(data=df, x='Model', y=metric, ax=axes[i], palette='viridis')
        axes[i].set_title(metric, fontsize=12)
        axes[i].set_xlabel('模型', fontsize=10)
        axes[i].set_ylabel('数值', fontsize=10)
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f'review_out_v4/benchmark_comparison/Type{coating_type}_benchmark_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"为Type{coating_type}生成了基准对比图")

def plot_rolling_fold_visuals(fold_df: pd.DataFrame, coating_type: str):
    """在滚动评估场景下，生成按折的可视化（箱线图与折线图），展示每折情况。"""
    if fold_df is None or fold_df.empty:
        return
    df = fold_df.copy()
    # 仅测试集
    if 'Set' in df.columns:
        df = df[df['Set'] == 'Test']
    # 组合标签：模型 (变体)
    df['Label'] = df.apply(lambda r: f"{r['Model']} ({r['ModelVariant']})", axis=1)
    metrics = ['RMSE_Power', 'nRMSE_range', 'R2_Power']
    for metric in metrics:
        try:
            # 箱线 + 散点
            plt.figure(figsize=(max(10, 1.2*df['Label'].nunique()), 6))
            sns.boxplot(data=df, x='Label', y=metric, color='#87CEEB')
            sns.stripplot(data=df, x='Label', y=metric, color='black', alpha=0.5, jitter=True)
            plt.title(f'Type{coating_type} 各模型{metric}按折分布', fontsize=14)
            plt.xlabel('模型(特征集/变体)')
            plt.ylabel(metric)
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig(f'review_out_v4/rolling_cv/Type{coating_type}_fold_boxplot_{metric}.png', dpi=300, bbox_inches='tight')
            plt.close()

            # 折线：随折号变化
            plt.figure(figsize=(12, 6))
            sns.lineplot(data=df, x='FoldIndex', y=metric, hue='Label', marker='o')
            plt.title(f'Type{coating_type} {metric} 随折号变化', fontsize=14)
            plt.xlabel('FoldIndex')
            plt.ylabel(metric)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.savefig(f'review_out_v4/rolling_cv/Type{coating_type}_fold_line_{metric}.png', dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"生成按折可视化失败({metric}) - Type{coating_type}: {str(e)}")


# ===================== 模型注册表与选择解释 =====================
def _append_registry(entry: dict):
    reg_path = 'review_out_v4/registry/model_registry.json'
    try:
        if os.path.exists(reg_path):
            try:
                with open(reg_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if not isinstance(data, list):
                    data = []
            except Exception:
                # 若历史文件损坏或非JSON，重置为列表
                data = []
        else:
            data = []
        data.append(entry)
        with open(reg_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"写入注册表失败: {str(e)}")


def save_model_and_register(coating_type: str, model_name: str, feature_set: str, model_variant: str, model_obj, feature_columns: list, fold_index: int, is_last_fold: bool, metrics_test: dict, train_start: str, train_end: str, test_start: str, test_end: str):
    try:
        # 保存模型
        model_tag = f"Type{coating_type}_{model_name.upper()}_{feature_set.capitalize()}_fold{fold_index}"
        model_path = f"review_out_v4/models/{model_tag}.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model_obj, f)

        # 保存特征列
        feat_path = f"review_out_v4/models/{model_tag}_features.json"
        with open(feat_path, 'w', encoding='utf-8') as f:
            json.dump(feature_columns, f, ensure_ascii=False, indent=2)

        # 准备可序列化的测试集指标（去除大体量与不可JSON序列化的字段）
        safe_metrics = {}
        try:
            for k, v in (metrics_test or {}).items():
                if k == 'y_pred':
                    continue
                # 转为原生Python数值或None
                if isinstance(v, (int, float)):
                    safe_metrics[k] = float(v)
                elif hasattr(v, 'item'):
                    # 处理 numpy 标量
                    try:
                        safe_metrics[k] = float(v.item())
                    except Exception:
                        continue
                else:
                    # 跳过无法安全序列化的对象
                    continue
        except Exception:
            safe_metrics = None

        # 注册表条目
        entry = {
            'coating_type': coating_type,
            'model': model_name.upper(),
            'feature_set': feature_set.lower(),
            'variant': model_variant,
            'fold': fold_index,
            'is_last_fold': is_last_fold,
            'metrics_test': safe_metrics,
            'model_path': model_path,
            'feature_columns_path': feat_path,
            'train_start': train_start,
            'train_end': train_end,
            'test_start': test_start,
            'test_end': test_end
        }
        _append_registry(entry)
        print(f"已保存并登记模型: {model_tag}")
    except Exception as e:
        print(f"保存/登记模型失败: {str(e)}")


def run_interpretation_from_selection(selection_path: str, merged_df: pd.DataFrame):
    try:
        with open(selection_path, 'r', encoding='utf-8') as f:
            sel = json.load(f)
    except Exception as e:
        print(f"读取选择文件失败: {str(e)}")
        return

    type_code = sel.get('Type')
    model = sel.get('Model', '').lower()
    feature_set = sel.get('FeatureSet', 'full').lower()
    variant = sel.get('Variant', 'standard')
    fold_spec = sel.get('Fold', 'last')
    interpret = sel.get('Interpret', ['shap', 'pdp'])
    scope = sel.get('InterpretScope', 'last_fold_test')
    fixed_range = sel.get('FixedRange', None)
    shap_cfg = sel.get('SHAP', {})
    pdp_cfg = sel.get('PDP', {})

    # 读取注册表
    reg_path = 'review_out_v4/registry/model_registry.json'
    if not os.path.exists(reg_path):
        print("未找到模型注册表，无法执行解释。请先完成训练评估。")
        return
    with open(reg_path, 'r', encoding='utf-8') as f:
        entries = json.load(f)
    # 过滤符合条件的条目
    cand = [e for e in entries if e.get('coating_type') == type_code and e.get('model', '').lower() == model and e.get('feature_set') == feature_set]
    if not cand:
        print("在注册表中未找到匹配的模型条目")
        return
    # 选择折
    if isinstance(fold_spec, int):
        picked = [e for e in cand if e.get('fold') == fold_spec]
        if not picked:
            print(f"未找到指定折: {fold_spec}")
            return
        entry = picked[-1]
    else:
        # 选择最后一折（is_last_fold=True）优先，否则选择最大fold
        last = [e for e in cand if e.get('is_last_fold')]
        if last:
            entry = last[-1]
        else:
            entry = max(cand, key=lambda x: x.get('fold', 0))

    model_path = entry.get('model_path')
    feat_path = entry.get('feature_columns_path')
    if not (os.path.exists(model_path) and os.path.exists(feat_path)):
        print("所选模型文件或特征列文件不存在，无法执行解释。")
        return

    with open(model_path, 'rb') as f:
        model_obj = pickle.load(f)
    with open(feat_path, 'r', encoding='utf-8') as f:
        feature_columns = json.load(f)

    # 构造解释数据集X_ref
    type_df = merged_df[merged_df['CoatingType'] == type_code].copy()
    # 选择范围
    if scope == 'fixed_range' and fixed_range:
        start = fixed_range.get('start_date')
        end = fixed_range.get('end_date')
        ref_df = type_df[(type_df['Timestamp'] >= start) & (type_df['Timestamp'] <= end)].copy()
    else:
        # 使用所选条目的折窗口
        train_start = entry.get('train_start')
        train_end = entry.get('train_end')
        test_start = entry.get('test_start')
        test_end = entry.get('test_end')
        # 兼容命名：last_fold_train/test 或 fold_train/test
        if scope in ['last_fold_train', 'fold_train']:
            ref_df = type_df[(type_df['Timestamp'] >= train_start) & (type_df['Timestamp'] <= train_end)].copy()
        else:  # 'last_fold_test' 或 'fold_test'
            ref_df = type_df[(type_df['Timestamp'] >= test_start) & (type_df['Timestamp'] <= test_end)].copy()

    if ref_df.empty:
        print("解释数据集为空，请检查选择范围")
        return

    X_ref = ref_df[feature_columns]

    # 执行SHAP
    if 'shap' in [s.lower() for s in interpret]:
        shap_values, shap_importance_df = perform_shap_analysis(model_obj, X_ref, model, type_code)
        generate_single_model_shap_plots(shap_values, X_ref, model, type_code, feature_set)

    # 执行PDP
    if 'pdp' in [s.lower() for s in interpret]:
        # 默认特征集（如未指定PDP参数）
        features_1d = pdp_cfg.get('features_1d')
        features_2d = pdp_cfg.get('features_2d')
        if not features_1d:
            if type_code == 'B':
                features_1d = ['radiation_squared', 'sunshine_duration (s)', 'effective_radiation_transmittance']
            elif type_code == 'C':
                features_1d = ['radiation_squared', 'sunshine_duration (s)', 'effective_radiation_transmittance', 'contact_angle']
            else:
                features_1d = feature_columns[:6]
        if not features_2d:
            if type_code == 'B':
                features_2d = [('radiation_squared', 'sunshine_duration (s)')]
            elif type_code == 'C':
                features_2d = [('radiation_squared', 'contact_angle')]
            else:
                features_2d = []
        plot_and_export_pdp(
            model_obj,
            X_ref,
            features_1d,
            features_2d,
            model,
            type_code,
            feature_set
        )

# ===================== PDP分析函数 (新增) =====================
def plot_and_export_pdp(model, X_train, features_1d, features_2d, model_name, coating_type, model_variant):
    """
    生成并保存一维和二维部分依赖图（PDP），并导出绘图数据。
    
    参数:
        model: 训练好的模型对象
        X_train: 训练特征数据
        features_1d: 一维PDP分析的特征列表
        features_2d: 二维PDP分析的特征对列表
        model_name: 模型名称
        coating_type: 涂层类型
        model_variant: 模型变体
    """
    print(f"生成PDP分析 - {model_name.upper()} Type{coating_type} ({model_variant.capitalize()})")
    
    try:
        # --- 1D PDP 分析 ---
        if features_1d:
            print(f"开始1D PDP分析，特征: {features_1d}")
            
            # 1. 计算一维PDP
            pdp_results_1d = partial_dependence(
                model, X_train, features_1d, kind="average", grid_resolution=50
            )
            
            # 2. 导出数据
            for i, feature in enumerate(features_1d):
                pdp_df = pd.DataFrame({
                    'feature_values': pdp_results_1d['grid_values'][i],
                    'partial_dependence': pdp_results_1d['average'][i]
                })
                # 清理特征名用于文件名
                clean_feature_name = feature.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
                output_path = f'review_out_v4/pdp_analysis/Type{coating_type}_{model_name}_{model_variant}_pdp_1d_{clean_feature_name}.csv'
                pdp_df.to_csv(output_path, index=False, float_format='%.6f')
                print(f"1D PDP数据已导出: {output_path}")

            # 3. 绘制图像
            display = PartialDependenceDisplay(
                pd_results=pdp_results_1d,
                features=[(i,) for i in range(len(features_1d))],
                feature_names=features_1d,
                target_idx=0
            )
            n_cols = 2
            n_rows = (len(features_1d) + n_cols - 1) // n_cols
            fig, ax = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 6 * n_rows), squeeze=False)
            display.plot(ax=ax, n_cols=n_cols, line_kw={"color": "blue", "linewidth": 2})
            fig.suptitle(f'Type{coating_type} {model_name.upper()} ({model_variant.capitalize()}) 1D Partial Dependence', fontsize=16)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            plt.savefig(f'review_out_v4/pdp_analysis/Type{coating_type}_{model_name}_{model_variant}_pdp_1d_plots.png', dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"1D PDP图表已保存")

        # --- 2D PDP 分析 ---
        if features_2d:
            print(f"开始2D PDP分析，特征对: {features_2d}")
            
            # 1. 转换特征名为索引
            feature_indices_2d = []
            for f1, f2 in features_2d:
                try:
                    idx1 = X_train.columns.get_loc(f1)
                    idx2 = X_train.columns.get_loc(f2)
                    feature_indices_2d.append((idx1, idx2))
                except KeyError as e:
                    print(f"警告：特征 {e} 不存在于训练数据中，跳过该特征对")
                    continue
            
            if not feature_indices_2d:
                print("没有有效的2D特征对，跳过2D PDP分析")
                return
            
            # 2. 计算二维PDP
            pdp_results_2d = partial_dependence(
                model, X_train, feature_indices_2d, kind="average", grid_resolution=25
            )

            # 3. 导出数据
            for i, (feat1, feat2) in enumerate(features_2d):
                if i >= len(pdp_results_2d['average']):
                    continue
                    
                pdp_values = pdp_results_2d['average'][i]
                grid_feat1 = pdp_results_2d['grid_values'][i][0]
                grid_feat2 = pdp_results_2d['grid_values'][i][1]
                
                # 创建DataFrame，行为feat2，列为feat1
                pdp_df = pd.DataFrame(pdp_values.T, index=grid_feat2, columns=grid_feat1)
                pdp_df.index.name = feat2
                pdp_df.columns.name = feat1
                
                # 清理特征名用于文件名
                clean_feat1 = feat1.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
                clean_feat2 = feat2.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
                output_path = f'review_out_v4/pdp_analysis/Type{coating_type}_{model_name}_{model_variant}_pdp_2d_{clean_feat1}_vs_{clean_feat2}.csv'
                pdp_df.to_csv(output_path, float_format='%.6f')
                print(f"2D PDP数据已导出: {output_path}")

            # 4. 绘制图像
            display = PartialDependenceDisplay(
                pd_results=pdp_results_2d,
                features=feature_indices_2d,
                feature_names=X_train.columns,
                target_idx=0
            )
            n_cols = 1  # 2D图通常较大，每行一个
            n_rows = len(feature_indices_2d)
            fig, ax = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 7 * n_rows), squeeze=False)
            display.plot(ax=ax, n_cols=n_cols)
            fig.suptitle(f'Type{coating_type} {model_name.upper()} ({model_variant.capitalize()}) 2D Partial Dependence', fontsize=16)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            plt.savefig(f'review_out_v4/pdp_analysis/Type{coating_type}_{model_name}_{model_variant}_pdp_2d_plots.png', dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"2D PDP图表已保存")
        
        print(f"PDP分析和数据导出完成 - {model_name.upper()} Type{coating_type} ({model_variant})")
        
    except Exception as e:
        print(f"PDP分析失败 - {model_name.upper()} Type{coating_type} ({model_variant}): {str(e)}")
        import traceback
        traceback.print_exc()

# ===================== 主要执行循环 =====================
all_metrics = []  # 用于汇总所有模型和涂层的评估指标
all_predictions_data = [] # 新增：用于存储所有测试集的预测数据
all_shap_results = {}  # 用于存储所有SHAP分析结果

# 确定要使用的模型 - 添加SVR
models_to_use = ['lgbm', 'rf']
if XGBOOST_AVAILABLE:
    models_to_use.append('xgb')
if SVR_AVAILABLE:
    models_to_use.append('svr')

active_robust_variants = ROBUST_LGBM_VARIANTS if ENABLE_ROBUST_LGBM_VARIANTS else []
if SMOKE_MODE or QUICK_MODE:
    # 冒烟/极简模式仅保留核心模型
    models_to_use = ['lgbm']
    active_robust_variants = []
else:
    models_to_use.extend([cfg['name'] for cfg in active_robust_variants])

print("将使用以下模型进行对比: " + ", ".join([format_model_label(m) for m in models_to_use]))

COATING_TYPES = ['B'] if (SMOKE_MODE or QUICK_MODE) else ['A', 'B', 'C']
for type_code in COATING_TYPES:
    print(f'\n===== 处理涂层Type{type_code} =====')
    time_range = coating_time_ranges[type_code]
    
    # 只保留当前涂层的数据
    type_df = merged_df[merged_df['CoatingType'] == type_code].copy()
    
    # ===================== 添加滞后特征 =====================
    print(f'Type{type_code} 开始添加滞后特征...')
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
    
    print(f'Type{type_code} 添加滞后特征完成')
    
    # 生成PVWatts基准全时段序列（一次计算）
    pvwatts_series = pvwatts_daily_ac(
        type_df[['Timestamp', 'shortwave_radiation_sum (MJ/m²)', 'temperature_2m_mean (°C)', 'sunshine_duration (s)']].copy(),
        SITE_PARAMS, SYSTEM_PARAMS
    )
    pv_df = pd.DataFrame({'Timestamp': type_df['Timestamp'].values, 'PVWatts_AC': pvwatts_series.values})
    pv_df.to_csv(f'review_out_v4/benchmarks/pvwatts/pvwatts_daily_predictions_Type{type_code}.csv', index=False, float_format='%.4f')

    if USE_WALK_FORWARD:
        # 生成滚动窗口
        windows = generate_walk_forward_windows(type_df, ROLL_TRAIN_DAYS, ROLL_TEST_DAYS, ROLL_STEP_DAYS)
        fold_rows = []

        # 特征列定义（与单次切分一致）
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
        reduced_feature_columns = sorted(list(set(base_features + periodic_time_features + lagged_features)))
        feature_sets = {'full': full_feature_columns, 'reduced': reduced_feature_columns}
        if SMOKE_MODE:
            feature_sets = {'reduced': reduced_feature_columns}

        print(f"Type{type_code} 滚动窗口数量: {len(windows)}")
        last_fold_idx = len(windows)
        for i, win in enumerate(windows, 1):
            train_df = type_df[(type_df['Timestamp'] >= win['train_start']) & (type_df['Timestamp'] <= win['train_end'])].copy()
            test_df = type_df[(type_df['Timestamp'] >= win['test_start']) & (type_df['Timestamp'] <= win['test_end'])].copy()
            if len(train_df) == 0 or len(test_df) == 0:
                continue

            y_true_test = test_df['Power'].reset_index(drop=True)

            # 评估基准：PVWatts
            try:
                y_pv_test = pvwatts_series.loc[test_df.index].reset_index(drop=True)
                pv_errors = y_pv_test - y_true_test
                pv_rmse = np.sqrt(mean_squared_error(y_true_test, y_pv_test))
                pv_range = float(np.max(y_true_test) - np.min(y_true_test)) if len(y_true_test) > 0 else np.nan
                pv_nrmse_range = (pv_rmse / pv_range) if (pv_range and pv_range != 0) else np.nan
                fold_rows.append({
                    'CoatingType': type_code, 'Model': format_model_label('pvwatts'), 'ModelVariant': 'Benchmark', 'Set': 'Test',
                    'FoldIndex': i, 'TrainStart': win['train_start'], 'TrainEnd': win['train_end'],
                    'TestStart': win['test_start'], 'TestEnd': win['test_end'],
                    'MSE_Power': mean_squared_error(y_true_test, y_pv_test),
                    'RMSE_Power': pv_rmse, 'nRMSE_range': pv_nrmse_range,
                    'MAE_Power': mean_absolute_error(y_true_test, y_pv_test), 'MBE_Power': float(np.mean(pv_errors)),
                    'R2_Power': r2_score(y_true_test, y_pv_test), 'Training_Time': 0.0
                })
            except Exception as e:
                print(f"PVWatts折评估失败 Type{type_code} 第{i}折: {str(e)}")

            # 评估基准：Persistence
            try:
                y_persist_test = test_df['previous_1day_power'].reset_index(drop=True)
                per_errors = y_persist_test - y_true_test
                per_rmse = np.sqrt(mean_squared_error(y_true_test, y_persist_test))
                per_range = float(np.max(y_true_test) - np.min(y_true_test)) if len(y_true_test) > 0 else np.nan
                per_nrmse_range = (per_rmse / per_range) if (per_range and per_range != 0) else np.nan
                fold_rows.append({
                    'CoatingType': type_code, 'Model': format_model_label('persistence'), 'ModelVariant': 'Benchmark', 'Set': 'Test',
                    'FoldIndex': i, 'TrainStart': win['train_start'], 'TrainEnd': win['train_end'],
                    'TestStart': win['test_start'], 'TestEnd': win['test_end'],
                    'MSE_Power': mean_squared_error(y_true_test, y_persist_test),
                    'RMSE_Power': per_rmse, 'nRMSE_range': per_nrmse_range,
                    'MAE_Power': mean_absolute_error(y_true_test, y_persist_test), 'MBE_Power': float(np.mean(per_errors)),
                    'R2_Power': r2_score(y_true_test, y_persist_test), 'Training_Time': 0.0
                })
            except Exception as e:
                print(f"Persistence折评估失败 Type{type_code} 第{i}折: {str(e)}")

            # 训练并评估各学习模型（不做SHAP/PDP以加速）
            for model_variant, feature_columns in feature_sets.items():
                missing_features = [col for col in feature_columns if col not in train_df.columns]
                if missing_features:
                    feature_columns = [col for col in feature_columns if col in train_df.columns]
                X_train = train_df[feature_columns]
                y_train = train_df['Power']
                X_test = test_df[feature_columns]
                y_test = y_true_test

                models = {}
                training_times = {}
                lgbm_categorical = ['weather_code (wmo code)'] if 'weather_code (wmo code)' in feature_columns else 'auto'

                # LightGBM（标准）
                start_t = time.time()
                models['lgbm'] = train_lightgbm_model(
                    X_train, y_train, X_test, y_test, type_code,
                    categorical_features=lgbm_categorical,
                    variant_name='lgbm',
                    feature_set=model_variant
                )
                training_times['lgbm'] = time.time() - start_t
                tr_res, te_res = evaluate_model_comprehensive(models['lgbm'], X_train, y_train, X_test, y_test, 'lgbm')
                if te_res is not None:
                    fold_rows.append({
                        'CoatingType': type_code, 'Model': format_model_label('lgbm'), 'ModelVariant': model_variant.capitalize(), 'Set': 'Test',
                        'FoldIndex': i, 'TrainStart': win['train_start'], 'TrainEnd': win['train_end'],
                        'TestStart': win['test_start'], 'TestEnd': win['test_end'],
                        'MSE_Power': te_res['MSE'], 'RMSE_Power': te_res['RMSE'], 'nRMSE_range': te_res.get('nRMSE_range', np.nan),
                        'MAE_Power': te_res['MAE'], 'MBE_Power': te_res['MBE'], 'R2_Power': te_res['R2'], 'Training_Time': training_times['lgbm']
                    })
                    save_model_and_register(
                        type_code, 'lgbm', model_variant, 'standard', models['lgbm'],
                        list(X_train.columns), i, i == last_fold_idx, te_res,
                        win['train_start'], win['train_end'], win['test_start'], win['test_end']
                    )
                    # 仅在最后一折生成分工况误差分析产物，避免多次覆盖
                    if i == last_fold_idx:
                        test_reference_df = test_df.reset_index(drop=True)
                        generate_regime_error_analysis(
                            y_true_test, te_res['y_pred'], test_reference_df, 'lgbm', type_code, model_variant
                        )

                # LightGBM鲁棒变体
                for robust_cfg in active_robust_variants:
                    variant_name = robust_cfg['name']
                    start_t = time.time()
                    models[variant_name] = train_lightgbm_model(
                        X_train, y_train, X_test, y_test, type_code,
                        categorical_features=lgbm_categorical,
                        variant_name=variant_name,
                        objective_config=robust_cfg,
                        feature_set=model_variant
                    )
                    training_times[variant_name] = time.time() - start_t
                    tr_res, te_res = evaluate_model_comprehensive(models[variant_name], X_train, y_train, X_test, y_test, variant_name)
                    if te_res is not None:
                        fold_rows.append({
                            'CoatingType': type_code, 'Model': format_model_label(variant_name), 'ModelVariant': model_variant.capitalize(), 'Set': 'Test',
                            'FoldIndex': i, 'TrainStart': win['train_start'], 'TrainEnd': win['train_end'],
                            'TestStart': win['test_start'], 'TestEnd': win['test_end'],
                            'MSE_Power': te_res['MSE'], 'RMSE_Power': te_res['RMSE'], 'nRMSE_range': te_res.get('nRMSE_range', np.nan),
                            'MAE_Power': te_res['MAE'], 'MBE_Power': te_res['MBE'], 'R2_Power': te_res['R2'], 'Training_Time': training_times[variant_name]
                        })
                        registry_variant = variant_name.replace('lgbm_', '') if variant_name != 'lgbm' else 'standard'
                        save_model_and_register(
                            type_code, variant_name, model_variant, registry_variant, models[variant_name],
                            list(X_train.columns), i, i == last_fold_idx, te_res,
                            win['train_start'], win['train_end'], win['test_start'], win['test_end']
                        )
                        if i == last_fold_idx:
                            test_reference_df = test_df.reset_index(drop=True)
                            generate_regime_error_analysis(
                                y_true_test, te_res['y_pred'], test_reference_df, variant_name, type_code, model_variant
                            )

                # Random Forest
                start_t = time.time()
                models['rf'] = train_random_forest_model(X_train, y_train, X_test, y_test, type_code, model_variant)
                training_times['rf'] = time.time() - start_t
                tr_res, te_res = evaluate_model_comprehensive(models['rf'], X_train, y_train, X_test, y_test, 'rf')
                if te_res is not None:
                    fold_rows.append({
                        'CoatingType': type_code, 'Model': format_model_label('rf'), 'ModelVariant': model_variant.capitalize(), 'Set': 'Test',
                        'FoldIndex': i, 'TrainStart': win['train_start'], 'TrainEnd': win['train_end'],
                        'TestStart': win['test_start'], 'TestEnd': win['test_end'],
                        'MSE_Power': te_res['MSE'], 'RMSE_Power': te_res['RMSE'], 'nRMSE_range': te_res.get('nRMSE_range', np.nan),
                        'MAE_Power': te_res['MAE'], 'MBE_Power': te_res['MBE'], 'R2_Power': te_res['R2'], 'Training_Time': training_times['rf']
                    })
                    save_model_and_register(type_code, 'rf', model_variant, 'standard', models['rf'], list(X_train.columns), i, i == last_fold_idx, te_res, win['train_start'], win['train_end'], win['test_start'], win['test_end'])
                    if i == last_fold_idx:
                        test_reference_df = test_df.reset_index(drop=True)
                        generate_regime_error_analysis(
                            y_true_test, te_res['y_pred'], test_reference_df, 'rf', type_code, model_variant
                        )

                # XGBoost（若可用）
                if XGBOOST_AVAILABLE:
                    start_t = time.time()
                    models['xgb'] = train_xgboost_model(X_train, y_train, X_test, y_test, type_code, model_variant)
                    training_times['xgb'] = time.time() - start_t
                    tr_res, te_res = evaluate_model_comprehensive(models['xgb'], X_train, y_train, X_test, y_test, 'xgb')
                    if te_res is not None:
                        fold_rows.append({
                            'CoatingType': type_code, 'Model': format_model_label('xgb'), 'ModelVariant': model_variant.capitalize(), 'Set': 'Test',
                            'FoldIndex': i, 'TrainStart': win['train_start'], 'TrainEnd': win['train_end'],
                            'TestStart': win['test_start'], 'TestEnd': win['test_end'],
                            'MSE_Power': te_res['MSE'], 'RMSE_Power': te_res['RMSE'], 'nRMSE_range': te_res.get('nRMSE_range', np.nan),
                            'MAE_Power': te_res['MAE'], 'MBE_Power': te_res['MBE'], 'R2_Power': te_res['R2'], 'Training_Time': training_times['xgb']
                        })
                        save_model_and_register(type_code, 'xgb', model_variant, 'standard', models['xgb'], list(X_train.columns), i, i == last_fold_idx, te_res, win['train_start'], win['train_end'], win['test_start'], win['test_end'])
                        if i == last_fold_idx:
                            test_reference_df = test_df.reset_index(drop=True)
                            generate_regime_error_analysis(
                                y_true_test, te_res['y_pred'], test_reference_df, 'xgb', type_code, model_variant
                            )

                # SVR（若可用）
                if SVR_AVAILABLE:
                    start_t = time.time()
                    models['svr'] = train_svr_model(X_train, y_train, X_test, y_test, type_code, model_variant)
                    training_times['svr'] = time.time() - start_t
                    tr_res, te_res = evaluate_model_comprehensive(models['svr'], X_train, y_train, X_test, y_test, 'svr')
                    if te_res is not None:
                        fold_rows.append({
                        'CoatingType': type_code, 'Model': format_model_label('svr'), 'ModelVariant': model_variant.capitalize(), 'Set': 'Test',
                            'FoldIndex': i, 'TrainStart': win['train_start'], 'TrainEnd': win['train_end'],
                            'TestStart': win['test_start'], 'TestEnd': win['test_end'],
                            'MSE_Power': te_res['MSE'], 'RMSE_Power': te_res['RMSE'], 'nRMSE_range': te_res.get('nRMSE_range', np.nan),
                            'MAE_Power': te_res['MAE'], 'MBE_Power': te_res['MBE'], 'R2_Power': te_res['R2'], 'Training_Time': training_times['svr']
                        })
                        save_model_and_register(type_code, 'svr', model_variant, 'standard', models['svr'], list(X_train.columns), i, i == last_fold_idx, te_res, win['train_start'], win['train_end'], win['test_start'], win['test_end'])
                        if i == last_fold_idx:
                            test_reference_df = test_df.reset_index(drop=True)
                            generate_regime_error_analysis(
                                y_true_test, te_res['y_pred'], test_reference_df, 'svr', type_code, model_variant
                            )

        # 导出折叠明细与汇总
        fold_df = pd.DataFrame(fold_rows)
        if not fold_df.empty:
            out_path = f'review_out_v4/rolling_cv/Type{type_code}_fold_scores.csv'
            fold_df.to_csv(out_path, index=False, float_format='%.4f')
            # 汇总：按模型与变体聚合均值与标准差
            agg_cols = ['RMSE_Power', 'MAE_Power', 'R2_Power', 'nRMSE_range']
            mean_df = fold_df.groupby(['Model', 'ModelVariant', 'Set'])[[c for c in agg_cols]].mean().reset_index()
            std_df = fold_df.groupby(['Model', 'ModelVariant', 'Set'])[[c for c in agg_cols]].std(ddof=0).reset_index()
            # 合并为单表（列名带 _mean/_std）
            summary = mean_df.copy()
            for col in agg_cols:
                summary.rename(columns={col: f'{col}_mean'}, inplace=True)
            for col in agg_cols:
                summary[f'{col}_std'] = std_df[col]
            summary.to_csv(f'review_out_v4/rolling_cv/Type{type_code}_scores_summary.csv', index=False, float_format='%.4f')
            # 生成按折可视化图
            plot_rolling_fold_visuals(fold_df, type_code)
        # 跳过单次固定切分逻辑
        continue
    
    # 训练/测试集划分（非滚动模式）
    if QUICK_MODE:
        ts_series = pd.to_datetime(type_df['Timestamp'])
        max_day = ts_series.max().normalize()
        test_end_dt = max_day
        test_start_dt = test_end_dt - pd.Timedelta(days=6)
        train_end_dt = test_start_dt - pd.Timedelta(days=1)
        train_start_dt = train_end_dt - pd.Timedelta(days=119)
        train_df = type_df[(type_df['Timestamp'] >= train_start_dt.strftime('%Y/%m/%d')) & (type_df['Timestamp'] <= train_end_dt.strftime('%Y/%m/%d'))].copy()
        test_df = type_df[(type_df['Timestamp'] >= test_start_dt.strftime('%Y/%m/%d')) & (type_df['Timestamp'] <= test_end_dt.strftime('%Y/%m/%d'))].copy()
        print(f"[极简超快] Type{type_code} 训练: {train_start_dt.date()}~{train_end_dt.date()} 测试: {test_start_dt.date()}~{test_end_dt.date()}")
    else:
        train_df = type_df[(type_df['Timestamp'] >= time_range['train_start']) & (type_df['Timestamp'] <= time_range['train_end'])].copy()
        test_df = type_df[(type_df['Timestamp'] >= time_range['test_start']) & (type_df['Timestamp'] <= time_range['test_end'])].copy()

    # ===================== 基准模型：PVWatts 与 Persistence（非滚动） =====================
    # 与测试集对齐并记录指标/图表，用于 benchmark_comparison
    try:
        y_true_test_single = test_df['Power'].reset_index(drop=True)
        # PVWatts
        y_pv_test_single = pvwatts_series.loc[test_df.index].reset_index(drop=True)
        pv_errors = y_pv_test_single - y_true_test_single
        pv_rmse = np.sqrt(mean_squared_error(y_true_test_single, y_pv_test_single))
        pv_range = float(np.max(y_true_test_single) - np.min(y_true_test_single)) if len(y_true_test_single) > 0 else np.nan
        pv_nrmse_range = (pv_rmse / pv_range) if (pv_range and pv_range != 0) else np.nan
        pv_metrics_test_single = {
            'CoatingType': type_code,
            'Model': format_model_label('pvwatts'),
            'ModelVariant': 'Benchmark',
            'Set': 'Test',
            'MSE_Power': mean_squared_error(y_true_test_single, y_pv_test_single),
            'RMSE_Power': pv_rmse,
            'nRMSE_range': pv_nrmse_range,
            'MAE_Power': mean_absolute_error(y_true_test_single, y_pv_test_single),
            'MBE_Power': float(np.mean(pv_errors)),
            'R2_Power': r2_score(y_true_test_single, y_pv_test_single),
            'Training_Time': 0.0
        }
        all_metrics.append(pv_metrics_test_single)
        pd.DataFrame([pv_metrics_test_single]).to_csv(
            f'review_out_v4/benchmarks/pvwatts/Type{type_code}_pvwatts_test_scores.csv', index=False, float_format='%.4f'
        )
        # 对比图
        plt.figure(figsize=(12, 6))
        plt.plot(y_true_test_single.values, label='实际值', color='black')
        plt.plot(y_pv_test_single.values, label=f'{format_model_label("pvwatts")}预测', color='purple')
        plt.title(f'Type{type_code} PVWatts vs 实际 (测试集)')
        plt.xlabel('样本索引')
        plt.ylabel('日AC能量 (kWh)')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f'review_out_v4/benchmarks/pvwatts/Type{type_code}_PVWatts_vs_Actual_test.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Persistence
        y_persist_test_single = test_df['previous_1day_power'].reset_index(drop=True)
        per_errors = y_persist_test_single - y_true_test_single
        per_rmse = np.sqrt(mean_squared_error(y_true_test_single, y_persist_test_single))
        per_range = float(np.max(y_true_test_single) - np.min(y_true_test_single)) if len(y_true_test_single) > 0 else np.nan
        per_nrmse_range = (per_rmse / per_range) if (per_range and per_range != 0) else np.nan
        per_metrics_test_single = {
            'CoatingType': type_code,
            'Model': format_model_label('persistence'),
            'ModelVariant': 'Benchmark',
            'Set': 'Test',
            'MSE_Power': mean_squared_error(y_true_test_single, y_persist_test_single),
            'RMSE_Power': per_rmse,
            'nRMSE_range': per_nrmse_range,
            'MAE_Power': mean_absolute_error(y_true_test_single, y_persist_test_single),
            'MBE_Power': float(np.mean(per_errors)),
            'R2_Power': r2_score(y_true_test_single, y_persist_test_single),
            'Training_Time': 0.0
        }
        all_metrics.append(per_metrics_test_single)
        pd.DataFrame([per_metrics_test_single]).to_csv(
            f'review_out_v4/benchmarks/persistence/Type{type_code}_persistence_test_scores.csv', index=False, float_format='%.4f'
        )
    except Exception as e:
        print(f"单次切分基准计算失败 - Type{type_code}: {str(e)}")

    # 特征列定义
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
    
    # 定义完整特征集和基线特征集
    full_feature_columns = sorted(list(set(base_features + material_features + periodic_time_features + lagged_features)))
    reduced_feature_columns = sorted(list(set(base_features + periodic_time_features + lagged_features)))

    feature_sets = {
        'full': full_feature_columns,
        'reduced': reduced_feature_columns
    }
    if SMOKE_MODE or QUICK_MODE:
        feature_sets = {'reduced': reduced_feature_columns}
    
    y_train_base = train_df['Power']
    y_test_base = test_df['Power'].reset_index(drop=True)

        # 为完整特征和精简特征进行循环
    for model_variant, feature_columns in feature_sets.items():
        print(f'\n--- 开始处理: Type{type_code}, 模型类型: {model_variant.upper()} ---')

        # 检查特征是否存在
        missing_features = [col for col in feature_columns if col not in train_df.columns]
        if missing_features:
            print(f"警告：以下特征在数据框中不存在: {missing_features}")
            feature_columns = [col for col in feature_columns if col in train_df.columns]
        
        X_train = train_df[feature_columns]
        y_train = y_train_base
        X_test = test_df[feature_columns]
        y_test = y_test_base
        test_reference_df = test_df.reset_index(drop=True)
        
        print(f"Type{type_code} ({model_variant}) 特征数量: {len(feature_columns)}")
        print(f"Type{type_code} ({model_variant}) 训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
        
        # ===================== 训练所有模型 =====================
        models = {}
        train_results = {}
        test_results = {}
        training_times = {}

        # 确定LightGBM的分类特征
        lgbm_categorical_features = ['weather_code (wmo code)']
        if 'CoatingTypeEncoded' in feature_columns:
            lgbm_categorical_features.append('CoatingTypeEncoded')
        
        # 训练LightGBM
        start_train_time = time.time()
        models['lgbm'] = train_lightgbm_model(
            X_train, y_train, X_test, y_test, type_code,
            categorical_features=lgbm_categorical_features,
            variant_name='lgbm',
            feature_set=model_variant
        )
        training_times['lgbm'] = time.time() - start_train_time
        train_results['lgbm'], test_results['lgbm'] = evaluate_model_comprehensive(models['lgbm'], X_train, y_train, X_test, y_test, 'lgbm')
        
        # 训练LightGBM鲁棒变体
        for robust_cfg in active_robust_variants:
            variant_name = robust_cfg['name']
            start_train_time = time.time()
            models[variant_name] = train_lightgbm_model(
                X_train, y_train, X_test, y_test, type_code,
                categorical_features=lgbm_categorical_features,
                variant_name=variant_name,
                objective_config=robust_cfg,
                feature_set=model_variant
            )
            training_times[variant_name] = time.time() - start_train_time
            train_results[variant_name], test_results[variant_name] = evaluate_model_comprehensive(
                models[variant_name], X_train, y_train, X_test, y_test, variant_name
            )
        
        # 训练Random Forest
        start_train_time = time.time()
        models['rf'] = train_random_forest_model(X_train, y_train, X_test, y_test, type_code, model_variant)
        training_times['rf'] = time.time() - start_train_time
        train_results['rf'], test_results['rf'] = evaluate_model_comprehensive(models['rf'], X_train, y_train, X_test, y_test, 'rf')
        
        # 训练XGBoost（如果可用）
        if XGBOOST_AVAILABLE:
            start_train_time = time.time()
            models['xgb'] = train_xgboost_model(X_train, y_train, X_test, y_test, type_code, model_variant)
            training_times['xgb'] = time.time() - start_train_time
            train_results['xgb'], test_results['xgb'] = evaluate_model_comprehensive(models['xgb'], X_train, y_train, X_test, y_test, 'xgb')
        else:
            models['xgb'] = None
            train_results['xgb'] = None
            test_results['xgb'] = None
            training_times['xgb'] = 0
        
        # 训练SVR（如果可用）
        if SVR_AVAILABLE:
            start_train_time = time.time()
            models['svr'] = train_svr_model(X_train, y_train, X_test, y_test, type_code, model_variant)
            training_times['svr'] = time.time() - start_train_time
            train_results['svr'], test_results['svr'] = evaluate_model_comprehensive(models['svr'], X_train, y_train, X_test, y_test, 'svr')
        else:
            models['svr'] = None
            train_results['svr'] = None
            test_results['svr'] = None
            training_times['svr'] = 0
        
        # ===================== SHAP分析 =====================
        shap_results = {}
        importance_results = {}
        
        for model_name in models_to_use:
            model = models.get(model_name)
            if model is None:
                shap_results[model_name] = None
                importance_results[model_name] = None
                continue

            shap_values = None
            shap_importance_df = None
            if model_name in SHAP_SUPPORTED_MODELS:
                shap_values, shap_importance_df = perform_shap_analysis(model, X_test, model_name, type_code)
            else:
                print(f"跳过{format_model_label(model_name)} SHAP分析（当前配置不支持或已禁用）")
            
            native_importance = extract_feature_importance(model, model_name)
            if native_importance is not None:
                native_importance_df = pd.DataFrame({
                    'Feature': X_test.columns,
                    'Native_Importance': native_importance
                }).sort_values(by='Native_Importance', ascending=False)
            else:
                native_importance_df = None
            
            shap_results[model_name] = shap_values
            importance_results[model_name] = {
                'shap_importance': shap_importance_df,
                'native_importance': native_importance_df
            }
            
            if shap_values is not None:
                generate_single_model_shap_plots(shap_values, X_test, model_name, type_code, model_variant)

        # 存储当前涂层的SHAP结果
        # 注意：这里会覆盖，但分析是独立的，所以没问题
        all_shap_results[f'{type_code}_{model_variant}'] = {
            'shap_values': shap_results,
            'importance': importance_results,
            'X_test': X_test
        }
        
        # ===================== 生成对比图表 =====================
        # 多模型预测对比图
        plot_model_predictions(test_results, y_test, type_code, model_variant)
        
        # 特征重要性对比图
        plot_feature_importance_comparison(importance_results, type_code, model_variant)
        
        # ===================== 保存评估结果 =====================
        for model_name in models_to_use:
            result_train = train_results[model_name]
            result_test = test_results[model_name]
            
            if result_test is not None:
                metrics_test = {
                    'CoatingType': type_code,
                    'Model': format_model_label(model_name),
                    'ModelVariant': model_variant.capitalize(),
                    'Set': 'Test',
                    'MSE_Power': result_test['MSE'],
                    'RMSE_Power': result_test['RMSE'],
                    'nRMSE_range': result_test.get('nRMSE_range', np.nan),
                    'MAE_Power': result_test['MAE'],
                    'MBE_Power': result_test['MBE'],
                    'R2_Power': result_test['R2'],
                    'Training_Time': training_times[model_name]
                }
                all_metrics.append(metrics_test)
                pd.DataFrame([metrics_test]).to_csv(
                    f'review_out_v4/model_comparison/Type{type_code}_{model_name}_{model_variant}_test_scores.csv', 
                    index=False, float_format='%.4f')
                
                # 新增：收集测试集的预测数据
                temp_pred_df = pd.DataFrame({
                    'Actual_Power': y_test,
                    'Predicted_Power': result_test['y_pred']
                })
                temp_pred_df['CoatingType'] = type_code
                temp_pred_df['Model'] = format_model_label(model_name)
                temp_pred_df['ModelVariant'] = model_variant.capitalize()
                temp_pred_df['Sample_Index'] = y_test.index
                all_predictions_data.append(temp_pred_df)
                
                # 分工况误差分析（仅测试集）
                generate_regime_error_analysis(
                    y_test, result_test['y_pred'], test_reference_df, model_name, type_code, model_variant
                )
            
            if result_train is not None:
                metrics_train = {
                    'CoatingType': type_code,
                    'Model': format_model_label(model_name),
                    'ModelVariant': model_variant.capitalize(),
                    'Set': 'Train',
                    'MSE_Power': result_train['MSE'],
                    'RMSE_Power': result_train['RMSE'],
                    'nRMSE_range': result_train.get('nRMSE_range', np.nan),
                    'MAE_Power': result_train['MAE'],
                    'MBE_Power': result_train['MBE'],
                    'R2_Power': result_train['R2'],
                    'Training_Time': training_times[model_name]
                }
                all_metrics.append(metrics_train)
                pd.DataFrame([metrics_train]).to_csv(
                    f'review_out_v4/model_comparison/Type{type_code}_{model_name}_{model_variant}_train_scores.csv', 
                    index=False, float_format='%.4f')

            # 保存特征重要性
            importance_data = importance_results[model_name]
            if importance_data:
                if importance_data['shap_importance'] is not None:
                    importance_data['shap_importance'].to_csv(
                        f'review_out_v4/feature_importance/Type{type_code}_{model_name}_{model_variant}_shap_importance.csv', 
                        index=False, float_format='%.4f')
                if importance_data['native_importance'] is not None:
                    importance_data['native_importance'].to_csv(
                        f'review_out_v4/feature_importance/Type{type_code}_{model_name}_{model_variant}_native_importance.csv', 
                        index=False, float_format='%.4f')

        # ===================== 线性回归分析 =====================
        for model_name in models_to_use:
            current_shap_values = all_shap_results[f'{type_code}_{model_variant}']['shap_values'].get(model_name)
            generate_comprehensive_analysis(
                train_results.get(model_name),
                test_results.get(model_name),
                model_name,
                type_code,
                y_train,
                y_test,
                current_shap_values,
                X_test,
                model_variant
            )

        # ===================== PDP分析 (新增) =====================
        if model_variant == 'full':  # 只对全特征模型进行分析
            model_to_analyze = models.get('lgbm')
            if model_to_analyze:
                if type_code == 'B':
                    pdp_features_1d = ['radiation_squared', 'sunshine_duration (s)', 'effective_radiation_transmittance']
                    pdp_features_2d = [('radiation_squared', 'sunshine_duration (s)')]
                    plot_and_export_pdp(model_to_analyze, X_train, pdp_features_1d, pdp_features_2d, 'lgbm', type_code, model_variant)
                
                elif type_code == 'C':
                    pdp_features_1d = ['radiation_squared', 'sunshine_duration (s)', 'effective_radiation_transmittance', 'contact_angle']
                    pdp_features_2d = [('radiation_squared', 'contact_angle')]
                    plot_and_export_pdp(model_to_analyze, X_train, pdp_features_1d, pdp_features_2d, 'lgbm', type_code, model_variant)

# ===================== 生成综合分析报告（仅非滚动模式） =====================
if not USE_WALK_FORWARD:
    print('\n===== 生成综合分析报告 =====')

    # 新增：保存所有模型的预测值与实际值
    if all_predictions_data:
        predictions_df = pd.concat(all_predictions_data, ignore_index=True)
        
        # 调整列顺序以便阅读
        column_order = ['CoatingType', 'Model', 'ModelVariant', 'Sample_Index', 'Actual_Power', 'Predicted_Power']
        predictions_df = predictions_df[column_order]
        
        output_path = 'review_out_v4/model_comparison/all_models_test_predictions.csv'
        predictions_df.to_csv(output_path, index=False, float_format='%.4f')
        print(f"成功导出所有模型在测试集上的预测值与实际值到 {output_path}")

    # 保存所有模型评估指标汇总
    all_metrics_df = pd.DataFrame(all_metrics)
    all_metrics_df.to_csv('review_out_v4/model_comparison/all_four_models_performance_summary.csv', 
                          index=False, float_format='%.4f')

    # 生成特征子集对比图与基准对比图
    for type_code in ['A', 'B', 'C']:
        plot_baseline_comparison(all_metrics_df, type_code)
        plot_benchmark_comparison(all_metrics_df, type_code)

# 解析选择文件，执行解释（可选）
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--selection-file', type=str, default=None)
args, _ = parser.parse_known_args()
if args.selection_file and os.path.exists(args.selection_file):
    print(f"检测到选择文件：{args.selection_file}，开始执行SHAP/PDP解释阶段…")
    try:
        # merged_df 在脚本前部已构建完成
        run_interpretation_from_selection(args.selection_file, merged_df)
    except Exception as e:
        print(f"解释阶段执行失败：{str(e)}")

    # 生成性能对比表
    print("\n===================== 四模型性能对比 (完整 vs. 精简) =====================")
    print("涂层类型 | 模型    | 模型变体   | 数据集 | RMSE     | R²      | MAE     | 训练时间(s)")
    print("--------|---------|------------|--------|----------|---------|---------|----------")

    for _, row in all_metrics_df.iterrows():
        print(f"{row['CoatingType']}      | {row['Model']:<7} | {row['ModelVariant']:<10} | {row['Set']:<6} | {row['RMSE_Power']:.4f} | {row['R2_Power']:.4f} | {row['MAE_Power']:.4f} | {row['Training_Time']:.2f}")

    # 计算模型平均性能
    if len(all_metrics_df) > 0:
        model_avg_performance = all_metrics_df.groupby(['Model', 'ModelVariant', 'Set']).agg({
            'RMSE_Power': 'mean',
            'R2_Power': 'mean',
            'MAE_Power': 'mean',
            'Training_Time': 'mean'
        }).round(4)

        print(f"\n===================== 四模型平均性能 (完整 vs. 精简) =====================")
        print(model_avg_performance)

        # 保存平均性能
        model_avg_performance.to_csv('review_out_v4/model_comparison/four_model_average_performance.csv', 
                                     float_format='%.4f')

# 保存优化的超参数
if ENABLE_HYPERPARAMETER_OPTIMIZATION and HYPEROPT_AVAILABLE:
    param_manager.save_optimized_params()
    optimized_count = len(param_manager.optimized_params_cache)
    if optimized_count > 0:
                print(f"\n[SUCCESS] 已保存 {optimized_count} 组优化参数")
    else:
        print("\n※ 未进行超参数优化（可能使用了缓存参数）")

# 记录总运行时间
end_time = time.time()
print(f"\n程序运行总耗时: {end_time - start_time:.2f} 秒")
print("四模型对比分析完成！")
print(f"结果保存在 review_out_v4/ 目录中")
print("包含以下分析图表：")
print("- 模型预测对比图 (model_comparison/)")
print("- 特征重要性对比图 (feature_importance/)")
print("- SHAP分析图表 (shap_analysis/)")
print("- 线性回归散点图 (linear_regression/)")
print("- SHAP特征影响热力图 (shap_heatmaps/)")
print("- 预测/实际比值分布图 (ratio_analysis/)")
print("- 特征子集对比图 (feature_set_comparison/) [兼容: baseline_comparison/]")
print("- 部分依赖图 (PDP) 分析及数据 (pdp_analysis/)")
print(f"包含模型: {', '.join([m.upper() for m in models_to_use])}") 
