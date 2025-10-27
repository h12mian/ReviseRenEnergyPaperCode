"""
智能增量超参数优化系统
采用分层优化 + 智能选择 + 并行加速的组合策略
"""

import optuna
import numpy as np
import pandas as pd
import time
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# ===================== 优化配置 =====================
HYPEROPT_CONFIG = {
    'enable_optimization': True,
    'models_to_optimize': ['lgbm', 'xgb', 'rf', 'svr'],
    'coatings_to_optimize': ['A', 'B', 'C'],
    'feature_sets': ['full', 'reduced'],
    'lgbm_trials': 50,
    'xgb_trials': 30,
    'rf_grid_size': 40,
    'svr_grid_size': 30,
    'parallel_jobs': 4,
    'sample_ratio': 0.7,  # 使用70%数据进行优化
    'save_results': True,
    'verbose': True,
    'random_seed': 42
}

# ===================== 参数搜索空间定义 =====================
def get_lgbm_search_space(trial):
    """LightGBM参数搜索空间"""
    return {
        'objective': 'rmse',
        'verbose': -1,
        'random_state': HYPEROPT_CONFIG['random_seed'],
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'n_estimators': trial.suggest_int('n_estimators', 500, 3000),
        'max_depth': trial.suggest_int('max_depth', 4, 15),
        'num_leaves': trial.suggest_int('num_leaves', 10, 100),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 1.0)
    }

def get_xgb_search_space(trial):
    """XGBoost参数搜索空间"""
    return {
        'objective': 'reg:squarederror',
        'random_state': HYPEROPT_CONFIG['random_seed'],
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'n_estimators': trial.suggest_int('n_estimators', 500, 2500),
        'max_depth': trial.suggest_int('max_depth', 4, 12),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 1.0),
        'tree_method': 'hist',
        'eval_metric': 'rmse'
    }

def get_rf_param_grid():
    """Random Forest参数网格"""
    return {
        'n_estimators': [100, 300, 500, 800],
        'max_depth': [10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', 0.7],
        'random_state': [HYPEROPT_CONFIG['random_seed']],
        'n_jobs': [-1],
        'oob_score': [True]
    }

def get_svr_param_grid():
    """SVR参数网格"""
    return {
        'kernel': ['rbf'],
        'C': [0.1, 1, 10, 100, 1000],
        'epsilon': [0.01, 0.1, 0.2, 0.5],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
        'cache_size': [200],
        'max_iter': [-1]
    }

# ===================== 数据采样工具 =====================
def sample_data_for_optimization(X_train, y_train, sample_ratio=0.7):
    """为超参数优化采样数据以加速计算"""
    if sample_ratio >= 1.0:
        return X_train, y_train
    
    sample_size = int(len(X_train) * sample_ratio)
    X_sample, _, y_sample, _ = train_test_split(
        X_train, y_train, 
        train_size=sample_size,
        random_state=HYPEROPT_CONFIG['random_seed'],
        stratify=None
    )
    return X_sample, y_sample

# ===================== 模型优化函数 =====================
class ModelOptimizer:
    def __init__(self, config=None):
        self.config = config or HYPEROPT_CONFIG
        self.optimization_results = {}
        
    def optimize_lgbm(self, X_train, y_train, X_val, y_val, coating_type, feature_set):
        """优化LightGBM模型"""
        print(f"开始优化LGBM - Type{coating_type} ({feature_set})")
        
        # 数据采样加速
        X_sample, y_sample = sample_data_for_optimization(
            X_train, y_train, self.config['sample_ratio']
        )
        
        def objective(trial):
            params = get_lgbm_search_space(trial)
            
            try:
                model = lgb.LGBMRegressor(**params)
                model.fit(
                    X_sample, y_sample,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
                )
                
                y_pred = model.predict(X_val)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                return rmse
                
            except Exception as e:
                print(f"LGBM优化试验失败: {e}")
                return float('inf')
        
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=self.config['lgbm_trials'])
        
        best_params = study.best_params
        best_params.update({
            'objective': 'rmse',
            'verbose': -1,
            'random_state': self.config['random_seed']
        })
        
        print(f"LGBM最佳RMSE: {study.best_value:.4f}")
        return best_params

    def optimize_xgboost(self, X_train, y_train, X_val, y_val, coating_type, feature_set):
        """优化XGBoost模型"""
        if not XGBOOST_AVAILABLE:
            print("XGBoost不可用，跳过优化")
            return None
            
        print(f"开始优化XGBoost - Type{coating_type} ({feature_set})")
        
        # 数据采样加速
        X_sample, y_sample = sample_data_for_optimization(
            X_train, y_train, self.config['sample_ratio']
        )
        
        def objective(trial):
            params = get_xgb_search_space(trial)
            
            try:
                model = xgb.XGBRegressor(**params)
                model.fit(
                    X_sample, y_sample,
                    eval_set=[(X_val, y_val)],
                    verbose=0
                )
                
                y_pred = model.predict(X_val)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                return rmse
                
            except Exception as e:
                print(f"XGBoost优化试验失败: {e}")
                return float('inf')
        
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=self.config['xgb_trials'])
        
        best_params = study.best_params
        best_params.update({
            'objective': 'reg:squarederror',
            'random_state': self.config['random_seed'],
            'tree_method': 'hist',
            'eval_metric': 'rmse'
        })
        
        print(f"XGBoost最佳RMSE: {study.best_value:.4f}")
        return best_params

    def optimize_random_forest(self, X_train, y_train, X_val, y_val, coating_type, feature_set):
        """优化Random Forest模型"""
        from itertools import product
        
        print(f"开始优化Random Forest - Type{coating_type} ({feature_set})")
        
        # 数据采样加速
        X_sample, y_sample = sample_data_for_optimization(
            X_train, y_train, self.config['sample_ratio']
        )
        
        param_grid = get_rf_param_grid()
        
        # 生成参数组合
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        
        best_rmse = float('inf')
        best_params = None
        
        # 限制搜索组合数量
        all_combinations = list(product(*values))
        np.random.seed(self.config['random_seed'])
        selected_combinations = np.random.choice(
            len(all_combinations), 
            min(self.config['rf_grid_size'], len(all_combinations)), 
            replace=False
        )
        
        for i in selected_combinations:
            params = dict(zip(keys, all_combinations[i]))
            
            try:
                model = RandomForestRegressor(**params)
                model.fit(X_sample, y_sample)
                
                y_pred = model.predict(X_val)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_params = params.copy()
                    
            except Exception as e:
                print(f"RF参数组合失败: {e}")
                continue
        
        print(f"Random Forest最佳RMSE: {best_rmse:.4f}")
        return best_params

    def optimize_svr(self, X_train, y_train, X_val, y_val, coating_type, feature_set):
        """优化SVR模型"""
        from itertools import product
        
        print(f"开始优化SVR - Type{coating_type} ({feature_set})")
        
        # 数据采样和标准化
        X_sample, y_sample = sample_data_for_optimization(
            X_train, y_train, self.config['sample_ratio']
        )
        
        scaler = StandardScaler()
        X_sample_scaled = scaler.fit_transform(X_sample)
        X_val_scaled = scaler.transform(X_val)
        
        param_grid = get_svr_param_grid()
        
        # 生成参数组合
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        
        best_rmse = float('inf')
        best_params = None
        
        # 限制搜索组合数量
        all_combinations = list(product(*values))
        np.random.seed(self.config['random_seed'])
        selected_combinations = np.random.choice(
            len(all_combinations), 
            min(self.config['svr_grid_size'], len(all_combinations)), 
            replace=False
        )
        
        for i in selected_combinations:
            params = dict(zip(keys, all_combinations[i]))
            
            try:
                model = SVR(**params)
                model.fit(X_sample_scaled, y_sample)
                
                y_pred = model.predict(X_val_scaled)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_params = params.copy()
                    
            except Exception as e:
                print(f"SVR参数组合失败: {e}")
                continue
        
        print(f"SVR最佳RMSE: {best_rmse:.4f}")
        return best_params

    def save_optimization_results(self, results, filename="optimized_params.json"):
        """保存优化结果"""
        if self.config['save_results']:
            os.makedirs('review_out_v4/optimization', exist_ok=True)
            filepath = f'review_out_v4/optimization/{filename}'
            
            with open(filepath, 'w') as f:
                json.dump(results, f, indent=2)
            
            print(f"优化结果已保存到: {filepath}")

    def load_optimization_results(self, filename="optimized_params.json"):
        """加载优化结果"""
        filepath = f'review_out_v4/optimization/{filename}'
        
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                return json.load(f)
        return {}

# ===================== 进度监控和时间估算 =====================
class OptimizationProgress:
    def __init__(self, total_tasks):
        self.total_tasks = total_tasks
        self.completed_tasks = 0
        self.start_time = time.time()
        
    def update(self, task_name=""):
        self.completed_tasks += 1
        elapsed = time.time() - self.start_time
        progress = self.completed_tasks / self.total_tasks
        
        if progress > 0:
            estimated_total = elapsed / progress
            remaining = estimated_total - elapsed
            
            print(f"进度: {self.completed_tasks}/{self.total_tasks} ({progress*100:.1f}%)")
            print(f"已用时: {elapsed/60:.1f}分钟, 预计剩余: {remaining/60:.1f}分钟")
            if task_name:
                print(f"刚完成: {task_name}")
        print("-" * 50)

# ===================== 并行优化支持 =====================
def optimize_single_model_config(args):
    """单个模型配置的优化任务（用于并行处理）"""
    model_name, coating_type, feature_set, X_train, y_train, X_val, y_val = args
    
    optimizer = ModelOptimizer()
    
    if model_name == 'lgbm':
        return optimizer.optimize_lgbm(X_train, y_train, X_val, y_val, coating_type, feature_set)
    elif model_name == 'xgb':
        return optimizer.optimize_xgboost(X_train, y_train, X_val, y_val, coating_type, feature_set)
    elif model_name == 'rf':
        return optimizer.optimize_random_forest(X_train, y_train, X_val, y_val, coating_type, feature_set)
    elif model_name == 'svr':
        return optimizer.optimize_svr(X_train, y_train, X_val, y_val, coating_type, feature_set)
    else:
        return None

def print_optimization_summary():
    """打印优化配置总结"""
    print("=" * 60)
    print("智能增量超参数优化系统")
    print("=" * 60)
    print(f"优化模型: {HYPEROPT_CONFIG['models_to_optimize']}")
    print(f"涂层类型: {HYPEROPT_CONFIG['coatings_to_optimize']}")
    print(f"特征集: {HYPEROPT_CONFIG['feature_sets']}")
    print(f"LGBM试验数: {HYPEROPT_CONFIG['lgbm_trials']}")
    print(f"XGB试验数: {HYPEROPT_CONFIG['xgb_trials']}")
    print(f"并行进程数: {HYPEROPT_CONFIG['parallel_jobs']}")
    print(f"数据采样比例: {HYPEROPT_CONFIG['sample_ratio']}")
    print("=" * 60)

if __name__ == "__main__":
    print_optimization_summary()
    print("超参数优化系统已就绪！")

