"""
PDP分析配置文件
用于调整PDP分析的各种参数，优化性能和结果质量
"""

from multiprocessing import cpu_count

# ==================== 性能优化配置 ====================

# 数据采样配置
SAMPLE_SIZE = 800  # 从训练集采样的样本数量
                   # 建议值：500-1000（越大越准确，但计算时间越长）
                   # 原始训练集通常有1000-2000个样本

# 网格分辨率配置
GRID_RESOLUTION_1D = 30  # 1D PDP的网格分辨率
                         # 原始值：50，优化值：30
                         # 建议范围：20-50

GRID_RESOLUTION_2D = 20  # 2D PDP的网格分辨率
                         # 原始值：25，优化值：20
                         # 建议范围：15-30
                         # 注意：2D计算量 = 分辨率²

# 并行计算配置
USE_PARALLEL = True  # 是否使用并行计算
N_JOBS = min(4, cpu_count())  # 并行进程数
                              # 建议：不超过CPU核心数的75%

# 缓存配置
CACHE_MODELS = True  # 是否缓存训练好的模型
                     # True：避免重复训练，节省时间
                     # False：每次重新训练，确保最新结果

# 显示配置
SHOW_PROGRESS = True  # 是否显示进度条
VERBOSE = True        # 是否显示详细信息

# ==================== 分析特征配置 ====================

# 涂层特定的PDP分析特征
PDP_FEATURES_CONFIG = {
    'B': {
        'features_1d': [
            'contact_angle',  # 接触角
            'effective_radiation_transmittance',  # 有效辐射透射率
            'precipitation_sum (mm)'
        ],
        'features_2d': [
            ('precipitation_sum (mm)', 'contact_angle')  # 降水量 vs 接触角
        ]
    },
    'C': {
        'features_1d': [
            'contact_angle',  # 接触角
            'effective_radiation_transmittance',  # 有效辐射透射率
            'precipitation_sum (mm)'  # 接触角
        ],
        'features_2d': [
            ('precipitation_sum (mm)', 'contact_angle')  # 辐射平方 vs 接触角
        ]
    }
}

# ==================== 输出配置 ====================

# 输出目录配置
OUTPUT_BASE_DIR = 'review_out_v1'
OUTPUT_PLOTS_DIR = f'{OUTPUT_BASE_DIR}/plots'
OUTPUT_DATA_DIR = f'{OUTPUT_BASE_DIR}/data'
OUTPUT_MODELS_DIR = f'{OUTPUT_BASE_DIR}/models'

# 图像保存配置
FIGURE_DPI = 300  # 图像分辨率
FIGURE_FORMAT = 'png'  # 图像格式

# 数据保存配置
CSV_FLOAT_FORMAT = '%.6f'  # CSV文件中浮点数的格式

# ==================== 预设配置方案 ====================

def get_fast_config():
    """快速配置：优先速度，适合测试"""
    return {
        'sample_size': 500,
        'grid_resolution_1d': 20,
        'grid_resolution_2d': 15,
        'use_parallel': True,
        'n_jobs': min(6, cpu_count()),
        'cache_models': True,
        'show_progress': True
    }

def get_balanced_config():
    """平衡配置：速度和质量的平衡，推荐使用"""
    return {
        'sample_size': 800,
        'grid_resolution_1d': 30,
        'grid_resolution_2d': 20,
        'use_parallel': True,
        'n_jobs': min(4, cpu_count()),
        'cache_models': True,
        'show_progress': True
    }

def get_high_quality_config():
    """高质量配置：优先结果质量，计算时间较长"""
    return {
        'sample_size': 1200,
        'grid_resolution_1d': 40,
        'grid_resolution_2d': 25,
        'use_parallel': True,
        'n_jobs': min(4, cpu_count()),
        'cache_models': True,
        'show_progress': True
    }

def get_original_config():
    """原始配置：与主脚本相同的参数，计算时间最长"""
    return {
        'sample_size': None,  # 使用全部训练数据
        'grid_resolution_1d': 50,
        'grid_resolution_2d': 25,
        'use_parallel': False,
        'n_jobs': 1,
        'cache_models': False,
        'show_progress': True
    }

# ==================== 时间估算 ====================

def estimate_computation_time(config, coating_types=['B', 'C']):
    """
    估算PDP计算时间（分钟）
    
    参数:
        config: 配置字典
        coating_types: 要分析的涂层类型列表
    
    返回:
        预估时间（分钟）
    """
    sample_size = config.get('sample_size', 1000)
    if sample_size is None:  # 处理原始配置中的None值
        sample_size = 1500
    grid_1d = config.get('grid_resolution_1d', 30)
    grid_2d = config.get('grid_resolution_2d', 20)
    use_parallel = config.get('use_parallel', True)
    
    # 基础计算时间（每1000次模型预测约需0.1秒）
    base_time_per_1000_pred = 0.1
    
    total_predictions = 0
    for coating_type in coating_types:
        if coating_type in PDP_FEATURES_CONFIG:
            features_1d = PDP_FEATURES_CONFIG[coating_type]['features_1d']
            features_2d = PDP_FEATURES_CONFIG[coating_type]['features_2d']
            
            # 1D PDP预测次数
            total_predictions += len(features_1d) * sample_size * grid_1d
            
            # 2D PDP预测次数
            total_predictions += len(features_2d) * sample_size * (grid_2d ** 2)
    
    # 计算基础时间
    base_time_seconds = (total_predictions / 1000) * base_time_per_1000_pred
    
    # 并行加速
    if use_parallel:
        n_jobs = config.get('n_jobs', 1)
        base_time_seconds /= min(n_jobs, len(coating_types))
    
    # 加上模型训练和其他开销时间
    overhead_seconds = 60 * len(coating_types)  # 每个涂层约1分钟开销
    
    total_time_seconds = base_time_seconds + overhead_seconds
    total_time_minutes = total_time_seconds / 60
    
    return total_time_minutes

# ==================== 使用示例 ====================

if __name__ == "__main__":
    print("PDP分析配置文件")
    print("=" * 50)
    
    configs = {
        "快速配置": get_fast_config(),
        "平衡配置": get_balanced_config(),
        "高质量配置": get_high_quality_config(),
        "原始配置": get_original_config()
    }
    
    for name, config in configs.items():
        estimated_time = estimate_computation_time(config)
        print(f"\n{name}:")
        print(f"  预估计算时间: {estimated_time:.1f} 分钟")
        print(f"  采样大小: {config['sample_size']}")
        print(f"  1D网格分辨率: {config['grid_resolution_1d']}")
        print(f"  2D网格分辨率: {config['grid_resolution_2d']}")
        print(f"  并行计算: {config['use_parallel']}") 
