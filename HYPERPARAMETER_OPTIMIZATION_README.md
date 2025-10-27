# 智能增量超参数优化系统

## 概述

本系统为光伏功率预测模型实现了智能的超参数优化功能，采用分层优化 + 智能选择 + 并行加速的策略，能够在1-2小时内完成所有模型的超参数优化。

## 特性

- ✅ **智能参数管理**：自动识别最优参数配置
- ✅ **分层优化策略**：LGBM(50试验) → XGBoost(30试验) → RF(网格搜索) → SVR(快速搜索)
- ✅ **并行计算支持**：利用多核CPU加速优化过程
- ✅ **进度监控**：实时显示优化进度和时间估算
- ✅ **参数缓存**：避免重复优化，提高效率
- ✅ **性能对比报告**：生成详细的优化效果分析

## 文件结构

```
hyperparameter_optimizer.py          # 核心优化系统
setup_optimization.py                # 环境检查和安装脚本  
optimization_report_generator.py     # 结果分析报告生成器
Four_predict_MultiModel_comparison_with_PDP.py  # 主程序（已集成优化）
```

## 快速开始

### 1. 环境准备

```bash
# 检查和安装依赖
python setup_optimization.py
```

### 2. 运行优化

```bash  
# 启用优化模式运行主程序
python Four_predict_MultiModel_comparison_with_PDP.py
```

### 3. 生成报告

```bash
# 生成优化结果分析报告
python optimization_report_generator.py
```

## 配置选项

### 优化开关

在主程序中可以控制优化行为：

```python
# 全局配置
ENABLE_HYPERPARAMETER_OPTIMIZATION = True  # 启用/禁用优化
OPTIMIZATION_MODE = 'smart'  # 优化模式: 'full', 'smart', 'fast'
```

### 优化参数

在 `hyperparameter_optimizer.py` 中调整优化策略：

```python
HYPEROPT_CONFIG = {
    'enable_optimization': True,
    'models_to_optimize': ['lgbm', 'xgb', 'rf', 'svr'],
    'coatings_to_optimize': ['A', 'B', 'C'], 
    'feature_sets': ['full', 'reduced'],
    'lgbm_trials': 50,        # LGBM优化试验数
    'xgb_trials': 30,         # XGBoost优化试验数
    'rf_grid_size': 40,       # RF网格搜索大小
    'svr_grid_size': 30,      # SVR网格搜索大小
    'parallel_jobs': 4,       # 并行进程数
    'sample_ratio': 0.7,      # 数据采样比例（加速）
    'save_results': True,     # 保存优化结果
    'random_seed': 42
}
```

## 优化策略

### 参数搜索空间

#### LightGBM
- learning_rate: [0.01, 0.3]
- n_estimators: [500, 3000]
- max_depth: [4, 15] 
- num_leaves: [10, 100]
- min_child_samples: [5, 50]
- subsample: [0.5, 1.0]
- colsample_bytree: [0.5, 1.0]
- reg_alpha: [0, 1.0]
- reg_lambda: [0, 1.0]

#### XGBoost
- learning_rate: [0.01, 0.3]
- n_estimators: [500, 2500]
- max_depth: [4, 12]
- subsample: [0.5, 1.0]
- colsample_bytree: [0.5, 1.0]
- reg_alpha: [0, 1.0]
- reg_lambda: [0, 1.0]

#### Random Forest
- n_estimators: [100, 300, 500, 800]
- max_depth: [10, 15, 20, None]
- min_samples_split: [2, 5, 10]
- min_samples_leaf: [1, 2, 4]
- max_features: ['sqrt', 'log2', 0.7]

#### SVR
- C: [0.1, 1, 10, 100, 1000]
- epsilon: [0.01, 0.1, 0.2, 0.5]
- gamma: ['scale', 'auto', 0.001, 0.01, 0.1]

## 时间估算

### 优化时间预期

| 模式 | 总时间 | LGBM | XGBoost | RF | SVR |
|------|--------|------|---------|----|----|
| **Smart** | 1-2小时 | 30分钟 | 45分钟 | 20分钟 | 10分钟 |
| Full | 3-6小时 | 60分钟 | 90分钟 | 40分钟 | 20分钟 |
| Fast | 30-60分钟 | 15分钟 | 20分钟 | 10分钟 | 5分钟 |

### 加速技巧

1. **数据采样**：使用70%训练数据进行优化（时间减少30%）
2. **并行计算**：多核CPU并行优化（加速2-4倍）
3. **早停机制**：防止过拟合，减少训练时间
4. **参数缓存**：避免重复优化

## 输出文件

### 优化结果

```
review_out_v4/
├── optimization/
│   ├── optimized_model_params.json     # 原始优化参数
│   └── optimization_report/
│       ├── optimization_report.html    # HTML报告
│       ├── performance_comparison.png  # 性能对比图
│       ├── optimization_summary.json   # 优化总结
│       └── optimized_params_readable.json  # 可读参数
└── model_comparison/
    ├── all_four_models_performance_summary.csv
    └── four_model_average_performance.csv
```

### 报告内容

- **性能提升分析**：RMSE、R²、MAE改进情况
- **最佳模型识别**：各指标下的最优配置
- **参数对比**：优化前后参数变化
- **时间成本统计**：优化耗时分析

## 性能预期

### 预期改进效果

- **RMSE降低**：10-25%
- **R²提升**：0.02-0.05
- **更稳定的性能**：减少过拟合风险
- **更公平的比较**：所有模型使用最优参数

### 最大收益模型

1. **LightGBM**：通常获得最大改进（15-25%）
2. **XGBoost**：中等改进（10-20%）
3. **Random Forest**：适中改进（5-15%）
4. **SVR**：相对较小改进（5-10%）

## 故障排除

### 常见问题

1. **Optuna未安装**
   ```bash
   pip install optuna>=3.0.0
   ```

2. **内存不足**
   - 减少 `sample_ratio` 到 0.5
   - 降低 `parallel_jobs` 到 2

3. **优化时间过长**
   - 减少试验数：`lgbm_trials=30, xgb_trials=20`
   - 启用快速模式：`OPTIMIZATION_MODE = 'fast'`

4. **参数加载失败**
   - 检查 `review_out_v4/optimization/` 目录权限
   - 确保JSON文件格式正确

### 调试模式

启用详细日志：

```python
HYPEROPT_CONFIG['verbose'] = True
```

## 扩展功能

### 自定义参数空间

修改 `get_lgbm_search_space` 等函数来自定义搜索范围：

```python
def get_custom_lgbm_space(trial):
    return {
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.5),
        'max_depth': trial.suggest_int('max_depth', 3, 20),
        # ... 其他参数
    }
```

### 添加新模型

1. 在 `ModelOptimizer` 类中添加优化函数
2. 在主程序中添加训练函数调用
3. 更新配置中的 `models_to_optimize`

## 版本历史

- **v1.0**：基础优化系统
- **v1.1**：添加并行计算支持  
- **v1.2**：智能参数缓存
- **v1.3**：详细报告生成

## 支持

如有问题或建议，请检查：

1. 依赖库版本兼容性
2. 数据文件完整性  
3. 系统资源充足性
4. 配置参数合理性

---

**智能增量超参数优化系统** - 让机器学习模型发挥最佳性能！

