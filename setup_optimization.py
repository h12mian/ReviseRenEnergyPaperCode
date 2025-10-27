"""
智能超参数优化系统安装脚本
确保所需库可用并提供安装指南
"""

import sys
import subprocess
import importlib

def check_and_install_packages():
    """检查并安装必需的优化库"""
    
    required_packages = {
        'optuna': 'optuna>=3.0.0',
        'scikit-learn': 'scikit-learn>=1.0.0',
        'lightgbm': 'lightgbm>=3.0.0',
        'xgboost': 'xgboost>=1.5.0',
        'numpy': 'numpy>=1.21.0',
        'pandas': 'pandas>=1.3.0'
    }
    
    missing_packages = []
    
    print("检查超参数优化系统依赖...")
    print("=" * 50)
    
    for package, version_spec in required_packages.items():
        try:
            importlib.import_module(package)
            print(f"[OK] {package} 已安装")
        except ImportError:
            print(f"[MISSING] {package} 未安装")
            missing_packages.append(version_spec)
    
    if missing_packages:
        print("\n需要安装以下包:")
        for package in missing_packages:
            print(f"  - {package}")
        
        print("\n安装命令:")
        print(f"pip install {' '.join(missing_packages)}")
        
        # 询问是否自动安装
        try:
            response = input("\n是否自动安装缺失的包? (y/n): ").lower().strip()
            if response in ['y', 'yes']:
                print("正在安装缺失的包...")
                subprocess.check_call([
                    sys.executable, '-m', 'pip', 'install'
                ] + missing_packages)
                print("[SUCCESS] 所有包安装完成！")
                return True
            else:
                print("请手动安装缺失的包后再运行优化系统")
                return False
        except KeyboardInterrupt:
            print("\n安装已取消")
            return False
    else:
        print("\n[SUCCESS] 所有依赖包已就绪！")
        return True

def test_optimization_system():
    """测试优化系统是否正常工作"""
    try:
        print("\n测试超参数优化系统...")
        
        # 导入关键组件
        from hyperparameter_optimizer import ModelOptimizer, HYPEROPT_CONFIG
        import optuna
        
        # 创建测试优化器
        optimizer = ModelOptimizer()
        
        print("[SUCCESS] 超参数优化系统导入成功")
        print("[SUCCESS] Optuna库工作正常")
        print("[SUCCESS] 优化配置加载成功")
        
        # 显示配置信息
        print(f"\n当前优化配置:")
        print(f"- 启用优化: {HYPEROPT_CONFIG['enable_optimization']}")
        print(f"- LGBM试验数: {HYPEROPT_CONFIG['lgbm_trials']}")
        print(f"- XGB试验数: {HYPEROPT_CONFIG['xgb_trials']}")
        print(f"- 并行进程数: {HYPEROPT_CONFIG['parallel_jobs']}")
        print(f"- 数据采样比例: {HYPEROPT_CONFIG['sample_ratio']}")
        
        return True
        
    except ImportError as e:
        print(f"[ERROR] 导入失败: {e}")
        return False
    except Exception as e:
        print(f"[ERROR] 测试失败: {e}")
        return False

def main():
    """主函数"""
    print("智能超参数优化系统 - 环境检查与安装")
    print("=" * 60)
    
    # 检查和安装包
    if not check_and_install_packages():
        return False
    
    # 测试系统
    if not test_optimization_system():
        print("\n系统测试失败，请检查安装")
        return False
    
    print("\n" + "=" * 60)
    print("[SUCCESS] 智能超参数优化系统准备就绪！")
    print("[SUCCESS] 现在可以运行主程序进行优化了")
    print("\n运行命令:")
    print("python Four_predict_MultiModel_comparison_with_PDP.py")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
