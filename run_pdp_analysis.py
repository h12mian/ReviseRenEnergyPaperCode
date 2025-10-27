#!/usr/bin/env python3
"""
PDP分析快速启动脚本
提供不同配置选项的便捷启动方式
"""

import sys
import os
from pdp_config import get_fast_config, get_balanced_config, get_high_quality_config, get_original_config, estimate_computation_time

def print_banner():
    """打印启动横幅"""
    print("=" * 60)
    print("PDP分析快速启动脚本")
    print("=" * 60)

def print_config_options():
    """显示配置选项"""
    configs = {
        "1": ("快速配置", get_fast_config()),
        "2": ("平衡配置", get_balanced_config()),
        "3": ("高质量配置", get_high_quality_config()),
        "4": ("原始配置", get_original_config())
    }
    
    print("\n可用配置选项：")
    print("-" * 50)
    
    for key, (name, config) in configs.items():
        estimated_time = estimate_computation_time(config)
        print(f"{key}. {name}")
        print(f"   预估时间: {estimated_time:.1f} 分钟")
        print(f"   采样大小: {config['sample_size']}")
        print(f"   1D分辨率: {config['grid_resolution_1d']}")
        print(f"   2D分辨率: {config['grid_resolution_2d']}")
        print(f"   并行计算: {config['use_parallel']}")
        print()
    
    return configs

def update_pdp_config(config):
    """更新PDP分析脚本中的配置"""
    # 读取原始脚本
    script_path = 'pdp_analysis_standalone.py'
    if not os.path.exists(script_path):
        print(f"错误：找不到 {script_path}")
        return False
    
    with open(script_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 构建新的配置字符串
    config_str = "PDP_CONFIG = {\n"
    for key, value in config.items():
        if isinstance(value, str):
            config_str += f"    '{key}': '{value}',\n"
        else:
            config_str += f"    '{key}': {value},\n"
    config_str += "}"
    
    # 替换配置
    import re
    pattern = r'PDP_CONFIG = \{[^}]*\}'
    new_content = re.sub(pattern, config_str, content, flags=re.DOTALL)
    
    # 写回文件
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print(f"配置已更新到 {script_path}")
    return True

def main():
    """主函数"""
    print_banner()
    
    # 检查必要文件
    required_files = [
        'pdp_analysis_standalone.py',
        'material_properties_table.csv',
        'open-meteo-28.86N118.73E101m-daily.csv'
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    if missing_files:
        print("错误：缺少必要文件：")
        for f in missing_files:
            print(f"  - {f}")
        print("\n请确保所有必要文件都存在于当前目录中。")
        return
    
    # 显示配置选项
    configs = print_config_options()
    
    # 获取用户选择
    while True:
        try:
            choice = input("请选择配置 (1-4) 或输入 'q' 退出: ").strip()
            
            if choice.lower() == 'q':
                print("退出程序。")
                return
            
            if choice in configs:
                config_name, config = configs[choice]
                print(f"\n选择了: {config_name}")
                
                # 确认执行
                estimated_time = estimate_computation_time(config)
                print(f"预估运行时间: {estimated_time:.1f} 分钟")
                
                confirm = input("确认执行? (y/n): ").strip().lower()
                if confirm in ['y', 'yes', '是']:
                    # 更新配置
                    if update_pdp_config(config):
                        print("\n开始执行PDP分析...")
                        print("=" * 60)
                        
                        # 执行分析脚本
                        import subprocess
                        try:
                            result = subprocess.run([sys.executable, 'pdp_analysis_standalone.py'], 
                                                  capture_output=False, text=True)
                            if result.returncode == 0:
                                print("\n" + "=" * 60)
                                print("PDP分析完成！")
                                print("结果保存在 review_out_v1/ 目录中")
                            else:
                                print(f"\n分析过程中出现错误，退出代码: {result.returncode}")
                        except Exception as e:
                            print(f"执行分析时出错: {str(e)}")
                    break
                else:
                    print("取消执行。")
                    continue
            else:
                print("无效选择，请输入 1-4 或 'q'")
                
        except KeyboardInterrupt:
            print("\n\n用户中断，退出程序。")
            break
        except Exception as e:
            print(f"发生错误: {str(e)}")

if __name__ == "__main__":
    main() 
