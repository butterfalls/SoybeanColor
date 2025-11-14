import pandas as pd
import json
import os
import sys
import numpy as np # 用于处理 NaN (空值)

# --- 配置 ---
script_dir = os.path.dirname(os.path.abspath(__file__))

# 输入: 核心管线生成的 JSON 文件
json_file_path = os.path.join(script_dir, 'final_results', 'color_average_results.json')

# 输出: 合并后的 Excel 报告文件
excel_combined_path = os.path.join(script_dir, 'final_results', 'color_average_results_combined.xlsx')


print(f"--- 启动 JSON 到 Excel 转换器 ---")
print(f"正在读取: '{json_file_path}'")

try:
    # 检查文件是否存在
    if not os.path.exists(json_file_path) or os.path.getsize(json_file_path) == 0:
        print(f"!! 错误: 文件 '{json_file_path}' 不存在或是空的。")
        print("请先成功运行核心管线 (run_pipeline_full_python.py) 脚本。")
    else:
        # 加载 JSON 文件
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data_by_image = json.load(f)

        # 存储所有最终写入 Excel 的行 (包括数据行、平均值行和空行)
        final_excel_rows = []

        if not data_by_image:
            print("!! 警告: JSON 文件已加载，但内部没有数据记录。")
            sys.exit(0) # 正常退出
            
        # 定义所有需要计算平均值的数值列
        numeric_cols = [
            "hilum_pixel_count", "soybean_coat_pixel_count",
            "hilum_R_trimmed_mean", "hilum_R_median",
            "hilum_G_trimmed_mean", "hilum_G_median",
            "hilum_B_trimmed_mean", "hilum_B_median",
            "soybean_R_trimmed_mean", "soybean_R_median",
            "soybean_G_trimmed_mean", "soybean_G_median",
            "soybean_B_trimmed_mean", "soybean_B_median",
        ]
        
        # 定义豆脐颜色相关的列 (用于条件平均)
        hilum_color_cols = [
            "hilum_R_trimmed_mean", "hilum_R_median",
            "hilum_G_trimmed_mean", "hilum_G_median",
            "hilum_B_trimmed_mean", "hilum_B_median",
        ]
        
        # 定义最终 Excel 的列顺序
        all_columns = ["image_name", "seed_id"] + numeric_cols
        
        
        # 按图像名称排序以便按顺序处理
        sorted_image_names = sorted(data_by_image.keys())

        # --- 核心逻辑：按图像逐个处理 ---
        for image_name in sorted_image_names:
            image_data = data_by_image[image_name]
            seeds_list = image_data.get("seeds", [])
            
            # 用于计算这张图片平均值的临时列表
            current_image_seed_rows_data = []

            if not seeds_list:
                # 如果图像没有种子，只添加一行占位符
                final_excel_rows.append({"image_name": image_name, "seed_id": "NO SEEDS FOUND"})
                final_excel_rows.append({}) # 添加一个空行
                continue

            # 1. 遍历该图片中的每一颗种子
            for seed_data in seeds_list:
                flat_seed_row = {
                    "image_name": image_name,
                    "seed_id": seed_data.get("seed_id"),
                    
                    "hilum_pixel_count": seed_data.get("pixel_counts", {}).get("original_hilum"),
                    "soybean_coat_pixel_count": seed_data.get("pixel_counts", {}).get("final_soybean_coat"),
                    
                    "hilum_R_trimmed_mean": seed_data.get("averages_hilum", {}).get("R", {}).get("trimmed_mean"),
                    "hilum_R_median": seed_data.get("averages_hilum", {}).get("R", {}).get("median"),
                    "hilum_G_trimmed_mean": seed_data.get("averages_hilum", {}).get("G", {}).get("trimmed_mean"),
                    "hilum_G_median": seed_data.get("averages_hilum", {}).get("G", {}).get("median"),
                    "hilum_B_trimmed_mean": seed_data.get("averages_hilum", {}).get("B", {}).get("trimmed_mean"),
                    "hilum_B_median": seed_data.get("averages_hilum", {}).get("B", {}).get("median"),

                    "soybean_R_trimmed_mean": seed_data.get("averages_soybean_coat", {}).get("R", {}).get("trimmed_mean"),
                    "soybean_R_median": seed_data.get("averages_soybean_coat", {}).get("R", {}).get("median"),
                    "soybean_G_trimmed_mean": seed_data.get("averages_soybean_coat", {}).get("G", {}).get("trimmed_mean"),
                    "soybean_G_median": seed_data.get("averages_soybean_coat", {}).get("G", {}).get("median"),
                    "soybean_B_trimmed_mean": seed_data.get("averages_soybean_coat", {}).get("B", {}).get("trimmed_mean"),
                    "soybean_B_median": seed_data.get("averages_soybean_coat", {}).get("B", {}).get("median"),
                }
                
                current_image_seed_rows_data.append(flat_seed_row) # 1. 用于计算平均值
                final_excel_rows.append(flat_seed_row)             # 2. 用于最终输出
            
            # --- 2. 计算这张图片的平均值 ---
            
            # 转换成临时 DataFrame 以便计算
            df_current_image = pd.DataFrame(current_image_seed_rows_data)
            
            # 创建一个用于计算平均值的副本
            df_for_avg = df_current_image.copy()

            # 核心逻辑: 将 "没有豆脐" (像素=0) 的种子的豆脐颜色值设为 NaN，
            # 这样 pandas 的 .mean() 就会自动跳过它们。
            # 我们保留 'hilum_pixel_count' 为 0，以便它的平均值被正确计算。
            df_for_avg.loc[df_for_avg['hilum_pixel_count'] == 0, hilum_color_cols] = np.nan

            # 此时 .mean() 会正确跳过 NaN 值
            image_averages = df_for_avg[numeric_cols].mean() # 这是一个 pandas Series

            # 统计当前图像的总种子数和有效豆脐数
            total_seed_count = len(df_current_image)
            hilum_seed_count = (df_current_image['hilum_pixel_count'] > 0).sum()

            # 3. 创建汇总平均值行
            summary_row = {
                "image_name": image_name,
                # 更新标签以包含统计信息
                "seed_id": f"AVERAGE ({total_seed_count} seeds total, {hilum_seed_count} with hilum)"
            }
            
            # 填充所有平均值
            for col in numeric_cols:
                summary_row[col] = image_averages[col]
            
            # 将平均值行添加到最终输出
            final_excel_rows.append(summary_row)
            
            # 4. 添加一个空行作为分隔
            final_excel_rows.append({}) 

        # --- 图像处理循环结束 ---
        
        if not final_excel_rows:
                print("!! 警告: 没有可写入的数据。")
                sys.exit(0) # 正常退出
                
        # --- 3. 创建并保存最终的 DataFrame ---
        df_combined = pd.DataFrame(final_excel_rows, columns=all_columns)
        
        try:
            df_combined.to_excel(excel_combined_path, index=False)
            print(f"\n--- 转换成功! ---")
            print(f"已将 {len(data_by_image)} 张图像的合并数据 (含平均值) 保存到:")
            print(f"{excel_combined_path}")
        except Exception as e:
            print(f"\n!! 错误: 保存合并 Excel 文件时失败: {e}")


except ImportError:
    print("\n" + "="*50)
    print("!! 错误: 缺少 'pandas' 或 'openpyxl' 或 'numpy' 库。")
    print("请在您的虚拟环境中安装它们:")
    print("pip install pandas openpyxl numpy")
    print("="*50)
    sys.exit(1) # 退出脚本
except Exception as e:
    print(f"\n!! 转换过程中发生意外错误: {e}")