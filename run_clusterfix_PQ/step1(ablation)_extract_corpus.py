# ==============================================================================
# step1_extract_corpus.py
# (已更新，支持超时跳过和增量处理)
# ==============================================================================

import os
import argparse
import logging
import numpy as np
import sys
from pathlib import Path
from tqdm import tqdm
import concurrent.futures
from functools import partial
import time
import subprocess # <-- 新增导入

# --- 路径设置和依赖导入 ---
try:
    current_file_path = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(current_file_path))
    sys.path.append(project_root)
    from LLVMEnv.actionspace.Grace_list import population as pass_sequences_population
    from LLVMEnv.obsUtility.Autophase import get_autophase_obs
    from LLVMEnv.common import GenerateOptimizedLLCode
    PROBES = pass_sequences_population[:100]
except ImportError:
    print("错误: 无法导入 LLVMEnv 依赖。"); PROBES = ['-O3'] * 100
    def get_autophase_obs(ir_code_str, llvm_version): return np.random.rand(56)
    def GenerateOptimizedLLCode(ir_code_str, probe, llvm_tools_path): return ir_code_str
    print("警告: 已使用占位符函数。")

# --- 核心函数 ---

def find_ll_files(directory):
    logging.info(f"正在扫描目录: {directory}")
    files = [str(p) for p in Path(directory).rglob('*.ll')]
    logging.info(f"找到了 {len(files)} 个 .ll 文件。")
    return files

# ==================== 函数已修改 ====================
def process_file_for_corpus(ll_file, llvm_version, llvm_tools_path):
    """
    处理单个 .ll 文件。如果任何步骤（特别是 GenerateOptimizedLLCode）超时，
    会捕获 TimeoutExpired 异常并跳过该文件。
    """
    try:
        with open(ll_file, 'r', errors='ignore') as f: ir_code_str = f.read()
        
        h_orig = np.array(get_autophase_obs(ir_code_str, llvm_version), dtype=np.float32)
        if h_orig.shape != (56,):
            logging.warning(f"文件 {ll_file} 的初始特征维度不正确，跳过。")
            return ll_file, None
            
        spectrum = []
        for probe in PROBES:
            # 这里的 GenerateOptimizedLLCode 现在可能会因为超时而抛出异常
            optimized_code = GenerateOptimizedLLCode(ir_code_str, probe, llvm_tools_path)
            h_opt = np.array(get_autophase_obs(optimized_code, llvm_version), dtype=np.float32)
            spectrum.append(h_opt - h_orig)
            
        return ll_file, np.stack(spectrum)

    # ** 关键修改 **: 专门捕获超时异常
    except subprocess.TimeoutExpired:
        logging.warning(f"处理文件 {ll_file} 超时，已跳过。")
        return ll_file, None # 返回 None 以表示处理失败
        
    except Exception as e:
        # 捕获所有其他类型的错误
        logging.error(f"处理文件 {ll_file} 时发生未知错误: {e}")
        return ll_file, None
# ==================== 修改结束 ====================


# --- 主程序入口 ---
def main():
    parser = argparse.ArgumentParser(description="步骤 1: 从 .ll 文件语料库中并行提取反应向量 (支持增量处理)。")
    parser.add_argument('--corpus_dir', type=str, required=True, help="包含训练 .ll 文件的根目录。")
    parser.add_argument('--output_file', type=str, required=True, help="保存所有反应向量的 .npy 输出文件路径。")
    parser.add_argument('--llvm_version', type=str, default="llvm-10.0.0", help="Autophase 使用的 LLVM 版本。")
    parser.add_argument('--llvm_tools_path', type=str, default=None, help="LLVM 工具 (如 opt) 的 bin 目录路径。")
    parser.add_argument('--num_workers', type=int, default=None, help="用于并行处理的进程数。默认为所有可用的 CPU 核心。")
    parser.add_argument('--chunk_size', type=int, default=1000, help="每处理多少个文件就向磁盘写入一次数据。")
    
    args = parser.parse_args()

    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    log_path = os.path.join(output_dir, "step1_extract_corpus.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])

    logging.info("--- 步骤 1: 开始提取反应向量语料库 ---")
    start_time = time.time()

    tracker_file_path = os.path.splitext(args.output_file)[0] + "_tracker.txt"
    processed_files = set()
    if os.path.exists(tracker_file_path):
        logging.info(f"找到账本文件: {tracker_file_path}，正在读取已处理记录...")
        with open(tracker_file_path, 'r') as f:
            for line in f:
                processed_files.add(line.strip())
        logging.info(f"已加载 {len(processed_files)} 条已处理文件记录。")

    all_ll_files = find_ll_files(args.corpus_dir)
    files_to_process = [f for f in all_ll_files if f not in processed_files]
    
    if not files_to_process:
        logging.info("所有文件均已处理完毕。程序退出。")
        return

    logging.info(f"总文件数: {len(all_ll_files)}, 已处理: {len(processed_files)}, 本次需处理: {len(files_to_process)}")

    worker_func = partial(process_file_for_corpus, llvm_version=args.llvm_version, llvm_tools_path=args.llvm_tools_path)

    temp_results = []
    temp_processed_paths = []
    total_newly_processed = 0
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        results_iterator = executor.map(worker_func, files_to_process)
        
        for file_path, result_data in tqdm(results_iterator, total=len(files_to_process), desc="处理 LLVM 文件"):
            # 无论成功失败（超时或错误），都将文件路径记录到临时列表中
            # 这样可以确保即使处理失败的文件也不会在下次运行时被重试
            temp_processed_paths.append(file_path)

            if result_data is not None:
                temp_results.append(result_data)

            # 修改写入逻辑：现在按处理的文件数来触发，而不是按成功的结果数
            if len(temp_processed_paths) >= args.chunk_size:
                logging.info(f"已处理 {len(temp_processed_paths)} 个文件，正在写入磁盘...")
                
                # 写入数据（如果存在）
                if temp_results:
                    chunk_data = np.concatenate(temp_results, axis=0)
                    with open(args.output_file, 'ab') as f_data:
                        np.save(f_data, chunk_data)
                
                # 写入账本
                with open(tracker_file_path, 'a') as f_tracker:
                    for path in temp_processed_paths:
                        f_tracker.write(path + '\n')
                
                total_newly_processed += len(temp_processed_paths)
                temp_results, temp_processed_paths = [], []
    
    if temp_processed_paths:
        logging.info(f"正在写入最后 {len(temp_processed_paths)} 个文件的结果...")
        if temp_results:
            chunk_data = np.concatenate(temp_results, axis=0)
            with open(args.output_file, 'ab') as f_data:
                np.save(f_data, chunk_data)
        
        with open(tracker_file_path, 'a') as f_tracker:
            for path in temp_processed_paths:
                f_tracker.write(path + '\n')
        total_newly_processed += len(temp_processed_paths)

    end_time = time.time()
    logging.info("--- 步骤 1: 本轮语料库提取完成 ---")
    logging.info(f"本轮尝试处理了 {total_newly_processed} 个文件。")
    logging.info(f"总耗时: {end_time - start_time:.2f} 秒。")

if __name__ == '__main__':
    main()