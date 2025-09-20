# ==============================================================================
# step1_extract_corpus_robust_parallel.py (最终双层并行版)
#
# 目的:
#   使用两层并行策略，最大化 CPU 利用率，高效地提取基于对数变化率的反应向量。
#   - 外层并行：处理不同的 .ll 文件。
#   - 内层并行：处理同一个文件的 100 个探针。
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
import subprocess

# --- 依赖导入 (与之前相同) ---
try:
    current_file_path = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(current_file_path))
    if project_root not in sys.path: sys.path.append(project_root)
    from LLVMEnv.actionspace.Grace_list import population as pass_sequences_population
    from LLVMEnv.obsUtility.Autophase import get_autophase_obs
    from LLVMEnv.common import GenerateOptimizedLLCode
    PROBES = pass_sequences_population[:100]
except ImportError:
    print("错误: 无法导入 LLVMEnv 依赖。"); PROBES = ['-O3'] * 100
    def get_autophase_obs(ir_code_str, llvm_version): return np.random.rand(56)
    def GenerateOptimizedLLCode(ir_code_str, probe, llvm_tools_path): return ir_code_str

# ==============================================================================
# 核心 Worker 函数 (已修改为双层并行)
# ==============================================================================

# --- 内层并行的辅助 Worker ---
# 这个函数需要定义在顶层，以便多进程可以 pickle 它
def _process_single_probe(probe, ir_code_str, llvm_version, llvm_tools_path):
    """
    一个辅助 worker，只负责处理单个探针。
    """
    try:
        optimized_code = GenerateOptimizedLLCode(ir_code_str, probe, llvm_tools_path)
        h_opt_raw = np.array(get_autophase_obs(optimized_code, llvm_version), dtype=np.float32)
        # 清洗 h_opt
        h_opt = np.maximum(0, h_opt_raw)
        return h_opt
    except Exception:
        # 如果单个探针失败，返回 None
        return None

def process_file_for_corpus(ll_file, llvm_version, llvm_tools_path, inner_workers):
    """
    (双层并行版) 处理单个 .ll 文件。
    它会创建一个内部的进程池来并行处理 100 个探针。
    """
    try:
        with open(ll_file, 'r', errors='ignore') as f: ir_code_str = f.read()
        
        h_orig_raw = np.array(get_autophase_obs(ir_code_str, llvm_version), dtype=np.float32)
        if h_orig_raw.shape != (56,):
            return ll_file, None
            
        h_orig = np.maximum(0, h_orig_raw)
        log_h_orig = np.log1p(h_orig)

        # --- 关键修改: 创建内层进程池 ---
        spectrum = []
        # partial 函数用于固定 _process_single_probe 的不变参数
        worker_func = partial(
            _process_single_probe, 
            ir_code_str=ir_code_str, 
            llvm_version=llvm_version, 
            llvm_tools_path=llvm_tools_path
        )
        
        # 使用 with 语句确保进程池被正确关闭
        with concurrent.futures.ProcessPoolExecutor(max_workers=inner_workers) as executor:
            # map 会保持结果的顺序与 PROBES 的顺序一致
            h_opt_results = list(executor.map(worker_func, PROBES))

        # --- 处理内层并行计算的结果 ---
        for h_opt in h_opt_results:
            if h_opt is not None:
                log_h_opt = np.log1p(h_opt)
                delta_log = log_h_opt - log_h_orig
                spectrum.append(delta_log)
            else:
                # 如果某个探针处理失败，我们追加一个零向量作为其反应
                spectrum.append(np.zeros_like(log_h_orig))
        
        # 确保我们总是得到 100 个向量
        if len(spectrum) != 100:
            logging.warning(f"文件 {ll_file} 未能完整生成 100 个反应向量，已跳过。")
            return ll_file, None
            
        return ll_file, np.stack(spectrum)

    except Exception as e:
        # 捕获读取文件或计算 h_orig 时的错误
        logging.error(f"处理文件 {ll_file} 时发生外部错误: {e}")
        return ll_file, None

# --- 主程序入口 ---
def main():
    parser = argparse.ArgumentParser(description="步骤 1 (双层并行版): 高效提取反应向量。")
    parser.add_argument('--corpus_dir', type=str, required=True)
    parser.add_argument('--output_file', type=str, default="output/corpus/reaction_vectors_relative.npy")
    parser.add_argument('--llvm_version', type=str, default="llvm-10.0.0")
    parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools")
    parser.add_argument('--num_workers', type=int, default=16, help="外层并行（文件级）的进程数。")
    # --- 新增内层并行参数 ---
    parser.add_argument('--inner_workers', type=int, default=8, help="内层并行（探针级）的进程数。")
    parser.add_argument('--chunk_size', type=int, default=1000)
    
    args = parser.parse_args()

    # --- 智能调整 worker 数量 ---
    max_total_workers = os.cpu_count() or 1
    if args.num_workers is None:
        # 如果用户未指定外层 worker，我们进行自动分配
        # 优先保证内层并行度，外层 worker 数 = 总核心数 / 内层 worker 数
        args.num_workers = max(1, max_total_workers // args.inner_workers)
        logging.info(f"自动分配外层 workers: {args.num_workers} (总核心: {max_total_workers}, 内层 workers: {args.inner_workers})")
    elif args.num_workers * args.inner_workers > max_total_workers:
        logging.warning(f"警告: 总进程数 ({args.num_workers} * {args.inner_workers}) 超过 CPU 核心数 ({max_total_workers})，可能会导致性能下降。")

    # ... (日志、文件扫描、增量处理等逻辑与之前完全相同) ...
    output_dir = os.path.dirname(args.output_file)
    if output_dir: os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "step1_extract_corpus_parallel.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])
    
    logging.info("--- 步骤 1 (双层并行版): 开始提取语料库 ---")
    tracker_file_path = os.path.splitext(args.output_file)[0] + "_tracker.txt"
    processed_files = set()
    if os.path.exists(tracker_file_path):
        with open(tracker_file_path, 'r') as f:
            processed_files.update(line.strip() for line in f)

    all_ll_files = [str(p) for p in Path(args.corpus_dir).rglob('*.ll')]
    files_to_process = [f for f in all_ll_files if f not in processed_files]
    logging.info(f"本次需处理: {len(files_to_process)} 个文件。")

    if not files_to_process: logging.info("所有文件均已处理。"); return

    # --- 关键修改: 将 inner_workers 传递给外层 worker ---
    worker_func = partial(process_file_for_corpus, 
                          llvm_version=args.llvm_version, 
                          llvm_tools_path=args.llvm_tools_path,
                          inner_workers=args.inner_workers)
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        results_iterator = executor.map(worker_func, files_to_process)
        temp_results = []; temp_processed_paths = []
        
        for file_path, result_data in tqdm(results_iterator, total=len(files_to_process)):
            temp_processed_paths.append(file_path)
            if result_data is not None:
                temp_results.append(result_data)
            
            if len(temp_processed_paths) >= args.chunk_size:
                if temp_results:
                    chunk_data = np.concatenate(temp_results).reshape(-1, 56)
                    with open(args.output_file, 'ab') as f_data: np.save(f_data, chunk_data)
                with open(tracker_file_path, 'a') as f_tracker:
                    f_tracker.write('\n'.join(temp_processed_paths) + '\n')
                temp_results, temp_processed_paths = [], []

        if temp_processed_paths:
            if temp_results:
                chunk_data = np.concatenate(temp_results).reshape(-1, 56)
                with open(args.output_file, 'ab') as f_data: np.save(f_data, chunk_data)
            with open(tracker_file_path, 'a') as f_tracker:
                f_tracker.write('\n'.join(temp_processed_paths) + '\n')

    logging.info("--- 语料库提取完成 ---")

if __name__ == '__main__':
    main()