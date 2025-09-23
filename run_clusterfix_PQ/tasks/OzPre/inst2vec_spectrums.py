# ==============================================================================
# generate_inst2vec_spectrum_final_v3.py
#
# 目的:
#   最终版。修复了所有已知Bug，并能应对环境问题。
#   1. 采用 'spawn' 模式，解决 fork-safety 问题。
#   2. 由主进程统一处理日志，避免日志死锁。
#   3. 使用健壮的方式跟踪进程超时，移除了不稳定的 monkey-patching。
#   4. 针对 'FileNotFoundError' 提供了运行策略建议。
# ==============================================================================
import os
import argparse
import logging
import pickle
import time
import traceback
from pathlib import Path
from tqdm import tqdm
import numpy as np
import multiprocessing as mp
import queue # For queue.Empty exception

# --- 导入 Inst2vecEncoder ---
# (这部分保持不变)
import sys
try:
    current_file_path = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))))
    if project_root not in sys.path: sys.path.append(project_root)
    from LLVMEnv.obsUtility.inst2vec import Inst2vecEncoder
except ImportError as e:
    print(f"警告: 无法导入 LLVMEnv 依赖: {e}")
    sys.exit(1)

# ==============================================================================
# 单文件处理函数 (仅返回结果，不打日志)
# ==============================================================================
def process_file_worker(file_path, result_queue):
    """
    这个函数在独立的 'spawn' 子进程中运行。
    """
    try:
        encoder = Inst2vecEncoder()
        ir_code_str = Path(file_path).read_text(errors='ignore')

        if not ir_code_str.strip():
            result_queue.put({'file_path': file_path, 'status': 'empty'})
            return

        embedding_sequence = encoder.embed(
            encoder.encode(
                encoder.preprocess(ir_code_str)
            )
        )

        if embedding_sequence is None or len(embedding_sequence) == 0:
            result_queue.put({'file_path': file_path, 'status': 'no_embedding'})
            return

        result_array = np.array(embedding_sequence, dtype=np.float32)
        result_queue.put({'file_path': file_path, 'status': 'success', 'feature': result_array})

    except Exception:
        error_info = traceback.format_exc()
        result_queue.put({'file_path': file_path, 'status': 'exception', 'error': error_info})

# ==============================================================================
# 核心生成函数 (主进程统一处理日志，健壮的超时)
# ==============================================================================
def generate_inst2vec_spectrum_robust(file_list, output_path, max_workers=4, timeout=60):
    """
    使用 'spawn' 模式，并由主进程统一处理所有日志记录。
    """
    ctx = mp.get_context('spawn')
    features_map = {}
    total_files = len(file_list)
    result_queue = ctx.Queue()
    
    files_to_process = file_list[:]
    # ★★★ 关键改动: 移除 monkey-patching, 直接在这里记录启动时间 ★★★
    active_processes = {}  # {process: (start_time, file_path)}

    with tqdm(total=total_files, desc="Processing files") as pbar:
        while files_to_process or active_processes:
            # 1. 启动新进程
            while len(active_processes) < max_workers and files_to_process:
                file_path = files_to_process.pop(0)
                process = ctx.Process(target=process_file_worker, args=(file_path, result_queue))
                process.start()
                # ★★★ 关键改动: 将启动时间和文件路径一起存入字典 ★★★
                active_processes[process] = (time.time(), file_path)

            # 2. 从队列中获取结果并处理日志
            try:
                result = result_queue.get(timeout=0.1) # 使用带超时的get，避免空转
                file_path = result['file_path']
                status = result['status']

                if status == 'success':
                    features_map[file_path] = result['feature']
                elif status == 'exception':
                    logging.warning(f"[FAIL] 文件 {file_path} 处理失败:\n{result['error']}")
                
                pbar.update(1)

            except queue.Empty:
                pass # 队列为空是正常情况，继续检查进程状态

            # 3. 检查并清理已结束或超时的进程
            for process, (start_time, file_path) in list(active_processes.items()):
                if not process.is_alive():
                    # 进程已正常结束，从 active_processes 中移除
                    # 结果已通过队列处理，无需额外操作
                    del active_processes[process]
                    continue
                
                # ★★★ 关键改动: 使用我们自己记录的 start_time 来检查超时 ★★★
                if time.time() - start_time > timeout:
                     logging.warning(f"[TIMEOUT] 文件 {file_path} (PID: {process.pid}) 处理超时，正在终止...")
                     process.terminate()
                     process.join(5)
                     if process.is_alive():
                         process.kill()
                         process.join()
                     
                     del active_processes[process]
                     pbar.update(1) # 超时也算一个文件处理完了

    with open(output_path, 'wb') as f:
        pickle.dump(features_map, f)
    logging.info(f"处理完成！已生成 inst2vec spectrum, 共保存 {len(features_map)} 个有效文件, 路径: {output_path}")

# ==============================================================================
# 主程序入口
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="最终健壮版: 安全高效生成 LLVM IR inst2vec spectrum")
    parser.add_argument('--input_dir', type=str, required=True, help="LLVM IR 文件目录")
    parser.add_argument('--output_path', type=str, default="inst2vec_spectrum.pkl", help="输出 pkl 文件路径")
    parser.add_argument('--max_workers', type=int, default=max(1, mp.cpu_count() // 2), help="并行进程数")
    parser.add_argument('--timeout', type=int, default=60, help="单文件处理超时时间（秒）")
    args = parser.parse_args()

    output_dir = os.path.dirname(args.output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    log_path = os.path.splitext(args.output_path)[0] + ".log"
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])

    try:
        file_list = [str(p) for p in Path(args.input_dir).rglob('*.ll')]
        if not file_list:
            logging.error(f"在目录 '{args.input_dir}' 中未找到任何 *.ll 文件。")
            return
    except FileNotFoundError:
        logging.error(f"输入目录 '{args.input_dir}' 不存在。")
        return

    logging.info(f"找到 {len(file_list)} 个 LLVM IR 文件，将使用 'spawn' 模式和 {args.max_workers} 个进程开始生成...")
    generate_inst2vec_spectrum_robust(file_list, args.output_path, max_workers=args.max_workers, timeout=args.timeout)


if __name__ == '__main__':
    main()