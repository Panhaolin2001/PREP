# ==============================================================================
# step2_build_vocabulary_pq.py
#
# 目的:
#   使用乘积量化 (Product Quantization, PQ) 来构建一个结构更精细、
#   信息损失更少的“行为词汇表”。
#
# 运行示例:
# python step2_build_vocabulary_pq.py \
#     --corpus_file "output/corpus/reaction_vectors_relative_log.npy" \
#     --output_dir "output/vocabulary_pq" \
#     --num_subquantizers 7 \
#     --sample_fraction 0.1
# ==============================================================================

import os
import argparse
import logging
import numpy as np
import time

try:
    import faiss
except ImportError:
    print("="*60); print("错误: 未找到 faiss 包。"); print("="*60); exit()

# --- 核心函数 (不变) ---
def stream_read_npy(file_path):
    # (与您之前的脚本相同)
    all_chunks = [];
    with open(file_path, 'rb') as f:
        fsz = os.fstat(f.fileno()).st_size
        while f.tell() < fsz:
            try: all_chunks.append(np.load(f, allow_pickle=True))
            except ValueError: break
    if not all_chunks: return np.array([])
    return np.concatenate(all_chunks)

def main():
    parser = argparse.ArgumentParser(description="步骤 2 (PQ版): 使用乘积量化构建行为词汇表。")
    parser.add_argument('--corpus_file', type=str, default="/root/project/PREP/run_clusterfix_PQ/output/corpus/reaction_vectors.npy")
    parser.add_argument('--output_dir', type=str, default="/root/project/PREP/run_clusterfix_PQ/output/vocabulary_no_relative")
    # --- 关键修改: PQ 相关参数 ---
    parser.add_argument('--num_subquantizers', '-M', type=int, default=7, help="PQ 的子量化器数量 (M)。必须能被向量维度 56 整除。")
    parser.add_argument('--bits_per_code', type=int, default=8, help="每个子量化器中质心数量的比特数 (通常为 8，即 2^8=256 个质心)。")
    # --- 采样和 GPU 参数保留 ---
    parser.add_argument('--sample_fraction', type=float, default=1)
    parser.add_argument('--use_gpu', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    np.random.seed(args.seed)

    # --- 初始化 ---
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "step2_build_vocabulary_pq.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])

    logging.info("--- 步骤 2 (PQ版): 开始构建行为词汇表 ---")
    start_time = time.time()

    # 1. 准备 PQ 训练
    d = 56  # 向量维度
    M = args.num_subquantizers
    n_bits = args.bits_per_code
    k_star = 2**n_bits # 每个子空间的质心数, 通常是 256

    if d % M != 0:
        logging.error(f"错误: 向量维度 ({d}) 必须能被子量化器数量 M ({M}) 整除。"); return
    
    logging.info(f"配置 Product Quantization: 维度(d)={d}, 子量化器(M)={M}, 子空间维度={d//M}, 每子空间质心数={k_star}")
    
    # 2. 采样数据 (与 K-Means 版本相同)
    logging.info(f"正在加载并采样 {args.sample_fraction * 100:.1f}% 的数据用于训练 PQ...")
    all_data = stream_read_npy(args.corpus_file)
    total_vectors_seen = len(all_data)
    if total_vectors_seen == 0: logging.error("未能加载任何数据。"); return
    
    sample_size = int(total_vectors_seen * args.sample_fraction)
    if sample_size == 0: logging.error("采样数量为 0。"); return

    indices = np.random.choice(total_vectors_seen, size=sample_size, replace=False)
    training_data = all_data[indices].astype('float32')
    logging.info(f"总共 {total_vectors_seen} 个向量，采样了 {len(training_data)} 个向量用于训练。")

    # 3. 训练 PQ 量化器
    logging.info("开始训练 Product Quantizer...")
    training_start_time = time.time()
    
    # 创建一个 PQ 索引。IndexPQ 是 Faiss 中实现 PQ 的核心类
    # 它本身就是一个索引，同时在训练后也包含了量化器（词汇表）
    pq_index = faiss.IndexPQ(d, M, n_bits)

    if args.use_gpu and faiss.get_num_gpus() > 0:
        logging.info(f"使用 {faiss.get_num_gpus()} 个 GPU 进行 PQ 训练。")
        gpu_index = faiss.index_cpu_to_all_gpus(pq_index)
        gpu_index.train(training_data)
        # 训练完成后，需要将索引（包含训练好的量化器）拷回 CPU 以便保存
        pq_index = faiss.index_gpu_to_cpu(gpu_index)
    else:
        if args.use_gpu: logging.warning("指定了 --use_gpu 但未找到 GPU，回退到 CPU。")
        logging.info("使用 CPU 进行 PQ 训练...")
        pq_index.train(training_data)
        
    training_end_time = time.time()
    logging.info(f"PQ 训练完成，耗时: {training_end_time - training_start_time:.2f} 秒。")

    # 4. 保存 PQ 索引/词汇表
    # 对于 PQ，索引文件本身就包含了所有的“子词典”信息。
    # 我们不再需要单独保存质心文件。
    index_path = os.path.join(args.output_dir, "pq_index.bin")
    logging.info(f"正在保存 Product Quantizer (包含词汇表) 到: {index_path}")
    faiss.write_index(pq_index, index_path)

    end_time = time.time()
    logging.info("--- 步骤 2 (PQ版): 行为词汇表构建完成 ---")
    logging.info(f"总耗时: {end_time - start_time:.2f} 秒。")
    logging.info(f"产出文件 (PQ索引/词汇表): {index_path}")
    logging.info("后续步骤 (step3) 需要进行相应修改，以加载此 pq_index.bin 文件并进行编码。")

if __name__ == '__main__':
    main()