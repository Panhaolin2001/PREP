# ==============================================================================
# step2_build_vocabulary_kmeans.py
#
# 目的:
#   读取步骤 1 生成的巨大语料库，使用 faiss 进行高效的 K-Means 聚类，
#   最终生成一个 "质心词汇表" 和一个可用于查询的 faiss 索引。
#   (这是您最初的 Step 2 版本，用于消融实验或基准对比)
#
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
    all_chunks = [];
    with open(file_path, 'rb') as f:
        fsz = os.fstat(f.fileno()).st_size
        while f.tell() < fsz:
            try: all_chunks.append(np.load(f, allow_pickle=True))
            except ValueError: break
    if not all_chunks: return np.array([])
    return np.concatenate(all_chunks)

def main():
    parser = argparse.ArgumentParser(description="步骤 2 (K-Means版): 使用 K-Means 聚类构建行为词汇表。")
    parser.add_argument('--corpus_file', type=str, default="/root/project/PREP/run_clusterfix_PQ/output/corpus/reaction_vectors_relative.npy")
    parser.add_argument('--output_dir', type=str, default="/root/project/PREP/run_clusterfix_PQ/output/vocabulary")
    # --- 关键修改: 恢复 K-Means 参数 ---
    parser.add_argument('--num_clusters', '-K', type=int, default=1792, help="要创建的“单词”数量 (K-Means 中的 K)。")
    # --- 采样和 GPU 参数保留 ---
    parser.add_argument('--sample_fraction', type=float, default=1.0)
    parser.add_argument('--use_gpu', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    np.random.seed(args.seed)

    # --- 初始化 ---
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "step2_build_vocabulary_kmeans.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])

    logging.info("--- 步骤 2 (K-Means版): 开始构建行为词汇表 ---")
    start_time = time.time()

    # 1. 准备 K-Means 训练
    d = 56  # 向量维度
    k = args.num_clusters
    logging.info(f"配置 K-Means: 维度(d)={d}, 簇数(K)={k}")
    
    # 2. 采样数据
    logging.info(f"正在加载并采样 {args.sample_fraction * 100:.1f}% 的数据用于训练 K-Means...")
    all_data = stream_read_npy(args.corpus_file)
    total_vectors_seen = len(all_data)
    if total_vectors_seen == 0: logging.error("未能加载任何数据。"); return
    
    sample_size = int(total_vectors_seen * args.sample_fraction)
    if sample_size == 0: logging.error("采样数量为 0。"); return

    indices = np.random.choice(total_vectors_seen, size=sample_size, replace=False)
    training_data = all_data[indices].astype('float32')
    logging.info(f"总共 {total_vectors_seen} 个向量，采样了 {len(training_data)} 个向量用于训练。")

    # 3. 训练 K-Means
    logging.info("开始训练 K-Means 模型...")
    training_start_time = time.time()
    
    # --- 关键修改: 使用 faiss.Kmeans ---
    kmeans = faiss.Kmeans(d=d, k=k, niter=20, verbose=True, seed=args.seed)
    
    if args.use_gpu and faiss.get_num_gpus() > 0:
        logging.info(f"使用 {faiss.get_num_gpus()} 个 GPU 进行 K-Means 训练。")
        # Kmeans 对象自身可以处理 GPU，只需指定 gpu=True 索引
        gpu_resources = [faiss.StandardGpuResources() for _ in range(faiss.get_num_gpus())]
        kmeans.index = faiss.index_cpu_to_all_gpus(faiss.IndexFlatL2(d), res=gpu_resources)

    kmeans.train(training_data)
    centroids = kmeans.centroids
        
    training_end_time = time.time()
    logging.info(f"K-Means 训练完成，耗时: {training_end_time - training_start_time:.2f} 秒。")

    # 4. 保存质心词汇表
    centroids_path = os.path.join(args.output_dir, "centroids_vocabulary.npy")
    logging.info(f"正在保存 {centroids.shape[0]}x{centroids.shape[1]} 的质心词汇表到: {centroids_path}")
    np.save(centroids_path, centroids)

    # 5. 构建并保存用于快速查询的 Faiss 索引
    logging.info("正在构建用于查询的 Faiss 索引...")
    index = faiss.IndexFlatL2(d)
    index.add(centroids)
    
    index_path = os.path.join(args.output_dir, "faiss_index.bin")
    logging.info(f"正在保存 Faiss 索引到: {index_path}")
    faiss.write_index(index, index_path)

    end_time = time.time()
    logging.info("--- 步骤 2 (K-Means版): 行为词汇表构建完成 ---")
    logging.info(f"总耗时: {end_time - start_time:.2f} 秒。")
    logging.info(f"产出文件:")
    logging.info(f"  - 质心 ('单词'): {centroids_path}")
    logging.info(f"  - 查询索引 (分词器): {index_path}")

if __name__ == '__main__':
    main()