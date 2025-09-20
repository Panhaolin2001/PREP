import os
import argparse
import logging
import numpy as np
from pathlib import Path
from tqdm import tqdm
from scipy.spatial.distance import pdist, squareform, cosine 
import time
# 关键修改: concurrent.futures 库保持不变，但我们调用的类会变
import concurrent.futures
from functools import partial

# --- 假设的依赖项 ---
# (这部分保持不变)
try:
    from LLVMEnv.actionspace.Grace_list import population as pass_sequences_population
    from LLVMEnv.obsUtility.Autophase import get_autophase_obs
    from LLVMEnv.common import GenerateOptimizedLLCode
except ImportError:
    # 占位符
    pass_sequences_population = ['-O3'] * 100
    def get_autophase_obs(ir_code_str, llvm_version): return np.random.rand(56)
    def GenerateOptimizedLLCode(ir_code_str, probe, llvm_tools_path): return ir_code_str

# --- 真实代码从这里开始 ---

def find_ll_files(directory):
    # (无变化)
    logging.info(f"Searching for .ll files in {directory}...")
    files = sorted(list(Path(directory).rglob('*.ll')))
    logging.info(f"Found {len(files)} .ll files.")
    return files

def process_program_worker(ll_file, probes, llvm_version, llvm_tools_path):
    # (无变化)
    try:
        with open(ll_file, 'r', errors='ignore') as f: ir_code_str = f.read()
    except Exception as e:
        logging.error(f"Failed to read {ll_file}: {e}"); return None, None, ll_file
    try:
        h_orig = np.array(get_autophase_obs(ir_code_str, llvm_version), dtype=np.float32)
        if h_orig.shape != (56,):
            logging.error(f"Initial feature for {ll_file} has incorrect shape: {h_orig.shape}"); return None, None, ll_file
    except Exception as e:
        logging.error(f"Failed to compute initial features for {ll_file}: {e}"); return None, None, ll_file
    program_spectrum = []
    for probe in probes:
        try:
            optimized_code = GenerateOptimizedLLCode(ir_code_str, probe, llvm_tools_path)
            h_opt = np.array(get_autophase_obs(optimized_code, llvm_version), dtype=np.float32)
            program_spectrum.append(h_opt - h_orig)
        except Exception as e:
            logging.warning(f"Failed to apply probe {probe} on {ll_file}. Using zero vector. Error: {e}")
            program_spectrum.append(np.zeros(56, dtype=np.float32))
    return h_orig, np.stack(program_spectrum), ll_file

def compute_features_and_spectrums_parallel(ll_files, probes, llvm_version, llvm_tools_path, num_workers):
    initial_features, reaction_spectrums, successful_files = [], [], []
    worker_func = partial(process_program_worker, probes=probes, llvm_version=llvm_version, llvm_tools_path=llvm_tools_path)
    
    # 关键修改: 将 ThreadPoolExecutor 更换为 ProcessPoolExecutor
    # 这将利用多核CPU真正地并行执行CPU密集型任务
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        # executor.map 的用法保持完全相同
        results = list(tqdm(executor.map(worker_func, ll_files), total=len(ll_files), desc="[Stage 1] Processing Programs (Parallel)"))
        
    for h_orig, spectrum, ll_file in results:
        if h_orig is not None and spectrum is not None:
            initial_features.append(h_orig); reaction_spectrums.append(spectrum); successful_files.append(ll_file)
        else:
            logging.error(f"Skipping program {ll_file} due to processing errors.")
    if not initial_features: return np.array([]), np.array([]), []
    return np.stack(initial_features), np.stack(reaction_spectrums), successful_files

def build_graph_edges_optimized(spectrums, graph_type, k):
    # (无变化，此函数已经是高效的向量化实现，无需多进程)
    num_programs, num_probes, _ = spectrums.shape
    desc_prefix = "[Stage 2] "

    logging.info(f"{desc_prefix}Computing aggregate similarity matrix using vectorized operations...")
    agg_sim_matrix = np.zeros((num_programs, num_programs), dtype=np.float32)

    for i in tqdm(range(num_probes), desc=f"{desc_prefix}Vectorized Similarity"):
        probe_reaction_data = spectrums[:, i, :]
        is_valid = np.any(probe_reaction_data != 0, axis=1)
        valid_indices = np.where(is_valid)[0]
        
        if len(valid_indices) < 2:
            continue

        valid_data = probe_reaction_data[valid_indices]
        distances_condensed = pdist(valid_data, 'cosine')
        similarities_condensed = 1 - distances_condensed
        similarities_square = squareform(similarities_condensed)
        
        full_probe_sim_matrix = np.zeros((num_programs, num_programs), dtype=np.float32)
        full_probe_sim_matrix[np.ix_(valid_indices, valid_indices)] = similarities_square
        agg_sim_matrix += full_probe_sim_matrix

    agg_sim_matrix /= num_probes
    np.fill_diagonal(agg_sim_matrix, 0)

    edge_index_i, edge_index_j = [], []
    if graph_type == 'full':
        logging.info(f"{desc_prefix}Building full graph edges...")
        rows, cols = np.where(np.triu(agg_sim_matrix, k=1) > -np.inf)
        edge_index_i, edge_index_j = rows.tolist(), cols.tolist()
        edge_index_i.extend(cols.tolist())
        edge_index_j.extend(rows.tolist())
        
    elif graph_type == 'knn':
        logging.info(f"{desc_prefix}Finding K-nearest neighbors (K={k})...")
        edge_set = set()
        for i in range(num_programs):
            neighbor_indices = np.argsort(-agg_sim_matrix[i, :])
            for neighbor_idx in neighbor_indices[:k]:
                if i != neighbor_idx:
                    edge = tuple(sorted((i, neighbor_idx)))
                    edge_set.add(edge)
        
        if not edge_set: return np.empty((2,0), dtype=np.int64), np.empty((0,num_probes), dtype=np.float32)
        rows, cols = zip(*list(edge_set))
        edge_index_i, edge_index_j = list(rows), list(cols)
        edge_index_i.extend(cols)
        edge_index_j.extend(rows)
    
    logging.info(f"{desc_prefix}Calculating full edge features for {len(set(zip(edge_index_i, edge_index_j)))} unique edges...")
    
    def get_relationship_vector(spec1, spec2):
        sims = [1 - cosine(spec1[i], spec2[i]) if not np.allclose(spec1[i], 0) and not np.allclose(spec2[i], 0) else 0.0 for i in range(num_probes)]
        return np.array(sims, dtype=np.float32)

    edge_features = []
    edge_feature_cache = {}
    unique_edges = set(zip(edge_index_i, edge_index_j))
    for i, j in tqdm(unique_edges, desc=f"{desc_prefix}Calculating Edge Features"):
        edge_key = tuple(sorted((i, j)))
        if edge_key not in edge_feature_cache:
            edge_feature_cache[edge_key] = get_relationship_vector(spectrums[i], spectrums[j])
    
    # Reconstruct the full edge_features list from the cache
    edge_features = [edge_feature_cache[tuple(sorted((i, j)))] for i, j in zip(edge_index_i, edge_index_j)]

    if not edge_features:
        return np.empty((2, 0), dtype=np.int64), np.empty((0, num_probes), dtype=np.float32)

    return np.array([edge_index_i, edge_index_j], dtype=np.int64), np.stack(edge_features)

def main():
    # (main 函数无变化)
    parser = argparse.ArgumentParser(description="Build a Program Relationship Graph with Caching.")
    parser.add_argument('--data_dir', type=str, required=True, help="Directory containing .ll files for training.")
    parser.add_argument('--output_dir', type=str, required=True, help="Directory to save the final graph and intermediate files.")
    parser.add_argument('--graph_type', type=str, default='knn', choices=['full', 'knn'], help="Type of graph to build.")
    parser.add_argument('--k_neighbors', type=int, default=10, help="Number of neighbors K for K-NN graph.")
    parser.add_argument('--num_probes', type=int, default=100, help="Number of pass sequences to use as probes.")
    parser.add_argument('--num_workers', type=int, default=None, help="Number of parallel workers. Defaults to all available cores.")
    parser.add_argument('--llvm_version', type=str, default="llvm-10.0.0", help="LLVM version for Autophase.")
    parser.add_argument('--llvm_tools_path', type=str, default=None, help="Path to LLVM tools bin directory.")
    parser.add_argument('--log_file', type=str, default='build_graph.log', help="File to write logs to.")
    parser.add_argument('--force_recompute', action='store_true', help="Force re-computation and ignore existing cache files.")
    
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, args.log_file)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])
    
    start_time = time.time()
    logging.info("--- Starting Graph Build Process ---")
    logging.info(f"Parameters: {vars(args)}")

    spectrum_cache_path = os.path.join(args.output_dir, "spectrums_cache.npz")
    if os.path.exists(spectrum_cache_path) and not args.force_recompute:
        logging.info(f"Cache hit! Loading features and spectrums from {spectrum_cache_path}...")
        cached_data = np.load(spectrum_cache_path, allow_pickle=True)
        initial_features, reaction_spectrums, successful_files = cached_data['initial_features'], cached_data['reaction_spectrums'], cached_data['successful_files']
    else:
        logging.info(f"Cache miss or --force_recompute=true. Starting Stage 1: Feature and Spectrum Computation...")
        ll_files = find_ll_files(args.data_dir)
        if not ll_files: logging.error("No .ll files found. Exiting."); return
        probes = pass_sequences_population[:args.num_probes]
        logging.info(f"Using {len(probes)} pass sequences as probes.")
        initial_features, reaction_spectrums, successful_files = compute_features_and_spectrums_parallel(
            ll_files, probes, args.llvm_version, args.llvm_tools_path, args.num_workers)
        if successful_files:
            logging.info(f"Saving Stage 1 results to cache: {spectrum_cache_path}")
            np.savez_compressed(spectrum_cache_path, initial_features=initial_features, reaction_spectrums=reaction_spectrums,
                                successful_files=np.array([str(p) for p in successful_files]))

    if len(successful_files) == 0:
        logging.error("No programs were successfully processed. Cannot build graph. Exiting.")
        return

    logging.info(f"Successfully processed/loaded {len(successful_files)} programs.")

    edge_index, edge_features = build_graph_edges_optimized(
        reaction_spectrums, args.graph_type, args.k_neighbors
    )
    logging.info(f"Graph built. Number of nodes: {len(successful_files)}, Number of edges: {edge_index.shape[1]}")

    final_output_path = os.path.join(args.output_dir, "program_graph.npz")
    np.savez_compressed(
        final_output_path,
        node_features=initial_features,
        edge_index=edge_index,
        edge_features=edge_features,
        ll_files=np.array([str(p) for p in successful_files])
    )
    logging.info(f"Final graph data successfully saved to {final_output_path}")
    
    end_time = time.time()
    logging.info(f"--- Graph Build Process Finished in {end_time - start_time:.2f} seconds ---")

if __name__ == "__main__":
    main()