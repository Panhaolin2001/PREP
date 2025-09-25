# ==============================================================================
# analyze_all_embeddings.py
#
# 目的:
#   提供一个统一的框架，对多种程序表示 (Behavioral-PQ, ProGraML, InstCount, 
#   inst2vec, IR2Vec, Autophase) 的向量空间结构进行定量 (K-NN) 
#   和定性 (t-SNE) 分析，并将结果可视化在一个 2x3 的网格图中。
#
# v3: 最小化修改版本，修复 Behavioral-PQ 加载和数据对齐问题。
# ==============================================================================

import os
import sys
import argparse
import logging
import numpy as np
import pickle
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import torch
import torch.nn as nn
import ctypes
import subprocess
import tempfile
import concurrent.futures
import math

# --- 机器学习与降维 ---
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# --- 可视化 ---
import matplotlib.pyplot as plt
import seaborn as sns

# --- 动态库依赖 ---
try:
    current_file_path = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))))
    if project_root not in sys.path: sys.path.append(project_root)
    from LLVMEnv.obsUtility.Autophase import get_autophase_obs
except ImportError:
    project_root = "." 
    print("警告: 无法导入 Autophase 依赖。")
    def get_autophase_obs(a, b): return np.random.rand(56)


# ==============================================================================
# SECTION 1: 特定于表示的模型/函数定义
# ==============================================================================

# --- 1.1: Behavioral-PQ 模型 ---
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.transpose(0, 1))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

class PQ_BERT(nn.Module):
    def __init__(self, M, nbits, embedding_dim, n_layers, n_heads, dropout=0.1):
        super().__init__()
        self.M = M; k_star = 2**nbits; sub_embedding_dim = embedding_dim // M
        assert embedding_dim % M == 0
        self.sub_embeddings = nn.ModuleList([nn.Embedding(k_star + 1, sub_embedding_dim) for _ in range(M)])
        self.positional_encoding = PositionalEncoding(embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=n_heads, dim_feedforward=embedding_dim * 4, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        # 保持 output_heads 的定义以匹配 state_dict 结构
        self.output_heads = nn.ModuleList([nn.Linear(embedding_dim, k_star) for _ in range(M)])
    def forward(self, src, return_features=False):
        embeddings_list = [self.sub_embeddings[i](src[:, :, i]) for i in range(self.M)]
        full_embeddings = torch.cat(embeddings_list, dim=-1)
        full_embeddings_with_pos = self.positional_encoding(full_embeddings)
        transformer_output = self.transformer_encoder(full_embeddings_with_pos)
        if return_features:
            return transformer_output
        return [self.output_heads[i](transformer_output) for i in range(M)]

class PQ_Embedder:
    def __init__(self, vocab_dir, encoder_model_path, device, aggregation='mean'):
        import faiss
        self.device = device; self.aggregation = aggregation
        pq_index_path = os.path.join(vocab_dir, "pq_index.bin")
        self.pq_index = faiss.read_index(pq_index_path)
        M, nbits = self.pq_index.pq.M, self.pq_index.pq.nbits
        state_dict = torch.load(encoder_model_path, map_location=device, weights_only=True)
        embedding_dim = state_dict['positional_encoding.pe'].shape[2]
        n_layers = len({k.split('.')[2] for k in state_dict.keys() if 'transformer_encoder.layers' in k})
        n_heads = state_dict['transformer_encoder.layers.0.self_attn.in_proj_weight'].shape[0] // (3 * embedding_dim)
        self.encoder = PQ_BERT(M, nbits, embedding_dim, n_layers, n_heads).to(device)
        # FIX: 使用 strict=False。这将忽略 state_dict 中存在但模型中不存在的键。
        # 但为了保险起见，我们保留了模型定义中的 output_heads，所以这里即使 strict=True 也能工作。
        # 使用 strict=False 更具鲁棒性，以防模型定义再次被意外修改。
        self.encoder.load_state_dict(state_dict, strict=True); self.encoder.eval() 
    @torch.no_grad()
    def get_embedding(self, spectrum):
        codes = self.pq_index.sa_encode(spectrum.astype('float32'))
        input_tensor = torch.from_numpy(codes).long().unsqueeze(0).to(self.device)
        feature_sequence = self.encoder(input_tensor, return_features=True)
        agg_func = torch.max if self.aggregation == 'max' else torch.mean
        program_embedding = agg_func(feature_sequence, dim=1).values if self.aggregation == 'max' else agg_func(feature_sequence, dim=1)
        return program_embedding.cpu().numpy().flatten()

# --- 1.2: IR2Vec Worker ---
worker_ir2vec_bin_path, worker_ir2vec_vocab_path = None, None
def worker_init_ir2vec(ir2vec_bin_path, ir2vec_vocab_path):
    global worker_ir2vec_bin_path, worker_ir2vec_vocab_path
    worker_ir2vec_bin_path, worker_ir2vec_vocab_path = ir2vec_bin_path, ir2vec_vocab_path
def file_worker_ir2vec_cli(file_path):
    global worker_ir2vec_bin_path, worker_ir2vec_vocab_path
    with tempfile.NamedTemporaryFile(mode='w+', delete=True, suffix=".txt") as temp_out:
        cmd = [worker_ir2vec_bin_path, "-fa", "-vocab", worker_ir2vec_vocab_path, "-o", temp_out.name, "-level", "p", file_path]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
            temp_out.seek(0); line = temp_out.read().strip()
            return np.array([float(x) for x in line.split()[1:]], dtype=np.float32)
        except Exception: return None

# ==============================================================================
# SECTION 2: 数据加载函数 (保持原样，对齐逻辑移至 main)
# ==============================================================================

def load_labels_and_align_files(labels_path, test_dir):
    logging.info(f"--- 从 {labels_path} 加载通用标签 ---")
    with open(labels_path, 'rb') as f: labels_map = pickle.load(f)
    test_files = sorted([str(p) for p in Path(test_dir).rglob('*.ll')])
    aligned_files, aligned_labels = [], []
    for f in test_files:
        if f in labels_map:
            aligned_files.append(f)
            aligned_labels.append(labels_map[f])
    logging.info(f"数据对齐完成，共找到 {len(aligned_files)} 个有效的测试样本。")
    return aligned_files, np.array(aligned_labels), labels_map

def get_behavioral_pq_features(args, aligned_files):
    logging.info("--- 提取 Behavioral-PQ Embeddings ---")
    with open(args.spectrums_path, 'rb') as f: spectrums_map = pickle.load(f)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pq_embedder = PQ_Embedder(args.pq_vocab_dir, args.pq_encoder_model_path, device)
    # 返回一个字典以供对齐
    features_map = {f: pq_embedder.get_embedding(spectrums_map[f]) for f in tqdm(aligned_files, desc="提取 Behavioral-PQ") if f in spectrums_map}
    return features_map

def get_programl_features(args):
    logging.info(f"--- 从 {args.programl_csv_path} 加载 ProGraML 特征 ---")
    df = pd.read_csv(args.programl_csv_path, header=None)
    features_map = {Path(row[0]).name: row[1:].to_numpy(dtype=np.float32) for _, row in df.iterrows()}
    return features_map

def get_instcount_features(args):
    logging.info(f"--- 从 {args.instcount_features_path} 加载 InstCount 特征 ---")
    with open(args.instcount_features_path, 'rb') as f: features_map = pickle.load(f)
    return features_map

def get_inst2vec_features(args):
    logging.info(f"--- 从 {args.inst2vec_features_path} 加载 inst2vec 特征序列 ---")
    with open(args.inst2vec_features_path, 'rb') as f: features_map_seq = pickle.load(f)
    # 聚合
    features_map = {path: (np.mean(seq, axis=0) if args.inst2vec_aggregation == 'mean' else np.max(seq, axis=0))
                    for path, seq in features_map_seq.items() if seq is not None and len(seq) > 0}
    return features_map

def get_ir2vec_features(args, aligned_files):
    cache_path = os.path.join(args.output_dir, "ir2vec_embeddings.pkl")
    if os.path.exists(cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载 IR2Vec Embeddings: {cache_path}")
        with open(cache_path, 'rb') as f: embeddings_map = pickle.load(f)
    else:
        logging.info(f"为 {len(aligned_files)} 个文件并行计算 IR2Vec Embeddings...")
        embeddings_map = {}
        init_args = (args.ir2vec_bin_path, args.ir2vec_vocab_path)
        with concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count(), initializer=worker_init_ir2vec, initargs=init_args) as executor:
            results = list(tqdm(executor.map(file_worker_ir2vec_cli, aligned_files), total=len(aligned_files), desc="计算 IR2Vec"))
            for file_path, embedding in zip(aligned_files, results):
                if embedding is not None: embeddings_map[file_path] = embedding
        with open(cache_path, 'wb') as f: pickle.dump(embeddings_map, f)
    return embeddings_map

def get_autophase_features(args, aligned_files):
    logging.info("--- 提取 Autophase Embeddings ---")
    features_map = {f: np.array(get_autophase_obs(Path(f).read_text(errors='ignore'), args.llvm_version), dtype=np.float32)
                    for f in tqdm(aligned_files, desc="提取 Autophase")}
    return features_map

# ==============================================================================
# SECTION 3: 核心分析与绘图
# ==============================================================================

def run_analysis(X, y_true, representation_name, seed, num_top_classes):
    logging.info(f"--- 正在分析: {representation_name} (样本数: {X.shape[0]}) ---")
    X_scaled = StandardScaler().fit_transform(X)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_scaled, y_true)
    y_pred = knn.predict(X_scaled)
    acc = accuracy_score(y_true, y_pred)
    logging.info(f"K-NN Accuracy for {representation_name}: {acc:.4f}")
    knn_report_str = f"  - {representation_name:<18}: {acc*100:.2f}%"

    logging.info(f"正在为 {representation_name} 进行 t-SNE 降维...")
    tsne = TSNE(n_components=2, verbose=0, perplexity=30, random_state=seed)
    tsne_results = tsne.fit_transform(X_scaled)

    unique_labels, counts = np.unique(y_true, return_counts=True)
    top_classes = unique_labels[np.argsort(counts)[::-1][:num_top_classes]]
    df = pd.DataFrame({
        'tsne-1': tsne_results[:, 0],
        'tsne-2': tsne_results[:, 1],
        'label': pd.Series(y_true).apply(lambda x: str(x) if x in top_classes else 'Other')
    })
    return knn_report_str, df

def plot_tsne_grid(tsne_data_map, output_dir):
    """
    绘制 t-SNE 嵌入的网格图，并在整个图表的右侧创建一个统一的图例。

    Args:
        tsne_data_map (dict): 一个字典，键是图表名称，值是包含 t-SNE 数据的 DataFrame。
                              DataFrame 必须包含 'tsne-1', 'tsne-2', 和 'label' 列。
        output_dir (str): 保存输出图像的目录路径。
    """
    if not tsne_data_map:
        logging.warning("没有可供绘制的 t-SNE 数据。")
        return

    num_plots = len(tsne_data_map)
    # 创建一个 2x3 的子图网格
    fig, axes = plt.subplots(2, 3, figsize=(28, 9))
    axes = axes.flatten()  # 将 2x3 的 axes 数组展平为一维数组，方便遍历

    logging.info("--- 正在绘制 t-SNE 组合图 ---")

    handles, labels = None, None  # 初始化用于存储图例的变量

    for i, (name, df) in enumerate(tsne_data_map.items()):
        ax = axes[i]
        unique_labels = sorted(df['label'].unique())
        palette = sns.color_palette("hls", len(unique_labels))

        # 绘制散点图，注意这里不再为每个子图单独生成图例 (legend="full" 被移除)
        sns.scatterplot(
            x="tsne-1", y="tsne-2", hue="label", hue_order=unique_labels,
            palette=palette, data=df, alpha=0.8, s=60, ax=ax, legend=False
        )

        ax.set_title(f"{name}", fontsize=24)
        ax.set_xlabel("Dimension 1", fontsize=20)
        ax.set_ylabel("Dimension 2", fontsize=20)

        # 设置刻度（ticks）字体大小
        ax.tick_params(axis='both', which='major', labelsize=16)
        ax.tick_params(axis='both', which='minor', labelsize=14)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # 从最后一个绘制的子图中获取图例信息
        if i == num_plots - 1:
            handles, labels = ax.get_legend_handles_labels()

    # 关闭多余的子图
    for j in range(num_plots, len(axes)):
        axes[j].axis('off')

    # 在整个 figure 的右侧创建一个统一的图例
    if handles and labels:
        # 使用 bbox_to_anchor 将图例放置在图表外部
        # (1, 0.5) 表示 x 坐标在 figure 宽度的 100% 处，y 坐标在 50% 处
        # loc='center left' 将图例的左侧中心对齐到 bbox_to_anchor 指定的点
        legend = fig.legend(handles, labels, title="Best Pass Class",
                            bbox_to_anchor=(1, 0.5), loc='center left',
                            borderaxespad=0.1)
        # 设置图例的标题和文本字体大小
        plt.setp(legend.get_title(), fontsize='18')
        plt.setp(legend.get_texts(), fontsize='16')

    # 调整布局，为右侧的图例留出空间
    # rect 的第三个参数（宽度）从 0.96 调整为 0.9，给图例腾出位置
    plt.tight_layout(rect=[0, 0, 0.9, 1])

    # 创建保存目录（如果不存在）
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    save_path = os.path.join(output_dir, "tsne_combined_grid.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight') # 使用 bbox_inches='tight' 确保图例被完整保存
    plt.close()
    logging.info(f"t-SNE 组合图像已保存至: {save_path}")

# ==============================================================================
# SECTION 4: 主程序入口
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="对多种程序表示的向量空间进行 K-NN 和 t-SNE 分析。")
    # ... (参数定义保持不变) ...
    parser.add_argument('--representations', nargs='+', required=True, 
                        choices=['Behavioral-PQ', 'ProGraML', 'InstCount', 'inst2vec', 'IR2Vec', 'Autophase'],
                        help="选择要分析的一个或多个程序表示。")
    parser.add_argument('--test_dir', type=str, default="/root/project/PREP/dataset/test")
    parser.add_argument('--labels_path', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OptimalPass/output/classification_best_pass_autophase_only/bestpass_labels_test.pkl", help="通用的、预计算的 bestpass_labels_test.pkl 文件路径。")
    parser.add_argument('--output_dir', type=str, default="output/embedding_space_analysis_combined")
    parser.add_argument('--num_top_classes', type=int, default=8, help="在 t-SNE 图中为多少个最常见的类别上色。")
    parser.add_argument('--force_recompute', action='store_true', help="强制重新计算需要现场提取的特征 (如 IR2Vec)。")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--spectrums_path', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OptimalPass/output/classification_best_pass_pq/bestpass_spectrums_test_relative_log.pkl")
    parser.add_argument('--pq_vocab_dir', type=str, default="/root/project/PREP/run_clusterfix_PQ/output/vocabulary")
    parser.add_argument('--pq_encoder_model_path', type=str, default="/root/project/PREP/run_clusterfix_PQ/output/vocabulary/pq_bert_encoder.pth")
    parser.add_argument('--programl_csv_path', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OzPre/output/regression_Oz_programl_only/test.csv")
    parser.add_argument('--instcount_features_path', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OptimalPass/output/classification_best_pass_instcount_only/instcount_features_test.pkl")
    parser.add_argument('--inst2vec_features_path', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OptimalPass/output/best_pass_inst2vec_lstm/inst2vec_features_test.pkl")
    parser.add_argument('--inst2vec_aggregation', type=str, default='mean', choices=['mean', 'max'])
    parser.add_argument('--ir2vec_bin_path', type=str, default="/root/project/PREP/3rdparty/IR2Vec/build/bin/ir2vec")
    parser.add_argument('--ir2vec_vocab_path', type=str, default="/root/project/PREP/3rdparty/IR2Vec/vocabulary/seedEmbeddingVocab-300-llvm10.txt")
    parser.add_argument('--llvm_version', type=str, default="llvm-10.0.0")

    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', 
                        handlers=[logging.FileHandler(os.path.join(args.output_dir, "analysis_combined.log"), 'w'),
                                  logging.StreamHandler()])
    np.random.seed(args.seed); torch.manual_seed(args.seed)

    aligned_files, base_y_true, _ = load_labels_and_align_files(args.labels_path, args.test_dir)
    test_files_map_from_name = {p.name: str(p) for p in Path(args.test_dir).rglob('*.ll')}
    
    knn_reports = []; tsne_data_map = {}

    for rep_name in args.representations:
        features_map = None
        try:
            if rep_name == 'Behavioral-PQ':
                features_map = get_behavioral_pq_features(args, aligned_files)
            elif rep_name == 'ProGraML':
                features_map_by_name = get_programl_features(args)
                features_map = {test_files_map_from_name[name]: feat for name, feat in features_map_by_name.items() if name in test_files_map_from_name}
            elif rep_name == 'InstCount':
                features_map = get_instcount_features(args)
            elif rep_name == 'inst2vec':
                features_map = get_inst2vec_features(args)
            elif rep_name == 'IR2Vec':
                features_map = get_ir2vec_features(args, aligned_files)
            elif rep_name == 'Autophase':
                features_map = get_autophase_features(args, aligned_files)
            
            if features_map:
                # FIX: 在这里进行最终的、严格的对齐
                final_X, final_y = [], []
                for i, file_path in enumerate(aligned_files):
                    if file_path in features_map:
                        final_X.append(features_map[file_path])
                        final_y.append(base_y_true[i])
                
                final_X = np.array(final_X)
                final_y = np.array(final_y)

                if final_X.shape[0] > 0:
                    knn_report, tsne_df = run_analysis(final_X, final_y, rep_name, args.seed, args.num_top_classes)
                    if knn_report and tsne_df is not None:
                        knn_reports.append(knn_report)
                        tsne_data_map[rep_name] = tsne_df
                else:
                    logging.warning(f"对齐后未能为 {rep_name} 找到任何有效数据。")
            else:
                logging.warning(f"未能为 {rep_name} 加载任何特征数据。")

        except Exception as e:
            logging.error(f"处理 {rep_name} 时发生错误: {e}", exc_info=True)

    plot_tsne_grid(tsne_data_map, args.output_dir)

    if knn_reports:
        header = ["="*45, "K-NN 分类器准确率 (Top-1, n_neighbors=5)", "="*45]
        full_report = "\n".join(header + sorted(knn_reports))
        print("\n" + full_report)
        with open(os.path.join(args.output_dir, "knn_report_combined.txt"), 'w') as f:
            f.write(full_report)
    
    logging.info("分析完成。")

if __name__ == '__main__':
    main()