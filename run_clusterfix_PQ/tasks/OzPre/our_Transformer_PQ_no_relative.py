# ==============================================================================
# evaluate_regression_Oz_pq.py (最终多功能版)
#
# 目的:
#   评估 PQ embedding 在 Oz 收益率预测任务上的性能。
#   支持从缓存加载或即时计算 spectrums，并可通过命令行开关
#   选择使用 "对数变化率" 或 "绝对差值"。
# ==============================================================================

import os
import argparse
import logging
import numpy as np
import pickle
import sys
from pathlib import Path
from tqdm import tqdm
import concurrent.futures
from functools import partial
import math
import subprocess

# --- 依赖导入 ---
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
try:
    import faiss
except ImportError:
    print("错误: faiss 包未找到。")
    exit()
try:
    current_file_path = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))))
    if project_root not in sys.path: sys.path.append(project_root)
    from LLVMEnv.common import get_instrcount, GenerateOptimizedLLCode
    from LLVMEnv.obsUtility.Autophase import get_autophase_obs
    from LLVMEnv.actionspace.Grace_list import population as pass_sequences_population
    PROBES = pass_sequences_population[:100]
except ImportError:
    print("警告: 无法导入 LLVMEnv 依赖。将使用占位符函数。")
    PROBES = ['-O3'] * 100
    def get_instrcount(a, b, c): return np.random.randint(100, 200)
    def GenerateOptimizedLLCode(a, b, c): return ""
    def get_autophase_obs(a, b): return np.zeros(56)

import random
def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

# ==============================================================================
# SECTION 1: 模型定义、推理器和 SpectrumCalculator
# ==============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100): super().__init__(); position = torch.arange(max_len).unsqueeze(1); div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)); pe = torch.zeros(max_len, 1, d_model); pe[:, 0, 0::2] = torch.sin(position * div_term); pe[:, 0, 1::2] = torch.cos(position * div_term); self.register_buffer('pe', pe.transpose(0, 1))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

class PQ_BERT(nn.Module):
    def __init__(self, M, nbits, embedding_dim, n_layers, n_heads, dropout=0.1):
        super().__init__(); self.M = M; k_star = 2**nbits; sub_embedding_dim = embedding_dim // M; assert embedding_dim % M == 0
        self.sub_embeddings = nn.ModuleList([nn.Embedding(k_star + 1, sub_embedding_dim) for _ in range(M)]); self.positional_encoding = PositionalEncoding(embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=n_heads, dim_feedforward=embedding_dim * 4, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers); self.output_heads = nn.ModuleList([nn.Linear(embedding_dim, k_star) for _ in range(M)])
    def forward(self, src, return_features=False):
        embeddings_list = [self.sub_embeddings[i](src[:, :, i]) for i in range(self.M)]; full_embeddings = torch.cat(embeddings_list, dim=-1)
        full_embeddings_with_pos = self.positional_encoding(full_embeddings); transformer_output = self.transformer_encoder(full_embeddings_with_pos)
        if return_features: return transformer_output
        return [self.output_heads[i](transformer_output) for i in range(self.M)]

class PQ_Embedder:
    def __init__(self, vocab_dir, encoder_model_path, device, aggregation='mean'):
        self.device = device; self.aggregation = aggregation; logging.info("--- 初始化 PQ_Embedder ---")
        pq_index_path = os.path.join(vocab_dir, "pq_index.bin"); self.pq_index = faiss.read_index(pq_index_path)
        M, nbits = self.pq_index.pq.M, self.pq_index.pq.nbits
        state_dict = torch.load(encoder_model_path, map_location=device, weights_only=True)
        embedding_dim = state_dict['positional_encoding.pe'].shape[2]
        n_layers = len({k.split('.')[2] for k in state_dict.keys() if 'transformer_encoder.layers' in k})
        n_heads = state_dict['transformer_encoder.layers.0.self_attn.in_proj_weight'].shape[0] // (3 * embedding_dim)
        self.encoder = PQ_BERT(M, nbits, embedding_dim, n_layers, n_heads).to(device)
        self.encoder.load_state_dict(state_dict); self.encoder.eval()
        logging.info(f"PQ-BERT 加载完成: M={M}, nbits={nbits}, emb_dim={embedding_dim}, layers={n_layers}, heads={n_heads}")
    @torch.no_grad()
    def get_embedding(self, spectrum):
        codes = self.pq_index.sa_encode(spectrum.astype('float32')); input_tensor = torch.from_numpy(codes).long().unsqueeze(0).to(self.device)
        feature_sequence = self.encoder(input_tensor, return_features=True)
        if self.aggregation == 'max': program_embedding = torch.max(feature_sequence, dim=1).values
        else: program_embedding = torch.mean(feature_sequence, dim=1)
        return program_embedding.cpu().numpy().flatten()

def _process_single_probe_for_spectrum(probe, ir_code_str, llvm_version, llvm_tools_path):
    try:
        optimized_code = GenerateOptimizedLLCode(ir_code_str, probe, llvm_tools_path)
        return np.array(get_autophase_obs(optimized_code, llvm_version), dtype=np.float32)
    except Exception: return None

class SpectrumCalculator:
    def __init__(self, llvm_version="llvm-10.0.0", llvm_tools_path=None, num_workers=4, use_relative_delta=True):
        self.llvm_version = llvm_version; self.llvm_tools_path = llvm_tools_path; self.num_workers = num_workers; self.use_relative_delta = use_relative_delta
        logging.info(f"SpectrumCalculator 初始化: 使用 {'对数变化率' if use_relative_delta else '绝对差值'} 模式。")
    def calculate(self, ir_code_str):
        try:
            h_orig_raw = np.array(get_autophase_obs(ir_code_str, self.llvm_version), dtype=np.float32)
            if h_orig_raw.shape != (56,): return None
            spectrum_vectors = []
            worker_func = partial(_process_single_probe_for_spectrum, ir_code_str=ir_code_str, llvm_version=self.llvm_version, llvm_tools_path=self.llvm_tools_path)
            with concurrent.futures.ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                h_opt_results = list(executor.map(worker_func, PROBES))
            if self.use_relative_delta:
                h_orig = np.maximum(0, h_orig_raw); log_h_orig = np.log1p(h_orig)
                for h_opt_raw in h_opt_results:
                    if h_opt_raw is not None and h_opt_raw.shape == (56,):
                        h_opt = np.maximum(0, h_opt_raw)
                        spectrum_vectors.append(np.log1p(h_opt) - log_h_orig)
                    else:
                        spectrum_vectors.append(np.zeros_like(log_h_orig))
            else:
                h_orig = h_orig_raw
                for h_opt in h_opt_results:
                    if h_opt is not None and h_opt.shape == (56,):
                        spectrum_vectors.append(h_opt - h_orig)
                    else:
                        spectrum_vectors.append(np.zeros_like(h_orig))
            return np.stack(spectrum_vectors)
        except Exception: return None

# ==============================================================================
# SECTION 2 & 3: Worker 和数据生成逻辑
# ==============================================================================
worker_spectrum_calculator = None; worker_llvm_tools_path = None
def worker_init(llvm_version, llvm_tools_path, inner_workers, use_relative_delta):
    global worker_spectrum_calculator, worker_llvm_tools_path
    worker_spectrum_calculator = SpectrumCalculator(llvm_version, llvm_tools_path, num_workers=inner_workers, use_relative_delta=use_relative_delta)
    worker_llvm_tools_path = llvm_tools_path

def worker_process_spectrum(file_path):
    try: return file_path, worker_spectrum_calculator.calculate(Path(file_path).read_text(errors='ignore'))
    except Exception: return file_path, None

def worker_process_label(file_path, llvm_tools_path):
    try:
        ir_code_str = Path(file_path).read_text(errors='ignore'); count_ox = get_instrcount(ir_code_str, ['-O0'], llvm_tools_path=llvm_tools_path); count_oz = get_instrcount(ir_code_str, ['-Oz'], llvm_tools_path=llvm_tools_path)
        if count_ox <= 0 or count_oz <= 0: return file_path, None
        return file_path, (count_ox - count_oz) / count_ox * 100.0
    except Exception: return file_path, None

def generate_data_for_set(file_list, args, embedder):
    if not file_list: return np.array([]), np.array([])
    dataset_name = Path(file_list[0]).parts[-3]
    delta_mode_suffix = "relative_log" if not args.no_relative_delta else "absolute"
    spectrum_cache_path = os.path.join(args.spectrums_dir, f"regression_spectrums_{dataset_name}_{delta_mode_suffix}.pkl")
    label_cache_path = os.path.join(args.output_dir, f"regression_labels_OverOz_{dataset_name}.pkl")
    final_data_cache_path = os.path.join(args.output_dir, f"regression_final_data_pq_{delta_mode_suffix}_{dataset_name}.pkl")

    if os.path.exists(final_data_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载最终数据: {final_data_cache_path}"); return pickle.load(open(final_data_cache_path, 'rb'))
    
    if os.path.exists(spectrum_cache_path) and not args.force_recompute:
        logging.info(f"阶段 A: 从缓存加载 Spectrums: {spectrum_cache_path}")
        with open(spectrum_cache_path, 'rb') as f: spectrums_map = pickle.load(f)
    else:
        logging.info(f"阶段 A: 未找到 Spectrums 缓存，开始即时计算 (模式: {delta_mode_suffix})...")
        spectrums_map = {}
        initializer = partial(worker_init, llvm_version=args.llvm_version, llvm_tools_path=args.llvm_tools_path, inner_workers=args.inner_workers, use_relative_delta=(not args.no_relative_delta))
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=initializer) as executor:
            results = list(tqdm(executor.map(worker_process_spectrum, file_list), total=len(file_list), desc=f"计算 Spectrums for {dataset_name}"))
            for file_path, spectrum in results:
                if spectrum is not None: spectrums_map[file_path] = spectrum
        logging.info(f"Spectrums 计算完成，保存到缓存: {spectrum_cache_path}")
        os.makedirs(os.path.dirname(spectrum_cache_path), exist_ok=True)
        with open(spectrum_cache_path, 'wb') as f: pickle.dump(spectrums_map, f)

    if os.path.exists(label_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载标签: {label_cache_path}"); labels_map = pickle.load(open(label_cache_path, 'rb'))
    else:
        logging.info(f"并行计算 OverOz 标签 for {dataset_name}..."); labels_map = {}
        worker_func = partial(worker_process_label, llvm_tools_path=args.llvm_tools_path)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            results = list(tqdm(executor.map(worker_func, file_list), total=len(file_list), desc="计算标签"))
            for file_path, label in results:
                if label is not None: labels_map[file_path] = label
        with open(label_cache_path, 'wb') as f: pickle.dump(labels_map, f)
    
    logging.info(f"使用 PQ_Embedder 计算 Embeddings for {dataset_name}...")
    X, y = [], []
    for file_path in tqdm(file_list, desc="生成 embeddings"):
        if file_path in spectrums_map and file_path in labels_map:
            try:
                embedding = embedder.get_embedding(spectrums_map[file_path])
                X.append(embedding); y.append(labels_map[file_path])
            except Exception as e:
                logging.warning(f"为文件 {file_path} 生成 PQ embedding 失败: {e}"); continue
    
    if not X: logging.error("未能生成任何有效数据。"); return np.array([]), np.array([])
    data = (np.array(X), np.array(y).reshape(-1, 1))
    with open(final_data_cache_path, 'wb') as f: pickle.dump(data, f)
    return data

# ==============================================================================
# SECTION 4 & 5: 训练评估与主程序
# ==============================================================================
class MLPRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__(); 
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4), nn.ReLU(),
            nn.Linear(hidden_dim // 4, hidden_dim // 8), nn.ReLU(),
            nn.Linear(hidden_dim // 8, hidden_dim // 16), nn.ReLU(),
            nn.Linear(hidden_dim // 16, hidden_dim // 32), nn.ReLU(),
            nn.Linear(hidden_dim // 32, hidden_dim // 64), nn.ReLU(),
            nn.Linear(hidden_dim // 64, 1)
        )
    def forward(self, x): return self.net(x)

def train_and_evaluate_mlp_regressor(X_train, y_train, X_val, y_val, X_test, y_test, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x_scaler = StandardScaler(); y_scaler = StandardScaler()
    X_train_scaled = x_scaler.fit_transform(X_train); X_val_scaled = x_scaler.transform(X_val); X_test_scaled = x_scaler.transform(X_test)
    y_train_scaled = y_scaler.fit_transform(y_train); y_val_scaled = y_scaler.transform(y_val)
    train_ds = TensorDataset(torch.from_numpy(X_train_scaled).float(), torch.from_numpy(y_train_scaled).float())
    val_ds = TensorDataset(torch.from_numpy(X_val_scaled).float(), torch.from_numpy(y_val_scaled).float())
    test_ds = TensorDataset(torch.from_numpy(X_test_scaled).float(), torch.from_numpy(y_test).float())
    train_loader, val_loader, test_loader = DataLoader(train_ds, args.batch_size, True), DataLoader(val_ds, args.batch_size), DataLoader(test_ds, args.batch_size)
    
    model = MLPRegressor(X_train.shape[1], args.mlp_hidden_dim).to(device)
    criterion, optimizer = nn.MSELoss(), optim.Adam(model.parameters(), lr=args.lr)
    best_val_loss = float('inf'); best_model_path = os.path.join(args.output_dir, f"best_mlp_regressor_pq_{'abs' if args.no_relative_delta else 'rel'}.pth")
    
    logging.info(f"开始在 {device} 上训练 MLP 回归器...")
    for epoch in range(args.mlp_epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device); optimizer.zero_grad(); outputs = model(inputs); loss = criterion(outputs, labels); loss.backward(); optimizer.step()
        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device); outputs = model(inputs); val_loss += criterion(outputs, labels).item() * inputs.size(0)
        val_loss /= len(val_ds); logging.info(f"Epoch {epoch+1}: Val Loss = {val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss; torch.save(model.state_dict(), best_model_path); logging.info(f"找到新的最佳模型，已保存。")
    
    model.load_state_dict(torch.load(best_model_path)); model.eval()
    test_preds_scaled, test_labels_actual = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device); outputs = model(inputs); test_preds_scaled.extend(outputs.cpu().numpy()); test_labels_actual.extend(labels.numpy())
    test_preds = y_scaler.inverse_transform(np.array(test_preds_scaled)); test_labels_actual = np.array(test_labels_actual)
    mse = mean_squared_error(test_labels_actual, test_preds); mae = mean_absolute_error(test_labels_actual, test_preds)
    return mse, mae

def main():
    parser = argparse.ArgumentParser(description="使用 PQ 编码评估 Oz 收益率预测 (带模式切换和自动计算)。")
    parser.add_argument('--spectrums_dir', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OzPre/output/regression_Oz_pq_no_relative/", help="存放/保存 regression_spectrums_ir_*.pkl 文件的目录。")
    parser.add_argument('--vocab_dir', type=str, default="/root/project/PREP/run_clusterfix_PQ/output/vocabulary_no_relative")
    parser.add_argument('--encoder_model_path', type=str, default="/root/project/PREP/run_clusterfix_PQ/output/vocabulary_no_relative/pq_bert_encoder.pth")
    parser.add_argument('--train_dir', type=str, default="/root/project/PREP/dataset/train")
    parser.add_argument('--val_dir', type=str, default="/root/project/PREP/dataset/val")
    parser.add_argument('--test_dir', type=str, default="/root/project/PREP/dataset/test")
    parser.add_argument('--output_dir', type=str, default="output/regression_Oz_pq_no_relative")
    parser.add_argument('--llvm_version', type=str, default="llvm-10.0.0")
    parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools/")
    parser.add_argument('--num_workers', type=int, default=16)
    parser.add_argument('--inner_workers', type=int, default=8)
    parser.add_argument('--force_recompute', action='store_true')
    parser.add_argument('--no_relative_delta', action='store_true', help="如果设置，则使用绝对差值 h_opt - h_orig。")
    parser.add_argument('--aggregation', type=str, default='mean', choices=['mean', 'max'])
    parser.add_argument('--mlp_hidden_dim', type=int, default=256)
    parser.add_argument('--mlp_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    set_random_seed(args.seed)
    
    max_total_workers = os.cpu_count() or 1
    if args.num_workers is None:
        args.num_workers = max(1, max_total_workers // args.inner_workers)
    
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(os.path.join(args.output_dir, "run.log"), 'w'), logging.StreamHandler()])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"配置: 外层 workers={args.num_workers}, 内层 workers={args.inner_workers}")

    logging.info("--- 阶段 1: 扫描数据集文件并初始化 Embedder ---")
    train_files = [str(p) for p in Path(args.train_dir).rglob('*.ll')]
    val_files = [str(p) for p in Path(args.val_dir).rglob('*.ll')]
    test_files = [str(p) for p in Path(args.test_dir).rglob('*.ll')]
    embedder = PQ_Embedder(args.vocab_dir, args.encoder_model_path, device, aggregation=args.aggregation)

    logging.info("--- 阶段 2: 为所有数据集生成特征和标签 ---")
    X_train, y_train = generate_data_for_set(train_files, args, embedder)
    X_val, y_val = generate_data_for_set(val_files, args, embedder)
    X_test, y_test = generate_data_for_set(test_files, args, embedder)

    if len(X_train) == 0: logging.error("未能为训练集生成任何 embedding，程序中止。"); return
    
    logging.info("--- 阶段 3: 训练并评估 MLP 回归器 ---")
    mse, mae = train_and_evaluate_mlp_regressor(X_train, y_train, X_val, y_val, X_val, y_val, args)

    logging.info("--- 阶段 4: 生成并保存评估报告 ---")
    delta_mode_str = "Absolute" if args.no_relative_delta else "Log-Relative"
    report_path = os.path.join(args.output_dir, f"report_regression_Oz_pq_{delta_mode_str.lower()}_agg_{args.aggregation}.txt")
    report_content = (f"{'='*60}\n"
        f"回归任务评估报告: 预测 OverOz 指令减少百分比\n"
        f"特征: PQ Embedding ({delta_mode_str}, 聚合: {args.aggregation})\n"
        f"{'='*60}\n"
        f"训练样本数: {len(X_train)}\n"
        f"验证样本数: {len(X_val)}\n"
        f"测试样本数: {len(X_test)}\n"
        f"特征维度: {X_train.shape[1]}\n"
        f"{'-'*60}\n"
        f"测试集均方误差 (MSE): {mse:.4f}\n"
        f"测试集平均绝对误差 (MAE): {mae:.4f}\n"
        f"{'-'*60}\n"
        f"MAE 解读: 模型对指令减少百分比的平均预测误差为 {mae:.2f} 个百分点。\n"
        f"{'='*60}\n")
    print("\n" + report_content)
    with open(report_path, 'w') as f: f.write(report_content)
    logging.info(f"评估报告已保存至: {report_path}")

if __name__ == '__main__':
    main()