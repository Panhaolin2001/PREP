# # ==============================================================================
# # evaluate_regression_Oz_inst2vec_only.py
# #
# # 目的:
# #   仅使用 inst2vec 作为特征，对预测 Oz 优化带来的指令减少百分比这一回归
# #   任务进行评估，作为一个表示学习的基线。
# #
# # 流程:
# #   1. (inst2vec) 并行计算所有程序的 inst2vec 嵌入序列。
# #   2. (不变) 并行计算所有程序的 OverOz 标签。
# #   3. (修改) 训练一个 LSTM 回归模型并评估其性能。
# #
# # ==============================================================================
# import os
# import argparse
# import logging
# import numpy as np
# import pickle
# import sys
# from pathlib import Path
# from tqdm import tqdm
# import concurrent.futures
# from functools import partial

# # --- PyTorch & Sklearn ---
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, Dataset
# from torch.nn.utils.rnn import pad_sequence
# from sklearn.metrics import mean_squared_error, mean_absolute_error
# from sklearn.preprocessing import StandardScaler

# # --- 依赖导入 ---
# try:
#     current_file_path = os.path.abspath(__file__)
#     project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))))
#     if project_root not in sys.path: sys.path.append(project_root)
#     from LLVMEnv.common import get_instrcount
#     # 导入 Inst2vecEncoder
#     from LLVMEnv.obsUtility.inst2vec import Inst2vecEncoder
# except ImportError as e:
#     print(f"警告: 无法导入 LLVMEnv 依赖: {e}")
#     sys.exit(1)

# # ==============================================================================
# # SECTION 1: 并行 Worker 函数 (已修改为 inst2vec)
# # ==============================================================================
# worker_llvm_tools_path = None
# # Inst2vecEncoder 实例是线程安全的，可以在多进程中共享
# # 我们通过惰性初始化的方式来确保每个 worker 进程有自己的实例
# worker_inst2vec_encoder_instance = None 

# def worker_init(llvm_tools_path):
#     global worker_llvm_tools_path, worker_inst2vec_encoder_instance
#     worker_llvm_tools_path = llvm_tools_path
#     # 每个 worker 进程创建一个自己的 encoder 实例
#     worker_inst2vec_encoder_instance = Inst2vecEncoder()

# def worker_process_inst2vec(file_info):
#     """为单个文件生成 inst2vec 嵌入序列的 worker。"""
#     global worker_inst2vec_encoder_instance
#     file_path = file_info['path']
#     try:
#         # 新增日志
#         logging.info(f"Worker {os.getpid()}: 开始处理 {os.path.basename(file_path)}")
        
#         ir_code_str = Path(file_path).read_text(errors='ignore')
#         if not ir_code_str.strip(): 
#             logging.warning(f"Worker {os.getpid()}: 文件为空 {file_path}")
#             return file_info, None
        
#         embedding_sequence = worker_inst2vec_encoder_instance.embed(
#             worker_inst2vec_encoder_instance.encode(
#                 worker_inst2vec_encoder_instance.preprocess(ir_code_str)
#             )
#         )
        
#         if embedding_sequence is None or len(embedding_sequence) == 0:
#             logging.warning(f"Worker {os.getpid()}: 未能从 {file_path} 生成嵌入")
#             return file_info, None

#         # 新增日志
#         logging.info(f"Worker {os.getpid()}: 成功处理 {os.path.basename(file_path)}, 序列长度 {len(embedding_sequence)}")
        
#         return file_info, np.array(embedding_sequence, dtype=np.float32)

#     except Exception as e:
#         # 打印更详细的错误
#         logging.error(f"Worker {os.getpid()}: 处理 {file_path} 时发生严重错误: {e}", exc_info=True)
#         return file_info, None

# def worker_process_label(file_info):
#     """为单个文件生成 OverOz 回归标签的 worker (逻辑不变)。"""
#     global worker_llvm_tools_path
#     file_path = file_info['path']
#     try:
#         ir_code_str = Path(file_path).read_text(errors='ignore')
#         count_ox = get_instrcount(ir_code_str, ['-O0'], llvm_tools_path=worker_llvm_tools_path)
#         count_oz = get_instrcount(ir_code_str, ['-Oz'], llvm_tools_path=worker_llvm_tools_path)
#         if count_ox <= 0 or count_oz <= 0: return file_info, None
#         over_oz = (count_ox - count_oz) / count_ox * 100.0
#         return file_info, over_oz
#     except Exception as e:
#         logging.warning(f"计算标签失败: {file_path}. 错误: {e}")
#         return file_info, None

# # ==============================================================================
# # SECTION 2: 核心数据处理逻辑 (已修改为 inst2vec)
# # ==============================================================================
# def generate_data_for_set(file_list_with_info, args):
#     if not file_list_with_info: return [], np.array([])
    
#     dataset_name = Path(file_list_with_info[0]['path']).parts[-3]
#     inst2vec_cache_path = os.path.join(args.output_dir, f"inst2vec_features_{dataset_name}.pkl")
#     label_cache_path = os.path.join(args.output_dir, f"regression_labels_OverOz_{dataset_name}.pkl")
#     final_data_cache_path = os.path.join(args.output_dir, f"inst2vec_only_regression_final_data_{dataset_name}.pkl")

#     if os.path.exists(final_data_cache_path) and not args.force_recompute:
#         logging.info(f"从缓存加载最终数据: {final_data_cache_path}"); return pickle.load(open(final_data_cache_path, 'rb'))

#     # --- 阶段 A: 计算或加载 inst2vec 特征 ---
#     if os.path.exists(inst2vec_cache_path) and not args.force_recompute:
#         logging.info(f"从缓存加载 inst2vec 特征: {inst2vec_cache_path}"); features_map = pickle.load(open(inst2vec_cache_path, 'rb'))
#     else:
#         logging.info(f"阶段 A: 为 {len(file_list_with_info)} 个文件并行计算 inst2vec 特征..."); features_map = {}
#         with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=worker_init, initargs=(args.llvm_tools_path,)) as executor:
#             results = list(tqdm(executor.map(worker_process_inst2vec, file_list_with_info), total=len(file_list_with_info), desc=f"计算 inst2vec for {dataset_name}"))
#             for file_info, feature in results:
#                 if feature is not None and feature.size > 0: features_map[file_info['path']] = feature
#         with open(inst2vec_cache_path, 'wb') as f: pickle.dump(features_map, f)
    
#     # --- 阶段 B: 计算或加载回归标签 ---
#     if os.path.exists(label_cache_path) and not args.force_recompute:
#         logging.info(f"从缓存加载标签: {label_cache_path}"); labels_map = pickle.load(open(label_cache_path, 'rb'))
#     else:
#         logging.info(f"阶段 B: 为 {len(file_list_with_info)} 个文件并行计算 OverOz 标签..."); labels_map = {}
#         # 注意：这里的 worker_init 只需要 llvm_tools_path
#         simple_initializer = partial(worker_init, llvm_tools_path=args.llvm_tools_path)
#         with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=simple_initializer) as executor:
#             results = list(tqdm(executor.map(worker_process_label, file_list_with_info), total=len(file_list_with_info), desc=f"计算标签 for {dataset_name}"))
#             for file_info, label in results:
#                 if label is not None: labels_map[file_info['path']] = label
#         with open(label_cache_path, 'wb') as f: pickle.dump(labels_map, f)

#     # --- 阶段 C: 合并数据 ---
#     logging.info("合并 inst2vec 特征和标签...")
#     # X 现在是一个列表的列表，而不是 numpy 数组
#     X, y = [], []
#     for file_info in tqdm(file_list_with_info, desc=f"合并数据 for {dataset_name}"):
#         file_path = file_info['path']
#         if file_path in features_map and file_path in labels_map:
#             X.append(features_map[file_path])
#             y.append(labels_map[file_path])

#     if not X: logging.error(f"未能为 {dataset_name} 生成任何有效数据。"); return [], np.array([])
#     data = (X, np.array(y).reshape(-1, 1))
#     with open(final_data_cache_path, 'wb') as f: pickle.dump(data, f)
#     return data

# # ==============================================================================
# # SECTION 3: PyTorch LSTM 回归器和训练/评估逻辑 (全新)
# # ==============================================================================
# class LSTMRegressor(nn.Module):
#     def __init__(self, input_dim, hidden_dim, n_layers, dropout):
#         super().__init__()
#         self.lstm = nn.LSTM(
#             input_size=input_dim,
#             hidden_size=hidden_dim,
#             num_layers=n_layers,
#             batch_first=True, # 输入和输出张量提供为 (batch, seq, feature)
#             dropout=dropout,
#             bidirectional=True # 使用双向LSTM以更好地捕捉上下文
#         )
#         # 双向LSTM的输出维度是 hidden_dim * 2
#         self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
#         self.relu = nn.ReLU()
#         self.fc2 = nn.Linear(hidden_dim, 1)

#     def forward(self, x, lengths):
#         # 打包填充的序列以提高效率
#         packed_input = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
#         # LSTM的输出: output, (hidden_state, cell_state)
#         packed_output, (hidden, cell) = self.lstm(packed_input)
        
#         # 我们使用最后一个时间步的隐藏状态作为整个序列的表示
#         # 双向LSTM，我们需要拼接前向和后向的最后一个隐藏状态
#         # hidden 的形状: (num_layers * num_directions, batch, hidden_dim)
#         # 我们取最后一层的 (前向: -2, 后向: -1)
#         hidden_cat = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        
#         out = self.fc1(hidden_cat)
#         out = self.relu(out)
#         out = self.fc2(out)
#         return out

# class SequenceDataset(Dataset):
#     def __init__(self, X, y):
#         self.X = X
#         self.y = y
#     def __len__(self):
#         return len(self.X)
#     def __getitem__(self, idx):
#         return torch.from_numpy(self.X[idx]).float(), torch.tensor(self.y[idx]).float()

# def collate_fn(batch):
#     """自定义collate_fn来处理变长序列"""
#     sequences, labels = zip(*batch)
#     lengths = torch.tensor([len(seq) for seq in sequences])
#     # 对序列进行填充
#     padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0.0)
#     return padded_sequences, torch.stack(labels), lengths


# def train_and_evaluate_lstm_regressor(X_train, y_train, X_val, y_val, X_test, y_test, args):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     logging.info(f"开始在设备 {device} 上训练 LSTM 回归器...")

#     # 只对标签进行标准化
#     y_scaler = StandardScaler()
#     y_train_scaled = y_scaler.fit_transform(y_train)
#     y_val_scaled = y_scaler.transform(y_val)

#     # 创建自定义数据集和数据加载器
#     train_dataset = SequenceDataset(X_train, y_train_scaled)
#     val_dataset = SequenceDataset(X_val, y_val_scaled)
#     test_dataset = SequenceDataset(X_test, y_test) # 测试集标签不缩放
    
#     train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
#     val_loader = DataLoader(val_dataset, batch_size=args.batch_size, collate_fn=collate_fn)
#     test_loader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=collate_fn)

#     # 确定输入维度
#     input_dim = X_train[0].shape[1]
#     model = LSTMRegressor(
#         input_dim, 
#         args.lstm_hidden_dim, 
#         args.lstm_layers, 
#         args.lstm_dropout
#     ).to(device)
    
#     criterion, optimizer = nn.MSELoss(), optim.Adam(model.parameters(), lr=args.lr)
#     best_val_loss = float('inf')
#     best_model_path = os.path.join(args.output_dir, f"best_lstm_regressor_OverOz_inst2vec_only.pth")
    
#     for epoch in range(args.lstm_epochs):
#         model.train()
#         for seqs, labels, lengths in train_loader:
#             seqs, labels = seqs.to(device), labels.to(device)
#             optimizer.zero_grad()
#             outputs = model(seqs, lengths)
#             loss = criterion(outputs, labels)
#             loss.backward()
#             optimizer.step()

#         model.eval()
#         val_loss = 0.0
#         with torch.no_grad():
#             for seqs, labels, lengths in val_loader:
#                 seqs, labels = seqs.to(device), labels.to(device)
#                 outputs = model(seqs, lengths)
#                 val_loss += criterion(outputs, labels).item() * seqs.size(0)
#         val_loss /= len(val_loader.dataset)
#         logging.info(f"Epoch {epoch+1}/{args.lstm_epochs}: Val Loss = {val_loss:.4f}")
#         if val_loss < best_val_loss:
#             best_val_loss = val_loss
#             torch.save(model.state_dict(), best_model_path)
#             logging.info(f"找到新的最佳模型，已保存。")

#     logging.info("在测试集上使用最佳模型进行评估...")
#     model.load_state_dict(torch.load(best_model_path))
#     model.eval()
#     test_preds_scaled, test_labels_actual = [], []
#     with torch.no_grad():
#         for seqs, labels, lengths in test_loader:
#             seqs = seqs.to(device)
#             outputs = model(seqs, lengths)
#             test_preds_scaled.extend(outputs.cpu().numpy())
#             test_labels_actual.extend(labels.numpy())
    
#     test_preds = y_scaler.inverse_transform(np.array(test_preds_scaled))
#     test_labels_actual = np.array(test_labels_actual)
#     mse = mean_squared_error(test_labels_actual, test_preds)
#     mae = mean_absolute_error(test_labels_actual, test_preds)
#     return mse, mae

# # ==============================================================================
# # SECTION 4: 主程序入口 (已修改)
# # ==============================================================================
# def main():
#     parser = argparse.ArgumentParser(description="使用 inst2vec 特征在 Oz 指令减少百分比预测任务上的性能。")
#     # --- 通用参数 ---
#     parser.add_argument('--train_dir', type=str,  default="/root/project/PREP/dataset/train")
#     parser.add_argument('--val_dir', type=str,  default="/root/project/PREP/dataset/val")
#     parser.add_argument('--test_dir', type=str,  default="/root/project/PREP/dataset/test")
#     parser.add_argument('--output_dir', type=str, default="output/regression_Oz_inst2vec_only")
#     parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools/")
#     parser.add_argument('--num_workers', type=int, default=1)
#     parser.add_argument('--force_recompute', action='store_true')
#     # --- 模型训练参数 ---
#     parser.add_argument('--lstm_hidden_dim', type=int, default=128, help="LSTM隐藏层维度")
#     parser.add_argument('--lstm_layers', type=int, default=2, help="LSTM层数")
#     parser.add_argument('--lstm_dropout', type=float, default=0.2, help="LSTM层间的Dropout率")
#     parser.add_argument('--lstm_epochs', type=int, default=50)
#     parser.add_argument('--lr', type=float, default=1e-4)
#     parser.add_argument('--batch_size', type=int, default=64)

#     args = parser.parse_args()
#     os.makedirs(args.output_dir, exist_ok=True)
#     log_path = os.path.join(args.output_dir, "evaluate_regression_Oz_inst2vec_only.log")
#     logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])
    
#     logging.info("--- 阶段 1: 扫描所有数据集文件 ---")
#     train_files = [{'path': str(p)} for p in Path(args.train_dir).rglob('*.ll')]
#     val_files = [{'path': str(p)} for p in Path(args.val_dir).rglob('*.ll')]
#     test_files = [{'path': str(p)} for p in Path(args.test_dir).rglob('*.ll')]
#     logging.info(f"找到 {len(train_files)} 训练, {len(val_files)} 验证, {len(test_files)} 测试文件。")

#     logging.info("--- 阶段 2: 为所有数据集生成特征 (inst2vec) 和标签 (OverOz) ---")
#     X_train, y_train = generate_data_for_set(train_files, args)
#     X_val, y_val = generate_data_for_set(val_files, args)
#     X_test, y_test = generate_data_for_set(test_files, args)
    
#     if not X_train: logging.error("未能为训练集生成任何数据，程序中止。"); return
    
#     input_dim = X_train[0].shape[1] if X_train else 'N/A'
#     logging.info(f"--- 阶段 3: 训练并评估 LSTM 回归器 (输入维度: {input_dim}) ---")
#     mse, mae = train_and_evaluate_lstm_regressor(X_train, y_train, X_val, y_val, X_test, y_test, args)

#     logging.info("--- 阶段 4: 生成并保存评估报告 ---")
#     report_path = os.path.join(args.output_dir, "report_regression_OverOz_inst2vec_only.txt")
#     report_content = (f"{'='*60}\n"
#         f"回归任务评估报告: 预测 OverOz 指令减少百分比\n"
#         f"特征: inst2vec 嵌入序列\n"
#         f"{'='*60}\n"
#         f"训练样本数: {len(X_train)}\n"
#         f"验证样本数: {len(X_val)}\n"
#         f"测试样本数: {len(X_test)}\n"
#         f"嵌入维度 (特征维度): {input_dim}\n"
#         f"{'-'*60}\n"
#         f"测试集均方误差 (MSE): {mse:.4f}\n"
#         f"测试集平均绝对误差 (MAE): {mae:.4f}\n"
#         f"{'-'*60}\n"
#         f"MAE 解读: 模型对指令减少百分比的平均预测误差为 {mae:.2f} 个百分点。\n"
#         f"{'='*60}\n")
#     print("\n" + report_content)
#     with open(report_path, 'w') as f: f.write(report_content)
#     logging.info(f"评估报告已保存至: {report_path}")

# if __name__ == '__main__':
#     main()




# ==============================================================================
# evaluate_regression_Oz_inst2vec_only_single_process.py
#
# 目的:
#   (单进程版本) 仅使用 inst2vec 作为特征，对预测 Oz 优化带来的指令减少百分比
#   这一回归任务进行评估。用于调试和验证核心逻辑。
#
# ==============================================================================
import os
import argparse
import logging
import numpy as np
import pickle
import sys
from pathlib import Path
from tqdm import tqdm

# --- PyTorch & Sklearn ---
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# --- 依赖导入 ---
try:
    current_file_path = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))))
    if project_root not in sys.path: sys.path.append(project_root)
    from LLVMEnv.common import get_instrcount
    from LLVMEnv.obsUtility.inst2vec import Inst2vecEncoder
except ImportError as e:
    print(f"警告: 无法导入 LLVMEnv 依赖: {e}")
    sys.exit(1)

# ==============================================================================
# SECTION 1: 核心处理函数 (不再需要 worker 版本)
# ==============================================================================

def process_inst2vec_single(file_path, encoder_instance):
    """(单进程) 为单个文件生成 inst2vec 嵌入序列。"""
    try:
        ir_code_str = Path(file_path).read_text(errors='ignore')
        if not ir_code_str.strip():
            return None
        
        embedding_sequence = encoder_instance.embed(
            encoder_instance.encode(
                encoder_instance.preprocess(ir_code_str)
            )
        )
        
        if embedding_sequence is None or len(embedding_sequence) == 0:
            return None
            
        return np.array(embedding_sequence, dtype=np.float32)
    except Exception as e:
        logging.warning(f"inst2vec failed for {file_path}: {e}")
        return None

def process_label_single(file_path, llvm_tools_path):
    """(单进程) 为单个文件生成 OverOz 回归标签。"""
    try:
        ir_code_str = Path(file_path).read_text(errors='ignore')
        count_ox = get_instrcount(ir_code_str, ['-O0'], llvm_tools_path=llvm_tools_path)
        count_oz = get_instrcount(ir_code_str, ['-Oz'], llvm_tools_path=llvm_tools_path)
        if count_ox <= 0 or count_oz <= 0:
            return None
        over_oz = (count_ox - count_oz) / count_ox * 100.0
        return over_oz
    except Exception as e:
        logging.warning(f"计算标签失败: {file_path}. 错误: {e}")
        return None

# ==============================================================================
# SECTION 2: 核心数据处理逻辑 (修改为单进程)
# ==============================================================================
def generate_data_for_set(file_list_with_info, args):
    if not file_list_with_info: return [], np.array([])
    
    dataset_name = Path(file_list_with_info[0]['path']).parts[-3]
    inst2vec_cache_path = os.path.join(args.output_dir, f"inst2vec_features_{dataset_name}.pkl")
    label_cache_path = os.path.join(args.output_dir, f"regression_labels_OverOz_{dataset_name}.pkl")
    final_data_cache_path = os.path.join(args.output_dir, f"inst2vec_only_regression_final_data_{dataset_name}.pkl")

    if os.path.exists(final_data_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载最终数据: {final_data_cache_path}")
        return pickle.load(open(final_data_cache_path, 'rb'))

    # --- 阶段 A: 计算或加载 inst2vec 特征 (单进程) ---
    if os.path.exists(inst2vec_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载 inst2vec 特征: {inst2vec_cache_path}")
        features_map = pickle.load(open(inst2vec_cache_path, 'rb'))
    else:
        logging.info(f"阶段 A: 为 {len(file_list_with_info)} 个文件 [单进程] 计算 inst2vec 特征...")
        features_map = {}
        # 在主进程中只创建一个 encoder 实例
        inst2vec_encoder = Inst2vecEncoder()
        # --- START OF MODIFICATION ---
        for file_info in tqdm(file_list_with_info, desc=f"计算 inst2vec for {dataset_name}"):
            file_path = file_info['path']
            
            # 在处理前打印日志，这是关键！
            logging.info(f"--> [BEGIN] Processing file: {file_path}")
            
            feature = process_inst2vec_single(file_path, inst2vec_encoder)
            
            if feature is not None and feature.size > 0:
                features_map[file_info['path']] = feature
                # 处理成功后也打印日志
                logging.info(f"<-- [SUCCESS] Finished file: {file_path}")
            else:
                # 处理失败或跳过后打印日志
                logging.info(f"<-- [SKIPPED/FAILED] File: {file_path}")
        # --- END OF MODIFICATION ---
        with open(inst2vec_cache_path, 'wb') as f: pickle.dump(features_map, f)
    
    # --- 阶段 B: 计算或加载回归标签 (单进程) ---
    if os.path.exists(label_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载标签: {label_cache_path}")
        labels_map = pickle.load(open(label_cache_path, 'rb'))
    else:
        logging.info(f"阶段 B: 为 {len(file_list_with_info)} 个文件 [单进程] 计算 OverOz 标签...")
        labels_map = {}
        for file_info in tqdm(file_list_with_info, desc=f"计算标签 for {dataset_name}"):
            label = process_label_single(file_info['path'], args.llvm_tools_path)
            if label is not None:
                labels_map[file_info['path']] = label
        with open(label_cache_path, 'wb') as f: pickle.dump(labels_map, f)

    # --- 阶段 C: 合并数据 ---
    logging.info("合并 inst2vec 特征和标签...")
    X, y = [], []
    for file_info in tqdm(file_list_with_info, desc=f"合并数据 for {dataset_name}"):
        file_path = file_info['path']
        if file_path in features_map and file_path in labels_map:
            X.append(features_map[file_path])
            y.append(labels_map[file_path])

    if not X:
        logging.error(f"未能为 {dataset_name} 生成任何有效数据。")
        return [], np.array([])
    data = (X, np.array(y).reshape(-1, 1))
    with open(final_data_cache_path, 'wb') as f: pickle.dump(data, f)
    return data

# ==============================================================================
# SECTION 3: PyTorch LSTM 回归器和训练/评估逻辑 (保持不变)
# ==============================================================================
class LSTMRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        packed_input = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_output, (hidden, cell) = self.lstm(packed_input)
        hidden_cat = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        out = self.fc1(hidden_cat)
        out = self.relu(out)
        out = self.fc2(out)
        return out

class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]).float(), torch.tensor(self.y[idx]).float()

def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences])
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    return padded_sequences, torch.stack(labels), lengths


def train_and_evaluate_lstm_regressor(X_train, y_train, X_val, y_val, X_test, y_test, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"开始在设备 {device} 上训练 LSTM 回归器...")

    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train)
    y_val_scaled = y_scaler.transform(y_val)

    train_dataset = SequenceDataset(X_train, y_train_scaled)
    val_dataset = SequenceDataset(X_val, y_val_scaled)
    test_dataset = SequenceDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=collate_fn)

    input_dim = X_train[0].shape[1]
    model = LSTMRegressor(
        input_dim, 
        args.lstm_hidden_dim, 
        args.lstm_layers, 
        args.lstm_dropout
    ).to(device)
    
    criterion, optimizer = nn.MSELoss(), optim.Adam(model.parameters(), lr=args.lr)
    best_val_loss = float('inf')
    best_model_path = os.path.join(args.output_dir, f"best_lstm_regressor_OverOz_inst2vec_only.pth")
    
    for epoch in range(args.lstm_epochs):
        model.train()
        for seqs, labels, lengths in train_loader:
            seqs, labels = seqs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(seqs, lengths)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for seqs, labels, lengths in val_loader:
                seqs, labels = seqs.to(device), labels.to(device)
                outputs = model(seqs, lengths)
                val_loss += criterion(outputs, labels).item() * seqs.size(0)
        val_loss /= len(val_loader.dataset)
        logging.info(f"Epoch {epoch+1}/{args.lstm_epochs}: Val Loss = {val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            logging.info(f"找到新的最佳模型，已保存。")

    logging.info("在测试集上使用最佳模型进行评估...")
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    test_preds_scaled, test_labels_actual = [], []
    with torch.no_grad():
        for seqs, labels, lengths in test_loader:
            seqs = seqs.to(device)
            outputs = model(seqs, lengths)
            test_preds_scaled.extend(outputs.cpu().numpy())
            test_labels_actual.extend(labels.numpy())
    
    test_preds = y_scaler.inverse_transform(np.array(test_preds_scaled))
    test_labels_actual = np.array(test_labels_actual)
    mse = mean_squared_error(test_labels_actual, test_preds)
    mae = mean_absolute_error(test_labels_actual, test_preds)
    return mse, mae

# ==============================================================================
# SECTION 4: 主程序入口 (已修改)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="[单进程] 使用 inst2vec 特征在 Oz 指令减少百分比预测任务上的性能。")
    # --- 通用参数 ---
    parser.add_argument('--train_dir', type=str,  default="/root/project/PREP/dataset/train")
    parser.add_argument('--val_dir', type=str,  default="/root/project/PREP/dataset/val")
    parser.add_argument('--test_dir', type=str,  default="/root/project/PREP/dataset/test")
    parser.add_argument('--output_dir', type=str, default="output/regression_Oz_inst2vec_only")
    parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools/")
    
    # --- 移除了 num_workers 参数 ---
    # parser.add_argument('--num_workers', type=int, default=1)
    
    parser.add_argument('--force_recompute', action='store_true')
    # --- 模型训练参数 ---
    parser.add_argument('--lstm_hidden_dim', type=int, default=128, help="LSTM隐藏层维度")
    parser.add_argument('--lstm_layers', type=int, default=2, help="LSTM层数")
    parser.add_argument('--lstm_dropout', type=float, default=0.2, help="LSTM层间的Dropout率")
    parser.add_argument('--lstm_epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=64)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "evaluate_regression_Oz_inst2vec_only_single_process.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])
    
    logging.info("--- 阶段 1: 扫描所有数据集文件 ---")
    train_files = [{'path': str(p)} for p in Path(args.train_dir).rglob('*.ll')]
    val_files = [{'path': str(p)} for p in Path(args.val_dir).rglob('*.ll')]
    test_files = [{'path': str(p)} for p in Path(args.test_dir).rglob('*.ll')]
    logging.info(f"找到 {len(train_files)} 训练, {len(val_files)} 验证, {len(test_files)} 测试文件。")

    logging.info("--- 阶段 2: 为所有数据集生成特征 (inst2vec) 和标签 (OverOz) ---")
    X_train, y_train = generate_data_for_set(train_files, args)
    X_val, y_val = generate_data_for_set(val_files, args)
    X_test, y_test = generate_data_for_set(test_files, args)
    
    if not X_train: logging.error("未能为训练集生成任何数据，程序中止。"); return
    
    input_dim = X_train[0].shape[1] if X_train else 'N/A'
    logging.info(f"--- 阶段 3: 训练并评估 LSTM 回归器 (输入维度: {input_dim}) ---")
    mse, mae = train_and_evaluate_lstm_regressor(X_train, y_train, X_val, y_val, X_test, y_test, args)

    logging.info("--- 阶段 4: 生成并保存评估报告 ---")
    report_path = os.path.join(args.output_dir, "report_regression_OverOz_inst2vec_only.txt")
    report_content = (f"{'='*60}\n"
        f"回归任务评估报告: 预测 OverOz 指令减少百分比\n"
        f"特征: inst2vec 嵌入序列\n"
        f"运行模式: 单进程\n"
        f"{'='*60}\n"
        f"训练样本数: {len(X_train)}\n"
        f"验证样本数: {len(X_val)}\n"
        f"测试样本数: {len(X_test)}\n"
        f"嵌入维度 (特征维度): {input_dim}\n"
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












