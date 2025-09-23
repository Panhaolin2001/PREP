# ==============================================================================
# evaluate_regression_Oz_programl_only.py
#
# 目的:
#   仅使用 ProGraML 作为特征，对预测 Oz 优化带来的指令减少百分比这一回归
#   任务进行评估。
#
# 流程:
#   1. (ProGraML) 以预计算的 CSV 文件为准，加载 ProGraML 特征和程序列表。
#   2. (不变) 为 CSV 中列出的程序查找对应文件，并并行计算 OverOz 标签。
#   3. (不变) 训练一个 MLP 回归模型并评估其性能。
#
# ==============================================================================
import os
import argparse
import logging
import numpy as np
import pandas as pd
import pickle
import sys
from pathlib import Path
from tqdm import tqdm
import concurrent.futures
from functools import partial

# --- PyTorch & Sklearn (用于回归器) ---
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# --- 依赖导入 ---
try:
    current_file_path = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))))
    if project_root not in sys.path: sys.path.append(project_root)
    from LLVMEnv.common import get_instrcount
except ImportError:
    print("警告: 无法导入 LLVMEnv 依赖。将使用随机值代替。")
    def get_instrcount(ir_code_str, flags, llvm_tools_path): return np.random.randint(100, 1000)

# ==============================================================================
# SECTION 1: 并行 Worker 函数 (标签计算部分不变)
# ==============================================================================
worker_llvm_tools_path = None

def worker_init(llvm_tools_path):
    global worker_llvm_tools_path
    worker_llvm_tools_path = llvm_tools_path

def worker_process_label(file_info):
    """为单个文件生成 OverOz 回归标签的 worker (逻辑不变)。"""
    global worker_llvm_tools_path
    file_path = file_info['path']
    try:
        ir_code_str = Path(file_path).read_text(errors='ignore')
        count_ox = get_instrcount(ir_code_str, ['-O0'], llvm_tools_path=worker_llvm_tools_path)
        count_oz = get_instrcount(ir_code_str, ['-Oz'], llvm_tools_path=worker_llvm_tools_path)
        if count_ox <= 0 or count_oz <= 0: return file_info, None
        over_oz = (count_ox - count_oz) / count_ox * 100.0
        return file_info, over_oz
    except Exception as e:
        logging.warning(f"计算标签失败: {file_path}. 错误: {e}")
        return file_info, None

# ==============================================================================
# SECTION 2: 核心数据处理逻辑 (已修改为 CSV 驱动)
# ==============================================================================
def generate_data_for_set(embedding_csv_path, dataset_base_dir, args):
    """
    为指定的数据集（由CSV文件定义）加载特征并计算标签。
    流程由 CSV 文件驱动，确保特征和标签的严格对应。
    """
    dataset_name = Path(embedding_csv_path).stem
    
    label_cache_path = os.path.join(args.output_dir, f"regression_labels_OverOz_{dataset_name}.pkl")
    final_data_cache_path = os.path.join(args.output_dir, f"programl_only_regression_final_data_{dataset_name}.pkl")

    if os.path.exists(final_data_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载最终数据: {final_data_cache_path}")
        return pickle.load(open(final_data_cache_path, 'rb'))

    # --- 阶段 A: 从 CSV 加载 ProGraML 特征，以 CSV 为准 ---
    logging.info(f"阶段 A: 从 {embedding_csv_path} 加载 ProGraML 特征...")
    features_map = {}
    try:
        df = pd.read_csv(embedding_csv_path, header=None)
        for _, row in df.iterrows():
            program_name = Path(row[0]).name 
            embedding = row[1:].to_numpy(dtype=np.float32)
            features_map[program_name] = embedding
        logging.info(f"成功从 CSV 加载 {len(features_map)} 个程序的 ProGraML 嵌入。")
    except FileNotFoundError:
        logging.error(f"特征文件未找到: {embedding_csv_path}。程序中止。")
        sys.exit(1)
    except Exception as e:
        logging.error(f"加载或处理特征文件 {embedding_csv_path} 时出错: {e}")
        sys.exit(1)
        
    # --- 阶段 B: 根据 CSV 中的程序名，查找对应的文件并准备计算标签 ---
    logging.info(f"正在 {dataset_base_dir} 中查找 CSV 文件对应的源文件...")
    all_files_in_dir_map = {p.name: str(p) for p in Path(dataset_base_dir).rglob('*.ll')}
    
    files_to_process_for_labels = []
    for program_name in features_map.keys():
        if program_name in all_files_in_dir_map:
            files_to_process_for_labels.append({'path': all_files_in_dir_map[program_name]})
        else:
            logging.warning(f"程序 '{program_name}' 在 CSV 中存在，但在目录 '{dataset_base_dir}' 中未找到，将被跳过。")
    
    if not files_to_process_for_labels:
        logging.error(f"未能为 {dataset_name} 在指定目录中找到任何对应的 .ll 文件。请检查路径和文件名。")
        return np.array([]), np.array([])
    
    # --- 阶段 C: 计算或加载回归标签 ---
    if os.path.exists(label_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载标签: {label_cache_path}")
        labels_map = pickle.load(open(label_cache_path, 'rb'))
    else:
        logging.info(f"阶段 C: 为 {len(files_to_process_for_labels)} 个已找到的文件并行计算 OverOz 标签...")
        labels_map = {}
        initializer = partial(worker_init, llvm_tools_path=args.llvm_tools_path)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=initializer) as executor:
            results = list(tqdm(executor.map(worker_process_label, files_to_process_for_labels), total=len(files_to_process_for_labels), desc=f"计算标签 for {dataset_name}"))
            for file_info, label in results:
                if label is not None: labels_map[file_info['path']] = label
        with open(label_cache_path, 'wb') as f: pickle.dump(labels_map, f)

    # --- 阶段 D: 合并数据 ---
    logging.info("合并 ProGraML 特征和标签...")
    X, y = [], []
    # 再次使用 file_to_process 列表来确保顺序和对应关系
    for file_info in tqdm(files_to_process_for_labels, desc=f"合并数据 for {dataset_name}"):
        file_path = file_info['path']
        program_name = Path(file_path).name 
        
        # 因为流程是由CSV驱动的，所以这里的 program_name 一定在 features_map 中
        # 只需要检查标签是否成功计算即可
        if file_path in labels_map:
            X.append(features_map[program_name])
            y.append(labels_map[file_path])

    if not X:
        logging.error(f"未能为 {dataset_name} 生成任何有效的训练数据。")
        return np.array([]), np.array([])
        
    data = (np.array(X), np.array(y).reshape(-1, 1))
    with open(final_data_cache_path, 'wb') as f: pickle.dump(data, f)
    logging.info(f"为 {dataset_name} 成功生成 {len(X)} 个数据点。")
    return data

# ==============================================================================
# SECTION 3: PyTorch 回归器和训练/评估逻辑 (逻辑不变)
# ==============================================================================
class MLPRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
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
    logging.info(f"开始在设备 {device} 上训练 MLP 回归器...")
    x_scaler, y_scaler = StandardScaler(), StandardScaler()
    X_train_scaled = x_scaler.fit_transform(X_train)
    X_val_scaled = x_scaler.transform(X_val)
    X_test_scaled = x_scaler.transform(X_test)
    y_train_scaled = y_scaler.fit_transform(y_train)
    y_val_scaled = y_scaler.transform(y_val)
    
    batch_size = args.batch_size
    train_dataset = TensorDataset(torch.from_numpy(X_train_scaled).float(), torch.from_numpy(y_train_scaled).float())
    val_dataset = TensorDataset(torch.from_numpy(X_val_scaled).float(), torch.from_numpy(y_val_scaled).float())
    test_dataset = TensorDataset(torch.from_numpy(X_test_scaled).float(), torch.from_numpy(y_test).float())
    train_loader = DataLoader(train_dataset, batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size)
    test_loader = DataLoader(test_dataset, batch_size)
    
    model = MLPRegressor(X_train.shape[1], args.mlp_hidden_dim).to(device)
    # 正确的代码
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    best_val_loss = float('inf')
    best_model_path = os.path.join(args.output_dir, f"best_mlp_regressor_OverOz_programl_only.pth")
    
    for epoch in range(args.mlp_epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(); outputs = model(inputs)
            loss = criterion(outputs, labels); loss.backward(); optimizer.step()
        
        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                val_loss += criterion(outputs, labels).item() * inputs.size(0)
        val_loss /= len(val_loader.dataset)
        logging.info(f"Epoch {epoch+1}/{args.mlp_epochs}: Val Loss = {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            logging.info(f"找到新的最佳模型，已保存。")

    logging.info("在测试集上使用最佳模型进行评估..."); model.load_state_dict(torch.load(best_model_path)); model.eval()
    test_preds_scaled, test_labels_actual = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device); outputs = model(inputs)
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
    parser = argparse.ArgumentParser(description="使用 ProGraML 特征在 Oz 指令减少百分比预测任务上的性能。")
    # --- 数据路径参数 ---
    parser.add_argument('--train_dir', type=str, default="/root/project/PREP/dataset/train", help="包含训练 .ll 文件的根目录。")
    parser.add_argument('--val_dir', type=str, default="/root/project/PREP/dataset/val", help="包含验证 .ll 文件的根目录。")
    parser.add_argument('--test_dir', type=str, default="/root/project/PREP/dataset/test", help="包含测试 .ll 文件的根目录。")
    parser.add_argument('--train_csv', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OzPre/output/regression_Oz_programl_only/train.csv", help="训练集的 ProGraML 嵌入 CSV 文件。")
    parser.add_argument('--val_csv', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OzPre/output/regression_Oz_programl_only/val.csv", help="验证集的 ProGraML 嵌入 CSV 文件。")
    parser.add_argument('--test_csv', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OzPre/output/regression_Oz_programl_only/test.csv", help="测试集的 ProGraML 嵌入 CSV 文件。")
    # --- 通用参数 ---
    parser.add_argument('--output_dir', type=str, default="output/regression_Oz_programl_only")
    parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools/")
    parser.add_argument('--num_workers', type=int, default=16)
    parser.add_argument('--force_recompute', action='store_true', help="强制重新计算标签和合并数据，即使存在缓存。")
    # --- 模型训练参数 ---
    parser.add_argument('--mlp_hidden_dim', type=int, default=256)
    parser.add_argument('--mlp_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=128)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "evaluate_regression_Oz_programl_only.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])
    
    logging.info("--- 阶段 1: 为所有数据集加载特征 (ProGraML) 和计算标签 (OverOz) ---")
    X_train, y_train = generate_data_for_set(args.train_csv, args.train_dir, args)
    X_val, y_val = generate_data_for_set(args.val_csv, args.val_dir, args)
    X_test, y_test = generate_data_for_set(args.test_csv, args.test_dir, args)
    
    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        logging.error("一个或多个数据集未能生成任何数据，程序中止。请检查 CSV 文件和目录路径。")
        return

    logging.info(f"--- 阶段 2: 训练并评估 MLP 回归器 (输入维度: {X_train.shape[1]}) ---")
    mse, mae = train_and_evaluate_mlp_regressor(X_train, y_train, X_val, y_val, X_test, y_test, args)

    logging.info("--- 阶段 3: 生成并保存评估报告 ---")
    report_path = os.path.join(args.output_dir, "report_regression_OverOz_programl_only.txt")
    
    feature_dim = X_train.shape[1]
    report_content = (f"{'='*60}\n"
        f"回归任务评估报告: 预测 OverOz 指令减少百分比\n"
        f"特征: ProGraML\n"
        f"{'='*60}\n"
        f"训练样本数: {len(X_train)}\n"
        f"验证样本数: {len(X_val)}\n"
        f"测试样本数: {len(X_test)}\n"
        f"特征维度: {feature_dim}\n"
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