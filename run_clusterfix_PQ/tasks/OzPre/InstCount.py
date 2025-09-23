# ==============================================================================
# evaluate_regression_Oz_instcount_only.py
#
# 目的:
#   仅使用 instcount 作为特征，对预测 Oz 优化带来的指令减少百分比这一回归
#   任务进行评估，作为一个经典的特征工程基线。
#
# 流程:
#   1. (instcount) 并行计算所有程序的 instcount 特征。
#   2. (不变) 并行计算所有程序的 OverOz 标签。
#   3. (不变) 训练一个 MLP 回归模型并评估其性能。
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
import concurrent.futures
from functools import partial
import ctypes  # <--- 新增: 为 instcount 添加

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
    # from LLVMEnv.obsUtility.Autophase import get_autophase_obs # <--- 已移除
except ImportError:
    print("警告: 无法导入 LLVMEnv 依赖。")
    def get_instrcount(ir_code_str, flags, llvm_tools_path): return np.random.randint(100, 1000)

# ==============================================================================
# SECTION A: InstCount 特征提取逻辑 (新增)
# ==============================================================================
class InstCountDataStruct(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 64), ("value", ctypes.c_int)]

def get_inst_count_obs(ir_file_path):
    """
    通过调用 C++ 动态链接库来获取给定 LLVM IR 文件的指令计数特征。
    """
    try:
        dll_path = os.path.join(project_root, 'DLL', 'libInstCount_10_0_0.so')
        if not os.path.exists(dll_path):
            raise FileNotFoundError(f"动态库未找到: {dll_path}")
            
        result_array = (InstCountDataStruct * 70)()
        my_cpp_lib = ctypes.CDLL(dll_path)
        my_cpp_lib.GetInstCount(ir_file_path.encode(), result_array)
        
        # 为了确保特征向量的顺序始终一致，我们按名称排序
        result_list = sorted([(item.name.decode(), item.value) for item in result_array])
        
        # 返回一个有序的特征向量（仅包含值）
        return np.array([value for name, value in result_list], dtype=np.float32)

    except Exception as e:
        logging.error(f"从 {ir_file_path} 提取 InstCount 特征失败: {e}")
        return None

# ==============================================================================
# SECTION 1: 并行 Worker 函数 (已修改为 instcount)
# ==============================================================================
worker_llvm_tools_path = None

def worker_init(llvm_tools_path):
    global worker_llvm_tools_path
    worker_llvm_tools_path = llvm_tools_path

def worker_process_instcount(file_info):
    """为单个文件生成 instcount 特征的 worker。"""
    file_path = file_info['path']
    try:
        from pathlib import Path

        h_orig = get_inst_count_obs(Path(file_path).read_text())
        if h_orig is None or h_orig.shape[0] != 70:
            return file_info, None
        return file_info, h_orig
    except Exception as e:
        logging.warning(f"InstCount failed for {file_path}: {e}")
        return file_info, None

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
# SECTION 2: 核心数据处理逻辑 (已修改为 instcount)
# ==============================================================================
def generate_data_for_set(file_list_with_info, args):
    if not file_list_with_info: return np.array([]), np.array([])
    
    dataset_name = Path(file_list_with_info[0]['path']).parts[-3]
    instcount_cache_path = os.path.join(args.output_dir, f"instcount_features_{dataset_name}.pkl") # <-- 修改
    label_cache_path = os.path.join(args.output_dir, f"regression_labels_OverOz_{dataset_name}.pkl")
    final_data_cache_path = os.path.join(args.output_dir, f"instcount_only_regression_final_data_{dataset_name}.pkl") # <-- 修改

    if os.path.exists(final_data_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载最终数据: {final_data_cache_path}"); return pickle.load(open(final_data_cache_path, 'rb'))

    # --- 阶段 A: 计算或加载 instcount 特征 ---
    if os.path.exists(instcount_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载 instcount 特征: {instcount_cache_path}"); features_map = pickle.load(open(instcount_cache_path, 'rb'))
    else:
        logging.info(f"阶段 A: 为 {len(file_list_with_info)} 个文件并行计算 instcount 特征..."); features_map = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            results = list(tqdm(executor.map(worker_process_instcount, file_list_with_info), total=len(file_list_with_info), desc=f"计算 InstCount for {dataset_name}"))
            for file_info, feature in results:
                if feature is not None: features_map[file_info['path']] = feature
        with open(instcount_cache_path, 'wb') as f: pickle.dump(features_map, f)
    
    # --- 阶段 B: 计算或加载回归标签 (逻辑不变) ---
    if os.path.exists(label_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载标签: {label_cache_path}"); labels_map = pickle.load(open(label_cache_path, 'rb'))
    else:
        logging.info(f"阶段 B: 为 {len(file_list_with_info)} 个文件并行计算 OverOz 标签..."); labels_map = {}
        initializer = partial(worker_init, llvm_tools_path=args.llvm_tools_path)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=initializer) as executor:
            results = list(tqdm(executor.map(worker_process_label, file_list_with_info), total=len(file_list_with_info), desc=f"计算标签 for {dataset_name}"))
            for file_info, label in results:
                if label is not None: labels_map[file_info['path']] = label
        with open(label_cache_path, 'wb') as f: pickle.dump(labels_map, f)

    # --- 阶段 C: 合并数据 ---
    logging.info("合并 instcount 特征和标签...") # <-- 修改
    X, y = [], []
    for file_info in tqdm(file_list_with_info, desc=f"合并数据 for {dataset_name}"):
        file_path = file_info['path']
        if file_path in features_map and file_path in labels_map:
            X.append(features_map[file_path])
            y.append(labels_map[file_path])

    if not X: logging.error(f"未能为 {dataset_name} 生成任何有效数据。"); return np.array([]), np.array([])
    data = (np.array(X), np.array(y).reshape(-1, 1))
    with open(final_data_cache_path, 'wb') as f: pickle.dump(data, f)
    return data

# ==============================================================================
# SECTION 3: PyTorch 回归器和训练/评估逻辑 (不变)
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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); logging.info(f"开始在设备 {device} 上训练 MLP 回归器...")
    x_scaler = StandardScaler(); y_scaler = StandardScaler()
    X_train_scaled = x_scaler.fit_transform(X_train); X_val_scaled = x_scaler.transform(X_val); X_test_scaled = x_scaler.transform(X_test)
    y_train_scaled = y_scaler.fit_transform(y_train); y_val_scaled = y_scaler.transform(y_val)
    batch_size = args.batch_size
    train_dataset = TensorDataset(torch.from_numpy(X_train_scaled).float(), torch.from_numpy(y_train_scaled).float())
    val_dataset = TensorDataset(torch.from_numpy(X_val_scaled).float(), torch.from_numpy(y_val_scaled).float())
    test_dataset = TensorDataset(torch.from_numpy(X_test_scaled).float(), torch.from_numpy(y_test).float())
    train_loader, val_loader, test_loader = DataLoader(train_dataset, batch_size, True), DataLoader(val_dataset, batch_size), DataLoader(test_dataset, batch_size)
    
    model = MLPRegressor(X_train.shape[1], args.mlp_hidden_dim).to(device)
    criterion, optimizer = nn.MSELoss(), optim.Adam(model.parameters(), lr=args.lr)
    best_val_loss = float('inf'); best_model_path = os.path.join(args.output_dir, f"best_mlp_regressor_OverOz_instcount_only.pth") # <-- 修改
    
    for epoch in range(args.mlp_epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device); optimizer.zero_grad(); outputs = model(inputs)
            loss = criterion(outputs, labels); loss.backward(); optimizer.step()
        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device); outputs = model(inputs)
                val_loss += criterion(outputs, labels).item() * inputs.size(0)
        val_loss /= len(val_loader.dataset); logging.info(f"Epoch {epoch+1}: Val Loss = {val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss; torch.save(model.state_dict(), best_model_path); logging.info(f"找到新的最佳模型，已保存。")

    logging.info("在测试集上使用最佳模型进行评估..."); model.load_state_dict(torch.load(best_model_path)); model.eval()
    test_preds_scaled, test_labels_actual = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device); outputs = model(inputs)
            test_preds_scaled.extend(outputs.cpu().numpy()); test_labels_actual.extend(labels.numpy())
    
    test_preds = y_scaler.inverse_transform(np.array(test_preds_scaled))
    test_labels_actual = np.array(test_labels_actual)
    mse = mean_squared_error(test_labels_actual, test_preds); mae = mean_absolute_error(test_labels_actual, test_preds)
    return mse, mae

# ==============================================================================
# SECTION 4: 主程序入口 (已修改)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="使用 instcount 特征在 Oz 指令减少百分比预测任务上的性能。")
    # --- 通用参数 ---
    parser.add_argument('--train_dir', type=str,  default="/root/project/PREP/dataset/train")
    parser.add_argument('--val_dir', type=str,  default="/root/project/PREP/dataset/val")
    parser.add_argument('--test_dir', type=str,  default="/root/project/PREP/dataset/test")
    parser.add_argument('--output_dir', type=str, default="output/regression_Oz_instcount_only") # <-- 修改
    parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools/")
    parser.add_argument('--num_workers', type=int, default=64)
    parser.add_argument('--force_recompute', action='store_true')
    # --- Autophase 特定参数 (已移除) ---
    # parser.add_argument('--llvm_version', type=str, default="llvm-10.0.0", help="Autophase 使用的 LLVM 版本。")
    # --- 模型训练参数 ---
    parser.add_argument('--mlp_hidden_dim', type=int, default=256)
    parser.add_argument('--mlp_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=128)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "evaluate_regression_Oz_instcount_only.log") # <-- 修改
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])
    
    logging.info("--- 阶段 1: 扫描所有数据集文件 ---")
    train_files = [{'path': str(p)} for p in Path(args.train_dir).rglob('*.ll')]
    val_files = [{'path': str(p)} for p in Path(args.val_dir).rglob('*.ll')]
    test_files = [{'path': str(p)} for p in Path(args.test_dir).rglob('*.ll')]
    logging.info(f"找到 {len(train_files)} 训练, {len(val_files)} 验证, {len(test_files)} 测试文件。")

    logging.info("--- 阶段 2: 为所有数据集生成特征 (instcount) 和标签 (OverOz) ---") # <-- 修改
    X_train, y_train = generate_data_for_set(train_files, args)
    X_val, y_val = generate_data_for_set(val_files, args)
    X_test, y_test = generate_data_for_set(test_files, args)
    
    if len(X_train) == 0: logging.error("未能为训练集生成任何数据，程序中止。"); return

    logging.info(f"--- 阶段 3: 训练并评估 MLP 回归器 (输入维度: {X_train.shape[1]}) ---")
    mse, mae = train_and_evaluate_mlp_regressor(X_train, y_train, X_val, y_val, X_val, y_val, args)

    logging.info("--- 阶段 4: 生成并保存评估报告 ---")
    report_path = os.path.join(args.output_dir, "report_regression_OverOz_instcount_only.txt") # <-- 修改
    report_content = (f"{'='*60}\n"
        f"回归任务评估报告: 预测 OverOz 指令减少百分比\n"
        f"特征: InstCount (70 维)\n" # <-- 修改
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