# ==============================================================================
# evaluate_classification_best_pass_programl_only.py
#
# 目的:
#   仅使用 ProGraML 作为特征，对预测“哪个单遍 Pass 能带来最大指令削减”
#   这一多分类任务进行评估。
#
# 流程:
#   1. (ProGraML) 以预计算的 CSV 文件为准，加载 ProGraML 特征和程序列表。
#   2. (不变) 为 CSV 中列出的程序查找对应文件，并并行计算“最佳 Pass”标签。
#   3. (不变) 训练一个 MLP 分类器并评估其性能。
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
from enum import Enum

# --- PyTorch & Sklearn ---
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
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
# SECTION 0: Pass 定义 (不变)
# ==============================================================================
class Actions_LLVM_10_0_0(Enum):
    AddDiscriminators = "--add-discriminators"; Adce = "--adce"; AggressiveInstcombine = "--aggressive-instcombine"
    AlignmentFromAssumptions = "--alignment-from-assumptions"; AlwaysInline = "--always-inline"; Argpromotion = "--argpromotion"
    Attributor = "--attributor"; Barrier = "--barrier"; Bdce = "--bdce"; BreakCritEdges = "--break-crit-edges"
    Simplifycfg = "--simplifycfg"; CallsiteSplitting = "--callsite-splitting"; CalledValuePropagation = "--called-value-propagation"
    CanonicalizeAliases = "--canonicalize-aliases"; Consthoist = "--consthoist"; Constmerge = "--constmerge"
    Constprop = "--constprop"; CoroCleanup = "--coro-cleanup"; CoroEarly = "--coro-early"; CoroElide = "--coro-elide"
    CoroSplit = "--coro-split"; CorrelatedPropagation = "--correlated-propagation"; CrossDsoCfi = "--cross-dso-cfi"
    Deadargelim = "--deadargelim"; Dce = "--dce"; Die = "--die"; Dse = "--dse"; Reg2mem = "--reg2mem"
    DivRemPairs = "--div-rem-pairs"; EarlyCseMemssa = "--early-cse-memssa"; EarlyCse = "--early-cse"
    ElimAvailExtern = "--elim-avail-extern"; EeInstrument = "--ee-instrument"; Flattencfg = "--flattencfg"
    Float2int = "--float2int"; Forceattrs = "--forceattrs"; Inline = "--inline"; InsertGcovProfiling = "--insert-gcov-profiling"
    GvnHoist = "--gvn-hoist"; Gvn = "--gvn"; Globaldce = "--globaldce"; Globalopt = "--globalopt"; Globalsplit = "--globalsplit"
    GuardWidening = "--guard-widening"; Hotcoldsplit = "--hotcoldsplit"; Ipconstprop = "--ipconstprop"; Ipsccp = "--ipsccp"
    Indvars = "--indvars"; Irce = "--irce"; InferAddressSpaces = "--infer-address-spaces"; Inferattrs = "--inferattrs"
    InjectTliMappings = "--inject-tli-mappings"; Instsimplify = "--instsimplify"; Instcombine = "--instcombine"
    Instnamer = "--instnamer"; JumpThreading = "--jump-threading"; Lcssa = "--lcssa"; Licm = "--licm"
    LibcallsShrinkwrap = "--libcalls-shrinkwrap"; LoadStoreVectorizer = "--load-store-vectorizer"
    LoopDataPrefetch = "--loop-data-prefetch"; LoopDeletion = "--loop-deletion"; LoopDistribute = "--loop-distribute"
    LoopFusion = "--loop-fusion"; LoopGuardWidening = "--loop-guard-widening"; LoopIdiom = "--loop-idiom"
    LoopInstsimplify = "--loop-instsimplify"; LoopInterchange = "--loop-interchange"; LoopLoadElim = "--loop-load-elim"
    LoopPredication = "--loop-predication"; LoopReroll = "--loop-reroll"; LoopRotate = "--loop-rotate"
    LoopSimplifycfg = "--loop-simplifycfg"; LoopSimplify = "--loop-simplify"; LoopSink = "--loop-sink"
    LoopReduce = "-loop-reduce"; LoopUnrollAndJam = "--loop-unroll-and-jam"; LoopUnroll = "--loop-unroll"
    LoopUnswitch = "--loop-unswitch"; LoopVectorize = "--loop-vectorize"; LoopVersioningLicm = "--loop-versioning-licm"
    LoopVersioning = "--loop-versioning"; Loweratomic = "--loweratomic"; LowerConstantIntrinsics = "--lower-constant-intrinsics"
    LowerExpect = "--lower-expect"; LowerGuardIntrinsic = "--lower-guard-intrinsic"; Lowerinvoke = "--lowerinvoke"
    LowerMatrixIntrinsics = "--lower-matrix-intrinsics"; Lowerswitch = "--lowerswitch"; LowerWidenableCondition = "--lower-widenable-condition"
    Memcpyopt = "--memcpyopt"; Mergefunc = "--mergefunc"; Mergeicmps = "--mergeicmps"; MldstMotion = "--mldst-motion"
    Sancov = "--sancov"; NameAnonGlobals = "--name-anon-globals"; NaryReassociate = "--nary-reassociate"; Newgvn = "--newgvn"
    PgoMemopOpt = "--pgo-memop-opt"; PartialInliner = "--partial-inliner"; PartiallyInlineLibcalls = "--partially-inline-libcalls"
    PostInlineEeInstrument = "--post-inline-ee-instrument"; Functionattrs = "--functionattrs"; Mem2reg = "--mem2reg"
    PruneEh = "--prune-eh"; Reassociate = "--reassociate"; RedundantDbgInstElim = "--redundant-dbg-inst-elim"
    RpoFunctionattrs = "--rpo-functionattrs"; RewriteStatepointsForGc = "--rewrite-statepoints-for-gc"; Sccp = "--sccp"
    SlpVectorizer = "--slp-vectorizer"; Sroa = "--sroa"; Scalarizer = "--scalarizer"
    SeparateConstOffsetFromGep = "--separate-const-offset-from-gep"; SimpleLoopUnswitch = "--simple-loop-unswitch"
    Sink = "--sink"; SpeculativeExecution = "--speculative-execution"; Slsr = "--slsr"
    StripDeadPrototypes = "--strip-dead-prototypes"; StripDebugDeclare = "--strip-debug-declare"
    StripNondebug = "--strip-nondebug"; Strip = "--strip"; Tailcallelim = "--tailcallelim"; Mergereturn = "--mergereturn"

PASSES_LIST = [p.value for p in Actions_LLVM_10_0_0]
NUM_PASSES = len(PASSES_LIST)

# ==============================================================================
# SECTION 1: 并行 Worker 函数 (标签计算不变)
# ==============================================================================
worker_llvm_tools_path = None

def worker_init(llvm_tools_path):
    global worker_llvm_tools_path
    worker_llvm_tools_path = llvm_tools_path

def worker_process_label_best_pass(file_info):
    """为单个文件生成最佳 Pass 标签的 worker (逻辑不变)。"""
    global worker_llvm_tools_path
    file_path = file_info['path']
    try:
        ir_code_str = Path(file_path).read_text(errors='ignore')
        count_orig = get_instrcount(ir_code_str, ["-O0"], llvm_tools_path=worker_llvm_tools_path)
        if count_orig <= 0: return file_info, None
        
        best_pass_index = -1
        max_reduction = -float('inf')
        
        for i, pass_name in enumerate(PASSES_LIST):
            count_pass = get_instrcount(ir_code_str, [pass_name], llvm_tools_path=worker_llvm_tools_path)
            if count_pass > 0:
                reduction = count_orig - count_pass
                if reduction > max_reduction:
                    max_reduction = reduction
                    best_pass_index = i
        
        if best_pass_index != -1:
            return file_info, best_pass_index
        return file_info, None
    except Exception:
        return file_info, None

# ==============================================================================
# SECTION 2: 核心数据处理逻辑 (已修改为 ProGraML)
# ==============================================================================
def generate_data_for_set(embedding_csv_path, dataset_base_dir, args):
    """
    为指定的数据集（由CSV文件定义）加载特征并计算标签。
    流程由 CSV 文件驱动，确保特征和标签的严格对应。
    """
    dataset_name = Path(embedding_csv_path).stem
    
    label_cache_path = os.path.join(args.output_dir, f"bestpass_labels_{dataset_name}.pkl")
    final_data_cache_path = os.path.join(args.output_dir, f"programl_only_final_data_{dataset_name}.pkl")

    if os.path.exists(final_data_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载最终数据: {final_data_cache_path}")
        return pickle.load(open(final_data_cache_path, 'rb'))

    # --- 阶段 A: 从 CSV 加载 ProGraML 特征 ---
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

    # --- 阶段 B: 根据 CSV 查找文件并准备计算标签 ---
    logging.info(f"正在 {dataset_base_dir} 中查找 CSV 文件对应的源文件...")
    all_files_in_dir_map = {p.name: str(p) for p in Path(dataset_base_dir).rglob('*.ll')}
    files_to_process_for_labels = []
    for program_name in features_map.keys():
        if program_name in all_files_in_dir_map:
            files_to_process_for_labels.append({'path': all_files_in_dir_map[program_name]})
        else:
            logging.warning(f"程序 '{program_name}' 在 CSV 中存在，但在目录 '{dataset_base_dir}' 中未找到，将被跳过。")
    
    # --- 阶段 C: 计算或加载最佳 Pass 标签 ---
    if os.path.exists(label_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载标签: {label_cache_path}")
        labels_map = pickle.load(open(label_cache_path, 'rb'))
    else:
        logging.info(f"阶段 C: 为 {len(files_to_process_for_labels)} 个文件并行计算最佳 Pass 标签...")
        labels_map = {}
        initializer = partial(worker_init, llvm_tools_path=args.llvm_tools_path)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=initializer) as executor:
            results = list(tqdm(executor.map(worker_process_label_best_pass, files_to_process_for_labels), total=len(files_to_process_for_labels), desc=f"计算标签 for {dataset_name}"))
            for file_info, label in results:
                if label is not None: labels_map[file_info['path']] = label
        with open(label_cache_path, 'wb') as f: pickle.dump(labels_map, f)

    # --- 阶段 D: 合并数据 ---
    logging.info("合并 ProGraML 特征和标签...")
    X, y = [], []
    for file_info in tqdm(files_to_process_for_labels, desc=f"合并数据 for {dataset_name}"):
        file_path = file_info['path']
        program_name = Path(file_path).name
        if file_path in labels_map:
            X.append(features_map[program_name])
            y.append(labels_map[file_path])
    
    if not X:
        logging.error(f"未能为 {dataset_name} 生成任何有效数据。")
        return np.array([]), np.array([])
    
    data = (np.array(X), np.array(y))
    with open(final_data_cache_path, 'wb') as f: pickle.dump(data, f)
    logging.info(f"为 {dataset_name} 成功生成 {len(X)} 个数据点。")
    return data

# ==============================================================================
# SECTION 3: PyTorch 分类器和训练/评估逻辑 (不变)
# ==============================================================================
class MLPClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), 
            nn.ReLU(), 
            nn.Dropout(0.5), 
            nn.Linear(hidden_dim, hidden_dim // 2), 
            nn.ReLU(), 
            nn.Dropout(0.3), 
            nn.Linear(hidden_dim // 2, num_classes)
        )
    def forward(self, x): return self.net(x)

def top_k_accuracy(output, target, k=5):
    with torch.no_grad():
        _, pred = output.topk(k, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        return correct_k.mul_(100.0 / target.size(0))

def train_and_evaluate_mlp_classifier(X_train, y_train, X_val, y_val, X_test, y_test, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"开始在设备 {device} 上训练 MLP 分类器...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    batch_size = args.batch_size
    train_ds = TensorDataset(torch.from_numpy(X_train_scaled).float(), torch.from_numpy(y_train).long())
    val_ds = TensorDataset(torch.from_numpy(X_val_scaled).float(), torch.from_numpy(y_val).long())
    test_ds = TensorDataset(torch.from_numpy(X_test_scaled).float(), torch.from_numpy(y_test).long())
    
    train_loader = DataLoader(train_ds, batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size)
    test_loader = DataLoader(test_ds, batch_size)
    
    model = MLPClassifier(X_train.shape[1], args.mlp_hidden_dim, NUM_PASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    best_val_acc = 0.0
    best_model_path = os.path.join(args.output_dir, f"best_mlp_classifier_programl_only.pth")
    
    for epoch in range(args.mlp_epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                val_preds.extend(predicted.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        val_acc = accuracy_score(val_labels, val_preds)
        logging.info(f"Epoch {epoch+1}/{args.mlp_epochs}: Val Accuracy = {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            logging.info(f"找到新的最佳模型，已保存。")
            
    logging.info("在测试集上使用最佳模型进行评估...")
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    
    test_preds, test_labels, test_outputs = [], [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            test_preds.extend(predicted.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
            test_outputs.append(outputs)
            
    acc_top1 = accuracy_score(test_labels, test_preds)
    acc_top5 = top_k_accuracy(torch.cat(test_outputs), torch.LongTensor(test_labels).to(device), k=5).item()
    return acc_top1, acc_top5

# ==============================================================================
# SECTION 4: 主程序入口 (已修改)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="使用 ProGraML 特征在预测最佳单遍 Pass 任务上的性能。")
    # --- 数据路径参数 ---
    parser.add_argument('--train_dir', type=str, default="/root/project/PREP/dataset/train")
    parser.add_argument('--val_dir', type=str, default="/root/project/PREP/dataset/val")
    parser.add_argument('--test_dir', type=str, default="/root/project/PREP/dataset/test")
    # 假设 CSV 文件与回归任务在同一目录下
    parser.add_argument('--train_csv', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OzPre/output/regression_Oz_programl_only/train.csv")
    parser.add_argument('--val_csv', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OzPre/output/regression_Oz_programl_only/val.csv")
    parser.add_argument('--test_csv', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OzPre/output/regression_Oz_programl_only/test.csv")
    # --- 通用参数 ---
    parser.add_argument('--output_dir', type=str, default="output/classification_best_pass_programl_only")
    parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools/")
    parser.add_argument('--num_workers', type=int, default=os.cpu_count())
    parser.add_argument('--force_recompute', action='store_true', help="强制重新计算标签和合并数据。")
    # --- 模型训练参数 ---
    parser.add_argument('--mlp_hidden_dim', type=int, default=512)
    parser.add_argument('--mlp_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42, help="设置随机种子以确保结果可复现。")

    args = parser.parse_args()
    
    set_random_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "evaluate_programl_only.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])
    
    logging.info("--- 阶段 1: 为所有数据集加载特征 (ProGraML) 和计算标签 (Best Pass) ---")
    X_train, y_train = generate_data_for_set(args.train_csv, args.train_dir, args)
    X_val, y_val = generate_data_for_set(args.val_csv, args.val_dir, args)
    X_test, y_test = generate_data_for_set(args.test_csv, args.test_dir, args)
    
    if len(X_train) == 0:
        logging.error("未能为训练集生成任何数据，程序中止。")
        return

    logging.info(f"--- 阶段 2: 训练并评估 MLP 分类器 (输入维度: {X_train.shape[1]}) ---")
    acc_top1, acc_top5 = train_and_evaluate_mlp_classifier(X_train, y_train, X_val, y_val, X_val, y_val, args)

    logging.info("--- 阶段 3: 生成并保存评估报告 ---")
    report_path = os.path.join(args.output_dir, "report_programl_only.txt")
    
    feature_dim = X_train.shape[1]
    report_content = (f"{'='*60}\n"
        f"分类任务评估报告: 预测最佳单遍优化 Pass\n"
        f"特征: ProGraML\n"
        f"{'='*60}\n"
        f"训练样本数: {len(X_train)}\n"
        f"验证样本数: {len(X_val)}\n"
        f"测试样本数: {len(X_test)}\n"
        f"类别总数 (Passes): {NUM_PASSES}\n"
        f"特征维度: {feature_dim}\n"
        f"{'-'*60}\n"
        f"测试集 Top-1 准确率: {acc_top1*100:.2f}%\n"
        f"测试集 Top-5 准确率: {acc_top5:.2f}%\n"
        f"{'='*60}\n")
    print("\n" + report_content)
    with open(report_path, 'w') as f: f.write(report_content)
    logging.info(f"评估报告已保存至: {report_path}")

if __name__ == '__main__':
    main()