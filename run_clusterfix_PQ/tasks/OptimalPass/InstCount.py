# ==============================================================================
# evaluate_classification_best_pass_instcount_only.py
#
# 目的:
#   仅使用 instcount 作为特征，对预测“哪个单遍 Pass 能带来最大指令削减”
#   这一多分类任务进行评估，作为一个经典的特征工程基线。
#
# 流程:
#   1. (instcount) 并行计算所有程序的 instcount 特征。
#   2. (不变) 并行计算所有程序的“最佳 Pass”标签。
#   3. (不变) 训练一个 MLP 分类器并评估其性能。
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
from enum import Enum
import ctypes  # <--- 新增: 为 instcount 添加
import random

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
    # 假设 DLL/so 文件位于项目的固定位置
    # 注意: 这里的路径可能需要根据您的项目结构进行调整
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

def set_random_seed(seed=42):
    # ... (与之前相同) ...
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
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

PASSES_LIST = [p.value for p in Actions_LLVM_10_0_0]; NUM_PASSES = len(PASSES_LIST)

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
        # get_inst_count_obs 函数直接接收文件路径
        from pathlib import Path

        h_orig = get_inst_count_obs(Path(file_path).read_text())
        if h_orig is None or h_orig.shape[0] != 70: 
            return file_info, None
        return file_info, h_orig
    except Exception as e:
        logging.warning(f"InstCount failed for {file_path}: {e}")
        return file_info, None

def worker_process_label_best_pass(file_info):
    """为单个文件生成最佳 Pass 标签的 worker (逻辑不变)。"""
    global worker_llvm_tools_path
    file_path = file_info['path']
    try:
        ir_code_str = Path(file_path).read_text(errors='ignore')
        count_orig = get_instrcount(ir_code_str, ["-O0"], llvm_tools_path=worker_llvm_tools_path)
        if count_orig <= 0: return file_info, None
        best_pass_index = -1; max_reduction = -float('inf')
        for i, pass_name in enumerate(PASSES_LIST):
            count_pass = get_instrcount(ir_code_str, [pass_name], llvm_tools_path=worker_llvm_tools_path)
            if count_pass > 0:
                reduction = count_orig - count_pass
                if reduction > max_reduction:
                    max_reduction = reduction; best_pass_index = i
        if best_pass_index != -1: return file_info, best_pass_index
        return file_info, None
    except Exception: return file_info, None

# ==============================================================================
# SECTION 2: 核心数据处理逻辑 (已修改为 instcount)
# ==============================================================================
def generate_data_for_set(file_list_with_info, args):
    if not file_list_with_info: return np.array([]), np.array([])
    
    dataset_name = Path(file_list_with_info[0]['path']).parts[-3]
    instcount_cache_path = os.path.join(args.output_dir, f"instcount_features_{dataset_name}.pkl") # <-- 修改
    label_cache_path = os.path.join(args.output_dir, f"bestpass_labels_{dataset_name}.pkl")
    final_data_cache_path = os.path.join(args.output_dir, f"instcount_only_final_data_{dataset_name}.pkl") # <-- 修改

    if os.path.exists(final_data_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载最终数据: {final_data_cache_path}"); return pickle.load(open(final_data_cache_path, 'rb'))

    # --- 阶段 A: 计算或加载 instcount 特征 ---
    if os.path.exists(instcount_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载 instcount 特征: {instcount_cache_path}"); features_map = pickle.load(open(instcount_cache_path, 'rb'))
    else:
        logging.info(f"阶段 A: 为 {len(file_list_with_info)} 个文件并行计算 instcount 特征..."); features_map = {}
        # 注意: instcount 的 worker 不需要 llvm_version，因此简化 initializer
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            results = list(tqdm(executor.map(worker_process_instcount, file_list_with_info), total=len(file_list_with_info), desc=f"计算 InstCount for {dataset_name}"))
            for file_info, feature in results:
                if feature is not None: features_map[file_info['path']] = feature
        with open(instcount_cache_path, 'wb') as f: pickle.dump(features_map, f)
    
    # --- 阶段 B: 计算或加载最佳 Pass 标签 (逻辑不变) ---
    if os.path.exists(label_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载标签: {label_cache_path}"); labels_map = pickle.load(open(label_cache_path, 'rb'))
    else:
        logging.info(f"阶段 B: 为 {len(file_list_with_info)} 个文件并行计算最佳 Pass 标签..."); labels_map = {}
        initializer = partial(worker_init, llvm_tools_path=args.llvm_tools_path)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=initializer) as executor:
            results = list(tqdm(executor.map(worker_process_label_best_pass, file_list_with_info), total=len(file_list_with_info), desc=f"计算标签 for {dataset_name}"))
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
    data = (np.array(X), np.array(y))
    with open(final_data_cache_path, 'wb') as f: pickle.dump(data, f)
    return data

# ==============================================================================
# SECTION 3: PyTorch 分类器和训练/评估逻辑 (不变)
# ==============================================================================
class MLPClassifier(nn.Module):
    # (与您之前的脚本完全相同，以确保公平对比)
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.5), nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden_dim // 2, num_classes))
    def forward(self, x): return self.net(x)

def top_k_accuracy(output, target, k=5):
    # (与您之前的脚本完全相同)
    with torch.no_grad():
        _, pred = output.topk(k, 1, True, True); pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        return correct_k.mul_(100.0 / target.size(0))

def train_and_evaluate_mlp_classifier(X_train, y_train, X_val, y_val, X_test, y_test, args):
    # (与您之前的脚本完全相同，以确保公平对比)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); logging.info(f"开始在设备 {device} 上训练 MLP 分类器...")
    scaler = StandardScaler(); X_train_scaled = scaler.fit_transform(X_train); X_val_scaled = scaler.transform(X_val); X_test_scaled = scaler.transform(X_test)
    batch_size = args.batch_size
    train_ds = TensorDataset(torch.from_numpy(X_train_scaled).float(), torch.from_numpy(y_train).long()); val_ds = TensorDataset(torch.from_numpy(X_val_scaled).float(), torch.from_numpy(y_val).long()); test_ds = TensorDataset(torch.from_numpy(X_test_scaled).float(), torch.from_numpy(y_test).long())
    train_loader, val_loader, test_loader = DataLoader(train_ds, batch_size, shuffle=True), DataLoader(val_ds, batch_size), DataLoader(test_ds, batch_size)
    model = MLPClassifier(X_train.shape[1], args.mlp_hidden_dim, NUM_PASSES).to(device)
    criterion, optimizer = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=args.lr)
    best_val_acc = 0.0; best_model_path = os.path.join(args.output_dir, f"best_mlp_classifier_instcount_only.pth") # <-- 修改
    for epoch in range(args.mlp_epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device); optimizer.zero_grad(); outputs = model(inputs); loss = criterion(outputs, labels); loss.backward(); optimizer.step()
        model.eval(); val_preds, val_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device); outputs = model(inputs); _, predicted = torch.max(outputs.data, 1); val_preds.extend(predicted.cpu().numpy()); val_labels.extend(labels.cpu().numpy())
        val_acc = accuracy_score(val_labels, val_preds); logging.info(f"Epoch {epoch+1}: Val Accuracy = {val_acc:.4f}")
        if val_acc > best_val_acc: best_val_acc = val_acc; torch.save(model.state_dict(), best_model_path); logging.info(f"找到新的最佳模型，已保存。")
    logging.info("在测试集上使用最佳模型进行评估..."); model.load_state_dict(torch.load(best_model_path)); model.eval()
    test_preds, test_labels, test_outputs = [], [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device); outputs = model(inputs); _, predicted = torch.max(outputs.data, 1); test_preds.extend(predicted.cpu().numpy()); test_labels.extend(labels.cpu().numpy()); test_outputs.append(outputs)
    acc_top1 = accuracy_score(test_labels, test_preds); acc_top5 = top_k_accuracy(torch.cat(test_outputs), torch.LongTensor(test_labels).to(device), k=5).item()
    return acc_top1, acc_top5

# ==============================================================================
# SECTION 4: 主程序入口 (已修改)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="使用 instcount 特征在预测最佳单遍 Pass 任务上的性能。")
    # --- 通用参数 ---
    parser.add_argument('--train_dir',type=str, default="/root/project/PREP/dataset/train")
    parser.add_argument('--val_dir', type=str, default="/root/project/PREP/dataset/val")
    parser.add_argument('--test_dir', type=str, default="/root/project/PREP/dataset/test")
    parser.add_argument('--output_dir', type=str, default="output/classification_best_pass_instcount_only") # <-- 修改
    parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools/")
    parser.add_argument('--num_workers', type=int, default=64)
    parser.add_argument('--force_recompute', action='store_true')
    # --- Autophase 特定参数 (已移除) ---
    # parser.add_argument('--llvm_version', type=str, default="llvm-10.0.0", help="Autophase 使用的 LLVM 版本。")
    # --- 模型训练参数 (与其它脚本保持一致以供对比) ---
    parser.add_argument('--mlp_hidden_dim', type=int, default=512)
    parser.add_argument('--mlp_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42, help="设置随机种子以确保结果可复现。")

    args = parser.parse_args()
    
    # 设置随机种子
    set_random_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "evaluate_instcount_only.log") # <-- 修改
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])
    
    logging.info("--- 阶段 1: 扫描所有数据集文件 ---")
    train_files = [{'path': str(p)} for p in Path(args.train_dir).rglob('*.ll')]
    val_files = [{'path': str(p)} for p in Path(args.val_dir).rglob('*.ll')]
    test_files = [{'path': str(p)} for p in Path(args.test_dir).rglob('*.ll')]
    logging.info(f"找到 {len(train_files)} 训练, {len(val_files)} 验证, {len(test_files)} 测试文件。")

    logging.info("--- 阶段 2: 为所有数据集生成特征 (instcount) 和标签 (Best Pass) ---") # <-- 修改
    X_train, y_train = generate_data_for_set(train_files, args)
    X_val, y_val = generate_data_for_set(val_files, args)
    X_test, y_test = generate_data_for_set(test_files, args)
    
    if len(X_train) == 0: logging.error("未能为训练集生成任何数据，程序中止。"); return

    logging.info(f"--- 阶段 3: 训练并评估 MLP 分类器 (输入维度: {X_train.shape[1]}) ---")
    acc_top1, acc_top5 = train_and_evaluate_mlp_classifier(X_train, y_train, X_val, y_val, X_val, y_val, args)

    logging.info("--- 阶段 4: 生成并保存评估报告 ---")
    report_path = os.path.join(args.output_dir, "report_instcount_only.txt") # <-- 修改
    report_content = (f"{'='*60}\n"
        f"分类任务评估报告: 预测最佳单遍优化 Pass\n"
        f"特征: InstCount (70 维)\n" # <-- 修改
        f"{'='*60}\n"
        f"训练样本数: {len(X_train)}\n"
        f"验证样本数: {len(X_val)}\n"
        f"测试样本数: {len(X_test)}\n"
        f"类别总数 (Passes): {NUM_PASSES}\n"
        f"特征维度: {X_train.shape[1]}\n"
        f"{'-'*60}\n"
        f"测试集 Top-1 准确率: {acc_top1*100:.2f}%\n"
        f"测试集 Top-5 准确率: {acc_top5:.2f}%\n"
        f"{'='*60}\n")
    print("\n" + report_content)
    with open(report_path, 'w') as f: f.write(report_content)
    logging.info(f"评估报告已保存至: {report_path}")

if __name__ == '__main__':
    main()