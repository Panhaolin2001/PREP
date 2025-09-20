# ==============================================================================
# evaluate_classification_best_pass_ir2vec.py
#
# 目的:
#   使用 IR2Vec 作为特征，对预测“哪个单遍 Pass 能带来最大指令削减”
#   这一多分类任务进行评估，作为对比实验。
#
# 流程:
#   1. (IR2Vec) 并行计算所有程序的 IR2Vec embeddings。
#   2. (不变) 并行计算所有程序的“最佳 Pass”标签。
#   3. (不变) 训练一个 MLP 分类器并评估其 Top-1 和 Top-5 准确率。
#
# 运行示例:
# python evaluate_classification_best_pass_ir2vec.py \
#     --train_dir "/root/project/PREP/classifydata/ir_train" \
#     --val_dir "/root/project/PREP/classifydata/ir_val" \
#     --test_dir "/root/project/PREP/classifydata/ir_test" \
#     --ir2vec_bin_path "/path/to/your/ir2vec_cli" \
#     --ir2vec_vocab_path "/path/to/your/ir2vec/vocabulary.txt" \
#     --llvm_tools_path "/root/project/PREP/llvm_tools" \
#     --num_workers 8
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
import subprocess
import tempfile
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
    # get_instrcount 仍然需要
    from LLVMEnv.common import get_instrcount
except ImportError:
    print("警告: 无法导入 LLVMEnv 依赖。将使用占位符函数。")
    def get_instrcount(ir_code_str, flags, llvm_tools_path): return np.random.randint(100, 1000)


import random

def set_random_seed(seed=42):
    import numpy as np, torch, random, os

    random.seed(seed)           # Python 内置随机数
    np.random.seed(seed)        # NumPy
    torch.manual_seed(seed)     # PyTorch CPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 多 GPU
    # PyTorch 确定性选项
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 控制 Hash 随机性 (Python 3.3+)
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
# SECTION 1: 并行 Worker 函数 (已修改为 IR2Vec)
# ==============================================================================
worker_llvm_tools_path = None
worker_ir2vec_bin_path = None
worker_ir2vec_vocab_path = None

def worker_init(llvm_tools_path, ir2vec_bin_path, ir2vec_vocab_path):
    global worker_llvm_tools_path, worker_ir2vec_bin_path, worker_ir2vec_vocab_path
    worker_llvm_tools_path = llvm_tools_path
    worker_ir2vec_bin_path = ir2vec_bin_path
    worker_ir2vec_vocab_path = ir2vec_vocab_path

def file_worker_ir2vec_cli(file_info):
    """
    为单个文件生成 IR2Vec embedding 的 worker。
    file_info 是一个包含 'path' 和 'label_id' 的字典。
    """
    global worker_ir2vec_bin_path, worker_ir2vec_vocab_path
    with tempfile.NamedTemporaryFile(mode='w+', delete=True, suffix=".txt") as temp_out_file:
        cmd = [worker_ir2vec_bin_path, 
               "-fa", 
               "-vocab", worker_ir2vec_vocab_path, 
               "-o", temp_out_file.name, 
               "-level", "p", 
               "-class", str(file_info['label_id']), # label_id 只是 IR2Vec 的一个可选参数
               file_info['path']]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
            temp_out_file.seek(0)
            line = temp_out_file.read().strip()
            # 从输出行中解析 embedding 向量
            embedding = np.array([float(x) for x in line.split()[1:]], dtype=np.float32)
            if embedding.shape[0] != 300: # IR2Vec 通常是 300 维
                 logging.warning(f"IR2Vec embedding 维度不为 300: {embedding.shape[0]} for {file_info['path']}")
                 return file_info, None
            return file_info, embedding
        except Exception as e: 
            logging.warning(f"IR2Vec failed for {file_info['path']}: {e}")
            return file_info, None

def worker_process_label_best_pass(file_info):
    """
    为单个文件生成最佳 Pass 标签的 worker (逻辑不变)。
    """
    global worker_llvm_tools_path
    file_path = file_info['path']
    try:
        ir_code_str = Path(file_path).read_text(errors='ignore')
        count_orig = get_instrcount(ir_code_str, ["-O0"], llvm_tools_path=worker_llvm_tools_path)
        if count_orig <= 0: return file_info, None

        best_pass_index = -1; max_reduction = -1e9
        for i, pass_name in enumerate(PASSES_LIST):
            count_pass = get_instrcount(ir_code_str, [pass_name], llvm_tools_path=worker_llvm_tools_path)
            if count_pass > 0:
                reduction = count_orig - count_pass
                if reduction > max_reduction:
                    max_reduction = reduction; best_pass_index = i
        
        if max_reduction >= 0 and best_pass_index != -1: return file_info, best_pass_index
        return file_info, None
    except Exception: return file_info, None

# ==============================================================================
# SECTION 2: 核心数据处理逻辑 (已修改为 IR2Vec)
# ==============================================================================
def generate_data_for_set(file_list_with_ids, args):
    if not file_list_with_ids: return np.array([]), np.array([])
    
    dataset_name = Path(file_list_with_ids[0]['path']).parts[-3]
    embedding_cache_path = os.path.join(args.output_dir, f"ir2vec_embeddings_{dataset_name}.pkl")
    label_cache_path = os.path.join(args.output_dir, f"bestpass_labels_{dataset_name}.pkl") # 标签可以复用
    final_data_cache_path = os.path.join(args.output_dir, f"ir2vec_final_data_{dataset_name}.pkl")

    if os.path.exists(final_data_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载最终数据: {final_data_cache_path}"); return pickle.load(open(final_data_cache_path, 'rb'))

    # --- 阶段 A: 计算或加载 IR2Vec Embeddings (特征) ---
    if os.path.exists(embedding_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载 IR2Vec Embeddings: {embedding_cache_path}"); embeddings_map = pickle.load(open(embedding_cache_path, 'rb'))
    else:
        logging.info(f"阶段 A: 为 {len(file_list_with_ids)} 个文件并行计算 IR2Vec Embeddings..."); embeddings_map = {}
        initializer = partial(worker_init, llvm_tools_path=args.llvm_tools_path, ir2vec_bin_path=args.ir2vec_bin_path, ir2vec_vocab_path=args.ir2vec_vocab_path)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=initializer) as executor:
            results = list(tqdm(executor.map(file_worker_ir2vec_cli, file_list_with_ids), total=len(file_list_with_ids), desc=f"计算 IR2Vec Embeddings for {dataset_name}"))
            for file_info, embedding in results:
                if embedding is not None: embeddings_map[file_info['path']] = embedding
        with open(embedding_cache_path, 'wb') as f: pickle.dump(embeddings_map, f)
    
    # --- 阶段 B: 计算或加载最佳 Pass 标签 (逻辑不变) ---
    if os.path.exists(label_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载标签: {label_cache_path}"); labels_map = pickle.load(open(label_cache_path, 'rb'))
    else:
        logging.info(f"阶段 B: 为 {len(file_list_with_ids)} 个文件并行计算最佳 Pass 标签..."); labels_map = {}
        initializer = partial(worker_init, llvm_tools_path=args.llvm_tools_path, ir2vec_bin_path=None, ir2vec_vocab_path=None)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=initializer) as executor:
            results = list(tqdm(executor.map(worker_process_label_best_pass, file_list_with_ids), total=len(file_list_with_ids), desc=f"计算标签 for {dataset_name}"))
            for file_info, label in results:
                if label is not None: labels_map[file_info['path']] = label
        with open(label_cache_path, 'wb') as f: pickle.dump(labels_map, f)

    # --- 阶段 C: 合并数据 ---
    logging.info("合并 Embeddings 和标签...")
    X, y = [], []
    for file_info in tqdm(file_list_with_ids, desc=f"合并数据 for {dataset_name}"):
        file_path = file_info['path']
        if file_path in embeddings_map and file_path in labels_map:
            X.append(embeddings_map[file_path])
            y.append(labels_map[file_path])
    
    if not X: logging.error(f"未能为 {dataset_name} 生成任何有效数据。"); return np.array([]), np.array([])
    data = (np.array(X), np.array(y))
    with open(final_data_cache_path, 'wb') as f: pickle.dump(data, f)
    return data

# ==============================================================================
# SECTION 3: PyTorch 分类器和训练/评估逻辑 (不变)
# ==============================================================================
class MLPClassifier(nn.Module):
    # ... (与您之前的脚本完全相同) ...
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), 
            nn.ReLU(), 
            nn.Dropout(0.5), 
            nn.Linear(hidden_dim, hidden_dim // 2), 
            nn.ReLU(), 
            nn.Dropout(0.3), 
            nn.Linear(hidden_dim // 2, num_classes))
            
    def forward(self, x): return self.net(x)

def top_k_accuracy(output, target, k=5):
    # ... (与您之前的脚本完全相同) ...
    with torch.no_grad():
        _, pred = output.topk(k, 1, True, True); pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        return correct_k.mul_(100.0 / target.size(0))

def train_and_evaluate_mlp_classifier(X_train, y_train, X_val, y_val, X_test, y_test, args):
    # ... (与您之前的脚本完全相同) ...
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); logging.info(f"开始在设备 {device} 上训练 MLP 分类器...")
    scaler = StandardScaler(); X_train_scaled = scaler.fit_transform(X_train); X_val_scaled = scaler.transform(X_val); X_test_scaled = scaler.transform(X_test)
    batch_size = args.batch_size
    train_ds = TensorDataset(torch.from_numpy(X_train_scaled).float(), torch.from_numpy(y_train).long()); val_ds = TensorDataset(torch.from_numpy(X_val_scaled).float(), torch.from_numpy(y_val).long()); test_ds = TensorDataset(torch.from_numpy(X_test_scaled).float(), torch.from_numpy(y_test).long())
    train_loader, val_loader, test_loader = DataLoader(train_ds, batch_size, shuffle=True), DataLoader(val_ds, batch_size), DataLoader(test_ds, batch_size)
    model = MLPClassifier(X_train.shape[1], args.mlp_hidden_dim, NUM_PASSES).to(device)
    criterion, optimizer = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=args.lr)
    best_val_acc = 0.0; best_model_path = os.path.join(args.output_dir, f"best_mlp_classifier_ir2vec.pth")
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
    parser = argparse.ArgumentParser(description="使用 IR2Vec 在预测最佳单遍 Pass 任务上的性能。")
    # --- 通用参数 ---
    parser.add_argument('--train_dir',type=str, default="/root/project/PREP/dataset/train")
    parser.add_argument('--val_dir', type=str, default="/root/project/PREP/dataset/val")
    parser.add_argument('--test_dir', type=str, default="/root/project/PREP/dataset/test")
    parser.add_argument('--output_dir', type=str, default="output/classification_best_pass_ir2vec")
    parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools/", help="用于计算标签的 LLVM 工具 (opt) 路径。")
    parser.add_argument('--num_workers', type=int, default=os.cpu_count())
    parser.add_argument('--force_recompute', action='store_true')
    # --- IR2Vec 特定参数 ---
    parser.add_argument('--ir2vec_bin_path', type=str, default="/root/project/PREP/3rdparty/IR2Vec/build/bin/ir2vec", help="IR2Vec 命令行工具的可执行文件路径。")
    parser.add_argument('--ir2vec_vocab_path', type=str, default="/root/project/PREP/3rdparty/IR2Vec/vocabulary/seedEmbeddingVocab-300-llvm10.txt", help="IR2Vec 的词汇表文件路径。")
    # --- 模型训练参数 ---
    parser.add_argument('--mlp_hidden_dim', type=int, default=512)
    parser.add_argument('--mlp_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=128)

    set_random_seed(42)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "evaluate_ir2vec.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler()])
    
    logging.info("--- 阶段 1: 扫描所有数据集文件 ---")
    # 我们需要给每个文件一个假的 label_id，因为 ir2vec cli 需要它，但我们任务本身用不到
    train_files = [{'path': str(p), 'label_id': 0} for p in Path(args.train_dir).rglob('*.ll')]
    val_files = [{'path': str(p), 'label_id': 0} for p in Path(args.val_dir).rglob('*.ll')]
    test_files = [{'path': str(p), 'label_id': 0} for p in Path(args.test_dir).rglob('*.ll')]
    logging.info(f"找到 {len(train_files)} 训练, {len(val_files)} 验证, {len(test_files)} 测试文件。")

    logging.info("--- 阶段 2: 为所有数据集生成特征 (IR2Vec) 和标签 (Best Pass) ---")
    X_train, y_train = generate_data_for_set(train_files, args)
    X_val, y_val = generate_data_for_set(val_files, args)
    X_test, y_test = generate_data_for_set(test_files, args)
    
    if len(X_train) == 0: logging.error("未能为训练集生成任何数据，程序中止。"); return

    logging.info(f"--- 阶段 3: 训练并评估 MLP 分类器 (输入维度: {X_train.shape[1]}) ---")
    acc_top1, acc_top5 = train_and_evaluate_mlp_classifier(X_train, y_train, X_val, y_val, X_test, y_test, args)

    logging.info("--- 阶段 4: 生成并保存评估报告 ---")
    report_path = os.path.join(args.output_dir, "report_ir2vec.txt")
    report_content = (f"{'='*60}\n"
        f"分类任务评估报告: 预测最佳单遍优化 Pass\n"
        f"特征: IR2Vec\n"
        f"{'='*60}\n"
        f"训练样本数: {len(X_train)}\n"
        f"验证样本数: {len(X_val)}\n"
        f"测试样本数: {len(X_test)}\n"
        f"类别总数 (Passes): {NUM_PASSES}\n"
        f"特征维度: {X_train.shape[1]}\n"
        f"{'-'*60}\n"
        f"测试集 Top-1 准确率: {acc_top1*100:.2f}%\n"
        f"测试集 Top-5 准确率: {acc_top5:.2f}%\n"
        f"{'-'*60}\n"
        f"Top-1 解读: 模型精确预测出最佳 Pass 的概率是 {acc_top1*100:.2f}%。\n"
        f"Top-5 解读: 真实最佳的 Pass 出现在模型预测的前5个候选项中的概率是 {acc_top5:.2f}%。\n"
        f"{'='*60}\n")
    print("\n" + report_content)
    with open(report_path, 'w') as f: f.write(report_content)
    logging.info(f"评估报告已保存至: {report_path}")

if __name__ == '__main__':
    main()