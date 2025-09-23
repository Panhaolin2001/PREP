# ==============================================================================
# evaluate_classification_best_pass_pq_shallow.py (消融实验)
#
# 目的:
#   通过移除 Transformer，直接对 PQ 编码后的随机子 embedding 进行池化，
#   以此来评估 Transformer 在预测最佳 Pass 分类任务中的贡献。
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
import math

# --- 依赖导入 ---
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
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
    from LLVMEnv.common import get_instrcount
except ImportError:
    print("警告: 无法导入 LLVMEnv.common 依赖。")
    def get_instrcount(a, b, c): return np.random.randint(100, 200)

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
# SECTION 0 & 1: Pass 定义 和 新的 Shallow_PQ_Embedder
# ==============================================================================
class Actions_LLVM_10_0_0(Enum):
    AddDiscriminators = "--add-discriminators"; Adce = "--adce"; AggressiveInstcombine = "--aggressive-instcombine"; AlignmentFromAssumptions = "--alignment-from-assumptions"; AlwaysInline = "--always-inline"; Argpromotion = "--argpromotion"; Attributor = "--attributor"; Barrier = "--barrier"; Bdce = "--bdce"; BreakCritEdges = "--break-crit-edges"; Simplifycfg = "--simplifycfg"; CallsiteSplitting = "--callsite-splitting"; CalledValuePropagation = "--called-value-propagation"; CanonicalizeAliases = "--canonicalize-aliases"; Consthoist = "--consthoist"; Constmerge = "--constmerge"; Constprop = "--constprop"; CoroCleanup = "--coro-cleanup"; CoroEarly = "--coro-early"; CoroElide = "--coro-elide"; CoroSplit = "--coro-split"; CorrelatedPropagation = "--correlated-propagation"; CrossDsoCfi = "--cross-dso-cfi"; Deadargelim = "--deadargelim"; Dce = "--dce"; Die = "--die"; Dse = "--dse"; Reg2mem = "--reg2mem"; DivRemPairs = "--div-rem-pairs"; EarlyCseMemssa = "--early-cse-memssa"; EarlyCse = "--early-cse"; ElimAvailExtern = "--elim-avail-extern"; EeInstrument = "--ee-instrument"; Flattencfg = "--flattencfg"; Float2int = "--float2int"; Forceattrs = "--forceattrs"; Inline = "--inline"; InsertGcovProfiling = "--insert-gcov-profiling"; GvnHoist = "--gvn-hoist"; Gvn = "--gvn"; Globaldce = "--globaldce"; Globalopt = "--globalopt"; Globalsplit = "--globalsplit"; GuardWidening = "--guard-widening"; Hotcoldsplit = "--hotcoldsplit"; Ipconstprop = "--ipconstprop"; Ipsccp = "--ipsccp"; Indvars = "--indvars"; Irce = "--irce"; InferAddressSpaces = "--infer-address-spaces"; Inferattrs = "--inferattrs"; InjectTliMappings = "--inject-tli-mappings"; Instsimplify = "--instsimplify"; Instcombine = "--instcombine"; Instnamer = "--instnamer"; JumpThreading = "--jump-threading"; Lcssa = "--lcssa"; Licm = "--licm"; LibcallsShrinkwrap = "--libcalls-shrinkwrap"; LoadStoreVectorizer = "--load-store-vectorizer"; LoopDataPrefetch = "--loop-data-prefetch"; LoopDeletion = "--loop-deletion"; LoopDistribute = "--loop-distribute"; LoopFusion = "--loop-fusion"; LoopGuardWidening = "--loop-guard-widening"; LoopIdiom = "--loop-idiom"; LoopInstsimplify = "--loop-instsimplify"; LoopInterchange = "--loop-interchange"; LoopLoadElim = "--loop-load-elim"; LoopPredication = "--loop-predication"; LoopReroll = "--loop-reroll"; LoopRotate = "--loop-rotate"; LoopSimplifycfg = "--loop-simplifycfg"; LoopSimplify = "--loop-simplify"; LoopSink = "--loop-sink"; LoopReduce = "-loop-reduce"; LoopUnrollAndJam = "--loop-unroll-and-jam"; LoopUnroll = "--loop-unroll"; LoopUnswitch = "--loop-unswitch"; LoopVectorize = "--loop-vectorize"; LoopVersioningLicm = "--loop-versioning-licm"; LoopVersioning = "--loop-versioning"; Loweratomic = "--loweratomic"; LowerConstantIntrinsics = "--lower-constant-intrinsics"; LowerExpect = "--lower-expect"; LowerGuardIntrinsic = "--lower-guard-intrinsic"; Lowerinvoke = "--lowerinvoke"; LowerMatrixIntrinsics = "--lower-matrix-intrinsics"; Lowerswitch = "--lowerswitch"; LowerWidenableCondition = "--lower-widenable-condition"; Memcpyopt = "--memcpyopt"; Mergefunc = "--mergefunc"; Mergeicmps = "--mergeicmps"; MldstMotion = "--mldst-motion"; Sancov = "--sancov"; NameAnonGlobals = "--name-anon-globals"; NaryReassociate = "--nary-reassociate"; Newgvn = "--newgvn"; PgoMemopOpt = "--pgo-memop-opt"; PartialInliner = "--partial-inliner"; PartiallyInlineLibcalls = "--partially-inline-libcalls"; PostInlineEeInstrument = "--post-inline-ee-instrument"; Functionattrs = "--functionattrs"; Mem2reg = "--mem2reg"; PruneEh = "--prune-eh"; Reassociate = "--reassociate"; RedundantDbgInstElim = "--redundant-dbg-inst-elim"; RpoFunctionattrs = "--rpo-functionattrs"; RewriteStatepointsForGc = "--rewrite-statepoints-for-gc"; Sccp = "--sccp"; SlpVectorizer = "--slp-vectorizer"; Sroa = "--sroa"; Scalarizer = "--scalarizer"; SeparateConstOffsetFromGep = "--separate-const-offset-from-gep"; SimpleLoopUnswitch = "--simple-loop-unswitch"; Sink = "--sink"; SpeculativeExecution = "--speculative-execution"; Slsr = "--slsr"; StripDeadPrototypes = "--strip-dead-prototypes"; StripDebugDeclare = "--strip-debug-declare"; StripNondebug = "--strip-nondebug"; Strip = "--strip"; Tailcallelim = "--tailcallelim"; Mergereturn = "--mergereturn"
PASSES_LIST = [p.value for p in Actions_LLVM_10_0_0]
NUM_PASSES = len(PASSES_LIST)

class Shallow_PQ_Embedder:
    def __init__(self, vocab_dir, embedding_dim, device, aggregation='mean'):
        self.device = device; self.aggregation = aggregation; self.embedding_dim = embedding_dim
        logging.info("--- 初始化 Shallow_PQ_Embedder (消融实验) ---")
        pq_index_path = os.path.join(vocab_dir, "pq_index.bin")
        self.pq_index = faiss.read_index(pq_index_path)
        self.M = self.pq_index.pq.M; nbits = self.pq_index.pq.nbits; k_star = 2**nbits
        sub_embedding_dim = self.embedding_dim // self.M
        assert self.embedding_dim % self.M == 0, "Embedding dim must be divisible by M"
        self.sub_embeddings = nn.ModuleList(
            [nn.Embedding(k_star, sub_embedding_dim) for _ in range(self.M)]
        ).to(device)
        self.sub_embeddings.eval()
        logging.info(f"已创建 {self.M} 个随机初始化的子 embedding 层。")
    @torch.no_grad()
    def get_embedding(self, spectrum):
        codes = self.pq_index.sa_encode(spectrum.astype('float32'))
        codes_tensor = torch.from_numpy(codes).long().to(self.device)
        embeddings_list = [self.sub_embeddings[i](codes_tensor[:, i]) for i in range(self.M)]
        feature_sequence = torch.cat(embeddings_list, dim=-1)
        if self.aggregation == 'max':
            program_embedding = torch.max(feature_sequence, dim=0).values
        else:
            program_embedding = torch.mean(feature_sequence, dim=0)
        return program_embedding.cpu().numpy().flatten()

# ==============================================================================
# SECTION 2 & 3: Worker 和数据生成逻辑
# ==============================================================================
def worker_process_label_best_pass(file_path, llvm_tools_path):
    try:
        ir_code_str = Path(file_path).read_text(errors='ignore'); count_orig = get_instrcount(ir_code_str, ["-O0"], llvm_tools_path=llvm_tools_path)
        if count_orig <= 0: return file_path, None
        best_pass_index, max_reduction = -1, -float('inf')
        for i, pass_name in enumerate(PASSES_LIST):
            count_pass = get_instrcount(ir_code_str, [pass_name], llvm_tools_path=llvm_tools_path)
            if count_pass > 0:
                reduction = count_orig - count_pass
                if reduction > max_reduction: max_reduction, best_pass_index = reduction, i
        if best_pass_index != -1: return file_path, best_pass_index
        return file_path, None
    except Exception: return file_path, None

def generate_data_for_set(file_list, args, embedder):
    if not file_list: return np.array([]), np.array([])
    dataset_name = Path(file_list[0]).parts[-3]
    spectrum_cache_path = os.path.join(args.spectrums_dir, f"bestpass_spectrums_{dataset_name}_relative_log.pkl")
    label_cache_path = os.path.join(args.output_dir, f"bestpass_labels_{dataset_name}.pkl")
    final_data_cache_path = os.path.join(args.output_dir, f"bestpass_final_data_pq_shallow_{dataset_name}.pkl")

    if os.path.exists(final_data_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载最终数据: {final_data_cache_path}"); return pickle.load(open(final_data_cache_path, 'rb'))
    
    if not os.path.exists(spectrum_cache_path):
        logging.error(f"错误: 未找到预计算的 spectrums 缓存: {spectrum_cache_path}"); sys.exit(1)
    logging.info(f"阶段 A: 从缓存加载 Spectrums: {spectrum_cache_path}")
    with open(spectrum_cache_path, 'rb') as f: spectrums_map = pickle.load(f)
    
    if os.path.exists(label_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载标签: {label_cache_path}"); labels_map = pickle.load(open(label_cache_path, 'rb'))
    else:
        logging.info(f"并行计算最佳 Pass 标签 for {dataset_name}..."); labels_map = {}
        worker_func = partial(worker_process_label_best_pass, llvm_tools_path=args.llvm_tools_path)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            results = list(tqdm(executor.map(worker_func, file_list), total=len(file_list), desc="计算标签"))
            for file_path, label in results:
                if label is not None: labels_map[file_path] = label
        with open(label_cache_path, 'wb') as f: pickle.dump(labels_map, f)
    
    logging.info(f"使用 Shallow_PQ_Embedder 计算 Embeddings for {dataset_name}...")
    X, y = [], []
    for file_path in tqdm(file_list, desc="生成 embeddings"):
        if file_path in spectrums_map and file_path in labels_map:
            try:
                embedding = embedder.get_embedding(spectrums_map[file_path])
                X.append(embedding); y.append(labels_map[file_path])
            except Exception as e:
                logging.warning(f"为文件 {file_path} 生成 shallow PQ embedding 失败: {e}"); continue
    
    if not X: logging.error("未能生成任何有效数据。"); return np.array([]), np.array([])
    data = (np.array(X), np.array(y))
    with open(final_data_cache_path, 'wb') as f: pickle.dump(data, f)
    return data

# ==============================================================================
# SECTION 4 & 5: 训练评估与主程序
# ==============================================================================
class MLPClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__(); self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.5), nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden_dim // 2, num_classes))
    def forward(self, x): return self.net(x)

def top_k_accuracy(output, target, k=5):
    with torch.no_grad():
        _, pred = output.topk(k, 1, True, True); pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        return correct_k.mul_(100.0 / target.size(0))

def train_and_evaluate_mlp_classifier(X_train, y_train, X_val, y_val, X_test, y_test, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    scaler = StandardScaler(); X_train_scaled = scaler.fit_transform(X_train); X_val_scaled = scaler.transform(X_val); X_test_scaled = scaler.transform(X_test)
    train_ds = TensorDataset(torch.from_numpy(X_train_scaled).float(), torch.from_numpy(y_train).long())
    val_ds = TensorDataset(torch.from_numpy(X_val_scaled).float(), torch.from_numpy(y_val).long())
    test_ds = TensorDataset(torch.from_numpy(X_test_scaled).float(), torch.from_numpy(y_test).long())
    train_loader, val_loader, test_loader = DataLoader(train_ds, args.batch_size, shuffle=True), DataLoader(val_ds, args.batch_size), DataLoader(test_ds, args.batch_size)
    
    model = MLPClassifier(X_train.shape[1], args.mlp_hidden_dim, NUM_PASSES).to(device)
    criterion, optimizer = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=args.lr)
    best_val_acc = 0.0; best_model_path = os.path.join(args.output_dir, "best_mlp_classifier_pq_shallow.pth")
    logging.info(f"开始在 {device} 上训练 MLP 分类器...")
    for epoch in range(args.mlp_epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device); optimizer.zero_grad(); outputs = model(inputs); loss = criterion(outputs, labels); loss.backward(); optimizer.step()
        model.eval(); val_preds, val_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device); outputs = model(inputs); _, predicted = torch.max(outputs.data, 1); val_preds.extend(predicted.cpu().numpy()); val_labels.extend(labels.cpu().numpy())
        val_acc = accuracy_score(val_labels, val_preds); logging.info(f"Epoch {epoch+1}: Val Accuracy = {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc; torch.save(model.state_dict(), best_model_path); logging.info(f"找到新的最佳模型，已保存。")
    
    model.load_state_dict(torch.load(best_model_path)); model.eval()
    test_preds, test_labels, test_outputs = [], [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device); outputs = model(inputs); _, predicted = torch.max(outputs.data, 1); test_preds.extend(predicted.cpu().numpy()); test_labels.extend(labels.cpu().numpy()); test_outputs.append(outputs)
    acc_top1 = accuracy_score(test_labels, test_preds)
    acc_top5 = top_k_accuracy(torch.cat(test_outputs), torch.LongTensor(test_labels).to(device), k=5).item()
    return acc_top1, acc_top5

def main():
    parser = argparse.ArgumentParser(description="评估 (消融实验: 无 Transformer) 在最佳 Pass 预测上的性能。")
    parser.add_argument('--spectrums_dir', type=str, default="/root/project/PREP/run_clusterfix_PQ/tasks/OptimalPass/output/classification_best_pass_pq_shallow")
    parser.add_argument('--vocab_dir', type=str, default="/root/project/PREP/run_clusterfix_PQ/output/vocabulary", help="包含 pq_index.bin 的目录。")
    parser.add_argument('--train_dir', type=str, default="/root/project/PREP/dataset/train")
    parser.add_argument('--val_dir', type=str, default="/root/project/PREP/dataset/val")
    parser.add_argument('--test_dir', type=str, default="/root/project/PREP/dataset/test")
    parser.add_argument('--output_dir', type=str, default="output/classification_best_pass_pq_shallow")
    parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools/")
    parser.add_argument('--num_workers', type=int, default=os.cpu_count())
    parser.add_argument('--force_recompute', action='store_true')
    parser.add_argument('--embedding_dim', type=int, default=252, help="用于随机初始化的总 embedding 维度。")
    parser.add_argument('--aggregation', type=str, default='mean', choices=['mean', 'max'])
    parser.add_argument('--mlp_hidden_dim', type=int, default=512)
    parser.add_argument('--mlp_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    set_random_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(os.path.join(args.output_dir, "run.log"), 'w'), logging.StreamHandler()])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logging.info("--- 阶段 1: 扫描数据集文件并初始化 Embedder ---")
    train_files = [str(p) for p in Path(args.train_dir).rglob('*.ll')]
    val_files = [str(p) for p in Path(args.val_dir).rglob('*.ll')]
    test_files = [str(p) for p in Path(args.test_dir).rglob('*.ll')]
    embedder = Shallow_PQ_Embedder(args.vocab_dir, args.embedding_dim, device, aggregation=args.aggregation)

    logging.info("--- 阶段 2: 为所有数据集生成特征和标签 ---")
    X_train, y_train = generate_data_for_set(train_files, args, embedder)
    X_val, y_val = generate_data_for_set(val_files, args, embedder)
    X_test, y_test = generate_data_for_set(test_files, args, embedder)

    if len(X_train) == 0: logging.error("未能为训练集生成任何 embedding，程序中止。"); return
    
    logging.info("--- 阶段 3: 训练并评估 MLP 分类器 ---")
    acc_top1, acc_top5 = train_and_evaluate_mlp_classifier(X_train, y_train, X_val, y_val, X_val, y_val, args)

    logging.info("--- 阶段 4: 生成并保存评估报告 ---")
    report_path = os.path.join(args.output_dir, f"report_best_pass_pq_shallow_agg_{args.aggregation}.txt")
    report_content = (f"{'='*60}\n"
        f"分类任务评估报告: 预测最佳单遍优化 Pass\n"
        f"特征: Shallow PQ Embedding (消融实验, 聚合: {args.aggregation})\n"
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