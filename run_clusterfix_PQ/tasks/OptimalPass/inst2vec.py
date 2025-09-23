# ==============================================================================
# evaluate_classification_best_pass_inst2vec.py
#
# 目的:
#   使用 inst2vec 作为特征，并配合 LSTM 模型，对预测最佳单遍 Pass 这一
#   多分类任务进行评估。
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

# --- PyTorch & Sklearn ---
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# --- 依赖导入 ---
try:
    current_file_path = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))))
    if project_root not in sys.path: sys.path.append(project_root)
    from LLVMEnv.common import get_instrcount
    from LLVMEnv.obsUtility.inst2vec import Inst2vecEncoder
except ImportError as e:
    print(f"警告: 无法导入 LLVMEnv 依赖: {e}"); sys.exit(1)

# ==============================================================================
# SECTION 0: Pass 定义
# ==============================================================================
class Actions_LLVM_10_0_0(Enum):
    AddDiscriminators = "--add-discriminators"; Adce = "--adce"; AggressiveInstcombine = "--aggressive-instcombine"; AlignmentFromAssumptions = "--alignment-from-assumptions"; AlwaysInline = "--always-inline"; Argpromotion = "--argpromotion"; Attributor = "--attributor"; Barrier = "--barrier"; Bdce = "--bdce"; BreakCritEdges = "--break-crit-edges"; Simplifycfg = "--simplifycfg"; CallsiteSplitting = "--callsite-splitting"; CalledValuePropagation = "--called-value-propagation"; CanonicalizeAliases = "--canonicalize-aliases"; Consthoist = "--consthoist"; Constmerge = "--constmerge"; Constprop = "--constprop"; CoroCleanup = "--coro-cleanup"; CoroEarly = "--coro-early"; CoroElide = "--coro-elide"; CoroSplit = "--coro-split"; CorrelatedPropagation = "--correlated-propagation"; CrossDsoCfi = "--cross-dso-cfi"; Deadargelim = "--deadargelim"; Dce = "--dce"; Die = "--die"; Dse = "--dse"; Reg2mem = "--reg2mem"; DivRemPairs = "--div-rem-pairs"; EarlyCseMemssa = "--early-cse-memssa"; EarlyCse = "--early-cse"; ElimAvailExtern = "--elim-avail-extern"; EeInstrument = "--ee-instrument"; Flattencfg = "--flattencfg"; Float2int = "--float2int"; Forceattrs = "--forceattrs"; Inline = "--inline"; InsertGcovProfiling = "--insert-gcov-profiling"; GvnHoist = "--gvn-hoist"; Gvn = "--gvn"; Globaldce = "--globaldce"; Globalopt = "--globalopt"; Globalsplit = "--globalsplit"; GuardWidening = "--guard-widening"; Hotcoldsplit = "--hotcoldsplit"; Ipconstprop = "--ipconstprop"; Ipsccp = "--ipsccp"; Indvars = "--indvars"; Irce = "--irce"; InferAddressSpaces = "--infer-address-spaces"; Inferattrs = "--inferattrs"; InjectTliMappings = "--inject-tli-mappings"; Instsimplify = "--instsimplify"; Instcombine = "--instcombine"; Instnamer = "--instnamer"; JumpThreading = "--jump-threading"; Lcssa = "--lcssa"; Licm = "--licm"; LibcallsShrinkwrap = "--libcalls-shrinkwrap"; LoadStoreVectorizer = "--load-store-vectorizer"; LoopDataPrefetch = "--loop-data-prefetch"; LoopDeletion = "--loop-deletion"; LoopDistribute = "--loop-distribute"; LoopFusion = "--loop-fusion"; LoopGuardWidening = "--loop-guard-widening"; LoopIdiom = "--loop-idiom"; LoopInstsimplify = "--loop-instsimplify"; LoopInterchange = "--loop-interchange"; LoopLoadElim = "--loop-load-elim"; LoopPredication = "--loop-predication"; LoopReroll = "--loop-reroll"; LoopRotate = "--loop-rotate"; LoopSimplifycfg = "--loop-simplifycfg"; LoopSimplify = "--loop-simplify"; LoopSink = "--loop-sink"; LoopReduce = "-loop-reduce"; LoopUnrollAndJam = "--loop-unroll-and-jam"; LoopUnroll = "--loop-unroll"; LoopUnswitch = "--loop-unswitch"; LoopVectorize = "--loop-vectorize"; LoopVersioningLicm = "--loop-versioning-licm"; LoopVersioning = "--loop-versioning"; Loweratomic = "--loweratomic"; LowerConstantIntrinsics = "--lower-constant-intrinsics"; LowerExpect = "--lower-expect"; LowerGuardIntrinsic = "--lower-guard-intrinsic"; Lowerinvoke = "--lowerinvoke"; LowerMatrixIntrinsics = "--lower-matrix-intrinsics"; Lowerswitch = "--lowerswitch"; LowerWidenableCondition = "--lower-widenable-condition"; Memcpyopt = "--memcpyopt"; Mergefunc = "--mergefunc"; Mergeicmps = "--mergeicmps"; MldstMotion = "--mldst-motion"; Sancov = "--sancov"; NameAnonGlobals = "--name-anon-globals"; NaryReassociate = "--nary-reassociate"; Newgvn = "--newgvn"; PgoMemopOpt = "--pgo-memop-opt"; PartialInliner = "--partial-inliner"; PartiallyInlineLibcalls = "--partially-inline-libcalls"; PostInlineEeInstrument = "--post-inline-ee-instrument"; Functionattrs = "--functionattrs"; Mem2reg = "--mem2reg"; PruneEh = "--prune-eh"; Reassociate = "--reassociate"; RedundantDbgInstElim = "--redundant-dbg-inst-elim"; RpoFunctionattrs = "--rpo-functionattrs"; RewriteStatepointsForGc = "--rewrite-statepoints-for-gc"; Sccp = "--sccp"; SlpVectorizer = "--slp-vectorizer"; Sroa = "--sroa"; Scalarizer = "--scalarizer"; SeparateConstOffsetFromGep = "--separate-const-offset-from-gep"; SimpleLoopUnswitch = "--simple-loop-unswitch"; Sink = "--sink"; SpeculativeExecution = "--speculative-execution"; Slsr = "--slsr"; StripDeadPrototypes = "--strip-dead-prototypes"; StripDebugDeclare = "--strip-debug-declare"; StripNondebug = "--strip-nondebug"; Strip = "--strip"; Tailcallelim = "--tailcallelim"; Mergereturn = "--mergereturn"
PASSES_LIST = [p.value for p in Actions_LLVM_10_0_0]
NUM_PASSES = len(PASSES_LIST)

# ==============================================================================
# SECTION 1: 并行 Worker 函数
# ==============================================================================
worker_llvm_tools_path = None; worker_inst2vec_encoder_instance = None 
def worker_init(llvm_tools_path):
    global worker_llvm_tools_path, worker_inst2vec_encoder_instance
    worker_llvm_tools_path = llvm_tools_path; worker_inst2vec_encoder_instance = Inst2vecEncoder()

def worker_process_inst2vec(file_info):
    global worker_inst2vec_encoder_instance
    try:
        ir_code_str = Path(file_info['path']).read_text(errors='ignore')
        if not ir_code_str.strip(): return file_info, None
        embedding_sequence = worker_inst2vec_encoder_instance.embed(worker_inst2vec_encoder_instance.encode(worker_inst2vec_encoder_instance.preprocess(ir_code_str)))
        if embedding_sequence is None or len(embedding_sequence) == 0: return file_info, None
        return file_info, np.array(embedding_sequence, dtype=np.float32)
    except Exception as e:
        logging.error(f"Worker {os.getpid()} failed on {file_info['path']}: {e}", exc_info=True); return file_info, None

def worker_process_label_best_pass(file_info):
    """(新) 为单个文件生成最佳 Pass 标签的 worker。"""
    global worker_llvm_tools_path
    try:
        ir_code_str = Path(file_info['path']).read_text(errors='ignore')
        count_orig = get_instrcount(ir_code_str, ["-O0"], llvm_tools_path=worker_llvm_tools_path)
        if count_orig <= 0: return file_info, None
        best_pass_index, max_reduction = -1, -float('inf')
        for i, pass_name in enumerate(PASSES_LIST):
            count_pass = get_instrcount(ir_code_str, [pass_name], llvm_tools_path=worker_llvm_tools_path)
            if count_pass > 0:
                reduction = count_orig - count_pass
                if reduction > max_reduction: max_reduction, best_pass_index = reduction, i
        if best_pass_index != -1: return file_info, best_pass_index
        return file_info, None
    except Exception: return file_info, None

# ==============================================================================
# SECTION 2: 核心数据处理逻辑
# ==============================================================================
def generate_data_for_set(file_list_with_info, args):
    if not file_list_with_info: return [], np.array([])
    dataset_name = Path(file_list_with_info[0]['path']).parts[-3]
    inst2vec_cache_path = os.path.join(args.output_dir, f"inst2vec_features_{dataset_name}.pkl")
    label_cache_path = os.path.join(args.output_dir, f"bestpass_labels_{dataset_name}.pkl")
    final_data_cache_path = os.path.join(args.output_dir, f"inst2vec_bestpass_final_data_{dataset_name}.pkl")

    if os.path.exists(final_data_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载最终数据: {final_data_cache_path}"); return pickle.load(open(final_data_cache_path, 'rb'))

    if os.path.exists(inst2vec_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载 inst2vec 特征: {inst2vec_cache_path}"); features_map = pickle.load(open(inst2vec_cache_path, 'rb'))
    else:
        logging.info(f"并行计算 inst2vec 特征..."); features_map = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=worker_init, initargs=(args.llvm_tools_path,)) as executor:
            results = list(tqdm(executor.map(worker_process_inst2vec, file_list_with_info), total=len(file_list_with_info), desc=f"计算 inst2vec"))
            for file_info, feature in results:
                if feature is not None and feature.size > 0: features_map[file_info['path']] = feature
        with open(inst2vec_cache_path, 'wb') as f: pickle.dump(features_map, f)
    
    if os.path.exists(label_cache_path) and not args.force_recompute:
        logging.info(f"从缓存加载标签: {label_cache_path}"); labels_map = pickle.load(open(label_cache_path, 'rb'))
    else:
        logging.info(f"并行计算最佳 Pass 标签..."); labels_map = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers, initializer=worker_init, initargs=(args.llvm_tools_path,)) as executor:
            results = list(tqdm(executor.map(worker_process_label_best_pass, file_list_with_info), total=len(file_list_with_info), desc=f"计算标签"))
            for file_info, label in results:
                if label is not None: labels_map[file_info['path']] = label
        with open(label_cache_path, 'wb') as f: pickle.dump(labels_map, f)

    logging.info("合并 inst2vec 特征和标签...")
    X, y = [], []
    for file_info in tqdm(file_list_with_info, desc="合并数据"):
        file_path = file_info['path']
        if file_path in features_map and file_path in labels_map:
            X.append(features_map[file_path]); y.append(labels_map[file_path])

    if not X: logging.error("未能生成任何有效数据。"); return [], np.array([])
    data = (X, np.array(y))
    with open(final_data_cache_path, 'wb') as f: pickle.dump(data, f)
    return data

# ==============================================================================
# SECTION 3: PyTorch LSTM 分类器和训练/评估逻辑 (全新)
# ==============================================================================
class LSTMClassifier(nn.Module):
    """ (新) 使用 LSTM 进行序列分类的模型 """
    def __init__(self, input_dim, hidden_dim, n_layers, dropout, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=n_layers, batch_first=True, dropout=dropout, bidirectional=True)
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim) # 双向
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, num_classes) # 输出为类别数

    def forward(self, x, lengths):
        packed_input = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, cell) = self.lstm(packed_input)
        hidden_cat = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        out = self.fc1(hidden_cat)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out

class SequenceDataset(Dataset):
    def __init__(self, X, y): self.X = X; self.y = y
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return torch.from_numpy(self.X[idx]).float(), torch.tensor(self.y[idx]).long() # 标签为 long

def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences])
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    return padded_sequences, torch.stack(labels), lengths

def top_k_accuracy(output, target, k=5):
    with torch.no_grad():
        _, pred = output.topk(k, 1, True, True); pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        return correct_k.mul_(100.0 / target.size(0))

def train_and_evaluate_lstm_classifier(X_train, y_train, X_val, y_val, X_test, y_test, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"开始在设备 {device} 上训练 LSTM 分类器...")

    # 特征是变长的，不能用 StandardScaler
    train_dataset = SequenceDataset(X_train, y_train); val_dataset = SequenceDataset(X_val, y_val); test_dataset = SequenceDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=collate_fn)

    input_dim = X_train[0].shape[1]
    model = LSTMClassifier(input_dim, args.lstm_hidden_dim, args.lstm_layers, args.lstm_dropout, NUM_PASSES).to(device)
    
    criterion, optimizer = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=args.lr)
    best_val_acc = 0.0; best_model_path = os.path.join(args.output_dir, "best_lstm_classifier_inst2vec.pth")
    
    for epoch in range(args.lstm_epochs):
        model.train()
        for seqs, labels, lengths in train_loader:
            seqs, labels = seqs.to(device), labels.to(device); optimizer.zero_grad()
            outputs = model(seqs, lengths); loss = criterion(outputs, labels); loss.backward(); optimizer.step()

        model.eval(); val_preds, val_labels = [], []
        with torch.no_grad():
            for seqs, labels, lengths in val_loader:
                seqs, labels = seqs.to(device), labels.to(device); outputs = model(seqs, lengths)
                _, predicted = torch.max(outputs.data, 1); val_preds.extend(predicted.cpu().numpy()); val_labels.extend(labels.cpu().numpy())
        val_acc = accuracy_score(val_labels, val_preds); logging.info(f"Epoch {epoch+1}/{args.lstm_epochs}: Val Accuracy = {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc; torch.save(model.state_dict(), best_model_path); logging.info("找到新的最佳模型，已保存。")

    logging.info("在测试集上使用最佳模型进行评估...")
    model.load_state_dict(torch.load(best_model_path)); model.eval()
    test_preds, test_labels, test_outputs = [], [], []
    with torch.no_grad():
        for seqs, labels, lengths in test_loader:
            seqs, labels = seqs.to(device), labels.to(device); outputs = model(seqs, lengths)
            _, predicted = torch.max(outputs.data, 1); test_preds.extend(predicted.cpu().numpy()); test_labels.extend(labels.cpu().numpy()); test_outputs.append(outputs)
    
    acc_top1 = accuracy_score(test_labels, test_preds)
    acc_top5 = top_k_accuracy(torch.cat(test_outputs), torch.LongTensor(test_labels).to(device), k=5).item()
    return acc_top1, acc_top5

# ==============================================================================
# SECTION 4: 主程序入口
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="使用 inst2vec 序列 + LSTM 预测最佳 Pass。")
    parser.add_argument('--train_dir', type=str,  default="/root/project/PREP/dataset/train")
    parser.add_argument('--val_dir', type=str,  default="/root/project/PREP/dataset/val")
    parser.add_argument('--test_dir', type=str,  default="/root/project/PREP/dataset/test")
    parser.add_argument('--output_dir', type=str, default="output/best_pass_inst2vec_lstm")
    parser.add_argument('--llvm_tools_path', type=str, default="/root/project/PREP/llvm_tools/")
    parser.add_argument('--num_workers', type=int, default=64)
    parser.add_argument('--force_recompute', action='store_true')
    parser.add_argument('--lstm_hidden_dim', type=int, default=128)
    parser.add_argument('--lstm_layers', type=int, default=2)
    parser.add_argument('--lstm_dropout', type=float, default=0.2)
    parser.add_argument('--lstm_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=64)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(os.path.join(args.output_dir, "run.log"), 'w'), logging.StreamHandler()])
    
    logging.info("--- 阶段 1: 扫描所有数据集文件 ---")
    train_files = [{'path': str(p)} for p in Path(args.train_dir).rglob('*.ll')]
    val_files = [{'path': str(p)} for p in Path(args.val_dir).rglob('*.ll')]
    test_files = [{'path': str(p)} for p in Path(args.test_dir).rglob('*.ll')]

    logging.info("--- 阶段 2: 为所有数据集生成特征和标签 ---")
    X_train, y_train = generate_data_for_set(train_files, args)
    X_val, y_val = generate_data_for_set(val_files, args)
    X_test, y_test = generate_data_for_set(test_files, args)
    
    if not X_train: logging.error("未能为训练集生成任何数据，程序中止。"); return
    
    input_dim = X_train[0].shape[1] if X_train else 'N/A'
    logging.info(f"--- 阶段 3: 训练并评估 LSTM 分类器 (输入维度: {input_dim}) ---")
    acc_top1, acc_top5 = train_and_evaluate_lstm_classifier(X_train, y_train, X_val, y_val, X_val, y_val, args)

    logging.info("--- 阶段 4: 生成并保存评估报告 ---")
    report_path = os.path.join(args.output_dir, "report_best_pass_inst2vec_lstm.txt")
    report_content = (f"{'='*60}\n"
        f"分类任务评估报告: 预测最佳单遍优化 Pass\n"
        f"特征: inst2vec 嵌入序列 + LSTM 模型\n"
        f"{'='*60}\n"
        f"训练样本数: {len(X_train)}\n"
        f"验证样本数: {len(X_val)}\n"
        f"测试样本数: {len(X_test)}\n"
        f"嵌入维度 (特征维度): {input_dim}\n"
        f"{'-'*60}\n"
        f"测试集 Top-1 准确率: {acc_top1*100:.2f}%\n"
        f"测试集 Top-5 准确率: {acc_top5:.2f}%\n"
        f"{'='*60}\n")
    print("\n" + report_content)
    with open(report_path, 'w') as f: f.write(report_content)
    logging.info(f"评估报告已保存至: {report_path}")

if __name__ == '__main__':
    main()