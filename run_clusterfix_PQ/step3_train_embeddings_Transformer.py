# ==============================================================================
# step3_train_embeddings_pq.py
#
# 目的:
#   加载由 step2 (PQ版) 生成的乘积量化器，将程序反应谱编码为 "子单词"
#   序列，然后通过一个多任务的 MLM 任务来训练一个 Transformer 模型。
# ==============================================================================

import os
import argparse
import logging
import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tqdm import tqdm
import math

# --- 依赖导入 ---
try:
    import faiss
except ImportError:
    print("错误: faiss 包未找到。")
    exit()

# --- 核心组件 (已重构) ---
def stream_read_npy_in_chunks(file_path, chunk_size):
    # (不变)
    with open(file_path, 'rb') as f:
        fsz = os.fstat(f.fileno()).st_size
        while f.tell() < fsz:
            try:
                block = np.load(f, allow_pickle=True)
                num_programs = block.shape[0] // 100
                programs = block.reshape(num_programs, 100, 56)
                for i in range(0, num_programs, chunk_size): yield programs[i:i + chunk_size]
            except ValueError: break

class CorpusDatasetPQ(IterableDataset):
    """
    (新) 一个为 Product Quantization (PQ) 和 MLM 任务设计的数据集。
    """
    def __init__(self, corpus_file, pq_index_path, mask_prob=0.15):
        self.corpus_file = corpus_file
        self.pq_index_path = pq_index_path
        self.mask_prob = mask_prob

    def __iter__(self):
        worker_info = get_worker_info()
        pq_index = faiss.read_index(self.pq_index_path)
        M = pq_index.pq.M # 子量化器数量
        nbits = pq_index.pq.nbits # 每个子空间的比特数
        k_star = 2**nbits # 每个子空间的质心数
        
        # [MASK] 令牌的 ID 将是 k_star
        mask_token_id = k_star

        # 数据流和多进程分配
        chunk_iterator = stream_read_npy_in_chunks(self.corpus_file, 128) # 使用固定 chunk size
        if worker_info is None: worker_id, num_workers = 0, 1
        else: worker_id, num_workers = worker_info.id, worker_info.num_workers

        for i, programs_chunk in enumerate(chunk_iterator):
            if i % num_workers != worker_id: continue
            
            flat_vectors = programs_chunk.reshape(-1, 56)
            
            # --- 关键: 使用 PQ 进行编码 ---
            # sa_encode 返回一个 (N*100, M) 的 uint8 数组
            codes = pq_index.sa_encode(flat_vectors.astype('float32'))
            
            # 重塑为 (N, 100, M) 的文章格式
            articles = codes.reshape(programs_chunk.shape[0], 100, M)
            
            for article in articles:
                article_tensor = torch.LongTensor(article) # shape: (100, M)
                labels = article_tensor.clone()
                
                # --- Masking ---
                # 在 100*M 个子单词上进行 Masking
                prob_matrix = torch.full(article_tensor.shape, self.mask_prob)
                masked_indices = torch.bernoulli(prob_matrix).bool()
                if not masked_indices.any():
                    # 随机选择一个位置进行遮盖
                    idx1 = torch.randint(0, 100, (1,)).item()
                    idx2 = torch.randint(0, M, (1,)).item()
                    masked_indices[idx1, idx2] = True
                
                article_tensor[masked_indices] = mask_token_id
                labels[~masked_indices] = -100 # -100 用于在损失计算中忽略
                
                yield article_tensor, labels

class PQ_BERT(nn.Module):
    """
    (新) 一个为 PQ 编码设计的 Transformer 模型。
    """
    def __init__(self, M, nbits, embedding_dim, n_layers, n_heads, dropout=0.1):
        super().__init__()
        self.M = M
        k_star = 2**nbits
        
        # --- 关键修改: M 个独立的 Embedding 层 ---
        self.sub_embeddings = nn.ModuleList(
            [nn.Embedding(k_star + 1, embedding_dim // M) for _ in range(M)]
        )
        
        self.positional_encoding = PositionalEncoding(embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=n_heads, dim_feedforward=embedding_dim * 4, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # --- 关键修改: M 个独立的输出头 ---
        self.output_heads = nn.ModuleList(
            [nn.Linear(embedding_dim, k_star) for _ in range(M)]
        )

    def forward(self, src):
        # src shape: (batch_size, 100, M)
        
        # 1. 查找子 embedding 并拼接
        embeddings_list = []
        for i in range(self.M):
            # src[:, :, i] -> (batch_size, 100)
            sub_emb = self.sub_embeddings[i](src[:, :, i])
            embeddings_list.append(sub_emb)
        
        # 拼接成 (batch_size, 100, embedding_dim)
        full_embeddings = torch.cat(embeddings_list, dim=-1)
        
        # 2. 通过 Transformer
        full_embeddings_with_pos = self.positional_encoding(full_embeddings)
        transformer_output = self.transformer_encoder(full_embeddings_with_pos)
        
        # 3. 通过 M 个输出头进行预测
        logits_list = []
        for i in range(self.M):
            logits = self.output_heads[i](transformer_output)
            logits_list.append(logits)
        
        # 返回一个 logits 的列表
        return logits_list

# --- PositionalEncoding (不变) ---
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100): super().__init__(); position = torch.arange(max_len).unsqueeze(1); div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)); pe = torch.zeros(max_len, 1, d_model); pe[:, 0, 0::2] = torch.sin(position * div_term); pe[:, 0, 1::2] = torch.cos(position * div_term); self.register_buffer('pe', pe.transpose(0, 1))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

# --- 主程序入口 ---
def main():
    parser = argparse.ArgumentParser(description="步骤 3 (PQ版): 训练 Transformer。")
    # ... (参数) ...
    parser.add_argument('--corpus_file', type=str, required=True)
    parser.add_argument('--vocab_dir', type=str, required=True, help="包含 pq_index.bin 的目录。")
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--embedding_dim', type=int, default=252)
    parser.add_argument('--transformer_layers', type=int, default=2)
    parser.add_argument('--transformer_heads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=8)
    
    args = parser.parse_args()

    # --- 初始化 ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # ... (日志) ...

    # 1. 加载 PQ 索引以获取参数
    pq_index_path = os.path.join(args.vocab_dir, "pq_index.bin")
    if not os.path.exists(pq_index_path): logging.error(f"未找到 PQ 索引: {pq_index_path}"); return
    pq_index = faiss.read_index(pq_index_path)
    M = pq_index.pq.M
    nbits = pq_index.pq.nbits
    k_star = 2**nbits

    # 2. 初始化模型、损失函数和优化器
    model = PQ_BERT(M, nbits, args.embedding_dim, args.transformer_layers, args.transformer_heads).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 3. 创建数据集和 DataLoader
    dataset = CorpusDatasetPQ(args.corpus_file, pq_index_path)
    data_loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    # 4. 训练循环
    for epoch in range(args.epochs):
        model.train(); total_loss = 0; num_batches = 0
        pbar = tqdm(data_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for articles, labels in pbar:
            articles, labels = articles.to(device), labels.to(device)
            optimizer.zero_grad()
            
            logits_list = model(articles)
            
            # --- 关键修改: 计算并累加 M 个损失 ---
            total_batch_loss = 0
            for i in range(M):
                # logits: (batch, 100, k_star)
                # labels: (batch, 100)
                loss = criterion(logits_list[i].reshape(-1, k_star), labels[:, :, i].reshape(-1))
                total_batch_loss += loss
            
            # 使用平均损失
            avg_batch_loss = total_batch_loss / M
            
            avg_batch_loss.backward()
            optimizer.step()
            total_loss += avg_batch_loss.item(); num_batches += 1
            pbar.set_postfix({'avg_loss': f'{total_loss / num_batches:.4f}'})

    # 5. 保存最终模型
    # 产出是整个 PQ_BERT 模型
    model_path = os.path.join(args.output_dir, "pq_bert_encoder.pth")
    torch.save(model.state_dict(), model_path)
    logging.info(f"训练完成。最终的 PQ-BERT 模型已保存至: {model_path}")

if __name__ == '__main__':
    main()