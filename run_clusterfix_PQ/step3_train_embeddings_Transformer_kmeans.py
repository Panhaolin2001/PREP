# ==============================================================================
# step3_train_embeddings_kmeans.py
#
# 目的:
#   加载由 step2 (K-Means版) 生成的词汇表，将程序反应谱编码为 "单词" ID
#   序列，然后通过一个标准的 MLM 任务来训练一个 Transformer 模型。
#   (这是用于与 PQ 版本进行消融实验的基准)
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

# --- 核心组件 (已重构为 K-Means 版本) ---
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

class CorpusDatasetKMeans(IterableDataset):
    """
    (新) 一个为 K-Means "硬分词" 和 MLM 任务设计的数据集。
    """
    def __init__(self, corpus_file, faiss_index_path, vocab_size, mask_prob=0.15):
        self.corpus_file = corpus_file
        self.faiss_index_path = faiss_index_path
        self.vocab_size = vocab_size
        self.mask_prob = mask_prob
        self.mask_token_id = vocab_size # [MASK] 令牌的 ID

    def __iter__(self):
        worker_info = get_worker_info()
        faiss_index = faiss.read_index(self.faiss_index_path)
        
        chunk_iterator = stream_read_npy_in_chunks(self.corpus_file, 128)
        if worker_info is None: worker_id, num_workers = 0, 1
        else: worker_id, num_workers = worker_info.id, worker_info.num_workers

        for i, programs_chunk in enumerate(chunk_iterator):
            if i % num_workers != worker_id: continue
            
            flat_vectors = programs_chunk.reshape(-1, 56)
            
            # --- 关键: 使用 K-Means (最近邻) 进行编码 ---
            # .search 返回距离和索引，我们只需要索引
            _, codes = faiss_index.search(flat_vectors.astype('float32'), 1)
            
            articles = codes.reshape(programs_chunk.shape[0], 100)
            
            for article in articles:
                article_tensor = torch.LongTensor(article) # shape: (100,)
                labels = article_tensor.clone()
                
                prob_matrix = torch.full(article_tensor.shape, self.mask_prob)
                masked_indices = torch.bernoulli(prob_matrix).bool()
                if not masked_indices.any():
                    masked_indices[torch.randint(0, len(article_tensor), (1,))] = True
                
                article_tensor[masked_indices] = self.mask_token_id
                labels[~masked_indices] = -100
                
                yield article_tensor, labels

class KMeans_BERT(nn.Module):
    """
    (新) 一个为 K-Means 编码设计的标准 Transformer 模型。
    """
    def __init__(self, vocab_size, embedding_dim, n_layers, n_heads, dropout=0.1):
        super().__init__()
        # --- 关键修改: 只有一个 Embedding 层 ---
        self.embedding = nn.Embedding(vocab_size + 1, embedding_dim) # +1 for [MASK]
        
        self.positional_encoding = PositionalEncoding(embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=n_heads, dim_feedforward=embedding_dim * 4, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # --- 关键修改: 只有一个输出头 ---
        self.output_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, src):
        # src shape: (batch_size, 100)
        
        # 1. 查找 embedding
        embedded = self.embedding(src)
        
        # 2. 通过 Transformer
        embedded_with_pos = self.positional_encoding(embedded)
        transformer_output = self.transformer_encoder(embedded_with_pos)
        
        # 3. 预测
        logits = self.output_head(transformer_output) # shape: (batch, 100, vocab_size)
        
        return logits

# --- PositionalEncoding (不变) ---
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100): super().__init__(); position = torch.arange(max_len).unsqueeze(1); div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)); pe = torch.zeros(max_len, 1, d_model); pe[:, 0, 0::2] = torch.sin(position * div_term); pe[:, 0, 1::2] = torch.cos(position * div_term); self.register_buffer('pe', pe.transpose(0, 1))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

# --- 主程序入口 ---
def main():
    parser = argparse.ArgumentParser(description="步骤 3 (K-Means版): 训练 Transformer。")
    parser.add_argument('--corpus_file', type=str, required=True)
    parser.add_argument('--vocab_dir', type=str, required=True, help="包含 faiss_index.bin 和 centroids_vocabulary.npy 的目录。")
    parser.add_argument('--output_dir', type=str, required=True)
    # ... (其他参数与 PQ 版保持一致，以供公平对比) ...
    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--transformer_layers', type=int, default=2)
    parser.add_argument('--transformer_heads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=8)
    
    args = parser.parse_args()

    # --- 初始化 ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(os.path.join(args.output_dir, "run_kmeans_bert.log"), 'w'), logging.StreamHandler()])

    # 1. 加载 K-Means 词汇表信息
    faiss_index_path = os.path.join(args.vocab_dir, "faiss_index.bin")
    centroids_path = os.path.join(args.vocab_dir, "centroids_vocabulary.npy")
    if not os.path.exists(faiss_index_path) or not os.path.exists(centroids_path):
        logging.error("错误: 未在 vocab_dir 中找到 K-Means 所需的 faiss_index.bin 或 centroids_vocabulary.npy。"); return
    vocab_size = np.load(centroids_path).shape[0]
    logging.info(f"K-Means 词汇表加载完成，词汇量 K = {vocab_size}")

    # 2. 初始化模型、损失函数和优化器
    model = KMeans_BERT(vocab_size, args.embedding_dim, args.transformer_layers, args.transformer_heads).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 3. 创建数据集和 DataLoader
    dataset = CorpusDatasetKMeans(args.corpus_file, faiss_index_path, vocab_size)
    data_loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    # 4. 训练循环
    for epoch in range(args.epochs):
        model.train(); total_loss = 0; num_batches = 0
        pbar = tqdm(data_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for articles, labels in pbar:
            articles, labels = articles.to(device), labels.to(device)
            optimizer.zero_grad()
            
            logits = model(articles)
            
            # --- 关键修改: 只计算一次损失 ---
            loss = criterion(logits.reshape(-1, vocab_size), labels.reshape(-1))
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item(); num_batches += 1
            pbar.set_postfix({'avg_loss': f'{total_loss / num_batches:.4f}'})

    # 5. 保存最终的 Embedding 词典
    # 产出是 nn.Embedding 层的权重
    final_embeddings = model.embedding.weight.data.cpu().numpy()[:vocab_size] # 排除 [MASK]
    output_path = os.path.join(args.output_dir, "component_embedding_vocabulary_kmeans.npy")
    torch.save(model.state_dict(), os.path.join(args.output_dir, "kmeans_bert_model.pth"))
    np.save(output_path, final_embeddings)
    logging.info(f"训练完成。最终的 K-Means Embedding 词典已保存至: {output_path}")

if __name__ == '__main__':
    main()