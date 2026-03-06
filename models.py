import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Optional
import math
import pandas as pd
from collections import Counter, defaultdict

class LMDataset(Dataset):
    def __init__(self, ids: List[int], seq_len: int):
        self.ids = ids
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.ids) - self.seq_len - 1)

    def __getitem__(self, idx):
        x = torch.tensor(self.ids[idx: idx + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.ids[idx + 1: idx + self.seq_len + 1], dtype=torch.long)
        return x, y

class RNNLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.rnn = nn.RNN(emb_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.rnn(x, hidden)
        logits = self.fc(out)
        return logits, hidden


class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        logits = self.fc(out)
        return logits, hidden
    
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (B, T, D)
        return x + self.pe[:, : x.size(1), :]

class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int, d_ff: int, dropout: float):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size)

    @staticmethod
    def causal_mask(T: int, device: torch.device):
        # attention mask
        return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, x):
        h = self.tok_emb(x)
        h = self.pos(h)
        mask = self.causal_mask(x.size(1), x.device)
        h = self.encoder(h, mask=mask)
        logits = self.lm_head(h)
        return logits
    
class NGramLM:
    def __init__(self, n: int, vocab_size: int, add_k: float = 0.1):
        self.n = n
        self.vocab_size = vocab_size
        self.add_k = add_k
        self.counts = defaultdict(Counter)
        self.hist = Counter()

    def fit(self, ids: List[int]):
        n = self.n
        for i in range(n - 1, len(ids)):
            h = tuple(ids[i - (n - 1): i]) if n > 1 else tuple()
            w = ids[i]
            self.counts[h][w] += 1
            self.hist[h] += 1

    def nll(self, ids: List[int]) -> float:
        n = self.n
        total_nll = 0.0
        total = 0
        V = self.vocab_size
        k = self.add_k

        for i in range(n - 1, len(ids)):
            h = tuple(ids[i - (n - 1): i]) if n > 1 else tuple()
            w = ids[i]
            ch = self.hist[h]
            cw = self.counts[h][w]
            p = (cw + k) / (ch + k * V)
            total_nll += -math.log(max(p, 1e-12))
            total += 1

        return total_nll / max(total, 1)

    def generate(self, prompt_ids: List[int], max_new_tokens: int = 100) -> List[int]:
        import random
        hist = prompt_ids[:]
        out = prompt_ids[:]
        n = self.n
        V = self.vocab_size
        k = self.add_k

        for _ in range(max_new_tokens):
            h = tuple(hist[-(n - 1):]) if n > 1 else tuple()
            counter = self.counts.get(h, None)
            if not counter:
                break
            words = list(counter.keys())
            weights = [counter[w] + k for w in words]
            nxt = random.choices(words, weights=weights, k=1)[0]
            out.append(nxt)
            hist.append(nxt)
        return out