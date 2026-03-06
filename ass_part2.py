import os
import re
import time
import math
import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from datasets import load_dataset
from gensim.models import Word2Vec, KeyedVectors
import gensim.downloader as api

@dataclass
class Config:
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # dataset
    dataset_name: str = "Salesforce/wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    max_lines: int = 50000

    target_train_tokens: int = 100_000
    valid_tokens: int = 20_000
    test_tokens: int = 20_000

    # vocab
    min_freq: int = 2
    max_vocab: int = 30_000

    # training
    seq_len: int = 128
    batch_size: int = 64
    epochs: int = 6
    lr: float = 1e-3

    emb_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2

    # transformer
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1

    # Part II variants
    # self-trained word2vec
    w2v_dim: int = 100
    w2v_window: int = 5
    w2v_min_count: int = 2
    w2v_sg: int = 1   # 1=skip-gram

    glove_name: str = "glove-wiki-gigaword-100"
    glove_local_path: str = "" 

    models_dir: str = "models"
    outputs_dir: str = "outputs"


CFG = Config()


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Tokenizer
def tokenize_line(line: str) -> List[str]:
    line = line.strip().lower()
    if not line:
        return []
    if re.fullmatch(r"=+\s*.*\s*=+", line):
        return []
    return re.findall(r"\w+|[^\w\s]", line)


def build_token_stream(lines: List[str], max_lines: int) -> List[str]:
    tokens = []
    for line in lines[:max_lines]:
        toks = tokenize_line(line)
        if toks:
            tokens.extend(["<s>"] + toks + ["</s>"])
    return tokens

# Vocab / Numericalization
def build_vocab(tokens: List[str], min_freq: int, max_vocab: int) -> Tuple[Dict[str, int], Dict[int, str]]:
    from collections import Counter
    cnt = Counter(tokens)
    specials = ["<pad>", "<unk>", "<s>", "</s>"]
    words = [w for w, c in cnt.items() if c >= min_freq and w not in specials]
    words.sort(key=lambda w: (-cnt[w], w))
    words = words[: max(0, max_vocab - len(specials))]
    itos = specials + words
    stoi = {w: i for i, w in enumerate(itos)}
    return stoi, {i: w for w, i in stoi.items()}


def encode(tokens: List[str], stoi: Dict[str, int]) -> List[int]:
    unk = stoi["<unk>"]
    return [stoi.get(t, unk) for t in tokens]


# Dataset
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

# Embedding module
class EmbeddingWithProjection(nn.Module):
    def __init__(self, weight: torch.Tensor, trainable: bool, out_dim: int):
        super().__init__()
        V, in_dim = weight.shape
        self.embedding = nn.Embedding(V, in_dim)
        self.embedding.weight.data.copy_(weight)
        self.embedding.weight.requires_grad = trainable

        self.in_dim = in_dim
        self.out_dim = out_dim
        if in_dim != out_dim:
            self.proj = nn.Linear(in_dim, out_dim, bias=False)
        else:
            self.proj = None

    def forward(self, x):
        e = self.embedding(x)
        if self.proj is not None:
            e = self.proj(e)
        return e

# Models
class RNNLanguageModel(nn.Module):
    def __init__(self, emb: nn.Module, hidden_dim: int, num_layers: int, vocab_size: int):
        super().__init__()
        self.emb = emb
        self.rnn = nn.RNN(emb.out_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        x = self.emb(x)
        out, hidden = self.rnn(x, hidden)
        logits = self.fc(out)
        return logits, hidden


class LSTMLanguageModel(nn.Module):
    def __init__(self, emb: nn.Module, hidden_dim: int, num_layers: int, vocab_size: int):
        super().__init__()
        self.emb = emb
        self.lstm = nn.LSTM(emb.out_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        x = self.emb(x)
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
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TransformerLM(nn.Module):
    def __init__(self, emb: nn.Module, d_model: int, n_heads: int, n_layers: int, d_ff: int, dropout: float, vocab_size: int):
        super().__init__()
        self.emb = emb
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size)

    @staticmethod
    def causal_mask(T: int, device: torch.device):
        return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, x):
        h = self.emb(x)
        h = self.pos(h)
        mask = self.causal_mask(x.size(1), x.device)
        h = self.encoder(h, mask=mask)
        logits = self.lm_head(h)
        return logits

# Train / Eval
def lm_loss_from_logits(logits, targets):
    V = logits.size(-1)
    return F.cross_entropy(logits.view(-1, V), targets.view(-1))


@torch.no_grad()
def eval_lm(model, loader, device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        loss = lm_loss_from_logits(logits, y)
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()
    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(20, avg_loss))
    return avg_loss, ppl


def train_one(model, train_loader, valid_loader, device, epochs, lr, tag: str) -> Tuple[float, List[Dict]]:
    model.to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    curves = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        tokens = 0
        pbar = tqdm(train_loader, desc=f"[{tag}] epoch {ep}/{epochs}")
        for x, y in pbar:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad()
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = lm_loss_from_logits(logits, y)
            loss.backward()
            opt.step()

            total += loss.item() * y.numel()
            tokens += y.numel()
            pbar.set_postfix(loss=float(loss.item()))

        train_loss = total / max(tokens, 1)
        train_ppl = math.exp(min(20, train_loss))
        val_loss, val_ppl = eval_lm(model, valid_loader, device)

        curves.append({
            "tag": tag,
            "epoch": ep,
            "train_loss": train_loss,
            "train_ppl": train_ppl,
            "valid_loss": val_loss,
            "valid_ppl": val_ppl,
        })
    train_time = time.perf_counter() - t0
    return train_time, curves

def build_random_trainable_embedding(vocab_size: int, dim_out: int) -> EmbeddingWithProjection:
    w = torch.randn(vocab_size, dim_out) * 0.02
    emb = EmbeddingWithProjection(w, trainable=True, out_dim=dim_out)
    emb.out_dim = dim_out
    return emb

def train_word2vec_self(tokens_train: List[str]) -> KeyedVectors:
    sents = []
    cur = []
    for t in tokens_train:
        if t == "</s>":
            if cur:
                sents.append(cur)
            cur = []
        else:
            if t not in ("<s>",):
                cur.append(t)
    if cur:
        sents.append(cur)

    w2v = Word2Vec(
        sentences=sents,
        vector_size=CFG.w2v_dim,
        window=CFG.w2v_window,
        min_count=CFG.w2v_min_count,
        sg=CFG.w2v_sg,
        workers=os.cpu_count() or 4,
        epochs=5,
    )
    return w2v.wv


def load_pretrained_glove() -> KeyedVectors:
    if CFG.glove_local_path and os.path.exists(CFG.glove_local_path):
        kv = KeyedVectors.load_word2vec_format(CFG.glove_local_path, binary=False, no_header=True)
        return kv

    try:
        return api.load(CFG.glove_name)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load pretrained embeddings '{CFG.glove_name}'.\n"
            f"- If you have no internet, download a glove .txt locally and set CFG.glove_local_path.\n"
            f"- Or change CFG.glove_name to another gensim vector package.\n"
            f"Original error: {repr(e)}"
        )


def build_fixed_embedding_from_keyedvectors(
    kv: KeyedVectors,
    stoi: Dict[str, int],
    out_dim: int,
) -> EmbeddingWithProjection:
    V = len(stoi)
    in_dim = kv.vector_size
    w = torch.zeros(V, in_dim)
    rng = np.random.default_rng(0)

    for sp in ["<pad>", "<unk>", "<s>", "</s>"]:
        if sp in stoi:
            w[stoi[sp]] = torch.tensor(rng.normal(0, 0.02, size=(in_dim,)), dtype=torch.float32)

    for word, idx in stoi.items():
        if word in ("<pad>", "<unk>", "<s>", "</s>"):
            continue
        if word in kv:
            w[idx] = torch.tensor(kv[word], dtype=torch.float32)
        else:
            w[idx] = torch.tensor(rng.normal(0, 0.02, size=(in_dim,)), dtype=torch.float32)

    emb = EmbeddingWithProjection(w, trainable=False, out_dim=out_dim)
    emb.out_dim = out_dim
    return emb

def main():
    set_seed(CFG.seed)
    os.makedirs(CFG.models_dir, exist_ok=True)
    os.makedirs(CFG.outputs_dir, exist_ok=True)

    print(f"[Info] device={CFG.device}")

    # load dataset
    ds = load_dataset(CFG.dataset_name, CFG.dataset_config)
    train_lines = ds["train"]["text"]

    # build token stream and slice
    full_tokens = build_token_stream(train_lines, CFG.max_lines)
    need = CFG.target_train_tokens + CFG.valid_tokens + CFG.test_tokens
    if len(full_tokens) < need:
        raise RuntimeError(f"Not enough tokens ({len(full_tokens)}) for requested split ({need}).")
    tokens_train = full_tokens[: CFG.target_train_tokens]
    tokens_valid = full_tokens[CFG.target_train_tokens: CFG.target_train_tokens + CFG.valid_tokens]
    tokens_test  = full_tokens[CFG.target_train_tokens + CFG.valid_tokens: need]

    # vocab from train
    stoi, itos = build_vocab(tokens_train, CFG.min_freq, CFG.max_vocab)
    vocab_size = len(stoi)
    print(f"[Info] vocab_size={vocab_size}")

    # encode
    ids_train = encode(tokens_train, stoi)
    ids_valid = encode(tokens_valid, stoi)
    ids_test  = encode(tokens_test, stoi)

    # loaders
    train_loader = DataLoader(LMDataset(ids_train, CFG.seq_len), batch_size=CFG.batch_size, shuffle=True, drop_last=True)
    valid_loader = DataLoader(LMDataset(ids_valid, CFG.seq_len), batch_size=CFG.batch_size, shuffle=False)
    test_loader  = DataLoader(LMDataset(ids_test,  CFG.seq_len), batch_size=CFG.batch_size, shuffle=False)

    # prepare embeddings
    print("\n[Part II] Training self-trained Word2Vec...")
    self_kv = train_word2vec_self(tokens_train)
    self_vec_path = os.path.join(CFG.models_dir, "selftrained_word2vec.kv")
    self_kv.save(self_vec_path)
    print(f"[Info] saved self-trained vectors: {self_vec_path}")

    print("\n[Part II] Loading pretrained GloVe...")
    glove_kv = load_pretrained_glove()
    print(f"[Info] loaded pretrained vectors: dim={glove_kv.vector_size}")

    variants = [
        ("random_trainable", "random_trainable"),
        ("selftrained_fixed", "selftrained_fixed"),
        ("pretrained_fixed", "pretrained_fixed"),
    ]

    summary_rows = []
    curve_rows = []

    def save_model(tag: str, model: nn.Module):
        path = os.path.join(CFG.models_dir, f"{tag}.pt")
        torch.save({
            "cfg": asdict(CFG),
            "stoi": stoi,
            "itos": itos,
            "state_dict": model.state_dict(),
            "tag": tag,
        }, path)
        return path

    def get_embedding(variant_name: str, out_dim: int) -> EmbeddingWithProjection:
        if variant_name == "random_trainable":
            return build_random_trainable_embedding(vocab_size, out_dim)
        elif variant_name == "selftrained_fixed":
            return build_fixed_embedding_from_keyedvectors(self_kv, stoi, out_dim=out_dim)
        elif variant_name == "pretrained_fixed":
            return build_fixed_embedding_from_keyedvectors(glove_kv, stoi, out_dim=out_dim)
        else:
            raise ValueError(variant_name)

    # loop models x variants
    model_specs = [
        ("rnn", "RNNLanguageModel"),
        ("lstm", "LSTMLanguageModel"),
        ("transformer", "TransformerLM"),
    ]

    for model_name, _ in model_specs:
        for variant_short, variant_name in variants:
            tag = f"part2_{model_name}_{variant_short}"
            print("\n" + "=" * 90)
            print(f"[Run] {tag}")

            if model_name in ("rnn", "lstm"):
                emb = get_embedding(variant_name, out_dim=CFG.emb_dim)
                if model_name == "rnn":
                    model = RNNLanguageModel(emb, CFG.hidden_dim, CFG.num_layers, vocab_size)
                else:
                    model = LSTMLanguageModel(emb, CFG.hidden_dim, CFG.num_layers, vocab_size)
            else:
                emb = get_embedding(variant_name, out_dim=CFG.d_model)
                model = TransformerLM(emb, CFG.d_model, CFG.n_heads, CFG.n_layers, CFG.d_ff, CFG.dropout, vocab_size)

            # train
            train_time, curves = train_one(model, train_loader, valid_loader, CFG.device, CFG.epochs, CFG.lr, tag=tag)

            test_loss, test_ppl = eval_lm(model.to(CFG.device), test_loader, CFG.device)

            # save model
            model_path = save_model(tag, model)

            curve_rows.extend(curves)

            last = curves[-1]
            summary_rows.append({
                "tag": tag,
                "model": model_name,
                "variant": variant_short,
                "train_time_sec": train_time,
                "final_train_loss": last["train_loss"],
                "final_train_ppl": last["train_ppl"],
                "final_valid_loss": last["valid_loss"],
                "final_valid_ppl": last["valid_ppl"],
                "test_loss": test_loss,
                "test_ppl": test_ppl,
                "model_path": model_path,
            })

    # csv
    df_sum = pd.DataFrame(summary_rows)
    df_curve = pd.DataFrame(curve_rows)

    out_sum = os.path.join(CFG.outputs_dir, "part2_results.csv")
    out_curve = os.path.join(CFG.outputs_dir, "part2_curves.csv")
    df_sum.to_csv(out_sum, index=False)
    df_curve.to_csv(out_curve, index=False)

    print("\n[Done] Saved:")
    print(" -", out_sum)
    print(" -", out_curve)
    print(df_sum[["tag", "train_time_sec", "final_valid_loss", "final_valid_ppl", "test_ppl"]])


if __name__ == "__main__":
    main()
