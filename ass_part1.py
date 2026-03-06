import os
import re
import time
import math
import json
import pickle
from dataclasses import asdict, dataclass
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import pandas as pd
from datasets import load_dataset
from models import RNNLanguageModel, LSTMLanguageModel, TransformerLM, NGramLM

@dataclass
class Config:
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # data
    dataset_name: str = "Salesforce/wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    target_train_tokens: int = 100_000
    valid_tokens: int = 20_000
    test_tokens: int = 20_000
    max_lines: int = 50000

    # tokenization / vocab
    min_freq: int = 2
    max_vocab: int = 30_000

    # LM training
    seq_len: int = 128
    batch_size: int = 64
    epochs: int = 2
    lr: float = 1e-3

    # RNN/LSTM
    emb_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2

    # Transformer
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1

    # ngram
    ngram_n: int = 2
    add_k: float = 0.1 

CFG = Config()

def set_seed(seed: int):
    import random
    import numpy as np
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
    # words + punctuation
    return re.findall(r"\w+|[^\w\s]", line)

def build_token_stream(lines: List[str], max_lines: int) -> List[str]:
    tokens = []
    for line in lines[:max_lines]:
        toks = tokenize_line(line)
        if toks:
            tokens.extend(["<s>"] + toks + ["</s>"])
    return tokens

# Vocab
def build_vocab(tokens: List[str], min_freq: int, max_vocab: int) -> Tuple[Dict[str, int], Dict[int, str]]:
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

# Dataset for neural LMs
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

# Train Eval 
def lm_loss_from_logits(logits, targets, pad_id: Optional[int] = None):
    V = logits.size(-1)
    if pad_id is None:
        return F.cross_entropy(logits.view(-1, V), targets.view(-1))
    else:
        return F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=pad_id)


@torch.no_grad()
def eval_neural_lm(model, loader, device, pad_id=None) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        out = model(x)
        if isinstance(out, tuple):
            logits = out[0]
        else:
            logits = out
        loss = lm_loss_from_logits(logits, y, pad_id=pad_id)
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()
    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(20, avg_loss))
    return avg_loss, ppl


def train_rnn_family(model, train_loader, valid_loader, device, epochs, lr, pad_id=None) -> Tuple[float, float, float]:
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id) if pad_id is not None else nn.CrossEntropyLoss()

    start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"train epoch {ep}/{epochs}")
        for x, y in pbar:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad()
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss.item()))
    train_time = time.perf_counter() - start

    val_loss, val_ppl = eval_neural_lm(model, valid_loader, device, pad_id=pad_id)
    return train_time, val_loss, val_ppl


@torch.no_grad()
def generate_neural(model, stoi, itos, prompt: str, max_new_tokens: int, device: str, temperature: float = 1.0) -> str:
    model.eval()
    prompt_tokens = tokenize_line(prompt)
    if not prompt_tokens:
        prompt_tokens = ["<s>"]
    ids = torch.tensor([encode(["<s>"] + prompt_tokens, stoi)], dtype=torch.long).to(device)
    if ids.size(1) > CFG.seq_len:
        ids = ids[:, -CFG.seq_len:]

    out_ids = ids.squeeze(0).tolist()

    for _ in range(max_new_tokens):
        x = torch.tensor([out_ids[-CFG.seq_len:]], dtype=torch.long, device=device)
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        next_logits = logits[0, -1, :] / max(temperature, 1e-6)
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, 1).item()
        out_ids.append(next_id)
        if itos.get(next_id, "") == "</s>":
            break

    toks = [itos.get(i, "<unk>") for i in out_ids]
    text = " ".join(toks)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text


def measure_inference_time_generate(fn, warmup=3, repeat=10) -> float:
    # avg seconds
    for _ in range(warmup):
        _ = fn()
    t0 = time.perf_counter()
    for _ in range(repeat):
        _ = fn()
    t1 = time.perf_counter()
    return (t1 - t0) / repeat

# Main pipeline
def main():
    set_seed(CFG.seed)
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    print(f"[Info] device = {CFG.device}")

    # Load WikiText-2
    ds = load_dataset(CFG.dataset_name, CFG.dataset_config)
    train_lines = ds["train"]["text"]

    # Build token stream and cut to sizes
    full_tokens = build_token_stream(train_lines, CFG.max_lines)
    print("[Info] total raw tokens from lines =", len(full_tokens))

    need = CFG.target_train_tokens + CFG.valid_tokens + CFG.test_tokens
    if len(full_tokens) < need:
        raise RuntimeError(f"Not enough tokens ({len(full_tokens)}) for requested split ({need}).")

    train_tokens = full_tokens[: CFG.target_train_tokens]
    valid_tokens = full_tokens[CFG.target_train_tokens: CFG.target_train_tokens + CFG.valid_tokens]
    test_tokens = full_tokens[CFG.target_train_tokens + CFG.valid_tokens: need]

    print("\n[Sanity check] First 1000 TRAIN tokens:")
    for i, tok in enumerate(train_tokens[:1000]):
        print(f"{i:04d}: {tok}")

    print("\n[Sanity check] First 1000 TRAIN tokens (joined):")
    print(" ".join(train_tokens[:1000]))
    print("\n-----------------------------------------------\n")

    # Vocab from TRAIN only
    stoi, itos = build_vocab(train_tokens, CFG.min_freq, CFG.max_vocab)
    vocab_size = len(stoi)
    pad_id = stoi["<pad>"]
    print("[Info] vocab_size =", vocab_size)

    # Encode
    train_ids = encode(train_tokens, stoi)
    valid_ids = encode(valid_tokens, stoi)
    test_ids = encode(test_tokens, stoi)

    # Dataloaders
    train_loader = DataLoader(LMDataset(train_ids, CFG.seq_len), batch_size=CFG.batch_size, shuffle=True, drop_last=True)
    valid_loader = DataLoader(LMDataset(valid_ids, CFG.seq_len), batch_size=CFG.batch_size, shuffle=False)
    test_loader  = DataLoader(LMDataset(test_ids,  CFG.seq_len), batch_size=CFG.batch_size, shuffle=False)

    results = []
    prompt = "the"
    gen_len = 80

    print("\n=== Train n-gram ===")
    t0 = time.perf_counter()
    ngram = NGramLM(n=CFG.ngram_n, vocab_size=vocab_size, add_k=CFG.add_k)
    ngram.fit(train_ids)
    train_time = time.perf_counter() - t0

    # Evaluate
    val_loss = ngram.nll(valid_ids)
    val_ppl = math.exp(min(20, val_loss))
    test_loss = ngram.nll(test_ids)
    test_ppl = math.exp(min(20, test_loss))

    # Inference time
    prompt_ids = encode(["<s>"] + tokenize_line(prompt), stoi)
    infer_time = measure_inference_time_generate(lambda: ngram.generate(prompt_ids, max_new_tokens=gen_len))
    gen_ids = ngram.generate(prompt_ids, max_new_tokens=gen_len)
    gen_text = " ".join([itos[i] for i in gen_ids])
    gen_text = re.sub(r"\s+([.,!?;:])", r"\1", gen_text)

    with open("models/ngram_bigram.pkl", "wb") as f:
        pickle.dump({"cfg": asdict(CFG), "stoi": stoi, "itos": itos, "model": ngram}, f)

    results.append({
        "model": f"ngram_{CFG.ngram_n}",
        "train_time_sec": train_time,
        "inference_time_sec_per_gen": infer_time,
        "valid_loss": val_loss,
        "valid_ppl": val_ppl,
        "test_loss": test_loss,
        "test_ppl": test_ppl,
        "sample": gen_text[:500],
    })

    print("\n=== Train RNN ===")
    rnn = RNNLanguageModel(vocab_size, CFG.emb_dim, CFG.hidden_dim, CFG.num_layers)
    train_time, val_loss, val_ppl = train_rnn_family(rnn, train_loader, valid_loader, CFG.device, CFG.epochs, CFG.lr, pad_id=None)
    test_loss, test_ppl = eval_neural_lm(rnn, test_loader, CFG.device, pad_id=None)

    infer_time = measure_inference_time_generate(
        lambda: generate_neural(rnn.to(CFG.device), stoi, itos, prompt, gen_len, CFG.device),
    )
    gen_text = generate_neural(rnn.to(CFG.device), stoi, itos, prompt, gen_len, CFG.device)

    torch.save({
        "cfg": asdict(CFG),
        "stoi": stoi,
        "itos": itos,
        "state_dict": rnn.state_dict(),
        "arch": "RNNLanguageModel",
    }, "models/rnn_lm.pt")

    results.append({
        "model": "rnn",
        "train_time_sec": train_time,
        "inference_time_sec_per_gen": infer_time,
        "valid_loss": val_loss,
        "valid_ppl": val_ppl,
        "test_loss": test_loss,
        "test_ppl": test_ppl,
        "sample": gen_text[:500],
    })

    print("\n=== Train LSTM ===")
    lstm = LSTMLanguageModel(vocab_size, CFG.emb_dim, CFG.hidden_dim, CFG.num_layers)
    train_time, val_loss, val_ppl = train_rnn_family(lstm, train_loader, valid_loader, CFG.device, CFG.epochs, CFG.lr, pad_id=None)
    test_loss, test_ppl = eval_neural_lm(lstm, test_loader, CFG.device, pad_id=None)

    infer_time = measure_inference_time_generate(
        lambda: generate_neural(lstm.to(CFG.device), stoi, itos, prompt, gen_len, CFG.device),
    )
    gen_text = generate_neural(lstm.to(CFG.device), stoi, itos, prompt, gen_len, CFG.device)

    torch.save({
        "cfg": asdict(CFG),
        "stoi": stoi,
        "itos": itos,
        "state_dict": lstm.state_dict(),
        "arch": "LSTMLanguageModel",
    }, "models/lstm_lm.pt")

    results.append({
        "model": "lstm",
        "train_time_sec": train_time,
        "inference_time_sec_per_gen": infer_time,
        "valid_loss": val_loss,
        "valid_ppl": val_ppl,
        "test_loss": test_loss,
        "test_ppl": test_ppl,
        "sample": gen_text[:500],
    })

    print("\n=== Train Transformer (decoder-only) ===")
    tfm = TransformerLM(vocab_size, CFG.d_model, CFG.n_heads, CFG.n_layers, CFG.d_ff, CFG.dropout).to(CFG.device)
    opt = torch.optim.Adam(tfm.parameters(), lr=CFG.lr)

    start = time.perf_counter()
    for ep in range(1, CFG.epochs + 1):
        tfm.train()
        pbar = tqdm(train_loader, desc=f"train epoch {ep}/{CFG.epochs}")
        for x, y in pbar:
            x = x.to(CFG.device)
            y = y.to(CFG.device)
            opt.zero_grad()
            logits = tfm(x)
            loss = lm_loss_from_logits(logits, y, pad_id=None)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss.item()))
    train_time = time.perf_counter() - start

    val_loss, val_ppl = eval_neural_lm(tfm, valid_loader, CFG.device, pad_id=None)
    test_loss, test_ppl = eval_neural_lm(tfm, test_loader, CFG.device, pad_id=None)

    infer_time = measure_inference_time_generate(
        lambda: generate_neural(tfm, stoi, itos, prompt, gen_len, CFG.device),
    )
    gen_text = generate_neural(tfm, stoi, itos, prompt, gen_len, CFG.device)

    torch.save({
        "cfg": asdict(CFG),
        "stoi": stoi,
        "itos": itos,
        "state_dict": tfm.state_dict(),
        "arch": "TransformerLM",
    }, "models/transformer_lm.pt")

    results.append({
        "model": "transformer",
        "train_time_sec": train_time,
        "inference_time_sec_per_gen": infer_time,
        "valid_loss": val_loss,
        "valid_ppl": val_ppl,
        "test_loss": test_loss,
        "test_ppl": test_ppl,
        "sample": gen_text[:500],
    })

    df = pd.DataFrame(results)
    df.to_csv("outputs/part1_results.csv", index=False)
    print("\nSaved: outputs/part1_results.csv")
    print(df[["model","train_time_sec","inference_time_sec_per_gen","valid_loss","valid_ppl","test_loss","test_ppl"]])

    with open("outputs/part1_samples.txt", "w", encoding="utf-8") as f:
        for r in results:
            f.write("="*80 + "\n")
            f.write(f"MODEL: {r['model']}\n")
            f.write(r["sample"] + "\n\n")
    print("Saved: outputs/part1_samples.txt")


if __name__ == "__main__":
    main()
