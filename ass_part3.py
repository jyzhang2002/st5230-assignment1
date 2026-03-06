import os
import re
import time
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets import load_dataset
from ass_part2 import TransformerLM

@dataclass
class Part3Config:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # model picked
    lm_ckpt_path: str = r"models\part2_transformer_random_trainable.pt"

    # downstream dataset
    downstream_name: str = "imdb"
    max_len: int = 128

    batch_size: int = 32
    epochs: int = 5
    lr: float = 2e-5  # fine-tune LR for LM
    head_lr: float = 1e-3 

    # fine-tune LM or freeze it, now fine-tune
    finetune_lm: bool = True 

    # which representations to compare
    rep_settings: Tuple[Dict, ...] = (
        {"layer": 0, "pool": "mean"},
        {"layer": "mid", "pool": "mean"},
        {"layer": -1, "pool": "mean"},
        {"layer": -1, "pool": "last"},
        {"layer": -1, "pool": "first"},
    )

    outputs_dir: str = "outputs"
    models_dir: str = "models"


CFG = Part3Config()

# Tokenization
def tokenize_line(line: str) -> List[str]:
    line = line.strip().lower()
    if not line:
        return []
    return re.findall(r"\w+|[^\w\s]", line)


def encode(tokens: List[str], stoi: Dict[str, int]) -> List[int]:
    unk = stoi["<unk>"]
    return [stoi.get(t, unk) for t in tokens]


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

class RepExtractor:
    def __init__(self, lm: TransformerLM):
        self.lm = lm
        self.hidden_states: List[torch.Tensor] = []
        self.hooks = []
        # hook
        for layer in self.lm.encoder.layers:
            self.hooks.append(layer.register_forward_hook(self._hook_fn))

    def _hook_fn(self, module, inp, out):
        self.hidden_states.append(out)

    def clear(self):
        self.hidden_states.clear()

    def close(self):
        for h in self.hooks:
            h.remove()

    def get_rep(self, layer: int, pool: str, pad_id: int, x_ids: torch.Tensor) -> torch.Tensor:
        hs = self.hidden_states[layer]

        if pool == "mean":
            mask = (x_ids != pad_id).float().unsqueeze(-1)
            summed = (hs * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1.0)
            return summed / denom

        if pool == "first":
            return hs[:, 0, :]

        if pool == "last":
            lengths = (x_ids != pad_id).sum(dim=1).clamp(min=1)
            idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, hs.size(-1))
            return hs.gather(dim=1, index=idx).squeeze(1)

        raise ValueError(f"Unknown pool: {pool}")

# Downstream classifier
class LinearHead(nn.Module):
    def __init__(self, d_model: int, num_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, rep):
        return self.fc(rep)

# Data
def make_collate(stoi: Dict[str, int], max_len: int, device: str):
    pad_id = stoi["<pad>"]

    def collate(batch):
        xs, ys = [], []
        for ex in batch:
            toks = tokenize_line(ex["text"])
            ids = encode(["<s>"] + toks, stoi)[:max_len]
            xs.append(torch.tensor(ids, dtype=torch.long))
            ys.append(int(ex["label"]))
        xs = nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=pad_id)
        ys = torch.tensor(ys, dtype=torch.long)
        return xs.to(device), ys.to(device)

    return collate


@torch.no_grad()
def eval_classifier(lm: TransformerLM, extractor: RepExtractor, head: LinearHead,
                    loader: DataLoader, layer_idx: int, pool: str, pad_id: int, device: str) -> Tuple[float, float]:
    lm.eval()
    head.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    for x, y in loader:
        extractor.clear()
        _ = lm(x)
        rep = extractor.get_rep(layer=layer_idx, pool=pool, pad_id=pad_id, x_ids=x)
        logits = head(rep)
        loss = F.cross_entropy(logits, y)

        total_loss += loss.item() * y.size(0)
        total += y.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()

    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    os.makedirs(CFG.outputs_dir, exist_ok=True)
    os.makedirs(CFG.models_dir, exist_ok=True)

    device = CFG.device
    print(f"[Info] device={device}")

    # load LM checkpoint
    ckpt = torch.load(CFG.lm_ckpt_path, map_location=device)
    stoi = ckpt["stoi"]
    itos = ckpt["itos"]
    lm_cfg = ckpt["cfg"]
    vocab_size = len(stoi)
    pad_id = stoi["<pad>"]

    d_model = int(lm_cfg["d_model"])
    n_heads = int(lm_cfg["n_heads"])
    n_layers = int(lm_cfg["n_layers"])
    d_ff = int(lm_cfg["d_ff"])
    dropout = float(lm_cfg["dropout"])

    sd = ckpt["state_dict"]
    emb_w_key = "emb.embedding.weight"
    if emb_w_key not in sd:
        raise RuntimeError(f"Checkpoint doesn't have '{emb_w_key}'. Keys look different; check the checkpoint you passed.")

    V, in_dim = sd[emb_w_key].shape
    if V != vocab_size:
        raise RuntimeError("Vocab size mismatch between checkpoint and loaded stoi.")

    dummy_weight = torch.zeros(vocab_size, in_dim, dtype=torch.float32)
    emb = EmbeddingWithProjection(weight=dummy_weight, trainable=True, out_dim=d_model)

    lm = TransformerLM(
        emb=emb,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        dropout=dropout,
        vocab_size=vocab_size,
    ).to(device)

    lm.load_state_dict(sd)
    print(f"[Info] loaded LM from: {CFG.lm_ckpt_path}")

    extractor = RepExtractor(lm)

    ds = load_dataset(CFG.downstream_name)
    collate = make_collate(stoi, CFG.max_len, device)
    train_loader = DataLoader(ds["train"], batch_size=CFG.batch_size, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(ds["test"], batch_size=CFG.batch_size, shuffle=False, collate_fn=collate)

    results = []
    for setting in CFG.rep_settings:
        layer = setting["layer"]
        pool = setting["pool"]

        if layer == "mid":
            layer_idx = n_layers // 2
        elif isinstance(layer, int) and layer < 0:
            layer_idx = n_layers + layer
        else:
            layer_idx = int(layer)

        tag = f"rep_layer{setting['layer']}_{pool}"
        print("\n" + "=" * 80)
        print(f"[Run] {tag} (resolved layer_idx={layer_idx}/{n_layers-1})")

        head = LinearHead(d_model=d_model, num_classes=2).to(device)

        for p in lm.parameters():
            p.requires_grad = CFG.finetune_lm

        params = []
        if CFG.finetune_lm:
            params.append({"params": [p for p in lm.parameters() if p.requires_grad], "lr": CFG.lr})
        params.append({"params": head.parameters(), "lr": CFG.head_lr})
        opt = torch.optim.Adam(params)

        t0 = time.perf_counter()
        for ep in range(1, CFG.epochs + 1):
            lm.train() if CFG.finetune_lm else lm.eval()
            head.train()

            pbar = tqdm(train_loader, desc=f"{tag} epoch {ep}/{CFG.epochs}")
            for x, y in pbar:
                extractor.clear()
                _ = lm(x)

                rep = extractor.get_rep(layer=layer_idx, pool=pool, pad_id=pad_id, x_ids=x)
                logits = head(rep)
                loss = F.cross_entropy(logits, y)

                opt.zero_grad()
                loss.backward()
                opt.step()
                pbar.set_postfix(loss=float(loss.item()))

            test_loss, test_acc = eval_classifier(lm, extractor, head, test_loader, layer_idx, pool, pad_id, device)
            print(f"[Eval] epoch={ep} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")

        train_time = time.perf_counter() - t0
        test_loss, test_acc = eval_classifier(lm, extractor, head, test_loader, layer_idx, pool, pad_id, device)

        save_path = os.path.join(CFG.models_dir, f"part3_{tag}.pt")
        torch.save({
            "tag": tag,
            "rep_setting": setting,
            "resolved_layer_idx": layer_idx,
            "pool": pool,
            "finetune_lm": CFG.finetune_lm,
            "lm_ckpt_path": CFG.lm_ckpt_path,
            "head_state_dict": head.state_dict(),
            "lm_state_dict": lm.state_dict() if CFG.finetune_lm else None,
            "stoi": stoi,
            "itos": itos,
            "lm_cfg": lm_cfg,
        }, save_path)

        results.append({
            "tag": tag,
            "layer": setting["layer"],
            "resolved_layer_idx": layer_idx,
            "pool": pool,
            "finetune_lm": CFG.finetune_lm,
            "train_time_sec": train_time,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "saved_model": save_path,
        })

        print(f"[Result] {tag}: acc={test_acc:.4f} (saved {save_path})")

    extractor.close()

    df = pd.DataFrame(results)
    out_csv = os.path.join(CFG.outputs_dir, "part3_results.csv")
    df.to_csv(out_csv, index=False)
    print("\nSaved:", out_csv)
    print(df[["tag", "test_acc", "test_loss", "train_time_sec"]])


if __name__ == "__main__":
    main()
