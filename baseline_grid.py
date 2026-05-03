import json
import os
import time
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import psutil
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel

from utils import evaluate_triplets, load_domain_processed, set_seed

CONFIG = {
    "seed": 42,
    "model_name": "bert-base-uncased",
    "batch_size": 6,
    "lr": 2e-5,
    "epochs": 8,
    "max_grad_norm": 1.0,
    "max_tokens": 96,
    "pos_weight": 40.0,
    "early_stopping_patience": 3,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "processed_data_dir": "data/processed",
    "save_dir": "checkpoints/baseline_grid",
    "domains": ["restaurant", "laptop"],
    "labels": ["NONE", "AP_POS", "AP_NEG", "AP_NEU"],
    "exclude_diagonal_pairs": True,
    "verbose": True,
}


class GridDataset(Dataset):
    def __init__(self, rows: Sequence[Dict], max_tokens: int, label2id: Dict[str, int]):
        self.rows = rows
        self.max_tokens = max_tokens
        self.label2id = label2id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        input_ids = row["input_ids"][: self.max_tokens]
        attention_mask = row["attention_mask"][: self.max_tokens]
        tags = row["tags"][: self.max_tokens]

        n = len(input_ids)
        grid = torch.zeros((self.max_tokens, self.max_tokens), dtype=torch.long)

        aspects = self._decode_role_spans(tags, "ASPECT")
        opinions = self._decode_role_spans(tags, "OPINION")

        for a_start, a_end, pol in aspects:
            for o_start, o_end, opol in opinions:
                if pol != opol:
                    continue
                label = self.label2id.get(f"AP_{pol}", self.label2id["NONE"])
                for i in range(a_start, a_end + 1):
                    for j in range(o_start, o_end + 1):
                        if i < self.max_tokens and j < self.max_tokens:
                            grid[i, j] = label

        ids_pad = input_ids + [0] * (self.max_tokens - n)
        mask_pad = attention_mask + [0] * (self.max_tokens - n)

        return {
            "input_ids": torch.tensor(ids_pad, dtype=torch.long),
            "attention_mask": torch.tensor(mask_pad, dtype=torch.long),
            "grid_labels": grid,
            "tags": tags,
        }

    @staticmethod
    def _decode_role_spans(tags: Sequence[str], role: str) -> List[Tuple[int, int, str]]:
        spans = []
        i = 0
        while i < len(tags):
            tag = tags[i]
            if tag == "O":
                i += 1
                continue
            parts = tag.split("-")
            if len(parts) != 3:
                i += 1
                continue
            pref, r, pol = parts
            if r != role:
                i += 1
                continue
            if pref == "S":
                spans.append((i, i, pol))
                i += 1
            elif pref == "B":
                s = i
                j = i + 1
                while j < len(tags):
                    p = tags[j].split("-")
                    if len(p) != 3 or p[1] != role or p[2] != pol:
                        break
                    if p[0] == "E":
                        spans.append((s, j, pol))
                        j += 1
                        break
                    j += 1
                i = j
            else:
                i += 1
        return spans


class GridTagger(nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.pair_proj = nn.Linear(hidden * 2, hidden)
        self.classifier = nn.Linear(hidden, num_labels)
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.dropout(h)

        bsz, n, d = h.size()
        hi = h.unsqueeze(2).expand(bsz, n, n, d)
        hj = h.unsqueeze(1).expand(bsz, n, n, d)
        pair = torch.cat([hi, hj], dim=-1)

        z = torch.relu(self.pair_proj(pair))
        logits = self.classifier(z)
        return logits


def build_pair_mask(attention_mask: torch.Tensor, exclude_diagonal: bool) -> torch.Tensor:
    pair_mask = (attention_mask.unsqueeze(1) * attention_mask.unsqueeze(2)).bool()
    if exclude_diagonal:
        bsz, n = attention_mask.size(0), attention_mask.size(1)
        diag = torch.eye(n, device=attention_mask.device, dtype=torch.bool).unsqueeze(0).expand(bsz, n, n)
        pair_mask = pair_mask & (~diag)
    return pair_mask


def train_epoch(model, loader, optimizer, device, none_id: int, num_labels: int,
                exclude_diagonal_pairs: bool, pos_weight: float = 1.0):
    model.train()
    w = torch.ones(num_labels, device=device)
    for i in range(num_labels):
        if i != none_id:
            w[i] = pos_weight
    criterion = nn.CrossEntropyLoss(weight=w, reduction="none")
    total_loss = 0.0
    total_gold_pos = 0.0
    total_pred_pos = 0.0
    total_valid = 0.0

    for batch in tqdm(loader, desc="train_grid", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["grid_labels"].to(device)
        pair_mask = build_pair_mask(attention_mask, exclude_diagonal_pairs)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        flat_logits = logits.view(-1, logits.size(-1))
        flat_labels = labels.view(-1)
        flat_mask = pair_mask.view(-1)

        per_pair_loss = criterion(flat_logits, flat_labels)
        loss = (per_pair_loss * flat_mask.float()).sum() / flat_mask.float().sum().clamp(min=1.0)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CONFIG["max_grad_norm"])
        optimizer.step()

        total_loss += loss.item()
        with torch.no_grad():
            preds = logits.argmax(-1)
            valid_pairs = flat_mask.float().sum().item()
            gold_pos = ((labels != none_id) & pair_mask).float().sum().item()
            pred_pos = ((preds != none_id) & pair_mask).float().sum().item()
            total_valid += valid_pairs
            total_gold_pos += gold_pos
            total_pred_pos += pred_pos

    gold_pos_ratio = total_gold_pos / total_valid if total_valid else 0.0
    pred_pos_ratio = total_pred_pos / total_valid if total_valid else 0.0
    return total_loss / max(len(loader), 1), gold_pos_ratio, pred_pos_ratio


@torch.no_grad()
def infer_grid(model, loader, id2label: Dict[int, str], device: str):
    model.eval()
    pred_tag_sequences = []
    gold_tag_sequences = []
    total_pred_non_none = 0.0
    total_valid_pairs = 0.0

    infer_start = time.perf_counter()
    for batch in tqdm(loader, desc="infer_grid", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        pred_grid = logits.argmax(-1).cpu().tolist()

        for grid, mask, gold_tags in zip(pred_grid, batch["attention_mask"].tolist(), batch["tags"]):
            n = sum(mask)
            pred_tags = ["O"] * len(gold_tags)

            aspect_votes: defaultdict = defaultdict(Counter)
            opinion_votes: defaultdict = defaultdict(Counter)
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    label = id2label[grid[i][j]]
                    total_valid_pairs += 1.0
                    if label == "NONE":
                        continue
                    total_pred_non_none += 1.0
                    pol = label.split("_")[-1]
                    aspect_votes[i][pol] += 1
                    opinion_votes[j][pol] += 1
            for i, votes in aspect_votes.items():
                if i < len(pred_tags):
                    pred_tags[i] = f"S-ASPECT-{votes.most_common(1)[0][0]}"
            for j, votes in opinion_votes.items():
                if j < len(pred_tags):
                    pred_tags[j] = f"S-OPINION-{votes.most_common(1)[0][0]}"

            pred_tag_sequences.append(pred_tags)
            gold_tag_sequences.append(gold_tags)

    infer_time = time.perf_counter() - infer_start
    pred_non_none_ratio = total_pred_non_none / total_valid_pairs if total_valid_pairs else 0.0
    return gold_tag_sequences, pred_tag_sequences, infer_time, pred_non_none_ratio


def get_memory_usage_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)


def train_for_domain(domain: str, cfg: Dict) -> Dict:
    set_seed(cfg["seed"])
    if cfg.get("verbose", True):
        print(f"\n[Grid] ===== Domain: {domain} =====")
    data = load_domain_processed(cfg["processed_data_dir"], domain)

    label2id = {label: i for i, label in enumerate(cfg["labels"])}
    id2label = {i: label for label, i in label2id.items()}
    none_id = label2id["NONE"]

    train_ds = GridDataset(data["train"], cfg["max_tokens"], label2id)
    val_ds = GridDataset(data["val"], cfg["max_tokens"], label2id)
    test_ds = GridDataset(data["test"], cfg["max_tokens"], label2id)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"])
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"])

    model = GridTagger(cfg["model_name"], len(label2id)).to(cfg["device"])
    optimizer = AdamW(model.parameters(), lr=cfg["lr"])

    loss_curve = []
    val_history = []
    best_val_f1 = -1.0
    best_state = None
    patience_counter = 0
    for epoch in range(cfg["epochs"]):
        train_loss, train_gold_pos_ratio, train_pred_pos_ratio = train_epoch(
            model,
            train_loader,
            optimizer,
            cfg["device"],
            none_id=none_id,
            num_labels=len(label2id),
            exclude_diagonal_pairs=cfg.get("exclude_diagonal_pairs", True),
            pos_weight=cfg.get("pos_weight", 1.0),
        )
        loss_curve.append(train_loss)

        val_gold, val_pred, val_time, val_pred_non_none_ratio = infer_grid(model, val_loader, id2label, cfg["device"])
        val_metrics = evaluate_triplets(val_gold, val_pred)
        val_metrics["inference_time_sec"] = val_time
        val_metrics["val_pred_non_none_ratio"] = val_pred_non_none_ratio
        val_metrics["train_gold_positive_pair_ratio"] = train_gold_pos_ratio
        val_metrics["train_pred_positive_pair_ratio"] = train_pred_pos_ratio
        val_history.append(val_metrics)

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.get("early_stopping_patience", 3):
                if cfg.get("verbose", True):
                    print(f"[Grid][{domain}] Early stopping at epoch {epoch+1}")
                break

        if cfg.get("verbose", True):
            print(
                f"[Grid][{domain}] Epoch {epoch+1}/{cfg['epochs']} "
                f"loss={train_loss:.4f} VAL_F1={val_metrics['f1']:.4f} "
                f"(POS={val_metrics['pos_f1']:.4f}, NEG={val_metrics['neg_f1']:.4f}, NEU={val_metrics['neu_f1']:.4f}) "
                f"VAL_infer={val_time:.2f}s "
                f"TrainPos(gold/pred)={train_gold_pos_ratio:.4f}/{train_pred_pos_ratio:.4f} "
                f"ValPredPos={val_pred_non_none_ratio:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        if cfg.get("verbose", True):
            print(f"[Grid][{domain}] Loaded best checkpoint (val_f1={best_val_f1:.4f})")

    mem_before = get_memory_usage_mb()
    gold_tags, pred_tags, infer_time, test_pred_non_none_ratio = infer_grid(model, test_loader, id2label, cfg["device"])
    mem_after = get_memory_usage_mb()

    metrics = evaluate_triplets(gold_tags, pred_tags)
    metrics["memory_mb"] = max(mem_before, mem_after)
    metrics["inference_time_sec"] = infer_time
    metrics["test_pred_non_none_ratio"] = test_pred_non_none_ratio
    if cfg.get("verbose", True):
        print(
            f"[Grid][{domain}] TEST P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f} "
            f"| MEM={metrics['memory_mb']:.2f}MB INF={metrics['inference_time_sec']:.2f}s "
            f"PredPos={metrics['test_pred_non_none_ratio']:.4f}"
        )

    save_dir = os.path.join(cfg["save_dir"], domain)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "grid_model.pt"))

    with open(os.path.join(save_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(save_dir, "loss_curve.json"), "w", encoding="utf-8") as f:
        json.dump(loss_curve, f, indent=2)
    with open(os.path.join(save_dir, "val_history.json"), "w", encoding="utf-8") as f:
        json.dump(val_history, f, indent=2)

    return {
        "domain": domain,
        "metrics": metrics,
        "loss_curve": loss_curve,
        "val_history": val_history,
    }


def run_all_domains(cfg: Dict = None) -> Dict:
    cfg = cfg or CONFIG
    results = {}
    for domain in cfg["domains"]:
        results[domain] = train_for_domain(domain, cfg)
    return results


if __name__ == "__main__":
    results = run_all_domains(CONFIG)
    print(json.dumps(results, indent=2))
