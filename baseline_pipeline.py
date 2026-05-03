import json
import os
from typing import Dict, List, Sequence

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel

from utils import (
    SequenceTaggingDataset,
    evaluate_triplets,
    load_domain_processed,
    load_tag_mapping,
    set_seed,
)

CONFIG = {
    "seed": 42,
    "model_name": "bert-base-uncased",
    "batch_size": 16,
    "lr": 2e-5,
    "epochs": 5,
    "max_grad_norm": 1.0,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "processed_data_dir": "data/processed",
    "save_dir": "checkpoints/baseline_pipeline",
    "domains": ["restaurant", "laptop"],
    "verbose": True,
}


class BertTokenTagger(nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        x = self.dropout(outputs.last_hidden_state)
        logits = self.classifier(x)
        return logits


def make_role_labels(rows: Sequence[Dict], tag2id: Dict[str, int], role: str) -> List[Dict]:
    role_rows = []
    for row in rows:
        new_row = dict(row)
        role_tags = []
        for tag in row["tags"]:
            if tag == "O":
                role_tags.append("O")
                continue
            parts = tag.split("-")
            if len(parts) != 3:
                role_tags.append("O")
                continue
            pref, tag_role, _ = parts
            role_tags.append(f"{pref}-{tag_role}" if tag_role == role else "O")

        new_row["tags"] = role_tags
        role_rows.append(new_row)
    return role_rows


def build_role_mapping(rows: Sequence[Dict]) -> Dict[str, int]:
    vocab = sorted({tag for row in rows for tag in row["tags"]})
    if "O" not in vocab:
        vocab = ["O"] + vocab
    return {tag: i for i, tag in enumerate(vocab)}


def train_token_classifier(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss = 0.0

    for batch in tqdm(loader, desc="train", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CONFIG["max_grad_norm"])
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def predict_token_labels(model, loader, id2tag: Dict[int, str], device: str) -> List[List[str]]:
    model.eval()
    all_preds = []
    for batch in tqdm(loader, desc="predict", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        pred_ids = logits.argmax(-1).cpu().tolist()
        masks = attention_mask.cpu().tolist()

        for seq_ids, seq_mask in zip(pred_ids, masks):
            tags = []
            for pid, m in zip(seq_ids, seq_mask):
                if m == 0:
                    tags.append("O")
                else:
                    tags.append(id2tag[pid])
            all_preds.append(tags)
    return all_preds


def heuristic_polarity_from_text(text: str, opinion_tokens: List[str]) -> str:
    lex = {
        "POS": {"good", "great", "excellent", "amazing", "love", "best", "friendly", "nice", "clean"},
        "NEG": {"bad", "terrible", "awful", "hate", "worst", "slow", "dirty", "rude", "buggy"},
    }

    lower_text = text.lower()
    pos_hits = sum(1 for tok in opinion_tokens if tok.lower() in lex["POS"]) + sum(1 for w in lex["POS"] if w in lower_text)
    neg_hits = sum(1 for tok in opinion_tokens if tok.lower() in lex["NEG"]) + sum(1 for w in lex["NEG"] if w in lower_text)

    if pos_hits > neg_hits:
        return "POS"
    if neg_hits > pos_hits:
        return "NEG"
    return "NEU"


def merge_pipeline_predictions(
    rows: Sequence[Dict],
    asp_preds: Sequence[Sequence[str]],
    op_preds: Sequence[Sequence[str]],
) -> List[List[str]]:
    unified = []
    for row, asp_seq, op_seq in zip(rows, asp_preds, op_preds):
        pred_tags = ["O"] * len(row["tags"])

        for i, tag in enumerate(asp_seq):
            if tag == "O":
                continue
            pref, role = tag.split("-")
            pred_tags[i] = f"{pref}-{role}-NEU"

        opinion_tokens = [
            row["text"][s:e]
            for (s, e), t in zip(row["offset_mapping"], op_seq)
            if t != "O" and s < e
        ]
        sentence_pol = heuristic_polarity_from_text(row["text"], opinion_tokens)

        for i, tag in enumerate(op_seq):
            if tag == "O":
                continue
            pref, role = tag.split("-")
            pred_tags[i] = f"{pref}-{role}-{sentence_pol}"

        for i in range(len(pred_tags)):
            if "ASPECT" in pred_tags[i]:
                pref = pred_tags[i].split("-")[0]
                pred_tags[i] = f"{pref}-ASPECT-{sentence_pol}"

        unified.append(pred_tags)

    return unified


def train_for_domain(domain: str, cfg: Dict) -> Dict:
    set_seed(cfg["seed"])
    if cfg.get("verbose", True):
        print(f"\n[Pipeline] ===== Domain: {domain} =====")
    domain_data = load_domain_processed(cfg["processed_data_dir"], domain)
    train_rows = domain_data["train"]
    val_rows = domain_data["val"]
    test_rows = domain_data["test"]

    ate_rows_train = make_role_labels(train_rows, {}, "ASPECT")
    ate_rows_val = make_role_labels(val_rows, {}, "ASPECT")
    ate_rows_test = make_role_labels(test_rows, {}, "ASPECT")

    ote_rows_train = make_role_labels(train_rows, {}, "OPINION")
    ote_rows_val = make_role_labels(val_rows, {}, "OPINION")
    ote_rows_test = make_role_labels(test_rows, {}, "OPINION")

    ate_tag2id = build_role_mapping(ate_rows_train + ate_rows_val + ate_rows_test)
    ate_id2tag = {i: t for t, i in ate_tag2id.items()}

    ote_tag2id = build_role_mapping(ote_rows_train + ote_rows_val + ote_rows_test)
    ote_id2tag = {i: t for t, i in ote_tag2id.items()}

    ate_train_loader = DataLoader(SequenceTaggingDataset(ate_rows_train, ate_tag2id), batch_size=cfg["batch_size"], shuffle=True)
    ate_val_loader = DataLoader(SequenceTaggingDataset(ate_rows_val, ate_tag2id), batch_size=cfg["batch_size"])
    ate_test_loader = DataLoader(SequenceTaggingDataset(ate_rows_test, ate_tag2id), batch_size=cfg["batch_size"])

    ote_train_loader = DataLoader(SequenceTaggingDataset(ote_rows_train, ote_tag2id), batch_size=cfg["batch_size"], shuffle=True)
    ote_val_loader = DataLoader(SequenceTaggingDataset(ote_rows_val, ote_tag2id), batch_size=cfg["batch_size"])
    ote_test_loader = DataLoader(SequenceTaggingDataset(ote_rows_test, ote_tag2id), batch_size=cfg["batch_size"])

    ate_model = BertTokenTagger(cfg["model_name"], len(ate_tag2id)).to(cfg["device"])
    ote_model = BertTokenTagger(cfg["model_name"], len(ote_tag2id)).to(cfg["device"])

    ate_opt = AdamW(ate_model.parameters(), lr=cfg["lr"])
    ote_opt = AdamW(ote_model.parameters(), lr=cfg["lr"])

    loss_log = {"ate": [], "ote": []}
    val_history = []
    for epoch in range(cfg["epochs"]):
        ate_loss = train_token_classifier(ate_model, ate_train_loader, ate_opt, cfg["device"])
        ote_loss = train_token_classifier(ote_model, ote_train_loader, ote_opt, cfg["device"])
        loss_log["ate"].append(ate_loss)
        loss_log["ote"].append(ote_loss)

        asp_val_preds = predict_token_labels(ate_model, ate_val_loader, ate_id2tag, cfg["device"])
        op_val_preds = predict_token_labels(ote_model, ote_val_loader, ote_id2tag, cfg["device"])
        val_gold_tags = [row["tags"] for row in val_rows]
        val_pred_tags = merge_pipeline_predictions(val_rows, asp_val_preds, op_val_preds)
        val_metrics = evaluate_triplets(val_gold_tags, val_pred_tags)
        val_history.append(val_metrics)

        if cfg.get("verbose", True):
            print(
                f"[Pipeline][{domain}] Epoch {epoch+1}/{cfg['epochs']} "
                f"ATE_loss={ate_loss:.4f} OTE_loss={ote_loss:.4f} "
                f"VAL_F1={val_metrics['f1']:.4f} "
                f"(POS={val_metrics['pos_f1']:.4f}, NEG={val_metrics['neg_f1']:.4f}, NEU={val_metrics['neu_f1']:.4f})"
            )

    asp_test_preds = predict_token_labels(ate_model, ate_test_loader, ate_id2tag, cfg["device"])
    op_test_preds = predict_token_labels(ote_model, ote_test_loader, ote_id2tag, cfg["device"])

    gold_tags = [row["tags"] for row in test_rows]
    pred_tags = merge_pipeline_predictions(test_rows, asp_test_preds, op_test_preds)
    metrics = evaluate_triplets(gold_tags, pred_tags)
    if cfg.get("verbose", True):
        print(
            f"[Pipeline][{domain}] TEST P={metrics['precision']:.4f} "
            f"R={metrics['recall']:.4f} F1={metrics['f1']:.4f} "
            f"| POS_F1={metrics['pos_f1']:.4f} NEG_F1={metrics['neg_f1']:.4f} NEU_F1={metrics['neu_f1']:.4f}"
        )

    output_dir = os.path.join(cfg["save_dir"], domain)
    os.makedirs(output_dir, exist_ok=True)
    torch.save(ate_model.state_dict(), os.path.join(output_dir, "ate_model.pt"))
    torch.save(ote_model.state_dict(), os.path.join(output_dir, "ote_model.pt"))

    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(output_dir, "loss_log.json"), "w", encoding="utf-8") as f:
        json.dump(loss_log, f, indent=2)
    with open(os.path.join(output_dir, "val_history.json"), "w", encoding="utf-8") as f:
        json.dump(val_history, f, indent=2)

    return {
        "domain": domain,
        "metrics": metrics,
        "loss_log": loss_log,
        "val_history": val_history,
    }


def run_all_domains(cfg: Dict = None) -> Dict:
    cfg = cfg or CONFIG
    results = {}
    for domain in cfg["domains"]:
        results[domain] = train_for_domain(domain, cfg)
    return results


if __name__ == "__main__":
    all_results = run_all_domains(CONFIG)
    print(json.dumps(all_results, indent=2))
