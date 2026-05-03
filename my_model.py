import json
import os
from typing import Dict, List, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
try:
    from torchcrf import CRF
    CRF_BACKEND = "torchcrf"
except ImportError:
    from TorchCRF import CRF
    CRF_BACKEND = "TorchCRF"
from tqdm import tqdm
from transformers import AutoModel

from utils import (
    SequenceTaggingDataset,
    compute_class_weights,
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
    "epochs": 10,
    "max_grad_norm": 1.0,
    "boundary_loss_weight": 0.4,
    "use_weighted_loss": True,
    "use_boundary_loss": True,
    "early_stopping_patience": 3,
    "freeze_bottom_layers": 6,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "data_dir": "data/augmented",
    "save_dir": "checkpoints/my_model",
    "domains": ["restaurant", "laptop"],
    "verbose": True,
}


class UnifiedBertCRF(nn.Module):
    def __init__(self, model_name: str, num_tags: int, freeze_bottom_layers: int = 6):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        hidden = self.encoder.config.hidden_size

        self.tag_projection = nn.Linear(hidden, num_tags)
        self.start_proj = nn.Linear(hidden, 1)
        self.end_proj = nn.Linear(hidden, 1)
        if CRF_BACKEND == "torchcrf":
            self.crf = CRF(num_tags, batch_first=True)
        else:
            self.crf = CRF(num_tags, pad_idx=None, use_gpu=torch.cuda.is_available())

        self._freeze_bert_layers(freeze_bottom_layers)

    def _freeze_bert_layers(self, freeze_bottom_layers: int) -> None:
        if not hasattr(self.encoder, "encoder"):
            return
        layers = getattr(self.encoder.encoder, "layer", [])
        for i, layer in enumerate(layers):
            if i < freeze_bottom_layers:
                for p in layer.parameters():
                    p.requires_grad = False

    def emissions(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.dropout(h)

        tag_logits = self.tag_projection(h)
        start_logits = self.start_proj(h).squeeze(-1)
        end_logits = self.end_proj(h).squeeze(-1)
        return tag_logits, start_logits, end_logits

    def loss(
        self,
        input_ids,
        attention_mask,
        labels,
        start_boundary,
        end_boundary,
        class_weights: torch.Tensor,
        boundary_loss_weight: float,
    ):
        emissions, start_logits, end_logits = self.emissions(input_ids, attention_mask)
        mask = attention_mask.bool()

        if CRF_BACKEND == "torchcrf":
            log_likelihood = self.crf(emissions, labels, mask=mask, reduction="none")
        else:
            log_likelihood = self.crf(emissions, labels, mask)

        token_weights = class_weights[labels] * attention_mask
        seq_weight = token_weights.sum(-1) / attention_mask.sum(-1).clamp(min=1)
        weighted_nll = -(log_likelihood * seq_weight).mean()

        bce = nn.BCEWithLogitsLoss(reduction="none")
        start_loss = bce(start_logits, start_boundary)
        end_loss = bce(end_logits, end_boundary)

        boundary_loss = ((start_loss + end_loss) * attention_mask).sum() / attention_mask.sum().clamp(min=1)
        total_loss = weighted_nll + boundary_loss_weight * boundary_loss

        return total_loss, weighted_nll.detach(), boundary_loss.detach()

    @torch.no_grad()
    def decode(self, input_ids, attention_mask):
        emissions, _, _ = self.emissions(input_ids, attention_mask)
        mask = attention_mask.bool()
        if CRF_BACKEND == "torchcrf":
            return self.crf.decode(emissions, mask=mask)
        return self.crf.viterbi_decode(emissions, mask)


class BertOnlyTagger(nn.Module):
    def __init__(self, model_name: str, num_tags: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_tags)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.dropout(h)
        return self.classifier(h)


@torch.no_grad()
def evaluate_model(model, loader, id2tag, device, is_crf=True):
    model.eval()
    pred_tags = []
    gold_tags = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        if is_crf:
            pred_paths = model.decode(input_ids, attention_mask)
            for path, mask, gold in zip(pred_paths, batch["attention_mask"].tolist(), batch["labels"].tolist()):
                n = sum(mask)
                seq = [id2tag[idx] for idx in path] + ["O"] * (len(mask) - len(path))
                seq = seq[: len(mask)]
                pred_tags.append(seq)

                g = [id2tag[i] for i, m in zip(gold, mask) if m == 1]
                g += ["O"] * (len(mask) - len(g))
                gold_tags.append(g)
        else:
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            pred_ids = logits.argmax(-1).cpu().tolist()
            for p, mask, gold in zip(pred_ids, batch["attention_mask"].tolist(), batch["labels"].tolist()):
                pred = [id2tag[i] if m == 1 else "O" for i, m in zip(p, mask)]
                g = [id2tag[i] if m == 1 else "O" for i, m in zip(gold, mask)]
                pred_tags.append(pred)
                gold_tags.append(g)

    return evaluate_triplets(gold_tags, pred_tags)


def train_unified_for_domain(domain: str, cfg: Dict) -> Dict:
    set_seed(cfg["seed"])
    if cfg.get("verbose", True):
        print(f"\n[MyModel] ===== Domain: {domain} =====")
    data = load_domain_processed(cfg["data_dir"], domain)

    tag2id, id2tag = load_tag_mapping(data["metadata"])

    train_ds = SequenceTaggingDataset(data["train"], tag2id)
    val_ds = SequenceTaggingDataset(data["val"], tag2id)
    test_ds = SequenceTaggingDataset(data["test"], tag2id)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"])
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"])

    class_weights_map = compute_class_weights(data["train"], data["metadata"]["tag_vocab"])
    class_weights = torch.tensor(
        [class_weights_map[tag] for tag in data["metadata"]["tag_vocab"]],
        dtype=torch.float,
        device=cfg["device"],
    )
    if not cfg.get("use_weighted_loss", True):
        class_weights = torch.ones_like(class_weights)
    if cfg.get("verbose", True):
        print(f"[MyModel][{domain}] use_weighted_loss={cfg.get('use_weighted_loss', True)} use_boundary_loss={cfg.get('use_boundary_loss', True)}")
        print(f"[MyModel][{domain}] class weights (sample): {dict(list(class_weights_map.items())[:8])}")

    model = UnifiedBertCRF(
        cfg["model_name"],
        num_tags=len(tag2id),
        freeze_bottom_layers=cfg["freeze_bottom_layers"],
    ).to(cfg["device"])

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg["lr"])

    best_val_f1 = -1.0
    best_state = None
    patience_counter = 0
    history = []

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0.0
        total_main_loss = 0.0
        total_boundary_loss = 0.0
        for batch in tqdm(train_loader, desc=f"train_{domain}_e{epoch+1}", leave=False):
            input_ids = batch["input_ids"].to(cfg["device"])
            attention_mask = batch["attention_mask"].to(cfg["device"])
            labels = batch["labels"].to(cfg["device"])
            start_boundary = batch["start_boundary"].to(cfg["device"])
            end_boundary = batch["end_boundary"].to(cfg["device"])

            loss, main_loss, b_loss = model.loss(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                start_boundary=start_boundary,
                end_boundary=end_boundary,
                class_weights=class_weights,
                boundary_loss_weight=cfg["boundary_loss_weight"] if cfg.get("use_boundary_loss", True) else 0.0,
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            optimizer.step()

            total_loss += loss.item()
            total_main_loss += main_loss.item()
            total_boundary_loss += b_loss.item()

        val_metrics = evaluate_model(model, val_loader, id2tag, cfg["device"], is_crf=True)
        epoch_info = {
            "epoch": epoch + 1,
            "train_loss": total_loss / max(len(train_loader), 1),
            "val_f1": val_metrics["f1"],
            "val_pos_f1": val_metrics["pos_f1"],
            "val_neg_f1": val_metrics["neg_f1"],
            "val_neu_f1": val_metrics["neu_f1"],
        }
        history.append(epoch_info)

        if cfg.get("verbose", True):
            print(
                f"[MyModel][{domain}] Epoch {epoch+1}/{cfg['epochs']} "
                f"train_total={total_loss / max(len(train_loader), 1):.4f} "
                f"main={total_main_loss / max(len(train_loader), 1):.4f} "
                f"boundary={total_boundary_loss / max(len(train_loader), 1):.4f} "
                f"VAL_F1={val_metrics['f1']:.4f} "
                f"(POS={val_metrics['pos_f1']:.4f}, NEG={val_metrics['neg_f1']:.4f}, NEU={val_metrics['neu_f1']:.4f})"
            )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.get("early_stopping_patience", 3):
                if cfg.get("verbose", True):
                    print(f"[MyModel][{domain}] Early stopping triggered at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate_model(model, test_loader, id2tag, cfg["device"], is_crf=True)
    if cfg.get("verbose", True):
        print(
            f"[MyModel][{domain}] TEST P={test_metrics['precision']:.4f} R={test_metrics['recall']:.4f} F1={test_metrics['f1']:.4f} "
            f"| POS_F1={test_metrics['pos_f1']:.4f} NEG_F1={test_metrics['neg_f1']:.4f} NEU_F1={test_metrics['neu_f1']:.4f}"
        )

    save_dir = os.path.join(cfg["save_dir"], domain)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pt"))

    with open(os.path.join(save_dir, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    with open(os.path.join(save_dir, "class_weights.json"), "w", encoding="utf-8") as f:
        json.dump(class_weights_map, f, indent=2)

    with open(os.path.join(save_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    return {
        "domain": domain,
        "test_metrics": test_metrics,
        "history": history,
        "class_weights": class_weights_map,
    }


def train_bert_only_for_domain(domain: str, cfg: Dict) -> Dict:
    """Train plain BERT + linear head (no CRF) — used for BERT-only ablation."""
    set_seed(cfg["seed"])
    if cfg.get("verbose", True):
        print(f"\n[BertOnly] ===== Domain: {domain} =====")
    data = load_domain_processed(cfg["data_dir"], domain)
    tag2id, id2tag = load_tag_mapping(data["metadata"])

    train_ds = SequenceTaggingDataset(data["train"], tag2id)
    val_ds   = SequenceTaggingDataset(data["val"],   tag2id)
    test_ds  = SequenceTaggingDataset(data["test"],  tag2id)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"])
    test_loader  = DataLoader(test_ds,  batch_size=cfg["batch_size"])

    model = BertOnlyTagger(cfg["model_name"], len(tag2id)).to(cfg["device"])
    optimizer = AdamW(model.parameters(), lr=cfg["lr"])
    ce_loss = nn.CrossEntropyLoss()

    best_val_f1, best_state, patience_counter = -1.0, None, 0

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"bert_only_{domain}_e{epoch+1}", leave=False):
            input_ids     = batch["input_ids"].to(cfg["device"])
            attention_mask = batch["attention_mask"].to(cfg["device"])
            labels        = batch["labels"].to(cfg["device"])

            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            active = attention_mask.view(-1).bool()
            loss   = ce_loss(logits.view(-1, logits.size(-1))[active], labels.view(-1)[active])

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            optimizer.step()
            total_loss += loss.item()

        val_metrics = evaluate_model(model, val_loader, id2tag, cfg["device"], is_crf=False)
        if cfg.get("verbose", True):
            print(f"[BertOnly][{domain}] Epoch {epoch+1}/{cfg['epochs']} "
                  f"loss={total_loss/max(len(train_loader),1):.4f} "
                  f"VAL_F1={val_metrics['f1']:.4f}")

        if val_metrics["f1"] > best_val_f1:
            best_val_f1, patience_counter = val_metrics["f1"], 0
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= cfg.get("early_stopping_patience", 3):
                if cfg.get("verbose", True):
                    print(f"[BertOnly][{domain}] Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate_model(model, test_loader, id2tag, cfg["device"], is_crf=False)
    if cfg.get("verbose", True):
        print(f"[BertOnly][{domain}] TEST P={test_metrics['precision']:.4f} "
              f"R={test_metrics['recall']:.4f} F1={test_metrics['f1']:.4f}")
    return test_metrics


def train_all_domains(cfg: Dict = None) -> Dict:
    cfg = cfg or CONFIG
    results = {}
    for domain in cfg["domains"]:
        results[domain] = train_unified_for_domain(domain, cfg)
    return results


if __name__ == "__main__":
    outputs = train_all_domains(CONFIG)
    print(json.dumps(outputs, indent=2))
