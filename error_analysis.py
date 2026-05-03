"""
error_analysis.py — Categorise prediction failures of the unified model.

Outputs:
  results/error_analysis.json  — per-domain error stats + examples
  results/error_analysis.tex   — LaTeX table ready for paper

Categories analysed:
  1. Overall (all test sentences)
  2. Negation sentences (contain not/never/no/barely/hardly)
  3. Multi-triplet sentences (>1 gold triplet)
  4. Long-aspect sentences (aspect span > 3 tokens)
  5. Polarity confusion matrix (span matched, polarity wrong)
"""
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import torch
from torch.utils.data import DataLoader

import my_model as mm
from utils import SequenceTaggingDataset, load_domain_processed, load_tag_mapping, tags_to_triplets

CONFIG = {
    "results_dir":    "results",
    "processed_data_dir": "data/processed",
    "checkpoint_dir": "checkpoints/my_model",
    "domains":        ["restaurant", "laptop"],
    "device":         "cuda" if torch.cuda.is_available() else "cpu",
    "batch_size":     16,
}

NEGATORS = {"not", "never", "no", "barely", "hardly", "neither", "nor", "without", "n't"}


def load_trained_model(domain: str, cfg: Dict):
    data = load_domain_processed(cfg["processed_data_dir"], domain)
    tag2id, id2tag = load_tag_mapping(data["metadata"])
    model = mm.UnifiedBertCRF("bert-base-uncased", len(tag2id)).to(cfg["device"])
    ckpt = os.path.join(cfg["checkpoint_dir"], domain, "best_model.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}. Run train_my_model.py first.")
    model.load_state_dict(torch.load(ckpt, map_location=cfg["device"]))
    model.eval()
    return model, data, tag2id, id2tag


def run_inference(model, data: Dict, tag2id: Dict, id2tag: Dict, cfg: Dict):
    ds     = SequenceTaggingDataset(data["test"], tag2id)
    loader = DataLoader(ds, batch_size=cfg["batch_size"])
    pred_seqs, gold_seqs = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(cfg["device"])
            attention_mask = batch["attention_mask"].to(cfg["device"])
            pred_paths     = model.decode(input_ids, attention_mask)
            for path, mask, gold in zip(pred_paths, batch["attention_mask"].tolist(), batch["labels"].tolist()):
                n    = sum(mask)
                pred = [id2tag[i] for i in path] + ["O"] * (n - len(path))
                pred_seqs.append(pred[:n])
                gold_seqs.append([id2tag[i] for i, m in zip(gold, mask) if m == 1])
    return pred_seqs, gold_seqs


def _has_negation(tokens: List[str]) -> bool:
    return any(t.lower().strip(".,!?'\"") in NEGATORS for t in tokens)


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p  = tp / (tp + fp) if (tp + fp) else 0.0
    r  = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(100 * p, 2), round(100 * r, 2), round(100 * f1, 2)


def categorize_errors(rows: List[Dict], pred_seqs: List, gold_seqs: List) -> Dict:
    cats = {
        "overall":      {"tp": 0, "fp": 0, "fn": 0, "n_sents": 0},
        "negation":     {"tp": 0, "fp": 0, "fn": 0, "n_sents": 0},
        "multi_triplet":{"tp": 0, "fp": 0, "fn": 0, "n_sents": 0},
        "long_aspect":  {"tp": 0, "fp": 0, "fn": 0, "n_sents": 0},
    }
    polarity_confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    examples: Dict[str, List] = {"false_negatives": [], "false_positives": [], "polarity_errors": []}

    for row, pred_tags, gold_tags in zip(rows, pred_seqs, gold_seqs):
        tokens   = row.get("tokens", [])
        gold_set = tags_to_triplets(gold_tags)
        pred_set = tags_to_triplets(pred_tags)
        tp_set   = gold_set & pred_set
        fp_set   = pred_set - gold_set
        fn_set   = gold_set - pred_set

        tp, fp, fn = len(tp_set), len(fp_set), len(fn_set)

        cats["overall"]["tp"] += tp
        cats["overall"]["fp"] += fp
        cats["overall"]["fn"] += fn
        cats["overall"]["n_sents"] += 1

        if _has_negation(tokens):
            cats["negation"]["tp"] += tp
            cats["negation"]["fp"] += fp
            cats["negation"]["fn"] += fn
            cats["negation"]["n_sents"] += 1

        if len(gold_set) > 1:
            cats["multi_triplet"]["tp"] += tp
            cats["multi_triplet"]["fp"] += fp
            cats["multi_triplet"]["fn"] += fn
            cats["multi_triplet"]["n_sents"] += 1

        has_long = any((asp[1] - asp[0] + 1) > 3 for asp, _, _ in gold_set)
        if has_long:
            cats["long_aspect"]["tp"] += tp
            cats["long_aspect"]["fp"] += fp
            cats["long_aspect"]["fn"] += fn
            cats["long_aspect"]["n_sents"] += 1

        gold_spans = {(asp, op): pol for asp, op, pol in gold_set}
        pred_spans = {(asp, op): pol for asp, op, pol in pred_set}
        for span_key, gold_pol in gold_spans.items():
            if span_key in pred_spans:
                polarity_confusion[gold_pol][pred_spans[span_key]] += 1

        text = " ".join(t for t in tokens if not (t.startswith("[") and t.endswith("]")))
        if len(examples["false_negatives"]) < 5 and fn_set:
            examples["false_negatives"].append({
                "text": text, "missed": [str(t) for t in list(fn_set)[:3]],
            })
        if len(examples["false_positives"]) < 5 and fp_set:
            examples["false_positives"].append({
                "text": text, "spurious": [str(t) for t in list(fp_set)[:3]],
            })
        if len(examples["polarity_errors"]) < 5:
            for sk, gpol in gold_spans.items():
                if sk in pred_spans and pred_spans[sk] != gpol:
                    examples["polarity_errors"].append({
                        "text": text, "gold_polarity": gpol, "pred_polarity": pred_spans[sk],
                    })
                    break

    pconf = {k: dict(v) for k, v in polarity_confusion.items()}
    stats = {cat: dict(v) for cat, v in cats.items()}
    for cat in stats:
        p, r, f1 = _prf(stats[cat]["tp"], stats[cat]["fp"], stats[cat]["fn"])
        stats[cat].update({"precision": p, "recall": r, "f1": f1})
    stats["polarity_confusion"] = pconf
    stats["examples"]           = examples
    return stats


def build_error_latex(all_stats: Dict) -> str:
    L = [
        "% ===== Error Analysis Table =====",
        "\\begin{table}[t]", "\\centering",
        "\\caption{Error analysis: P/R/F1 (\\%) on test sentence subsets per domain.}",
        "\\label{tab:error}",
        "\\begin{tabular}{llcccr}",
        "\\hline",
        "\\textbf{Domain} & \\textbf{Subset} & \\textbf{P} & \\textbf{R} & \\textbf{F1}"
        " & \\textbf{\\#Sents} \\\\",
        "\\hline",
    ]
    label_map = {
        "overall":       "Overall",
        "negation":      "Negation sentences",
        "multi_triplet": "Multi-triplet sents",
        "long_aspect":   "Long aspect ($>$3 tok)",
    }
    for domain, stats in all_stats.items():
        first = True
        for cat, label in label_map.items():
            if cat not in stats:
                continue
            c    = stats[cat]
            dom  = domain.capitalize() if first else ""
            first = False
            L.append(f"{dom} & {label} & {c['precision']} & {c['recall']} & {c['f1']} & {c['n_sents']} \\\\")
        L.append("\\hline")

    L += ["\\end{tabular}", "\\end{table}", ""]

    L += [
        "% ===== Polarity Confusion Table =====",
        "\\begin{table}[t]", "\\centering",
        "\\caption{Polarity confusion matrix for correctly-localised spans (gold$\\to$predicted).}",
        "\\label{tab:polarity_confusion}",
        "\\begin{tabular}{llccc}",
        "\\hline",
        "\\textbf{Domain} & \\textbf{Gold} & \\textbf{$\\to$POS} & \\textbf{$\\to$NEG} & \\textbf{$\\to$NEU} \\\\",
        "\\hline",
    ]
    for domain, stats in all_stats.items():
        conf = stats.get("polarity_confusion", {})
        for gold_pol in ["POS", "NEG", "NEU"]:
            row = conf.get(gold_pol, {})
            L.append(f"{domain.capitalize()} & {gold_pol}"
                     f" & {row.get('POS', 0)} & {row.get('NEG', 0)} & {row.get('NEU', 0)} \\\\")
        L.append("\\hline")
    L += ["\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def run_error_analysis(cfg: Dict = None) -> Dict:
    cfg = cfg or CONFIG
    os.makedirs(cfg["results_dir"], exist_ok=True)
    all_stats: Dict = {}

    for domain in cfg["domains"]:
        print(f"\n[ErrorAnalysis] ===== Domain: {domain} =====")
        try:
            model, data, tag2id, id2tag = load_trained_model(domain, cfg)
        except FileNotFoundError as e:
            print(f"[ErrorAnalysis] SKIP — {e}")
            continue

        pred_seqs, gold_seqs = run_inference(model, data, tag2id, id2tag, cfg)
        stats = categorize_errors(data["test"], pred_seqs, gold_seqs)
        all_stats[domain] = stats

        ov = stats["overall"]
        ng = stats["negation"]
        mt = stats["multi_triplet"]
        la = stats["long_aspect"]
        print(f"  Overall          P={ov['precision']}  R={ov['recall']}  F1={ov['f1']}  ({ov['n_sents']} sents)")
        print(f"  Negation         P={ng['precision']}  R={ng['recall']}  F1={ng['f1']}  ({ng['n_sents']} sents)")
        print(f"  Multi-triplet    P={mt['precision']}  R={mt['recall']}  F1={mt['f1']}  ({mt['n_sents']} sents)")
        print(f"  Long aspect      P={la['precision']}  R={la['recall']}  F1={la['f1']}  ({la['n_sents']} sents)")
        print(f"  Polarity confusion: {stats['polarity_confusion']}")

    out_json = os.path.join(cfg["results_dir"], "error_analysis.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)

    if all_stats:
        latex = build_error_latex(all_stats)
        out_tex = os.path.join(cfg["results_dir"], "error_analysis.tex")
        with open(out_tex, "w", encoding="utf-8") as f:
            f.write(latex)
        print(f"\n[ErrorAnalysis] Saved {out_json}")
        print(f"[ErrorAnalysis] Saved {out_tex}")

    return all_stats


if __name__ == "__main__":
    run_error_analysis()
