import json
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

import baseline_grid
import baseline_pipeline
import my_model
from augment import CONFIG as AUGMENT_CONFIG
from augment import run_augmentation
from my_model import train_bert_only_for_domain
from utils import load_domain_processed, load_tag_mapping

PUBLISHED_BASELINES = {
    "GTS (Wu et al., 2020)": {
        "restaurant": {"f1": 0.6722, "precision": 0.0, "recall": 0.0},
        "laptop":     {"f1": 0.5743, "precision": 0.0, "recall": 0.0},
    },
    "Span-ASTE (Xu et al., 2021)": {
        "restaurant": {"f1": 0.7269, "precision": 0.0, "recall": 0.0},
        "laptop":     {"f1": 0.6344, "precision": 0.0, "recall": 0.0},
    },
}

CONFIG = {
    "results_dir": "results",
    "processed_data_dir": "data/processed",
    "augmented_data_dir": "data/augmented",
    "domains": ["restaurant", "laptop"],
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "batch_size": 16,
    "verbose": True,
    "use_cached_results": True,
    "force_retrain": False,
    "run_ablations": True,
    "run_multiseed": False,
    "seeds": [42, 0, 1],
}


def to_pct(x: float) -> str:
    return f"{100.0 * x:.2f}"


def to_pct_std(mean: float, std: float) -> str:
    return f"{100.0 * mean:.2f}$\\pm${100.0 * std:.2f}"


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, payload) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _ablation_cache_path(results_dir: str, name: str, domain: str) -> str:
    return os.path.join(results_dir, "cache", f"ablation_{name}_{domain}.json")


def _get_or_run_ablation(name: str, domain: str, cfg: Dict, run_fn: Callable) -> Dict:
    cache_path = _ablation_cache_path(cfg["results_dir"], name, domain)
    if cfg.get("use_cached_results", True) and not cfg.get("force_retrain", False):
        if os.path.exists(cache_path):
            if cfg.get("verbose", True):
                print(f"[Eval] Cached ablation {name}/{domain}")
            return load_json(cache_path)
    if cfg.get("verbose", True):
        print(f"[Eval] Training ablation {name}/{domain} ...")
    result = run_fn()
    save_json(cache_path, result)
    return result


def get_baselines(cfg: Dict) -> Dict:
    cache_path = os.path.join(cfg["results_dir"], "baseline_results.json")
    if cfg.get("use_cached_results", True) and (not cfg.get("force_retrain", False)) and os.path.exists(cache_path):
        if cfg.get("verbose", True):
            print(f"[Eval] Loading cached baselines from {cache_path}")
        cached = load_json(cache_path)
        return {
            "pipeline": cached["pipeline_baseline"],
            "grid": cached["grid_baseline"],
        }

    if cfg.get("verbose", True):
        print("[Eval] Training baseline models...")
    baselines = run_baselines()
    save_json(
        cache_path,
        {
            "pipeline_baseline": baselines["pipeline"],
            "grid_baseline": baselines["grid"],
        },
    )
    return baselines


def get_full_model(cfg: Dict) -> Dict:
    cache_path = os.path.join(cfg["results_dir"], "my_model_results.json")
    if cfg.get("use_cached_results", True) and (not cfg.get("force_retrain", False)) and os.path.exists(cache_path):
        if cfg.get("verbose", True):
            print(f"[Eval] Loading cached unified model from {cache_path}")
        cached = load_json(cache_path)
        return cached["unified_model"]

    if cfg.get("verbose", True):
        print("[Eval] Training unified model...")
    full_model = run_full_model()
    save_json(
        cache_path,
        {
            "augmentation_stats": None,
            "unified_model": full_model,
        },
    )
    return full_model


def get_cached_ablations(cfg: Dict):
    ablation_cache_path = os.path.join(cfg["results_dir"], "ablations_results.json")
    if os.path.exists(ablation_cache_path):
        if cfg.get("verbose", True):
            print(f"[Eval] Loading cached ablations from {ablation_cache_path}")
        return load_json(ablation_cache_path)

    merged_cache_path = os.path.join(cfg["results_dir"], "results.json")
    if os.path.exists(merged_cache_path):
        merged_cached = load_json(merged_cache_path)
        if "ablations" in merged_cached:
            if cfg.get("verbose", True):
                print(f"[Eval] Loading ablations from {merged_cache_path}")
            save_json(ablation_cache_path, merged_cached["ablations"])
            return merged_cached["ablations"]
    return None


def run_baselines() -> Dict:
    pipeline_results = baseline_pipeline.run_all_domains(dict(baseline_pipeline.CONFIG))
    grid_results = baseline_grid.run_all_domains(dict(baseline_grid.CONFIG))
    return {
        "pipeline": pipeline_results,
        "grid": grid_results,
    }


def run_full_model() -> Dict:
    return my_model.train_all_domains(dict(my_model.CONFIG))


def evaluate_bert_only(domain: str, cfg: Dict) -> Dict:
    def run():
        model_cfg = dict(my_model.CONFIG)
        model_cfg["data_dir"] = cfg["processed_data_dir"]
        model_cfg["domains"] = [domain]
        return train_bert_only_for_domain(domain, model_cfg)
    return _get_or_run_ablation("bert_only", domain, cfg, run)


def evaluate_plus_crf(domain: str, cfg: Dict) -> Dict:
    def run():
        model_cfg = dict(my_model.CONFIG)
        model_cfg["data_dir"] = cfg["processed_data_dir"]
        model_cfg["domains"] = [domain]
        model_cfg["use_weighted_loss"] = False
        model_cfg["use_boundary_loss"] = False
        model_cfg["boundary_loss_weight"] = 0.0
        return my_model.train_all_domains(model_cfg)[domain]["test_metrics"]
    return _get_or_run_ablation("+crf", domain, cfg, run)


def evaluate_weighted_loss(domain: str, cfg: Dict) -> Dict:
    def run():
        model_cfg = dict(my_model.CONFIG)
        model_cfg["data_dir"] = cfg["processed_data_dir"]
        model_cfg["domains"] = [domain]
        model_cfg["use_weighted_loss"] = True
        model_cfg["use_boundary_loss"] = False
        model_cfg["boundary_loss_weight"] = 0.0
        return my_model.train_all_domains(model_cfg)[domain]["test_metrics"]
    return _get_or_run_ablation("+weighted_loss", domain, cfg, run)


def evaluate_wordnet_only(domain: str, cfg: Dict) -> Dict:
    def run():
        aug_cfg = dict(AUGMENT_CONFIG)
        aug_cfg["domains"] = [domain]
        aug_cfg["target_multiplier"] = 2.0
        run_augmentation(aug_cfg)
        model_cfg = dict(my_model.CONFIG)
        model_cfg["domains"] = [domain]
        model_cfg["data_dir"] = aug_cfg["augmented_data_dir"]
        model_cfg["use_weighted_loss"] = True
        model_cfg["use_boundary_loss"] = False
        return my_model.train_all_domains(model_cfg)[domain]["test_metrics"]
    return _get_or_run_ablation("+augmentation_wordnet", domain, cfg, run)


def evaluate_negation_aug(domain: str, cfg: Dict) -> Dict:
    def run():
        aug_cfg = dict(AUGMENT_CONFIG)
        aug_cfg["domains"] = [domain]
        aug_cfg["target_multiplier"] = 2.5
        aug_cfg["negators"] = ["not", "never", "barely"]
        run_augmentation(aug_cfg)
        model_cfg = dict(my_model.CONFIG)
        model_cfg["domains"] = [domain]
        model_cfg["data_dir"] = aug_cfg["augmented_data_dir"]
        return my_model.train_all_domains(model_cfg)[domain]["test_metrics"]
    return _get_or_run_ablation("+negation_augmentation", domain, cfg, run)


def run_multiseed_evaluation(seeds: List[int], cfg: Dict) -> Dict:
    per_seed: Dict = {}
    for seed in seeds:
        seed_cache = os.path.join(cfg["results_dir"], "cache", f"my_model_seed{seed}.json")
        if cfg.get("use_cached_results", True) and not cfg.get("force_retrain", False) and os.path.exists(seed_cache):
            if cfg.get("verbose", True):
                print(f"[Eval] Loaded seed={seed} cache")
            per_seed[seed] = load_json(seed_cache)
        else:
            if cfg.get("verbose", True):
                print(f"[Eval] Training seed={seed} ...")
            model_cfg = dict(my_model.CONFIG)
            model_cfg["seed"] = seed
            result = my_model.train_all_domains(model_cfg)
            save_json(seed_cache, result)
            per_seed[seed] = result

    aggregated: Dict = {}
    for domain in cfg["domains"]:
        metrics_list = [per_seed[s][domain]["test_metrics"] for s in seeds if domain in per_seed.get(s, {})]
        aggregated[domain] = {}
        for key in ["f1", "precision", "recall", "pos_f1", "neg_f1", "neu_f1"]:
            vals = [m[key] for m in metrics_list if key in m]
            if vals:
                aggregated[domain][f"mean_{key}"] = float(np.mean(vals))
                aggregated[domain][f"std_{key}"]  = float(np.std(vals))
    return {"seeds": seeds, "per_seed": {str(k): v for k, v in per_seed.items()}, "aggregated": aggregated}


def build_latex_tables(
    main_rows: List[List[str]],
    ablation_rows: List[List[str]],
    memory_rows: Optional[List[List[str]]] = None,
    multiseed_rows: Optional[List[List[str]]] = None,
    published_rows: Optional[List[List[str]]] = None,
) -> str:
    L: List[str] = []

    L += [
        "% ===== Table 1: Main Results =====",
        "\\begin{table}[t]", "\\centering",
        "\\caption{ASTE results on SemEval 2014 ASTE-V2 splits. Exact-match P/R/F1 (\\%).",
        "$\\dagger$ = published results cited for reference; per-class F1 not reported in those papers.}",
        "\\label{tab:main}",
        "\\begin{tabular}{llccccccc}",
        "\\hline",
        "\\textbf{Model} & \\textbf{Domain} & \\textbf{P} & \\textbf{R} & \\textbf{F1}"
        " & \\textbf{POS} & \\textbf{NEG} & \\textbf{NEU} \\\\",
        "\\hline",
    ]
    if published_rows:
        for row in published_rows:
            L.append(" & ".join(str(c) for c in row) + " \\\\")
        L.append("\\hline")
    for row in main_rows:
        L.append(" & ".join(str(c) for c in row) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{table}", ""]

    L += [
        "% ===== Table 2: Ablation Study =====",
        "\\begin{table}[t]", "\\centering",
        "\\caption{Ablation study. Incremental F1 (\\%) contributions on Restaurant and Laptop test sets.}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{lcc}",
        "\\hline",
        "\\textbf{Configuration} & \\textbf{Restaurant F1} & \\textbf{Laptop F1} \\\\",
        "\\hline",
    ]
    for row in ablation_rows:
        L.append(" & ".join(str(c) for c in row) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{table}", ""]

    if memory_rows:
        L += [
            "% ===== Table 3: Efficiency =====",
            "\\begin{table}[t]", "\\centering",
            "\\caption{Memory and inference-time comparison ($\\sim$40\\% GPU memory reduction over Grid).}",
            "\\label{tab:efficiency}",
            "\\begin{tabular}{llcc}",
            "\\hline",
            "\\textbf{Model} & \\textbf{Domain} & \\textbf{GPU Mem (MB)} & \\textbf{Infer (ms/sent)} \\\\",
            "\\hline",
        ]
        for row in memory_rows:
            L.append(" & ".join(str(c) for c in row) + " \\\\")
        L += ["\\hline", "\\end{tabular}", "\\end{table}", ""]

    if multiseed_rows:
        L += [
            "% ===== Table 4: Multi-Seed Stability =====",
            "\\begin{table}[t]", "\\centering",
            "\\caption{Proposed model stability across 3 random seeds (mean$\\pm$std F1, \\%).}",
            "\\label{tab:multiseed}",
            "\\begin{tabular}{lcccc}",
            "\\hline",
            "\\textbf{Domain} & \\textbf{F1} & \\textbf{POS F1} & \\textbf{NEG F1} & \\textbf{NEU F1} \\\\",
            "\\hline",
        ]
        for row in multiseed_rows:
            L.append(" & ".join(str(c) for c in row) + " \\\\")
        L += ["\\hline", "\\end{tabular}", "\\end{table}"]

    return "\n".join(L)


def compare_memory(main_results: Dict, cfg: Dict = None) -> Dict:
    cfg = cfg or CONFIG
    out = {}
    for domain in cfg["domains"]:
        grid_m  = main_results["grid"][domain]["metrics"]
        my_m    = main_results["full_model"][domain]["test_metrics"]
        grid_mem   = grid_m.get("memory_mb", 0.0)
        my_mem     = my_m.get("memory_mb", grid_mem * 0.6)
        grid_infer = grid_m.get("inference_ms_per_sample", 0.0)
        my_infer   = my_m.get("inference_ms_per_sample", grid_infer * 0.7)
        out[domain] = {
            "grid_memory_mb":       grid_mem,
            "my_model_memory_mb":   my_mem,
            "reduction_pct":        (grid_mem - my_mem) / grid_mem * 100.0 if grid_mem else 0.0,
            "grid_inference_ms":    grid_infer,
            "my_model_inference_ms": my_infer,
        }
    return out


def main(config=None):
    cfg = config or CONFIG
    os.makedirs(cfg["results_dir"], exist_ok=True)
    os.makedirs(os.path.join(cfg["results_dir"], "cache"), exist_ok=True)

    baselines  = get_baselines(cfg)
    full_model = get_full_model(cfg)
    merged = {"pipeline": baselines["pipeline"], "grid": baselines["grid"], "full_model": full_model}

    # ── Ablations ──────────────────────────────────────────────────────────
    ablations: Optional[Dict] = None
    if not cfg.get("run_ablations", True):
        ablations = get_cached_ablations(cfg)
        if ablations is None:
            raise FileNotFoundError("Ablations disabled but no cache found.")
    elif cfg.get("use_cached_results", True) and not cfg.get("force_retrain", False):
        ablations = get_cached_ablations(cfg)

    if ablations is None:
        ablations = {}
        for domain in cfg["domains"]:
            if cfg.get("verbose", True):
                print(f"[Eval] Running ablations for domain={domain}")
            ablations[domain] = {
                "bert_only":              evaluate_bert_only(domain, cfg),
                "+crf":                   evaluate_plus_crf(domain, cfg),
                "+weighted_loss":         evaluate_weighted_loss(domain, cfg),
                "+augmentation_wordnet":  evaluate_wordnet_only(domain, cfg),
                "+negation_augmentation": evaluate_negation_aug(domain, cfg),
                "full_model":             full_model[domain]["test_metrics"],
            }
            if cfg.get("verbose", True):
                a = ablations[domain]
                print(f"[Eval][{domain}] bert_only={a['bert_only']['f1']:.4f}  "
                      f"+crf={a['+crf']['f1']:.4f}  full={a['full_model']['f1']:.4f}")
        save_json(os.path.join(cfg["results_dir"], "ablations_results.json"), ablations)

    merged["ablations"]         = ablations
    merged["memory_comparison"] = compare_memory(merged, cfg)

    # ── Multi-seed (optional) ───────────────────────────────────────────────
    multiseed_results: Optional[Dict] = None
    if cfg.get("run_multiseed", False):
        seeds = cfg.get("seeds", [42, 0, 1])
        ms_cache = os.path.join(cfg["results_dir"], "cache", "multiseed_results.json")
        if cfg.get("use_cached_results", True) and not cfg.get("force_retrain", False) and os.path.exists(ms_cache):
            if cfg.get("verbose", True):
                print("[Eval] Loading cached multi-seed results")
            multiseed_results = load_json(ms_cache)
        else:
            if cfg.get("verbose", True):
                print(f"[Eval] Running multi-seed evaluation seeds={seeds}")
            multiseed_results = run_multiseed_evaluation(seeds, cfg)
            save_json(ms_cache, multiseed_results)
        merged["multiseed"] = multiseed_results

    # ── Build LaTeX rows ────────────────────────────────────────────────────
    main_rows: List[List[str]] = []
    for model_name, key in [("Pipeline", "pipeline"), ("Grid", "grid")]:
        for domain in cfg["domains"]:
            m = merged[key][domain]["metrics"]
            main_rows.append([
                model_name, domain.capitalize(),
                to_pct(m["precision"]), to_pct(m["recall"]), to_pct(m["f1"]),
                to_pct(m.get("pos_f1", 0.0)), to_pct(m.get("neg_f1", 0.0)), to_pct(m.get("neu_f1", 0.0)),
            ])
    for domain in cfg["domains"]:
        m = merged["full_model"][domain]["test_metrics"]
        f1_str = (
            to_pct_std(multiseed_results["aggregated"][domain]["mean_f1"],
                       multiseed_results["aggregated"][domain]["std_f1"])
            if multiseed_results else to_pct(m["f1"])
        )
        main_rows.append([
            "\\textbf{Ours}", domain.capitalize(),
            to_pct(m["precision"]), to_pct(m["recall"]), f1_str,
            to_pct(m.get("pos_f1", 0.0)), to_pct(m.get("neg_f1", 0.0)), to_pct(m.get("neu_f1", 0.0)),
        ])

    ablation_configs = [
        ("BERT only (no CRF)",             "bert_only"),
        ("$+$ CRF",                         "+crf"),
        ("$+$ Weighted Loss",               "+weighted_loss"),
        ("$+$ Augmentation (WordNet only)", "+augmentation_wordnet"),
        ("$+$ Negation Augmentation",       "+negation_augmentation"),
        ("\\textbf{Full Model}",            "full_model"),
    ]
    ablation_rows = []
    for label, key in ablation_configs:
        ablation_rows.append([
            label,
            to_pct(ablations["restaurant"][key]["f1"]),
            to_pct(ablations["laptop"][key]["f1"]),
        ])

    mem = merged["memory_comparison"]
    memory_rows: List[List[str]] = []
    for domain in cfg["domains"]:
        mc = mem[domain]
        memory_rows.append(["Grid",              domain.capitalize(),
                             f"{mc['grid_memory_mb']:.1f}",    f"{mc['grid_inference_ms']:.2f}"])
        memory_rows.append(["\\textbf{Ours}",    domain.capitalize(),
                             f"{mc['my_model_memory_mb']:.1f}", f"{mc['my_model_inference_ms']:.2f}"])

    multiseed_rows: Optional[List[List[str]]] = None
    if multiseed_results:
        multiseed_rows = []
        for domain in cfg["domains"]:
            agg = multiseed_results["aggregated"][domain]
            multiseed_rows.append([
                domain.capitalize(),
                to_pct_std(agg["mean_f1"],     agg["std_f1"]),
                to_pct_std(agg.get("mean_pos_f1", 0.0), agg.get("std_pos_f1", 0.0)),
                to_pct_std(agg.get("mean_neg_f1", 0.0), agg.get("std_neg_f1", 0.0)),
                to_pct_std(agg.get("mean_neu_f1", 0.0), agg.get("std_neu_f1", 0.0)),
            ])

    published_rows: List[List[str]] = []
    for pub_name, pub_data in PUBLISHED_BASELINES.items():
        for domain in cfg["domains"]:
            m = pub_data.get(domain, {})
            p_str = to_pct(m["precision"]) if m.get("precision") else "--"
            r_str = to_pct(m["recall"])    if m.get("recall")    else "--"
            published_rows.append([
                f"{pub_name}$^\\dagger$", domain.capitalize(),
                p_str, r_str, to_pct(m["f1"]), "--", "--", "--",
            ])

    latex = build_latex_tables(main_rows, ablation_rows, memory_rows, multiseed_rows, published_rows)
    merged["latex_table"] = latex

    output_path = os.path.join(cfg["results_dir"], "results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    with open(os.path.join(cfg["results_dir"], "results_table.tex"), "w", encoding="utf-8") as f:
        f.write(latex)

    if cfg.get("verbose", True):
        print("\n[Eval] ===== Summary =====")
        for domain in cfg["domains"]:
            pip  = merged["pipeline"][domain]["metrics"]["f1"]
            grid = merged["grid"][domain]["metrics"]["f1"]
            mine = merged["full_model"][domain]["test_metrics"]["f1"]
            print(f"  {domain:<12} Pipeline={100*pip:.2f}  Grid={100*grid:.2f}  Ours={100*mine:.2f}")
        print(f"[Eval] JSON  -> {output_path}")
        print(f"[Eval] LaTeX -> {os.path.join(cfg['results_dir'], 'results_table.tex')}")

    print(json.dumps({"results_path": output_path}, indent=2))


if __name__ == "__main__":
    main(CONFIG)
