"""
pipeline.py — Single-command entry point for the full ASTE experiment.

Usage
-----
  python pipeline.py                         # full pipeline, uses cache
  python pipeline.py --force_retrain         # retrain everything from scratch
  python pipeline.py --stage preprocess      # only preprocess data
  python pipeline.py --stage baselines       # only train baselines
  python pipeline.py --stage model           # only train unified model
  python pipeline.py --stage evaluate        # only evaluate + generate tables
  python pipeline.py --stage error           # only run error analysis
  python pipeline.py --no_ablations          # skip ablation study (faster)
  python pipeline.py --multiseed             # run 3-seed stability evaluation
  python pipeline.py --seeds 42 0 1 7        # custom seeds for multi-seed
  python pipeline.py --domains restaurant    # single domain
"""
import argparse
import json
import os
import sys
import time

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ASTE full pipeline — runs preprocessing, baselines, "
                    "unified model, evaluation, and error analysis.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--stage",
        choices=["all", "preprocess", "baselines", "model", "evaluate", "error"],
        default="all",
        help="Which pipeline stage to run (default: all).",
    )
    p.add_argument("--force_retrain", action="store_true",
                   help="Ignore all caches and retrain from scratch.")
    p.add_argument("--no_ablations", action="store_true",
                   help="Skip ablation study (saves significant runtime).")
    p.add_argument("--multiseed", action="store_true",
                   help="Run 3-seed stability evaluation and add Table 4 to LaTeX output.")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1],
                   help="Seeds to use for multi-seed evaluation (default: 42 0 1).")
    p.add_argument("--domains", nargs="+", default=["restaurant", "laptop"],
                   help="Domains to process (default: restaurant laptop).")
    p.add_argument("--results_dir", default="results",
                   help="Directory to write results to (default: results/).")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Stage helpers
# ──────────────────────────────────────────────────────────────────────────────

def _banner(title: str) -> None:
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def stage_preprocess(args: argparse.Namespace) -> None:
    _banner("STAGE 1 / 5 — DATA PREPROCESSING")
    from utils import CONFIG as UTILS_CFG, preprocess_all
    cfg = dict(UTILS_CFG)
    cfg["domains"] = args.domains
    outputs = preprocess_all(cfg)
    print(f"[Pipeline] Preprocessing done: {list(outputs.keys())}")


def stage_baselines(args: argparse.Namespace) -> None:
    _banner("STAGE 2 / 5 — BASELINE TRAINING  (Pipeline + Grid)")
    import baseline_pipeline
    import baseline_grid

    cache_path = os.path.join(args.results_dir, "baseline_results.json")
    if not args.force_retrain and os.path.exists(cache_path):
        print(f"[Pipeline] Skipping — cache found: {cache_path}")
        return

    pipeline_cfg = dict(baseline_pipeline.CONFIG)
    pipeline_cfg["domains"] = args.domains
    grid_cfg = dict(baseline_grid.CONFIG)
    grid_cfg["domains"] = args.domains

    print("[Pipeline] Training pipeline baseline ...")
    t0 = time.time()
    pipeline_results = baseline_pipeline.run_all_domains(pipeline_cfg)
    print(f"[Pipeline] Pipeline done in {time.time()-t0:.1f}s")

    print("[Pipeline] Training grid baseline ...")
    t0 = time.time()
    grid_results = baseline_grid.run_all_domains(grid_cfg)
    print(f"[Pipeline] Grid done in {time.time()-t0:.1f}s")

    os.makedirs(args.results_dir, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"pipeline_baseline": pipeline_results, "grid_baseline": grid_results}, f, indent=2)
    print(f"[Pipeline] Saved baseline results -> {cache_path}")


def stage_model(args: argparse.Namespace) -> None:
    _banner("STAGE 3 / 5 — UNIFIED MODEL  (BERT + CRF + Augmentation)")
    import augment
    import my_model

    aug_cfg = dict(augment.CONFIG)
    aug_cfg["domains"] = args.domains
    print("[Pipeline] Running data augmentation ...")
    augment.run_augmentation(aug_cfg)
    print("[Pipeline] Augmentation done.")

    cache_path = os.path.join(args.results_dir, "my_model_results.json")
    if not args.force_retrain and os.path.exists(cache_path):
        print(f"[Pipeline] Skipping model training — cache found: {cache_path}")
        return

    model_cfg = dict(my_model.CONFIG)
    model_cfg["domains"] = args.domains
    print("[Pipeline] Training unified model ...")
    t0 = time.time()
    results = my_model.train_all_domains(model_cfg)
    print(f"[Pipeline] Unified model done in {time.time()-t0:.1f}s")

    os.makedirs(args.results_dir, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"augmentation_stats": None, "unified_model": results}, f, indent=2)
    print(f"[Pipeline] Saved model results -> {cache_path}")


def stage_evaluate(args: argparse.Namespace) -> None:
    _banner("STAGE 4 / 5 — EVALUATION + ABLATION STUDY")
    import evaluate

    eval_cfg = dict(evaluate.CONFIG)
    eval_cfg["domains"]            = args.domains
    eval_cfg["results_dir"]        = args.results_dir
    eval_cfg["force_retrain"]      = args.force_retrain
    eval_cfg["use_cached_results"] = not args.force_retrain
    eval_cfg["run_ablations"]      = not args.no_ablations
    eval_cfg["run_multiseed"]      = args.multiseed
    eval_cfg["seeds"]              = args.seeds
    evaluate.main(eval_cfg)


def stage_error_analysis(args: argparse.Namespace) -> None:
    _banner("STAGE 5 / 5 — ERROR ANALYSIS")
    import error_analysis

    ea_cfg = dict(error_analysis.CONFIG)
    ea_cfg["domains"]     = args.domains
    ea_cfg["results_dir"] = args.results_dir
    error_analysis.run_error_analysis(ea_cfg)


# ──────────────────────────────────────────────────────────────────────────────
# Summary printer
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(args: argparse.Namespace) -> None:
    results_path = os.path.join(args.results_dir, "results.json")
    if not os.path.exists(results_path):
        return

    with open(results_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    print("\n" + "=" * 65)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 65)
    header = f"  {'Model':<12} {'Domain':<12} {'P':>7} {'R':>7} {'F1':>7} {'NEG F1':>8}"
    print(header)
    print("  " + "-" * 55)

    def _fmt(m: dict) -> str:
        return (f"  P={100*m.get('precision',0):.2f}"
                f"  R={100*m.get('recall',0):.2f}"
                f"  F1={100*m.get('f1',0):.2f}"
                f"  NEG={100*m.get('neg_f1',0):.2f}")

    for domain in args.domains:
        pip  = res.get("pipeline", {}).get(domain, {}).get("metrics", {})
        grid = res.get("grid",     {}).get(domain, {}).get("metrics", {})
        mine = res.get("full_model",{}).get(domain, {}).get("test_metrics", {})
        print(f"  {'Pipeline':<12} {domain:<12}{_fmt(pip)}")
        print(f"  {'Grid':<12} {domain:<12}{_fmt(grid)}")
        print(f"  {'Ours':<12} {domain:<12}{_fmt(mine)}")
        print()

    tex_path = os.path.join(args.results_dir, "results_table.tex")
    ea_path  = os.path.join(args.results_dir, "error_analysis.tex")
    print(f"  LaTeX tables   -> {tex_path}")
    if os.path.exists(ea_path):
        print(f"  Error analysis -> {ea_path}")
    print("=" * 65)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Pipeline] device={device}  domains={args.domains}  "
          f"stage={args.stage}  force_retrain={args.force_retrain}")

    os.makedirs(args.results_dir, exist_ok=True)

    stages_to_run = {
        "all":        ["preprocess", "baselines", "model", "evaluate", "error"],
        "preprocess": ["preprocess"],
        "baselines":  ["baselines"],
        "model":      ["model"],
        "evaluate":   ["evaluate"],
        "error":      ["error"],
    }[args.stage]

    t_total = time.time()

    if "preprocess"  in stages_to_run: stage_preprocess(args)
    if "baselines"   in stages_to_run: stage_baselines(args)
    if "model"       in stages_to_run: stage_model(args)
    if "evaluate"    in stages_to_run: stage_evaluate(args)
    if "error"       in stages_to_run: stage_error_analysis(args)

    elapsed = time.time() - t_total
    print(f"\n[Pipeline] Total wall time: {elapsed:.1f}s  ({elapsed/60:.1f} min)")
    print_summary(args)


if __name__ == "__main__":
    main()
