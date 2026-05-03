import json
import os

from baseline_grid import CONFIG as GRID_CONFIG
from baseline_grid import run_all_domains as run_grid
from baseline_pipeline import CONFIG as PIPE_CONFIG
from baseline_pipeline import run_all_domains as run_pipeline

CONFIG = {
    "output_dir": "results",
    "pipeline": dict(PIPE_CONFIG),
    "grid": dict(GRID_CONFIG),
}


def main(config=None):
    cfg = config or CONFIG
    os.makedirs(cfg["output_dir"], exist_ok=True)

    print("[1/2] Training pipeline baseline...")
    pipeline_results = run_pipeline(cfg["pipeline"])

    print("[2/2] Training grid baseline...")
    grid_results = run_grid(cfg["grid"])

    results = {
        "pipeline_baseline": pipeline_results,
        "grid_baseline": grid_results,
    }

    with open(os.path.join(cfg["output_dir"], "baseline_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(CONFIG)
