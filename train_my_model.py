import json
import os

from augment import CONFIG as AUGMENT_CONFIG
from augment import run_augmentation
from my_model import CONFIG as MODEL_CONFIG
from my_model import train_all_domains

CONFIG = {
    "output_dir": "results",
    "run_augmentation": True,
    "augmentation": dict(AUGMENT_CONFIG),
    "model": dict(MODEL_CONFIG),
}


def main(config=None):
    cfg = config or CONFIG
    os.makedirs(cfg["output_dir"], exist_ok=True)

    augmentation_stats = None
    if cfg["run_augmentation"]:
        print("[1/2] Running augmentation...")
        augmentation_stats = run_augmentation(cfg["augmentation"])

    print("[2/2] Training unified model...")
    model_results = train_all_domains(cfg["model"])

    payload = {
        "augmentation_stats": augmentation_stats,
        "unified_model": model_results,
    }

    with open(os.path.join(cfg["output_dir"], "my_model_results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main(CONFIG)
