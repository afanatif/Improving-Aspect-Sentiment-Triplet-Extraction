import argparse
import json
import os
import random
from copy import deepcopy
from typing import Dict, List, Sequence, Tuple

import nltk
from nltk.corpus import wordnet as wn

from utils import load_domain_processed, save_json, set_seed

CONFIG = {
    "seed": 42,
    "processed_data_dir": "data/processed",
    "augmented_data_dir": "data/augmented",
    "domains": ["restaurant", "laptop"],
    "target_multiplier": 2.5,
    "negators": ["not", "never", "barely"],
}


def ensure_wordnet() -> None:
    try:
        wn.synsets("good")
    except LookupError:
        nltk.download("wordnet")
        nltk.download("omw-1.4")


def flip_polarity(pol: str) -> str:
    if pol == "POS":
        return "NEG"
    if pol == "NEG":
        return "POS"
    return "NEU"


def parse_tag(tag: str):
    if tag == "O":
        return None
    parts = tag.split("-")
    if len(parts) != 3:
        return None
    return parts


def row_with_flipped_polarity(row: Dict) -> Dict:
    new_row = deepcopy(row)
    new_tags = []
    for tag in row["tags"]:
        p = parse_tag(tag)
        if p is None:
            new_tags.append(tag)
            continue
        pref, role, pol = p
        if role == "OPINION":
            pol = flip_polarity(pol)
        new_tags.append(f"{pref}-{role}-{pol}")

    for triplet in new_row["triplets"]:
        triplet["polarity"] = flip_polarity(triplet["polarity"])

    new_row["tags"] = new_tags
    new_row["augmentation"] = "polarity_inversion"
    return new_row


def get_synonyms(word: str) -> List[str]:
    syns = set()
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            candidate = lemma.name().replace("_", " ").lower()
            if candidate != word.lower() and candidate.isalpha():
                syns.add(candidate)
    return sorted(syns)


def opinion_token_indices(tags: Sequence[str]) -> List[int]:
    idxs = []
    for i, tag in enumerate(tags):
        p = parse_tag(tag)
        if p and p[1] == "OPINION":
            idxs.append(i)
    return idxs


def apply_synonym_substitution(row: Dict) -> Dict:
    new_row = deepcopy(row)
    tokens = list(new_row["text"])
    offsets = new_row["offset_mapping"]
    op_indices = opinion_token_indices(new_row["tags"])

    for idx in op_indices:
        start, end = offsets[idx]
        if start >= end or end > len(new_row["text"]):
            continue
        word = new_row["text"][start:end]
        synonyms = get_synonyms(word)
        if not synonyms:
            continue
        replacement = random.choice(synonyms)
        tokens[start:end] = list(replacement)

    new_row["text"] = "".join(tokens)
    new_row["augmentation"] = "wordnet_synonym"
    return new_row


def add_negation_before_first_opinion(row: Dict, negator: str) -> Dict:
    new_row = deepcopy(row)
    offsets = new_row["offset_mapping"]
    op_indices = opinion_token_indices(new_row["tags"])
    if not op_indices:
        return new_row

    first = op_indices[0]
    start, _ = offsets[first]
    if start <= 0:
        return new_row

    insert_str = f"{negator} "
    new_row["text"] = new_row["text"][:start] + insert_str + new_row["text"][start:]

    for triplet in new_row["triplets"]:
        triplet["polarity"] = flip_polarity(triplet["polarity"])

    new_tags = []
    for tag in new_row["tags"]:
        p = parse_tag(tag)
        if p is None:
            new_tags.append(tag)
            continue
        pref, role, pol = p
        if role in {"ASPECT", "OPINION"}:
            pol = flip_polarity(pol)
        new_tags.append(f"{pref}-{role}-{pol}")
    new_row["tags"] = new_tags

    new_row["augmentation"] = "negation_flip"
    return new_row


def augment_rows(rows: Sequence[Dict], target_multiplier: float, negators: Sequence[str]) -> List[Dict]:
    base = list(rows)
    augmented = list(rows)

    for row in base:
        augmented.append(row_with_flipped_polarity(row))
    for row in base:
        augmented.append(apply_synonym_substitution(row))
    for row in base:
        augmented.append(add_negation_before_first_opinion(row, random.choice(negators)))

    target_size = int(len(base) * target_multiplier)
    if len(augmented) > target_size:
        augmented = augmented[:target_size]

    return augmented


def run_augmentation(config: Dict = None) -> Dict:
    cfg = config or CONFIG
    set_seed(cfg["seed"])
    ensure_wordnet()
    os.makedirs(cfg["augmented_data_dir"], exist_ok=True)

    stats = {}
    for domain in cfg["domains"]:
        domain_data = load_domain_processed(cfg["processed_data_dir"], domain)
        train_rows = domain_data["train"]

        augmented_train = augment_rows(
            train_rows,
            target_multiplier=cfg["target_multiplier"],
            negators=cfg["negators"],
        )

        out_dir = os.path.join(cfg["augmented_data_dir"], domain)
        os.makedirs(out_dir, exist_ok=True)

        save_json(augmented_train, os.path.join(out_dir, "train_augmented.json"))
        save_json(domain_data["val"], os.path.join(out_dir, "val.json"))
        save_json(domain_data["test"], os.path.join(out_dir, "test.json"))
        save_json(domain_data["metadata"], os.path.join(out_dir, "metadata.json"))

        stats[domain] = {
            "original_train": len(train_rows),
            "augmented_train": len(augmented_train),
            "multiplier": len(augmented_train) / max(len(train_rows), 1),
        }

    save_json(stats, os.path.join(cfg["augmented_data_dir"], "augmentation_stats.json"))
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="Contrastive data augmentation for ASTE training.")
    parser.add_argument("--processed_data_dir", type=str, default=CONFIG["processed_data_dir"])
    parser.add_argument("--augmented_data_dir", type=str, default=CONFIG["augmented_data_dir"])
    parser.add_argument("--target_multiplier", type=float, default=CONFIG["target_multiplier"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--domains", nargs="+", default=CONFIG["domains"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = dict(CONFIG)
    cfg.update(vars(args))
    out = run_augmentation(cfg)
    print(json.dumps(out, indent=2))
