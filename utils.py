import argparse
import ast
import json
import os
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

CONFIG = {
    "seed": 42,
    "tokenizer_name": "bert-base-uncased",
    "max_length": 128,
    "val_ratio": 0.1,
    "default_domains": ["restaurant", "laptop"],
    "raw_data_dir": "data/raw",
    "processed_data_dir": "data/processed",
    "verbose": True,
    "use_aste_v2_source": False,
    "preserve_official_train_size": True,
    "enforce_expected_counts": True,
    "expected_counts": {
        "restaurant": {"train": 3041, "test": 800},
        "laptop": {"train": 2313, "test": 638},
    },
    "expected_counts_aste_v2": {
        "restaurant": {"train": 1266, "val": 310, "test": 492},
        "laptop": {"train": 906, "val": 219, "test": 328},
    },
    "sentiment_lexicon": {
        "POS": {
            "good",
            "great",
            "excellent",
            "amazing",
            "nice",
            "friendly",
            "fast",
            "clean",
            "love",
            "perfect",
            "delicious",
            "fresh",
            "cheap",
            "comfortable",
            "easy",
            "awesome",
            "best",
            "pleasant",
            "smooth",
        },
        "NEG": {
            "bad",
            "terrible",
            "awful",
            "slow",
            "dirty",
            "hate",
            "poor",
            "worse",
            "worst",
            "expensive",
            "broken",
            "buggy",
            "hard",
            "noisy",
            "rude",
            "bland",
            "overpriced",
            "disappointing",
            "laggy",
        },
        "NEU": {
            "okay",
            "average",
            "fine",
            "normal",
            "decent",
            "standard",
            "typical",
            "moderate",
        },
    },
}


POLARITY_MAP = {
    "positive": "POS",
    "negative": "NEG",
    "neutral": "NEU",
    "conflict": "NEU",
    "pos": "POS",
    "neg": "NEG",
    "neu": "NEU",
}

NEGATORS = {"not", "never", "barely", "hardly", "no"}


@dataclass
class Span:
    text: str
    start: int
    end: int


@dataclass
class Triplet:
    aspect: Span
    opinion: Span
    polarity: str


@dataclass
class SentenceExample:
    sentence_id: str
    domain: str
    text: str
    triplets: List[Triplet]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_polarity(raw: str) -> str:
    return POLARITY_MAP.get(raw.lower(), "NEU")


def parse_xml_sentence(sentence_el: ET.Element, domain: str) -> SentenceExample:
    sentence_id = sentence_el.get("id", "")
    text_el = sentence_el.find("text")
    text = text_el.text if text_el is not None and text_el.text is not None else ""

    aspect_spans: List[Tuple[Span, str]] = []
    opinion_spans: List[Tuple[Span, str]] = []

    aspect_terms = sentence_el.findall("./aspectTerms/aspectTerm")
    if not aspect_terms:
        aspect_terms = sentence_el.findall("./aspectterms/aspectterm")

    for aspect in aspect_terms:
        term = aspect.get("term", "")
        polarity = normalize_polarity(aspect.get("polarity", "neutral"))
        start = int(aspect.get("from", "-1"))
        end = int(aspect.get("to", "-1"))
        if term and start >= 0 and end > start:
            aspect_spans.append((Span(term, start, end), polarity))

    opinions = sentence_el.findall("./Opinions/Opinion")
    if not opinions:
        opinions = sentence_el.findall("./opinions/opinion")
    for opinion in opinions:
        target = opinion.get("target", "")
        polarity = normalize_polarity(opinion.get("polarity", "neutral"))
        op_from = opinion.get("from")
        op_to = opinion.get("to")
        if target and target != "NULL" and op_from is not None and op_to is not None:
            start = int(op_from)
            end = int(op_to)
            if start >= 0 and end > start:
                opinion_spans.append((Span(target, start, end), polarity))

    triplets = pair_aspects_opinions(text, aspect_spans, opinion_spans)

    return SentenceExample(
        sentence_id=sentence_id,
        domain=domain,
        text=text,
        triplets=triplets,
    )


def pair_aspects_opinions(
    text: str,
    aspects: List[Tuple[Span, str]],
    opinions: List[Tuple[Span, str]],
) -> List[Triplet]:
    triplets: List[Triplet] = []

    if opinions:
        for aspect_span, polarity in aspects:
            same_pol = [op for op in opinions if op[1] == polarity]
            if same_pol:
                best_op_span = min(same_pol, key=lambda x: abs(x[0].start - aspect_span.start))[0]
            else:
                best_op_span = min(opinions, key=lambda x: abs(x[0].start - aspect_span.start))[0]
            triplets.append(Triplet(aspect=aspect_span, opinion=best_op_span, polarity=polarity))
        return deduplicate_triplets(triplets)

    # Fallback for SemEval XML files without explicit opinion spans.
    token_spans = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\w+", text.lower())]
    for aspect_span, polarity in aspects:
        lex_words = CONFIG["sentiment_lexicon"][polarity]
        candidates = [
            Span(tok, start, end)
            for tok, start, end in token_spans
            if tok in lex_words
        ]
        if not candidates:
            candidates = [
                Span(tok, start, end)
                for tok, start, end in token_spans
                if tok not in {"the", "a", "an", "and", "or", "to", "of"}
            ]

        if candidates:
            best = min(candidates, key=lambda c: abs(c.start - aspect_span.start))
            triplets.append(Triplet(aspect=aspect_span, opinion=best, polarity=polarity))

    return deduplicate_triplets(triplets)


def deduplicate_triplets(triplets: Iterable[Triplet]) -> List[Triplet]:
    seen: Set[Tuple[str, int, int, str, int, int, str]] = set()
    deduped: List[Triplet] = []
    for t in triplets:
        key = (
            t.aspect.text.lower(),
            t.aspect.start,
            t.aspect.end,
            t.opinion.text.lower(),
            t.opinion.start,
            t.opinion.end,
            t.polarity,
        )
        if key not in seen:
            seen.add(key)
            deduped.append(t)
    return deduped


def parse_semeval_xml(xml_path: str, domain: str) -> List[SentenceExample]:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    sentence_nodes = root.findall(".//sentence")
    examples: List[SentenceExample] = []

    for sent in sentence_nodes:
        ex = parse_xml_sentence(sent, domain)
        if ex.text.strip() and len(ex.triplets) > 0:
            examples.append(ex)

    return examples


def token_offsets_from_space_split(text: str) -> List[Tuple[str, int, int]]:
    offsets = []
    cursor = 0
    for tok in text.split():
        start = text.find(tok, cursor)
        if start < 0:
            continue
        end = start + len(tok)
        offsets.append((tok, start, end))
        cursor = end
    return offsets


def parse_triplet_line(line: str):
    if "####" not in line:
        return None, []
    sentence, triplets_raw = line.split("####", 1)
    sentence = sentence.strip()
    triplets = ast.literal_eval(triplets_raw.strip())
    return sentence, triplets


def parse_aste_triplets_txt(file_path: str, domain: str, split_prefix: str) -> List[SentenceExample]:
    examples: List[SentenceExample] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for row_id, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            sentence, triplets_raw = parse_triplet_line(line)
            if not sentence:
                continue

            tok_offsets = token_offsets_from_space_split(sentence)
            if not tok_offsets:
                continue

            triplets: List[Triplet] = []
            for trip in triplets_raw:
                if len(trip) != 3:
                    continue
                asp_pos, op_pos, pol = trip
                if not asp_pos or not op_pos:
                    continue

                a_start_idx, a_end_idx = min(asp_pos), max(asp_pos)
                o_start_idx, o_end_idx = min(op_pos), max(op_pos)

                if a_end_idx >= len(tok_offsets) or o_end_idx >= len(tok_offsets):
                    continue

                a_start = tok_offsets[a_start_idx][1]
                a_end = tok_offsets[a_end_idx][2]
                o_start = tok_offsets[o_start_idx][1]
                o_end = tok_offsets[o_end_idx][2]

                aspect_text = sentence[a_start:a_end]
                opinion_text = sentence[o_start:o_end]
                polarity = normalize_polarity(pol)

                triplets.append(
                    Triplet(
                        aspect=Span(aspect_text, a_start, a_end),
                        opinion=Span(opinion_text, o_start, o_end),
                        polarity=polarity,
                    )
                )

            examples.append(
                SentenceExample(
                    sentence_id=f"{domain}-{split_prefix}-{row_id}",
                    domain=domain,
                    text=sentence,
                    triplets=deduplicate_triplets(triplets),
                )
            )

    return examples


def find_aste_v2_files(raw_data_dir: str, domain: str) -> Optional[Dict[str, str]]:
    domain_map = {"restaurant": "14res", "laptop": "14lap"}
    short_name = domain_map.get(domain.lower())
    if short_name is None:
        return None

    base = os.path.join(raw_data_dir, "ASTE-Data-V2-EMNLP2020", short_name)
    train_path = os.path.join(base, "train_triplets.txt")
    dev_path = os.path.join(base, "dev_triplets.txt")
    test_path = os.path.join(base, "test_triplets.txt")

    if all(os.path.exists(p) for p in [train_path, dev_path, test_path]):
        return {
            "train": train_path,
            "val": dev_path,
            "test": test_path,
            "source": "aste_triplets_v2",
        }
    return None


def find_domain_files(raw_data_dir: str, domain: str) -> Dict[str, str]:
    xml_files = [f for f in os.listdir(raw_data_dir) if f.lower().endswith(".xml")]
    domain_files = [f for f in xml_files if domain.lower() in f.lower()]

    train_file = None
    test_file = None
    for file_name in domain_files:
        lower_name = file_name.lower()
        if "train" in lower_name:
            train_file = file_name
        elif "test" in lower_name or "trial" in lower_name:
            test_file = file_name

    if train_file is None or test_file is None:
        raise FileNotFoundError(
            f"Could not infer train/test XML files for domain='{domain}' in {raw_data_dir}."
        )

    return {
        "train": os.path.join(raw_data_dir, train_file),
        "test": os.path.join(raw_data_dir, test_file),
    }


def tokenize_with_offsets(tokenizer, text: str, max_length: int) -> Dict[str, List[int]]:
    encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        padding="max_length",
    )
    return encoding


def span_to_token_indices(offsets: Sequence[Tuple[int, int]], start: int, end: int) -> List[int]:
    idxs = []
    for i, (s, e) in enumerate(offsets):
        if s == e:
            continue
        if s < end and e > start:
            idxs.append(i)
    return idxs


def make_tag(label_prefix: str, role: str, polarity: str) -> str:
    return f"{label_prefix}-{role}-{polarity}"


def assign_bioes(tags: List[str], token_idxs: List[int], role: str, polarity: str) -> None:
    if not token_idxs:
        return
    if len(token_idxs) == 1:
        tags[token_idxs[0]] = make_tag("S", role, polarity)
        return

    tags[token_idxs[0]] = make_tag("B", role, polarity)
    for idx in token_idxs[1:-1]:
        tags[idx] = make_tag("I", role, polarity)
    tags[token_idxs[-1]] = make_tag("E", role, polarity)


def sentence_to_tag_sequence(
    sentence: SentenceExample,
    tokenizer,
    max_length: int,
) -> Tuple[Dict[str, List[int]], List[str], List[int], List[int]]:
    encoding = tokenize_with_offsets(tokenizer, sentence.text, max_length)
    offsets = encoding["offset_mapping"]

    tags = ["O"] * len(offsets)
    start_boundary = [0] * len(offsets)
    end_boundary = [0] * len(offsets)

    for triplet in sentence.triplets:
        asp_idxs = span_to_token_indices(offsets, triplet.aspect.start, triplet.aspect.end)
        op_idxs = span_to_token_indices(offsets, triplet.opinion.start, triplet.opinion.end)

        assign_bioes(tags, asp_idxs, "ASPECT", triplet.polarity)
        assign_bioes(tags, op_idxs, "OPINION", triplet.polarity)

        if asp_idxs:
            start_boundary[asp_idxs[0]] = 1
            end_boundary[asp_idxs[-1]] = 1
        if op_idxs:
            start_boundary[op_idxs[0]] = 1
            end_boundary[op_idxs[-1]] = 1

    return encoding, tags, start_boundary, end_boundary


def build_tag_vocab(examples: Sequence[SentenceExample]) -> List[str]:
    tags = ["O"]
    polarities = sorted({t.polarity for ex in examples for t in ex.triplets})
    for polarity in polarities:
        for role in ["ASPECT", "OPINION"]:
            for prefix in ["B", "I", "E", "S"]:
                tags.append(make_tag(prefix, role, polarity))
    return tags


def split_train_val(examples: List[SentenceExample], val_ratio: float, seed: int) -> Tuple[List[SentenceExample], List[SentenceExample]]:
    rng = random.Random(seed)
    idxs = list(range(len(examples)))
    rng.shuffle(idxs)

    split_idx = int(len(idxs) * (1 - val_ratio))
    train_idxs = idxs[:split_idx]
    val_idxs = idxs[split_idx:]

    train = [examples[i] for i in train_idxs]
    val = [examples[i] for i in val_idxs]
    return train, val


def serialize_examples(examples: Sequence[SentenceExample]) -> List[Dict]:
    rows = []
    for ex in examples:
        rows.append(
            {
                "sentence_id": ex.sentence_id,
                "domain": ex.domain,
                "text": ex.text,
                "triplets": [
                    {
                        "aspect": asdict(t.aspect),
                        "opinion": asdict(t.opinion),
                        "polarity": t.polarity,
                    }
                    for t in ex.triplets
                ],
            }
        )
    return rows


def deserialize_examples(rows: Sequence[Dict]) -> List[SentenceExample]:
    examples = []
    for row in rows:
        triplets = []
        for t in row["triplets"]:
            triplets.append(
                Triplet(
                    aspect=Span(**t["aspect"]),
                    opinion=Span(**t["opinion"]),
                    polarity=t["polarity"],
                )
            )
        examples.append(
            SentenceExample(
                sentence_id=row["sentence_id"],
                domain=row["domain"],
                text=row["text"],
                triplets=triplets,
            )
        )
    return examples


def preprocess_domain(
    raw_data_dir: str,
    processed_data_dir: str,
    domain: str,
    tokenizer_name: str,
    max_length: int,
    val_ratio: float,
    seed: int,
) -> Dict[str, str]:
    verbose = CONFIG.get("verbose", True)
    use_aste_v2 = CONFIG.get("use_aste_v2_source", False)
    preserve_official_train_size = CONFIG.get("preserve_official_train_size", True)
    aste_v2 = find_aste_v2_files(raw_data_dir, domain) if use_aste_v2 else None
    if aste_v2 is not None:
        if verbose:
            print(
                f"[Preprocess] Domain={domain} source=ASTE-Data-V2 "
                f"train={aste_v2['train']} val={aste_v2['val']} test={aste_v2['test']}"
            )
        train_examples = parse_aste_triplets_txt(aste_v2["train"], domain, "train")
        val_examples = parse_aste_triplets_txt(aste_v2["val"], domain, "val")
        test_examples = parse_aste_triplets_txt(aste_v2["test"], domain, "test")
    else:
        files = find_domain_files(raw_data_dir, domain)
        if verbose:
            print(f"[Preprocess] Domain={domain} train_xml={files['train']} test_xml={files['test']}")
        train_examples = parse_semeval_xml(files["train"], domain)
        test_examples = parse_semeval_xml(files["test"], domain)
        if preserve_official_train_size:
            _, val_examples = split_train_val(train_examples, val_ratio, seed)
        else:
            train_examples, val_examples = split_train_val(train_examples, val_ratio, seed)
    if verbose:
        print(
            f"[Preprocess][{domain}] raw_counts train={len(train_examples)} val={len(val_examples)} test={len(test_examples)}"
        )

    if CONFIG.get("enforce_expected_counts", True):
        if aste_v2 is not None:
            expected = CONFIG.get("expected_counts_aste_v2", {}).get(domain.lower())
        else:
            expected = CONFIG.get("expected_counts", {}).get(domain.lower())
        if expected is not None:
            train_ok = len(train_examples) == expected["train"]
            val_ok = len(val_examples) == expected.get("val", len(val_examples))
            test_ok = len(test_examples) == expected["test"]
            if not (train_ok and val_ok and test_ok):
                raise ValueError(
                    f"Dataset count mismatch for domain='{domain}'. "
                    f"Expected train/val/test={expected['train']}/{expected.get('val', 'NA')}/{expected['test']} but got "
                    f"{len(train_examples)}/{len(val_examples)}/{len(test_examples)}. "
                    f"Please provide the exact split files used in your paper."
                )

    tag_vocab = build_tag_vocab(train_examples + val_examples + test_examples)

    domain_out = os.path.join(processed_data_dir, domain)
    os.makedirs(domain_out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    split_rows = {}
    for split_name, split_examples in {
        "train": train_examples,
        "val": val_examples,
        "test": test_examples,
    }.items():
        rows = []
        for ex in split_examples:
            encoding, tags, start_b, end_b = sentence_to_tag_sequence(ex, tokenizer, max_length)
            rows.append(
                {
                    "sentence_id": ex.sentence_id,
                    "domain": ex.domain,
                    "text": ex.text,
                    "input_ids": encoding["input_ids"],
                    "attention_mask": encoding["attention_mask"],
                    "offset_mapping": encoding["offset_mapping"],
                    "tags": tags,
                    "start_boundary": start_b,
                    "end_boundary": end_b,
                    "triplets": [
                        {
                            "aspect": asdict(t.aspect),
                            "opinion": asdict(t.opinion),
                            "polarity": t.polarity,
                        }
                        for t in ex.triplets
                    ],
                }
            )
        split_rows[split_name] = rows
        if verbose:
            print(f"[Preprocess][{domain}] built {split_name} rows={len(rows)}")

    with open(os.path.join(domain_out, "train.json"), "w", encoding="utf-8") as f:
        json.dump(split_rows["train"], f, ensure_ascii=False, indent=2)
    with open(os.path.join(domain_out, "val.json"), "w", encoding="utf-8") as f:
        json.dump(split_rows["val"], f, ensure_ascii=False, indent=2)
    with open(os.path.join(domain_out, "test.json"), "w", encoding="utf-8") as f:
        json.dump(split_rows["test"], f, ensure_ascii=False, indent=2)

    metadata = {
        "domain": domain,
        "tokenizer_name": tokenizer_name,
        "max_length": max_length,
        "splits": {
            "train": len(split_rows["train"]),
            "val": len(split_rows["val"]),
            "test": len(split_rows["test"]),
        },
        "tag_vocab": tag_vocab,
    }
    with open(os.path.join(domain_out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    if verbose:
        print(f"[Preprocess][{domain}] saved metadata + splits to {domain_out}")

    return {
        "domain_dir": domain_out,
        "metadata_path": os.path.join(domain_out, "metadata.json"),
    }


def preprocess_all(config: Dict) -> Dict[str, Dict[str, str]]:
    set_seed(config["seed"])
    os.makedirs(config["processed_data_dir"], exist_ok=True)
    CONFIG["verbose"] = config.get("verbose", True)
    CONFIG["use_aste_v2_source"] = config.get("use_aste_v2_source", False)
    CONFIG["preserve_official_train_size"] = config.get("preserve_official_train_size", True)
    CONFIG["enforce_expected_counts"] = config.get("enforce_expected_counts", True)

    domains = config.get("domains", config.get("default_domains", CONFIG["default_domains"]))
    if CONFIG.get("verbose", True):
        print(f"[Preprocess] Starting domains={domains} tokenizer={config['tokenizer_name']} max_len={config['max_length']}")
    outputs = {}
    for domain in domains:
        outputs[domain] = preprocess_domain(
            raw_data_dir=config["raw_data_dir"],
            processed_data_dir=config["processed_data_dir"],
            domain=domain,
            tokenizer_name=config["tokenizer_name"],
            max_length=config["max_length"],
            val_ratio=config["val_ratio"],
            seed=config["seed"],
        )
    return outputs


class SequenceTaggingDataset(Dataset):
    def __init__(self, rows: Sequence[Dict], tag2id: Dict[str, int]):
        self.rows = rows
        self.tag2id = tag2id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows[idx]
        labels = [self.tag2id.get(t, self.tag2id["O"]) for t in row["tags"]]
        return {
            "input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "start_boundary": torch.tensor(row["start_boundary"], dtype=torch.float),
            "end_boundary": torch.tensor(row["end_boundary"], dtype=torch.float),
        }


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_domain_processed(processed_data_dir: str, domain: str) -> Dict[str, List[Dict]]:
    base = os.path.join(processed_data_dir, domain)
    train_path = os.path.join(base, "train.json")
    if not os.path.exists(train_path):
        train_path = os.path.join(base, "train_augmented.json")

    return {
        "train": load_json(train_path),
        "val": load_json(os.path.join(base, "val.json")),
        "test": load_json(os.path.join(base, "test.json")),
        "metadata": load_json(os.path.join(base, "metadata.json")),
    }


def decode_spans(tags: Sequence[str], role: str, polarity: Optional[str] = None) -> List[Tuple[int, int, str]]:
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

        prefix, tag_role, tag_pol = parts
        if tag_role != role or (polarity is not None and tag_pol != polarity):
            i += 1
            continue

        if prefix == "S":
            spans.append((i, i, tag_pol))
            i += 1
        elif prefix == "B":
            start = i
            j = i + 1
            while j < len(tags):
                p = tags[j].split("-")
                if len(p) != 3:
                    break
                if p[1] != role or p[2] != tag_pol:
                    break
                if p[0] == "E":
                    spans.append((start, j, tag_pol))
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return spans


def tags_to_triplets(tags: Sequence[str]) -> Set[Tuple[Tuple[int, int], Tuple[int, int], str]]:
    aspects = decode_spans(tags, "ASPECT")
    opinions = decode_spans(tags, "OPINION")

    grouped_opinions: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for os_, oe, pol in opinions:
        grouped_opinions[pol].append((os_, oe))

    triplets: Set[Tuple[Tuple[int, int], Tuple[int, int], str]] = set()
    for as_, ae, pol in aspects:
        ops = grouped_opinions.get(pol, [])
        if not ops:
            continue
        best = min(ops, key=lambda x: abs(x[0] - as_))
        triplets.add(((as_, ae), best, pol))
    return triplets


def compute_prf(pred: int, gold: int, tp: int) -> Tuple[float, float, float]:
    precision = tp / pred if pred else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def evaluate_triplets(gold_tag_sequences: Sequence[Sequence[str]], pred_tag_sequences: Sequence[Sequence[str]]) -> Dict[str, float]:
    total_pred = 0
    total_gold = 0
    total_tp = 0

    per_class = {"POS": {"pred": 0, "gold": 0, "tp": 0}, "NEG": {"pred": 0, "gold": 0, "tp": 0}, "NEU": {"pred": 0, "gold": 0, "tp": 0}}

    for gold_tags, pred_tags in zip(gold_tag_sequences, pred_tag_sequences):
        gold_set = tags_to_triplets(gold_tags)
        pred_set = tags_to_triplets(pred_tags)

        tp = len(gold_set & pred_set)
        total_tp += tp
        total_gold += len(gold_set)
        total_pred += len(pred_set)

        for pol in ["POS", "NEG", "NEU"]:
            gold_pol = {t for t in gold_set if t[2] == pol}
            pred_pol = {t for t in pred_set if t[2] == pol}
            per_class[pol]["gold"] += len(gold_pol)
            per_class[pol]["pred"] += len(pred_pol)
            per_class[pol]["tp"] += len(gold_pol & pred_pol)

    precision, recall, f1 = compute_prf(total_pred, total_gold, total_tp)
    metrics = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    for pol in ["POS", "NEG", "NEU"]:
        p, r, pf1 = compute_prf(per_class[pol]["pred"], per_class[pol]["gold"], per_class[pol]["tp"])
        metrics[f"{pol.lower()}_precision"] = p
        metrics[f"{pol.lower()}_recall"] = r
        metrics[f"{pol.lower()}_f1"] = pf1

    return metrics


def compute_class_weights(rows: Sequence[Dict], tag_vocab: Sequence[str]) -> Dict[str, float]:
    counts = Counter()
    for row in rows:
        for tag in row["tags"]:
            if tag != "O":
                counts[tag] += 1

    weights = {}
    if not counts:
        return {tag: 1.0 for tag in tag_vocab}

    total = sum(counts.values())
    for tag in tag_vocab:
        c = counts.get(tag, 1)
        weights[tag] = total / c

    # normalize for numerical stability
    mean_w = sum(weights.values()) / len(weights)
    for tag in weights:
        weights[tag] /= mean_w

    return weights


def save_json(data, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_tag_mapping(metadata: Dict) -> Tuple[Dict[str, int], Dict[int, str]]:
    tag_vocab = metadata["tag_vocab"]
    tag2id = {t: i for i, t in enumerate(tag_vocab)}
    id2tag = {i: t for t, i in tag2id.items()}
    return tag2id, id2tag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess SemEval XML into BIOES-tagged JSON files.")
    parser.add_argument("--raw_data_dir", type=str, default=CONFIG["raw_data_dir"])
    parser.add_argument("--processed_data_dir", type=str, default=CONFIG["processed_data_dir"])
    parser.add_argument("--tokenizer_name", type=str, default=CONFIG["tokenizer_name"])
    parser.add_argument("--max_length", type=int, default=CONFIG["max_length"])
    parser.add_argument("--val_ratio", type=float, default=CONFIG["val_ratio"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--domains", nargs="+", default=CONFIG["default_domains"])
    parser.add_argument("--use_aste_v2_source", action="store_true")
    parser.add_argument("--preserve_official_train_size", dest="preserve_official_train_size", action="store_true")
    parser.add_argument("--no_preserve_official_train_size", dest="preserve_official_train_size", action="store_false")
    parser.add_argument("--enforce_expected_counts", dest="enforce_expected_counts", action="store_true")
    parser.add_argument("--no_enforce_expected_counts", dest="enforce_expected_counts", action="store_false")
    parser.set_defaults(preserve_official_train_size=CONFIG["preserve_official_train_size"])
    parser.set_defaults(enforce_expected_counts=CONFIG["enforce_expected_counts"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = dict(CONFIG)
    cfg.update(vars(args))
    outputs = preprocess_all(cfg)
    print(json.dumps(outputs, indent=2))
