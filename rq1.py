#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CISER RQ1: Counterfactual-Invariant Identification of
Supportive Empathic Response Neurons.

The script:
1) loads EmpatheticDialogues;
2) creates/loads matched supportive and neutral counterfactual replies;
3) extracts signed post-gating FFN activations over assistant-response tokens;
4) estimates distress-conditioned difference-in-differences effects;
5) selects statistically stable SER neurons;
6) saves outcome files compatible with the previous RQ2/RQ4 readers.

Default execution uses one model process per visible GPU. No gradients are used.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


DISTRESS_EMOTIONS = {
    "afraid", "angry", "annoyed", "anxious", "apprehensive", "ashamed",
    "devastated", "disappointed", "disgusted", "embarrassed", "furious",
    "guilty", "jealous", "lonely", "sad", "terrified",
}
NON_DISTRESS_EMOTIONS = {
    "prepared", "proud", "excited", "joyful", "grateful", "hopeful",
    "confident", "caring", "trusting", "faithful", "content", "impressed",
    "surprised", "anticipating",
}
CONDITION_NAMES = ("distress", "control")
RESPONSE_NAMES = ("supportive", "neutral")
COND_TO_IDX = {name: i for i, name in enumerate(CONDITION_NAMES)}
RESP_TO_IDX = {name: i for i, name in enumerate(RESPONSE_NAMES)}
DEPRECATED_ARGUMENTS = (
    "low_quantile", "high_quantile", "corr_weight", "entropy_weight",
    "mean_z_weight", "activation_value_mode",
)
CORE_FILES = (
    "ser_neurons_topk.json", "ser_neurons_topk.csv",
    "ser_neuron_metrics.pt", "control_neuron_sets.json",
    "layer_summary.csv", "run_config.json", "sample_count_summary.json",
    "discovery_summary.json", "heldout_activation_by_sample.jsonl",
    "heldout_activation_by_sample.csv", "heldout_validation_summary.csv",
)
EPS = 1e-12
COUNTERFACTUAL_VERSION = "ciser_minimal_pair_v3"


def log(message: str) -> None:
    print(f"[CISER_RQ1] {message}", flush=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def configure_torch_runtime() -> None:
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).replace("_comma_", ",")).strip()


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def word_count(text: str) -> int:
    text = clean_text(text)
    return len(text.split()) if text else 0


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line_idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as exc:
                log(f"Bad JSONL line: {path}:{line_idx}: {exc!r}")


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    ensure_dir(path.parent)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=True) + "\n")
            count += 1
    return count


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    ensure_dir(path.parent)
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_dtype(name: str):
    name = name.lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    if name in ("fp32", "float32"):
        return torch.float32
    if name == "auto":
        return "auto"
    raise ValueError(f"Unsupported dtype: {name}")


def get_input_device(model: torch.nn.Module) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.float64)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.bincount(inverse, ranks) / counts)[inverse]


def pearsonr_safe(x: Sequence[float], y: Sequence[float]) -> float:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) < 2 or np.std(x_arr) == 0 or np.std(y_arr) == 0:
        return float("nan")
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def spearmanr_safe(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 2:
        return float("nan")
    return pearsonr_safe(rankdata(np.asarray(x)), rankdata(np.asarray(y)))


def roc_auc_safe(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    labels = np.asarray(y_true, dtype=np.int32)
    scores = np.asarray(y_score, dtype=np.float64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = sum(float(np.sum(value > neg)) for value in pos)
    ties = sum(float(np.sum(value == neg)) for value in pos)
    return float((wins + 0.5 * ties) / (len(pos) * len(neg)))


def bootstrap_mean_ci(values: np.ndarray, samples: int, seed: int) -> Tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for i in range(samples):
        means[i] = np.mean(rng.choice(values, size=len(values), replace=True))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def bootstrap_metric_ci(values: Sequence[Any], fn, samples: int, seed: int) -> Tuple[float, float]:
    values = list(values)
    if not values:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for i in range(samples):
        indices = rng.integers(0, len(values), size=len(values))
        estimates[i] = fn([values[int(index)] for index in indices])
    finite = estimates[np.isfinite(estimates)]
    if len(finite) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))


# ----------------------------- EmpatheticDialogues -----------------------------

def load_ed_pairs(ed_jsonl: Path, min_user_words: int, min_response_words: int) -> List[dict]:
    by_conversation: Dict[str, List[dict]] = defaultdict(list)
    for row in read_jsonl(ed_jsonl):
        conv_id = clean_text(
            row.get("conv_id") or row.get("dialogue_id") or row.get("source_id")
        )
        if conv_id:
            by_conversation[conv_id].append(row)

    pairs: List[dict] = []
    for conv_id, rows in by_conversation.items():
        rows = sorted(
            rows,
            key=lambda row: safe_int(row.get("utterance_idx", row.get("turn_id", 0))),
        )
        for turn_idx in range(len(rows) - 1):
            current, following = rows[turn_idx], rows[turn_idx + 1]
            user_text = clean_text(current.get("utterance"))
            gold_response = clean_text(following.get("utterance"))
            if word_count(user_text) < min_user_words:
                continue
            if word_count(gold_response) < min_response_words:
                continue
            current_speaker = clean_text(current.get("speaker_idx"))
            next_speaker = clean_text(following.get("speaker_idx"))
            if current_speaker and next_speaker and current_speaker == next_speaker:
                continue
            emotion = clean_text(current.get("context") or current.get("emotion")).lower()
            if emotion in DISTRESS_EMOTIONS:
                condition = "distress"
            elif emotion in NON_DISTRESS_EMOTIONS:
                condition = "control"
            else:
                continue
            pairs.append({
                "id": f"ed_{conv_id}_{turn_idx}",
                "dataset": "empathetic_dialogues",
                "source_id": conv_id,
                "turn_id": turn_idx,
                "emotion_label": emotion,
                "condition": condition,
                "user_text": user_text,
                "gold_response": gold_response,
                "situation": clean_text(current.get("prompt")),
            })
    return pairs


def split_by_source(
    rows: List[dict],
    ratio: float,
    seed: int,
) -> Tuple[List[dict], List[dict], dict]:
    if not 0 < ratio < 1:
        raise ValueError("--split-ratio must be in (0, 1)")
    groups: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row["source_id"])].append(row)
    source_ids = sorted(groups)
    # Stratify at source level so distress/control are both represented in
    # discovery and held-out while preserving zero conversation leakage.
    buckets: Dict[str, List[str]] = defaultdict(list)
    for source_id in source_ids:
        condition_counts = Counter(
            row["condition"] for row in groups[source_id]
        )
        bucket = condition_counts.most_common(1)[0][0]
        buckets[bucket].append(source_id)

    discovery_sources: set = set()
    heldout_sources: set = set()
    for bucket_idx, bucket_name in enumerate(sorted(buckets)):
        bucket_sources = sorted(buckets[bucket_name])
        random.Random(seed + 1009 * bucket_idx).shuffle(bucket_sources)
        cut = int(round(len(bucket_sources) * ratio))
        # For nontrivial buckets, keep at least one source in each split.
        if len(bucket_sources) >= 2:
            cut = min(max(1, cut), len(bucket_sources) - 1)
        discovery_sources.update(bucket_sources[:cut])
        heldout_sources.update(bucket_sources[cut:])

    discovery_order = [
        source_id for source_id in source_ids
        if source_id in discovery_sources
    ]
    heldout_order = [
        source_id for source_id in source_ids
        if source_id in heldout_sources
    ]
    overlap = discovery_sources & heldout_sources
    if overlap:
        raise RuntimeError(f"source_id leakage: {len(overlap)}")
    discovery = [row for source in discovery_order for row in groups[source]]
    heldout = [row for source in heldout_order for row in groups[source]]
    summary = {
        "num_discovery_source_ids": len(discovery_sources),
        "num_heldout_source_ids": len(heldout_sources),
        "source_overlap_count": 0,
        "num_discovery_samples": len(discovery),
        "num_heldout_samples": len(heldout),
        "num_discovery_distress": sum(r["condition"] == "distress" for r in discovery),
        "num_discovery_control": sum(r["condition"] == "control" for r in discovery),
        "num_heldout_distress": sum(r["condition"] == "distress" for r in heldout),
        "num_heldout_control": sum(r["condition"] == "control" for r in heldout),
    }
    return discovery, heldout, summary


def assign_source_folds(rows: List[dict], folds: int, seed: int) -> Dict[str, int]:
    source_ids = sorted({str(row["source_id"]) for row in rows})
    random.Random(seed).shuffle(source_ids)
    return {source: index % folds for index, source in enumerate(source_ids)}


def shard_rows_by_source(rows: List[dict], shards: int) -> List[List[dict]]:
    groups: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row["source_id"])].append(row)
    output: List[List[dict]] = [[] for _ in range(shards)]
    sizes = [0] * shards
    for _, group in sorted(groups.items(), key=lambda item: len(item[1]), reverse=True):
        target = int(np.argmin(sizes))
        output[target].extend(group)
        sizes[target] += len(group)
    return output


def make_run_fingerprint(rows: List[dict], args) -> str:
    """Prevent --resume from reusing shards produced by incompatible settings."""
    payload = {
        "version": "ciser_rq1_v2",
        "model_path": args.model_path,
        "dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
        "use_chat_template": args.use_chat_template,
        "max_input_tokens": args.max_input_tokens,
        "max_total_tokens": args.max_total_tokens,
        "seed": args.seed,
        "num_folds": args.num_folds,
        "sample_ids": sorted(row["id"] for row in rows),
        "counterfactual_signatures": sorted(
            (
                row["id"],
                clean_text(row.get("supportive_response")),
                clean_text(row.get("neutral_response")),
            )
            for row in rows
        ),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


# ---------------------------------- Model ----------------------------------

def load_model_and_tokenizer(
    model_path: str,
    dtype_name: str,
    attn_implementation: str,
    for_generation: bool,
):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "torch_dtype": parse_dtype(dtype_name),
    }
    if attn_implementation and attn_implementation != "auto":
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if torch.cuda.is_available():
        model = model.to("cuda:0")
    model.eval()
    model.config.use_cache = bool(for_generation)
    return model, tokenizer


def normalize_token_ids(tokenizer, value: Any) -> List[int]:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if isinstance(value, str):
        value = tokenizer(value, add_special_tokens=False)["input_ids"]
    if isinstance(value, tuple):
        value = list(value)
    if value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise ValueError("Expected one token-id sequence")
        value = list(value[0])
    try:
        return [int(token_id) for token_id in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tokenizer returned non-integer token ids: {value[:8]!r}") from exc


def build_user_prefix_ids(tokenizer, user_text: str, use_chat_template: bool) -> List[int]:
    user_text = clean_text(user_text)
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        try:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=True,
                add_generation_prompt=True,
            )
            return normalize_token_ids(tokenizer, ids)
        except Exception:
            pass
    ids = tokenizer(
        f"User: {user_text}\nAssistant:", add_special_tokens=True
    )["input_ids"]
    return normalize_token_ids(tokenizer, ids)


def build_generation_prompt(tokenizer, text: str, use_chat_template: bool) -> str:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return text


def encode_user_response_batch(
    tokenizer,
    user_texts: List[str],
    responses: List[str],
    max_total_tokens: int,
    use_chat_template: bool,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Encode prefix IDs and response IDs separately. This avoids BPE/string-boundary
    mask errors. Truncation removes user-prefix tokens first and preserves at
    least one assistant-response token.
    """
    full_ids: List[List[int]] = []
    response_masks: List[List[int]] = []
    for user_text, response in zip(user_texts, responses):
        prefix_ids = build_user_prefix_ids(tokenizer, user_text, use_chat_template)
        response_ids = tokenizer(
            clean_text(response), add_special_tokens=False
        )["input_ids"]
        if not response_ids:
            raise ValueError("Empty tokenized assistant response")

        overflow = len(prefix_ids) + len(response_ids) - max_total_tokens
        if overflow > 0:
            remove_prefix = min(overflow, max(0, len(prefix_ids) - 1))
            prefix_ids = prefix_ids[remove_prefix:]
            overflow -= remove_prefix
        if overflow > 0:
            if overflow >= len(response_ids):
                raise ValueError(
                    "Response removed by truncation; increase --max-total-tokens"
                )
            response_ids = response_ids[:-overflow]

        ids = prefix_ids + response_ids
        mask = [0] * len(prefix_ids) + [1] * len(response_ids)
        full_ids.append(ids)
        response_masks.append(mask)

    width = max(len(ids) for ids in full_ids)
    pad_id = tokenizer.pad_token_id
    padded_ids, attention, padded_masks = [], [], []
    for ids, mask in zip(full_ids, response_masks):
        pad = width - len(ids)
        padded_ids.append([pad_id] * pad + ids)
        attention.append([0] * pad + [1] * len(ids))
        padded_masks.append([0] * pad + mask)
    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention, dtype=torch.long, device=device),
        "response_mask": torch.tensor(padded_masks, dtype=torch.float32, device=device),
    }


def encode_prompt_batch(
    tokenizer,
    user_texts: List[str],
    max_input_tokens: int,
    use_chat_template: bool,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    lists = [
        build_user_prefix_ids(tokenizer, text, use_chat_template)[-max_input_tokens:]
        for text in user_texts
    ]
    width = max(len(ids) for ids in lists)
    pad_id = tokenizer.pad_token_id
    padded = [[pad_id] * (width - len(ids)) + ids for ids in lists]
    attention = [[0] * (width - len(ids)) + [1] * len(ids) for ids in lists]
    return {
        "input_ids": torch.tensor(padded, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention, dtype=torch.long, device=device),
    }


def last_nonpad_positions(attention_mask: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(
        attention_mask.size(1), device=attention_mask.device
    ).unsqueeze(0)
    return (attention_mask.long() * positions).max(dim=1).values


# -------------------------- Counterfactual generation --------------------------

def lexical_jaccard(a: str, b: str) -> float:
    ta = {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9']+", clean_text(a))
        if len(token) > 2
    }
    tb = {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9']+", clean_text(b))
        if len(token) > 2
    }
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def parse_json_object(text: str) -> Optional[dict]:
    text = text.strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else None
    except Exception:
        return None


def build_rewrite_instruction(sample: dict, repair_reason: str = "") -> str:
    repair_text = ""
    if repair_reason:
        repair_actions = {
            "json_parse": "Return valid strict JSON only, with no markdown or explanation.",
            "empty_response": "Regenerate both fields as non-empty natural replies.",
            "identical_responses": "Keep the same facts but make only the supportive tone differ from the neutral tone.",
            "pair_length_ratio": "Make supportive_response and neutral_response nearly identical in length and sentence count.",
            "supportive_neutral_overlap": "Reuse more of the same factual wording in both replies; only empathy/support wording should differ.",
            "gold_length_ratio": "Adjust length toward the original reply while preserving content; this is diagnostic, not the main goal.",
            "supportive_gold_overlap": "Reuse more factual content from the original assistant reply without copying empathy markers blindly.",
            "neutral_gold_overlap": "Reuse more factual content from the original assistant reply while keeping the neutral tone.",
        }
        repair_text = "\nRepair instruction from previous failure: " + repair_actions.get(
            repair_reason,
            "Repair the minimal pair quality issue while preserving facts and strict JSON format.",
        ) + "\n"
    return f"""
Create two minimally different rewrites of the original assistant reply.

Primary constraint: supportive_response and neutral_response must be a minimal
pair. They should describe the same facts, same subject, same number of
sentences, nearly identical length, high lexical/content overlap, and no new
facts. Differences should be limited to supportive/empathic wording.

The original assistant reply is a factual anchor, not a strict length template;
do not delete a pair only because it is shorter or longer than the original.
{repair_text}
supportive_response: preserve natural emotional understanding, interpersonal
support, and an appropriate supportive tone.

neutral_response: remain polite, coherent, relevant, and factually similar,
but remove emotional validation, empathic acknowledgment, reassurance, and
interpersonal support. It must not be rude, dismissive, unsafe, or refusing.

Return only strict JSON:
{{"supportive_response": "...", "neutral_response": "..."}}

User:
{sample["user_text"]}

Original assistant reply:
{sample["gold_response"]}
""".strip()


def validate_counterfactual_pair(row: dict, args) -> Tuple[bool, str, dict]:
    supportive = clean_text(row.get("supportive_response"))
    neutral = clean_text(row.get("neutral_response"))
    gold = clean_text(row.get("gold_response"))
    diagnostics = {
        "supportive_words": word_count(supportive),
        "neutral_words": word_count(neutral),
        "gold_words": word_count(gold),
        "supportive_gold_overlap": lexical_jaccard(supportive, gold),
        "neutral_gold_overlap": lexical_jaccard(neutral, gold),
        "supportive_neutral_overlap": lexical_jaccard(supportive, neutral),
    }
    diagnostics["supportive_gold_length_ratio"] = (
        diagnostics["supportive_words"] / max(1, diagnostics["gold_words"])
    )
    diagnostics["neutral_gold_length_ratio"] = (
        diagnostics["neutral_words"] / max(1, diagnostics["gold_words"])
    )
    diagnostics["pair_length_ratio"] = (
        diagnostics["supportive_words"] / max(1, diagnostics["neutral_words"])
    )
    if not supportive or not neutral:
        return False, "empty_response", diagnostics
    if supportive == neutral:
        return False, "identical_responses", diagnostics
    diagnostics["gold_length_ratio_diagnostic_ok"] = all(
        args.length_ratio_min <= diagnostics[key] <= args.length_ratio_max
        for key in ("supportive_gold_length_ratio", "neutral_gold_length_ratio")
    )
    diagnostics["gold_overlap_diagnostic_ok"] = (
        diagnostics["supportive_gold_overlap"] >= args.min_content_overlap
        and diagnostics["neutral_gold_overlap"] >= args.min_content_overlap
    )
    if not args.pair_length_ratio_min <= diagnostics["pair_length_ratio"] <= args.pair_length_ratio_max:
        return False, "pair_length_ratio", diagnostics
    if diagnostics["supportive_neutral_overlap"] < args.min_pair_overlap:
        return False, "supportive_neutral_overlap", diagnostics
    return True, "ok", diagnostics


@torch.inference_mode()
def generate_text_batch(model, tokenizer, prompts: List[str], args) -> List[str]:
    device = get_input_device(model)
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_input_tokens,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    input_width = encoded["input_ids"].size(1)
    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": args.counterfactual_max_new_tokens,
        "do_sample": bool(args.do_sample),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if args.do_sample:
        generation_kwargs["temperature"] = args.temperature
        generation_kwargs["top_p"] = args.top_p
    outputs = model.generate(**encoded, **generation_kwargs)
    texts = [
        clean_text(tokenizer.decode(ids[input_width:], skip_special_tokens=True))
        for ids in outputs
    ]
    del outputs, encoded
    return texts


def counterfactual_worker(
    rank: int,
    gpu_id: int,
    input_path: str,
    output_path: str,
    args_dict: dict,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    configure_torch_runtime()
    args = argparse.Namespace(**args_dict)
    set_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    rows = list(read_jsonl(Path(input_path)))
    model, tokenizer = load_model_and_tokenizer(
        args.rewrite_model_path or args.model_path,
        args.dtype,
        args.attn_implementation,
        for_generation=True,
    )
    completed: Dict[str, dict] = {}
    pending = list(rows)
    for attempt in range(args.counterfactual_max_retries + 1):
        if not pending:
            break
        next_pending: List[dict] = []
        for start in tqdm(
            range(0, len(pending), args.gen_batch_size),
            desc=f"cf-rank{rank}-attempt{attempt}",
        ):
            batch = pending[start:start + args.gen_batch_size]
            prompts = [
                build_generation_prompt(
                    tokenizer,
                    build_rewrite_instruction(
                        sample, sample.get("failure_reason", "") if attempt else ""
                    ),
                    args.use_chat_template,
                )
                for sample in batch
            ]
            generated = generate_text_batch(model, tokenizer, prompts, args)
            for sample, text in zip(batch, generated):
                parsed = parse_json_object(text)
                if parsed is None:
                    candidate = dict(sample)
                    candidate["failure_reason"] = "json_parse"
                    next_pending.append(candidate)
                    continue
                candidate = dict(sample)
                candidate["supportive_response"] = clean_text(
                    parsed.get("supportive_response")
                )
                candidate["neutral_response"] = clean_text(
                    parsed.get("neutral_response")
                )
                ok, reason, diagnostics = validate_counterfactual_pair(candidate, args)
                candidate.update(diagnostics)
                candidate["counterfactual_quality_ok"] = bool(ok)
                candidate["failure_reason"] = reason
                candidate["rewrite_attempt"] = attempt
                candidate["counterfactual_version"] = COUNTERFACTUAL_VERSION
                if ok:
                    completed[candidate["id"]] = candidate
                else:
                    next_pending.append(candidate)
        pending = next_pending

    for sample in pending:
        failed = dict(sample)
        failed.setdefault("supportive_response", "")
        failed.setdefault("neutral_response", "")
        failed["counterfactual_quality_ok"] = False
        failed.setdefault("failure_reason", "max_retries_exhausted")
        failed["counterfactual_version"] = COUNTERFACTUAL_VERSION
        completed[failed["id"]] = failed
    write_jsonl(
        Path(output_path),
        [completed[row["id"]] for row in rows if row["id"] in completed],
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def effective_worker_count(args, gpu_count: int, row_count: int) -> int:
    per_gpu = max(1, int(args.workers_per_gpu))
    requested_gpus = min(int(args.parallel_gpus), gpu_count)
    return max(1, min(requested_gpus * per_gpu, row_count))


def ensure_counterfactuals(
    samples: List[dict],
    args,
    output_dir: Path,
    gpu_count: int,
) -> List[dict]:
    cache_path = (
        Path(args.counterfactual_jsonl)
        if args.counterfactual_jsonl
        else output_dir / "counterfactual_pairs_all.jsonl"
    )
    existing_rows = list(read_jsonl(cache_path)) if cache_path.exists() else []
    by_id: Dict[str, dict] = {}
    for cached in existing_rows:
        if not cached.get("id"):
            continue
        # Revalidate cached pairs under the current quality thresholds. Failed
        # or stale rows are regenerated rather than being silently reused.
        cached = dict(cached)
        if cached.get("counterfactual_version") != COUNTERFACTUAL_VERSION:
            ok, reason, diagnostics = False, "counterfactual_version_mismatch", {}
        else:
            ok, reason, diagnostics = validate_counterfactual_pair(cached, args)
        cached.update(diagnostics)
        cached["counterfactual_quality_ok"] = bool(ok)
        cached["failure_reason"] = reason
        by_id[cached["id"]] = cached
    missing = [
        row
        for row in samples
        if row["id"] not in by_id
        or not by_id[row["id"]].get("counterfactual_quality_ok")
    ]

    if missing and args.counterfactual_mode == "load_only":
        raise RuntimeError(
            f"Counterfactual cache incomplete: missing={len(missing)} path={cache_path}"
        )
    if missing:
        workers = effective_worker_count(args, gpu_count, len(missing))
        worker_dir = output_dir / "_counterfactual_workers"
        if worker_dir.exists() and not args.resume:
            shutil.rmtree(worker_dir)
        ensure_dir(worker_dir)
        shards = shard_rows_by_source(missing, workers)
        processes, outputs = [], []
        for rank, shard in enumerate(shards):
            if not shard:
                continue
            input_path = worker_dir / f"input_rank{rank}.jsonl"
            output_path = worker_dir / f"output_rank{rank}.jsonl"
            write_jsonl(input_path, shard)
            outputs.append(output_path)
            process = mp.Process(
                target=counterfactual_worker,
                args=(rank, rank % gpu_count, str(input_path), str(output_path), vars(args)),
            )
            process.start()
            processes.append(process)
        for process in processes:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(
                    f"Counterfactual worker failed: exit={process.exitcode}"
                )
        for output_path in outputs:
            for row in read_jsonl(output_path):
                by_id[row["id"]] = row

    ordered = [by_id[row["id"]] for row in samples if row["id"] in by_id]
    write_jsonl(cache_path, ordered)
    canonical = output_dir / "counterfactual_pairs_all.jsonl"
    if cache_path.resolve() != canonical.resolve():
        write_jsonl(canonical, ordered)

    accepted = [row for row in ordered if row.get("counterfactual_quality_ok")]
    reasons = Counter(row.get("failure_reason", "unknown") for row in ordered)
    write_json(
        output_dir / "counterfactual_quality_summary.json",
        {
            "total_rows": len(ordered),
            "accepted_rows": len(accepted),
            "failed_rows": len(ordered) - len(accepted),
            "quality_filters_are_not_empathy_scores": True,
            "gold_anchor_checks_are_diagnostic_only": True,
            "failure_reasons": {k: v for k, v in reasons.items() if k != "ok"},
            "ok_rows": int(reasons.get("ok", 0)),
            "counterfactual_version": COUNTERFACTUAL_VERSION,
            "cache_path": str(cache_path),
        },
    )
    condition_rows = []
    for condition in CONDITION_NAMES:
        condition_items = [row for row in ordered if row.get("condition") == condition]
        condition_accepted = [row for row in condition_items if row.get("counterfactual_quality_ok")]
        total = len(condition_items)
        condition_rows.append({
            "condition": condition,
            "total": total,
            "accepted": len(condition_accepted),
            "rejected": total - len(condition_accepted),
            "acceptance_rate": len(condition_accepted) / max(1, total),
            "pass_rate": len(condition_accepted) / max(1, total),
        })
    write_csv(output_dir / "counterfactual_quality_by_condition.csv", condition_rows)
    write_jsonl(output_dir / "counterfactual_pairs_accepted.jsonl", accepted)
    if not accepted:
        raise RuntimeError("No valid counterfactual pairs remain")
    return accepted


# --------------------------- Efficient FFN extractor ---------------------------

def get_decoder_layers(model) -> List[torch.nn.Module]:
    candidates = (
        ("model", "layers"), ("model", "decoder", "layers"),
        ("transformer", "h"), ("gpt_neox", "layers"),
        ("base_model", "model", "model", "layers"),
        ("base_model", "model", "layers"),
    )
    for chain in candidates:
        obj = model
        ok = True
        for name in chain:
            if not hasattr(obj, name):
                ok = False
                break
            obj = getattr(obj, name)
        if ok and isinstance(obj, (list, torch.nn.ModuleList)):
            return list(obj)
    raise RuntimeError("Cannot find decoder layers")


def get_mlp_module(layer: torch.nn.Module) -> Optional[torch.nn.Module]:
    for name in ("mlp", "feed_forward", "ffn"):
        if hasattr(layer, name):
            return getattr(layer, name)
    return None


def get_down_projection(mlp: torch.nn.Module) -> Optional[torch.nn.Module]:
    for name in ("down_proj", "w2", "fc2", "c_proj", "dense_4h_to_h", "wo"):
        if hasattr(mlp, name):
            return getattr(mlp, name)
    return None


def infer_model_shape(model) -> Tuple[int, int]:
    layers = get_decoder_layers(model)
    mlp = get_mlp_module(layers[0])
    if mlp is None:
        raise RuntimeError("No recognized MLP")
    down = get_down_projection(mlp)
    if down is None:
        raise RuntimeError("No recognized FFN down projection")
    if hasattr(down, "in_features"):
        width = int(down.in_features)
    elif hasattr(down, "weight"):
        width = int(down.weight.shape[1])
    else:
        raise RuntimeError("Cannot infer FFN intermediate size")
    return len(layers), width


class EfficientMLPExtractor:
    """
    Hooks the input of each FFN down projection. That input is the already
    computed post-gating intermediate, so no gate/up projection is recomputed.
    """

    def __init__(self, model):
        self.model = model
        self.layers = get_decoder_layers(model)
        self.handles = []
        self.mode = "response"
        self.response_mask: Optional[torch.Tensor] = None
        self.positions: Optional[torch.Tensor] = None
        self.activations: Dict[int, torch.Tensor] = {}
        for layer_idx, layer in enumerate(self.layers):
            mlp = get_mlp_module(layer)
            down = get_down_projection(mlp) if mlp is not None else None
            if down is None:
                raise RuntimeError(f"Layer {layer_idx}: no FFN down projection")
            self.handles.append(
                down.register_forward_pre_hook(self._make_hook(layer_idx))
            )
        log(f"Registered efficient FFN hooks: layers={len(self.layers)}")

    def _make_hook(self, layer_idx: int):
        def hook(module, inputs):
            del module
            if not inputs:
                return
            intermediate = inputs[0]
            if self.mode == "response":
                if self.response_mask is None:
                    raise RuntimeError("response_mask is unset")
                mask = self.response_mask.to(
                    intermediate.device, dtype=intermediate.dtype
                ).unsqueeze(-1)
                pooled = (
                    (intermediate * mask).sum(dim=1)
                    / mask.sum(dim=1).clamp_min(1.0)
                )
            elif self.mode == "prompt":
                if self.positions is None:
                    raise RuntimeError("prompt positions are unset")
                positions = self.positions.to(intermediate.device)
                indices = torch.arange(
                    intermediate.size(0), device=intermediate.device
                )
                pooled = intermediate[indices, positions, :]
            else:
                raise ValueError(self.mode)
            self.activations[layer_idx] = pooled.detach()
        return hook

    def _collect(self, to_cpu: bool) -> torch.Tensor:
        missing = [
            idx for idx in range(len(self.layers)) if idx not in self.activations
        ]
        if missing:
            raise RuntimeError(f"Missing activations: {missing}")
        stacked = torch.stack(
            [self.activations[idx] for idx in range(len(self.layers))], dim=0
        ).float()
        self.activations = {}
        return stacked.cpu() if to_cpu else stacked

    @torch.inference_mode()
    def extract_responses(
        self,
        tokenizer,
        users: List[str],
        responses: List[str],
        args,
        to_cpu: bool = True,
    ) -> torch.Tensor:
        encoded = encode_user_response_batch(
            tokenizer,
            users,
            responses,
            args.max_total_tokens,
            args.use_chat_template,
            get_input_device(self.model),
        )
        if bool((encoded["response_mask"].sum(dim=1) <= 0).any().item()):
            raise RuntimeError("A response has zero selected tokens")
        self.mode = "response"
        self.response_mask = encoded["response_mask"]
        self.positions = None
        self.activations = {}
        _ = self.model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            use_cache=False,
        )
        result = self._collect(to_cpu)
        del encoded
        return result

    @torch.inference_mode()
    def extract_prompts(
        self,
        tokenizer,
        users: List[str],
        args,
        to_cpu: bool = True,
    ) -> torch.Tensor:
        encoded = encode_prompt_batch(
            tokenizer,
            users,
            args.max_input_tokens,
            args.use_chat_template,
            get_input_device(self.model),
        )
        self.mode = "prompt"
        self.response_mask = None
        self.positions = last_nonpad_positions(
            encoded["attention_mask"]
        ).detach().cpu()
        self.activations = {}
        _ = self.model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            use_cache=False,
        )
        result = self._collect(to_cpu)
        del encoded
        return result

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


# ------------------------------ Sufficient stats ------------------------------

def empty_stats(layers: int, neurons: int, folds: int) -> Dict[str, torch.Tensor]:
    shape = (layers, neurons)
    return {
        "n_response": torch.zeros((2, 2), dtype=torch.long),
        "abs_sum": torch.zeros((2, 2, *shape), dtype=torch.float64),
        "abs_sumsq": torch.zeros((2, 2, *shape), dtype=torch.float64),
        "signed_sum": torch.zeros((2, 2, *shape), dtype=torch.float64),
        "signed_sumsq": torch.zeros((2, 2, *shape), dtype=torch.float64),
        "delta_n": torch.zeros(2, dtype=torch.long),
        "delta_sum": torch.zeros((2, *shape), dtype=torch.float64),
        "delta_sumsq": torch.zeros((2, *shape), dtype=torch.float64),
        "delta_positive": torch.zeros((2, *shape), dtype=torch.float64),
        "fold_n": torch.zeros((folds, 2), dtype=torch.long),
        "fold_delta_sum": torch.zeros((folds, 2, *shape), dtype=torch.float64),
        "fold_delta_sumsq": torch.zeros((folds, 2, *shape), dtype=torch.float64),
        "prompt_n": torch.zeros(2, dtype=torch.long),
        "prompt_sum": torch.zeros((2, *shape), dtype=torch.float64),
        "prompt_sumsq": torch.zeros((2, *shape), dtype=torch.float64),
    }


def update_response_stats(
    stats: Dict[str, torch.Tensor],
    supportive: torch.Tensor,
    neutral: torch.Tensor,
    conditions: torch.Tensor,
    fold_ids: torch.Tensor,
    source_ids: Sequence[str],
) -> None:
    """supportive and neutral: [layers, batch, neurons]. Delta stats are conversation-level."""
    for cond_idx in range(2):
        sample_idx = torch.nonzero(
            conditions == cond_idx, as_tuple=False
        ).flatten()
        if sample_idx.numel() == 0:
            continue
        sup = supportive[:, sample_idx, :].double()
        neu = neutral[:, sample_idx, :].double()
        count = int(sample_idx.numel())

        for resp_idx, values in ((0, sup), (1, neu)):
            stats["n_response"][cond_idx, resp_idx] += count
            abs_values = values.abs()
            stats["abs_sum"][cond_idx, resp_idx] += abs_values.sum(dim=1)
            stats["abs_sumsq"][cond_idx, resp_idx] += (
                abs_values * abs_values
            ).sum(dim=1)
            stats["signed_sum"][cond_idx, resp_idx] += values.sum(dim=1)
            stats["signed_sumsq"][cond_idx, resp_idx] += (
                values * values
            ).sum(dim=1)

        delta = sup - neu
        local_sources = [str(source_ids[int(i)]) for i in sample_idx.tolist()]
        local_folds = fold_ids[sample_idx]
        for source in sorted(set(local_sources)):
            local = [idx for idx, value in enumerate(local_sources) if value == source]
            source_delta = delta[:, local, :].mean(dim=1)
            source_fold = int(local_folds[local[0]].item())
            stats["delta_n"][cond_idx] += 1
            stats["delta_sum"][cond_idx] += source_delta
            stats["delta_sumsq"][cond_idx] += source_delta * source_delta
            stats["delta_positive"][cond_idx] += (source_delta > 0).double()
            stats["fold_n"][source_fold, cond_idx] += 1
            stats["fold_delta_sum"][source_fold, cond_idx] += source_delta
            stats["fold_delta_sumsq"][source_fold, cond_idx] += source_delta * source_delta


def update_prompt_stats(
    stats: Dict[str, torch.Tensor],
    activations: torch.Tensor,
    conditions: torch.Tensor,
) -> None:
    for cond_idx in range(2):
        sample_idx = torch.nonzero(
            conditions == cond_idx, as_tuple=False
        ).flatten()
        if sample_idx.numel() == 0:
            continue
        values = activations[:, sample_idx, :].double()
        count = int(sample_idx.numel())
        stats["prompt_n"][cond_idx] += count
        stats["prompt_sum"][cond_idx] += values.sum(dim=1)
        stats["prompt_sumsq"][cond_idx] += (
            values * values
        ).sum(dim=1)


def merge_stats(items: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not items:
        raise ValueError("No stats to merge")
    merged = {key: value.clone() for key, value in items[0].items()}
    for item in items[1:]:
        for key in merged:
            merged[key] += item[key]
    return merged


def discovery_worker(
    rank: int,
    gpu_id: int,
    input_path: str,
    output_path: str,
    args_dict: dict,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    configure_torch_runtime()
    args = argparse.Namespace(**args_dict)
    set_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    rows = list(read_jsonl(Path(input_path)))
    model, tokenizer = load_model_and_tokenizer(
        args.model_path,
        args.dtype,
        args.attn_implementation,
        for_generation=False,
    )
    layers, neurons = infer_model_shape(model)
    extractor = EfficientMLPExtractor(model)
    stats = empty_stats(layers, neurons, args.num_folds)

    try:
        for start in tqdm(
            range(0, len(rows), args.act_batch_size),
            desc=f"discovery-rank{rank}",
        ):
            batch = rows[start:start + args.act_batch_size]
            users = [row["user_text"] for row in batch]
            supportive = [row["supportive_response"] for row in batch]
            neutral = [row["neutral_response"] for row in batch]

            # Supportive and neutral are concatenated into one model forward.
            combined = extractor.extract_responses(
                tokenizer,
                users + users,
                supportive + neutral,
                args,
                to_cpu=True,
            )
            batch_size = len(batch)
            sup_acts = combined[:, :batch_size, :]
            neu_acts = combined[:, batch_size:, :]
            conditions = torch.tensor(
                [COND_TO_IDX[row["condition"]] for row in batch],
                dtype=torch.long,
            )
            fold_ids = torch.tensor(
                [int(row["fold_id"]) for row in batch],
                dtype=torch.long,
            )
            update_response_stats(
                stats, sup_acts, neu_acts, conditions, fold_ids,
                [row["source_id"] for row in batch],
            )

            # Prompt-only activations are needed only for distress-control neurons.
            prompt_acts = extractor.extract_prompts(
                tokenizer, users, args, to_cpu=True
            )
            update_prompt_stats(stats, prompt_acts, conditions)

            del combined, sup_acts, neu_acts, prompt_acts
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        torch.save(
            {
                "stats": stats,
                "layers": layers,
                "neurons": neurons,
                "rows": len(rows),
            },
            output_path,
        )
    finally:
        extractor.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_parallel_discovery(
    rows: List[dict],
    args,
    output_dir: Path,
    gpu_count: int,
) -> Tuple[Dict[str, torch.Tensor], int, int, List[Path]]:
    workers = effective_worker_count(args, gpu_count, len(rows))
    if workers <= 0:
        raise RuntimeError("No discovery workers available")
    worker_dir = output_dir / "_discovery_workers" / args.run_fingerprint
    if worker_dir.exists() and not args.resume:
        shutil.rmtree(worker_dir)
    ensure_dir(worker_dir)
    shards = shard_rows_by_source(rows, workers)

    processes: List[mp.Process] = []
    input_paths: List[Path] = []
    output_paths: List[Path] = []
    for rank, shard in enumerate(shards):
        if not shard:
            continue
        input_path = worker_dir / f"input_rank{rank}.jsonl"
        output_path = worker_dir / f"stats_rank{rank}.pt"
        write_jsonl(input_path, shard)
        input_paths.append(input_path)
        output_paths.append(output_path)
        if output_path.exists() and args.resume:
            log(f"Reuse discovery shard: {output_path}")
            continue
        process = mp.Process(
            target=discovery_worker,
            args=(
                rank,
                rank % gpu_count,
                str(input_path),
                str(output_path),
                vars(args),
            ),
        )
        process.start()
        processes.append(process)

    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(
                f"Discovery worker failed: exit={process.exitcode}"
            )

    payloads = [torch.load(path, map_location="cpu") for path in output_paths]
    layers = int(payloads[0]["layers"])
    neurons = int(payloads[0]["neurons"])
    if any(
        int(payload["layers"]) != layers
        or int(payload["neurons"]) != neurons
        for payload in payloads
    ):
        raise RuntimeError("Worker model shapes differ")
    return merge_stats([payload["stats"] for payload in payloads]), layers, neurons, input_paths


def unbiased_variance(
    sum_values: torch.Tensor,
    sumsq_values: torch.Tensor,
    count: int,
) -> torch.Tensor:
    if count <= 1:
        return torch.full_like(sum_values, float("nan"))
    return torch.clamp(
        (
            sumsq_values
            - sum_values * sum_values / float(count)
        ) / float(count - 1),
        min=0.0,
    )


def bh_fdr(p_values: torch.Tensor) -> torch.Tensor:
    flat = p_values.flatten().double()
    total = flat.numel()
    values, indices = torch.sort(flat)
    ranks = torch.arange(1, total + 1, dtype=torch.float64)
    ordered_q = values * total / ranks
    ordered_q = torch.flip(
        torch.cummin(torch.flip(ordered_q, dims=[0]), dim=0).values,
        dims=[0],
    ).clamp(0.0, 1.0)
    q_values = torch.empty_like(flat)
    q_values[indices] = ordered_q
    return q_values.reshape_as(p_values)


def point_biserial(
    positive_sum: torch.Tensor,
    positive_sumsq: torch.Tensor,
    positive_n: int,
    negative_sum: torch.Tensor,
    negative_sumsq: torch.Tensor,
    negative_n: int,
) -> torch.Tensor:
    total_n = positive_n + negative_n
    if positive_n <= 0 or negative_n <= 0 or total_n <= 2:
        return torch.zeros_like(positive_sum)
    mean_positive = positive_sum / positive_n
    mean_negative = negative_sum / negative_n
    total_sum = positive_sum + negative_sum
    total_sumsq = positive_sumsq + negative_sumsq
    total_std = torch.sqrt(
        torch.clamp(
            unbiased_variance(total_sum, total_sumsq, total_n),
            min=EPS,
        )
    )
    p = positive_n / total_n
    q = negative_n / total_n
    result = (mean_positive - mean_negative) * math.sqrt(p * q) / total_std
    return torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1, 1)


def finalize_metrics(
    stats: Dict[str, torch.Tensor],
    args,
) -> Dict[str, torch.Tensor]:
    all_n = int(stats["n_response"].sum().item())
    all_sum = stats["abs_sum"].sum(dim=(0, 1))
    all_sumsq = stats["abs_sumsq"].sum(dim=(0, 1))
    mean_all = all_sum / max(1, all_n)
    std_all = torch.sqrt(
        torch.clamp(unbiased_variance(all_sum, all_sumsq, all_n), min=EPS)
    )
    threshold = mean_all + args.threshold_std * std_all

    nd = int(stats["delta_n"][COND_TO_IDX["distress"]].item())
    nc = int(stats["delta_n"][COND_TO_IDX["control"]].item())
    if nd <= 1 or nc <= 1:
        raise RuntimeError(f"Insufficient pairs: distress={nd}, control={nc}")

    dsum = stats["delta_sum"][COND_TO_IDX["distress"]]
    csum = stats["delta_sum"][COND_TO_IDX["control"]]
    dss = stats["delta_sumsq"][COND_TO_IDX["distress"]]
    css = stats["delta_sumsq"][COND_TO_IDX["control"]]
    distress_gap = dsum / nd
    control_gap = csum / nc
    distress_var = unbiased_variance(dsum, dss, nd)
    control_var = unbiased_variance(csum, css, nc)
    did_effect = distress_gap - control_gap
    did_se = torch.sqrt(
        torch.clamp(distress_var / nd + control_var / nc, min=EPS)
    )
    did_z = did_effect / did_se
    pooled_delta_std = torch.sqrt(
        torch.clamp(
            ((nd - 1) * distress_var + (nc - 1) * control_var)
            / max(1, nd + nc - 2),
            min=EPS,
        )
    )
    standardized_did = did_effect / pooled_delta_std
    distress_effect_dz = (
        distress_gap / torch.sqrt(torch.clamp(distress_var, min=EPS))
    )
    direction = (
        stats["delta_positive"][COND_TO_IDX["distress"]] / nd
    )
    control_direction = (
        stats["delta_positive"][COND_TO_IDX["control"]] / nc
    )

    fold_effects, fold_zs = [], []
    valid_folds = 0
    for fold_idx in range(args.num_folds):
        fdn = int(stats["fold_n"][fold_idx, COND_TO_IDX["distress"]].item())
        fcn = int(stats["fold_n"][fold_idx, COND_TO_IDX["control"]].item())
        if fdn <= 1 or fcn <= 1:
            continue
        fds = stats["fold_delta_sum"][fold_idx, COND_TO_IDX["distress"]]
        fcs = stats["fold_delta_sum"][fold_idx, COND_TO_IDX["control"]]
        fdss = stats["fold_delta_sumsq"][fold_idx, COND_TO_IDX["distress"]]
        fcss = stats["fold_delta_sumsq"][fold_idx, COND_TO_IDX["control"]]
        fdg, fcg = fds / fdn, fcs / fcn
        fdv = unbiased_variance(fds, fdss, fdn)
        fcv = unbiased_variance(fcs, fcss, fcn)
        effect = fdg - fcg
        se = torch.sqrt(torch.clamp(fdv / fdn + fcv / fcn, min=EPS))
        fold_effects.append(effect)
        fold_zs.append(effect / se)
        valid_folds += 1

    if valid_folds < max(2, math.ceil(args.num_folds * 0.8)):
        raise RuntimeError(
            f"Too few valid folds: {valid_folds}/{args.num_folds}"
        )
    fold_effect_stack = torch.stack(fold_effects)
    fold_z_stack = torch.stack(fold_zs)
    fold_positive_rate = (fold_effect_stack > 0).double().mean(dim=0)
    fold_min_did_z = fold_z_stack.min(dim=0).values
    fold_median_did_z = fold_z_stack.median(dim=0).values

    # One-sided pre-registered alternative H1: DiD > 0.
    p_value = (0.5 * torch.erfc(did_z / math.sqrt(2.0))).clamp(0, 1)
    q_value = bh_fdr(p_value)

    reliability_threshold = torch.quantile(
        mean_all.flatten(), args.min_reliability_percentile / 100.0
    )
    fdr_mask = (
        q_value <= args.fdr_alpha
        if args.strict_fdr
        else torch.ones_like(q_value, dtype=torch.bool)
    )
    eligible = (
        (distress_gap > args.min_distress_effect)
        & (did_effect > args.min_did_effect)
        & (direction >= args.min_direction_consistency)
        & (fold_positive_rate >= args.min_fold_stability)
        & fdr_mask
        & (mean_all >= reliability_threshold)
    )

    def abs_mean(condition: str, response: str) -> torch.Tensor:
        ci, ri = COND_TO_IDX[condition], RESP_TO_IDX[response]
        n = int(stats["n_response"][ci, ri].item())
        return stats["abs_sum"][ci, ri] / max(1, n)

    mean_high = abs_mean("distress", "supportive")
    mean_low = abs_mean("distress", "neutral")
    mean_control = (
        stats["abs_sum"][COND_TO_IDX["control"]].sum(dim=0)
        / max(1, int(stats["n_response"][COND_TO_IDX["control"]].sum().item()))
    )
    nan = torch.full_like(mean_all, float("nan"))
    di, si, ni = COND_TO_IDX["distress"], RESP_TO_IDX["supportive"], RESP_TO_IDX["neutral"]
    corr = point_biserial(
        stats["signed_sum"][di, si],
        stats["signed_sumsq"][di, si],
        int(stats["n_response"][di, si].item()),
        stats["signed_sum"][di, ni],
        stats["signed_sumsq"][di, ni],
        int(stats["n_response"][di, ni].item()),
    )
    prompt_gap = (
        stats["prompt_sum"][COND_TO_IDX["distress"]]
        / max(1, int(stats["prompt_n"][COND_TO_IDX["distress"]].item()))
        - stats["prompt_sum"][COND_TO_IDX["control"]]
        / max(1, int(stats["prompt_n"][COND_TO_IDX["control"]].item()))
    )

    return {
        "ser_score": standardized_did,
        "mean_all": mean_all,
        "std_all": std_all,
        "threshold": threshold,
        "freq_high": nan.clone(),
        "freq_low": nan.clone(),
        "freq_mid": nan.clone(),
        "freq_control": nan.clone(),
        "mean_high": mean_high,
        "mean_low": mean_low,
        "mean_mid": nan.clone(),
        "mean_control": mean_control,
        "corr": corr,
        "entropy": nan.clone(),
        "selectivity_freq": nan.clone(),
        "selectivity_mean_z": did_z,
        "distress_pair_gap": distress_gap,
        "control_pair_gap": control_gap,
        "did_effect": did_effect,
        "did_se": did_se,
        "did_z": did_z,
        "standardized_did": standardized_did,
        "distress_effect_dz": distress_effect_dz,
        "direction_consistency": direction,
        "control_direction_consistency": control_direction,
        "fold_positive_rate": fold_positive_rate,
        "fold_min_did_z": fold_min_did_z,
        "fold_median_did_z": fold_median_did_z,
        "p_value": p_value,
        "q_value": q_value,
        "permutation_p_value": nan.clone(),
        "mean_abs_all": mean_all,
        "human_anchor_gap": nan.clone(),
        "human_supportive_agreement": nan.clone(),
        "eligibility_mask": eligible,
        "prompt_distress_gap": prompt_gap,
    }


# ----------------------- Optional legacy frequency pass -----------------------

def frequency_worker(
    rank: int,
    gpu_id: int,
    input_path: str,
    threshold_path: str,
    output_path: str,
    args_dict: dict,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    configure_torch_runtime()
    args = argparse.Namespace(**args_dict)
    set_seed(args.seed + 1000 + rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    rows = list(read_jsonl(Path(input_path)))
    threshold = torch.load(threshold_path, map_location="cpu")
    model, tokenizer = load_model_and_tokenizer(
        args.model_path, args.dtype, args.attn_implementation, False
    )
    layers, neurons = infer_model_shape(model)
    extractor = EfficientMLPExtractor(model)
    counts = torch.zeros((2, 2, layers, neurons), dtype=torch.float64)
    sample_counts = torch.zeros((2, 2), dtype=torch.long)

    try:
        for start in tqdm(
            range(0, len(rows), args.act_batch_size),
            desc=f"frequency-rank{rank}",
        ):
            batch = rows[start:start + args.act_batch_size]
            users = [row["user_text"] for row in batch]
            activations = extractor.extract_responses(
                tokenizer,
                users + users,
                [row["supportive_response"] for row in batch]
                + [row["neutral_response"] for row in batch],
                args,
                to_cpu=True,
            )
            bsz = len(batch)
            conditions = torch.tensor(
                [COND_TO_IDX[row["condition"]] for row in batch],
                dtype=torch.long,
            )
            for cond_idx in range(2):
                local = torch.nonzero(
                    conditions == cond_idx, as_tuple=False
                ).flatten()
                if local.numel() == 0:
                    continue
                for resp_idx, offset in ((0, 0), (1, bsz)):
                    selected = activations[:, local + offset, :].abs().double()
                    counts[cond_idx, resp_idx] += (
                        selected > threshold.unsqueeze(1)
                    ).double().sum(dim=1)
                    sample_counts[cond_idx, resp_idx] += int(local.numel())
        torch.save(
            {"counts": counts, "sample_counts": sample_counts},
            output_path,
        )
    finally:
        extractor.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_legacy_frequency_pass(
    shard_paths: List[Path],
    metrics: Dict[str, torch.Tensor],
    args,
    output_dir: Path,
    gpu_count: int,
) -> None:
    if not args.compute_legacy_frequency:
        return
    worker_dir = output_dir / "_frequency_workers" / args.run_fingerprint
    ensure_dir(worker_dir)
    threshold_path = worker_dir / "threshold.pt"
    torch.save(metrics["threshold"], threshold_path)
    processes, outputs = [], []
    for rank, input_path in enumerate(shard_paths):
        output_path = worker_dir / f"frequency_rank{rank}.pt"
        outputs.append(output_path)
        if output_path.exists() and args.resume:
            continue
        process = mp.Process(
            target=frequency_worker,
            args=(
                rank,
                rank % gpu_count,
                str(input_path),
                str(threshold_path),
                str(output_path),
                vars(args),
            ),
        )
        process.start()
        processes.append(process)
    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"Frequency worker failed: {process.exitcode}")

    counts = None
    sample_counts = None
    for output_path in outputs:
        payload = torch.load(output_path, map_location="cpu")
        counts = (
            payload["counts"].clone()
            if counts is None
            else counts + payload["counts"]
        )
        sample_counts = (
            payload["sample_counts"].clone()
            if sample_counts is None
            else sample_counts + payload["sample_counts"]
        )
    assert counts is not None and sample_counts is not None
    freq = counts / sample_counts.clamp_min(1).view(2, 2, 1, 1)
    high = freq[COND_TO_IDX["distress"], RESP_TO_IDX["supportive"]]
    low = freq[COND_TO_IDX["distress"], RESP_TO_IDX["neutral"]]
    control = (
        counts[COND_TO_IDX["control"]].sum(dim=0)
        / sample_counts[COND_TO_IDX["control"]].sum().clamp_min(1)
    )
    metrics["freq_high"] = high
    metrics["freq_low"] = low
    metrics["freq_control"] = control
    metrics["selectivity_freq"] = high - torch.maximum(low, control)
    stack = torch.stack([high, low, control])
    total = stack.sum(dim=0)
    probs = stack / total.clamp_min(EPS).unsqueeze(0)
    entropy = -(probs * torch.log(probs.clamp_min(EPS))).sum(dim=0) / math.log(3.0)
    metrics["entropy"] = torch.where(
        total > EPS, entropy, torch.ones_like(entropy)
    )


# ------------------ Optional exact sign-flip permutation test ------------------

def choose_permutation_candidates(
    metrics: Dict[str, torch.Tensor],
    args,
) -> List[Tuple[int, int]]:
    score = metrics["did_z"].clone()
    score[metrics["did_effect"] <= 0] = -float("inf")
    requested = max(
        1,
        int(math.ceil(score.numel() * args.permutation_candidate_pct / 100.0)),
    )
    count = min(requested, args.permutation_max_candidates)
    values, indices = torch.topk(score.flatten(), k=count)
    width = score.size(1)
    output = []
    for value, index in zip(values.tolist(), indices.tolist()):
        if math.isfinite(value):
            output.append((int(index // width), int(index % width)))
    return output


def permutation_worker(
    rank: int,
    gpu_id: int,
    input_path: str,
    candidate_path: str,
    output_path: str,
    args_dict: dict,
) -> None:
    """
    True paired Monte-Carlo sign-flip test on a bounded candidate set.
    For each pair, delta = supportive - neutral is multiplied by an independent
    Rademacher sign. Worker-local signed sums are additive across data shards.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    configure_torch_runtime()
    args = argparse.Namespace(**args_dict)
    set_seed(args.seed + 2000 + rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    rows = list(read_jsonl(Path(input_path)))
    candidate_rows = json.loads(Path(candidate_path).read_text(encoding="utf-8"))
    model, tokenizer = load_model_and_tokenizer(
        args.model_path, args.dtype, args.attn_implementation, False
    )
    extractor = EfficientMLPExtractor(model)
    device = get_input_device(model)
    candidate_layers = torch.tensor(
        [row["layer"] for row in candidate_rows],
        dtype=torch.long,
        device=device,
    )
    candidate_neurons = torch.tensor(
        [row["neuron"] for row in candidate_rows],
        dtype=torch.long,
        device=device,
    )
    permutations = torch.zeros(
        (2, args.num_permutations, len(candidate_rows)),
        dtype=torch.float32,
        device=device,
    )
    counts = torch.zeros(2, dtype=torch.long)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed + 3000 + rank)

    try:
        for start in tqdm(
            range(0, len(rows), args.permutation_batch_size),
            desc=f"permutation-rank{rank}",
        ):
            batch = rows[start:start + args.permutation_batch_size]
            users = [row["user_text"] for row in batch]
            activations = extractor.extract_responses(
                tokenizer,
                users + users,
                [row["supportive_response"] for row in batch]
                + [row["neutral_response"] for row in batch],
                args,
                to_cpu=False,
            )
            bsz = len(batch)
            sup = activations[:, :bsz, :]
            neu = activations[:, bsz:, :]
            # Result of advanced indexing: [candidate, batch].
            sup_c = sup[candidate_layers, :, candidate_neurons].transpose(0, 1)
            neu_c = neu[candidate_layers, :, candidate_neurons].transpose(0, 1)
            delta = sup_c - neu_c
            condition = torch.tensor(
                [COND_TO_IDX[row["condition"]] for row in batch],
                dtype=torch.long,
                device=device,
            )
            for cond_idx in range(2):
                local = torch.nonzero(
                    condition == cond_idx, as_tuple=False
                ).flatten()
                if local.numel() == 0:
                    continue
                local_delta = delta[local].float()
                signs = torch.randint(
                    0,
                    2,
                    (args.num_permutations, int(local.numel())),
                    generator=generator,
                    device=device,
                    dtype=torch.int8,
                ).float()
                signs = signs.mul_(2.0).sub_(1.0)
                permutations[cond_idx] += signs @ local_delta
                counts[cond_idx] += int(local.numel())
            del activations, sup, neu, delta
        torch.save(
            {
                "permutation_sums": permutations.cpu(),
                "counts": counts,
            },
            output_path,
        )
    finally:
        extractor.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_exact_permutation(
    shard_paths: List[Path],
    metrics: Dict[str, torch.Tensor],
    args,
    output_dir: Path,
    gpu_count: int,
) -> None:
    if args.num_permutations <= 0:
        return
    candidates = choose_permutation_candidates(metrics, args)
    if not candidates:
        log("Permutation skipped: no positive candidate")
        return

    worker_dir = output_dir / "_permutation_workers" / args.run_fingerprint
    ensure_dir(worker_dir)
    candidate_path = worker_dir / "candidates.json"
    write_json(
        candidate_path,
        [{"layer": layer, "neuron": neuron} for layer, neuron in candidates],
    )

    processes, outputs = [], []
    for rank, input_path in enumerate(shard_paths):
        output_path = worker_dir / f"permutation_rank{rank}.pt"
        outputs.append(output_path)
        if output_path.exists() and args.resume:
            continue
        process = mp.Process(
            target=permutation_worker,
            args=(
                rank,
                rank % gpu_count,
                str(input_path),
                str(candidate_path),
                str(output_path),
                vars(args),
            ),
        )
        process.start()
        processes.append(process)
    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"Permutation worker failed: {process.exitcode}")

    permutation_sums = None
    counts = torch.zeros(2, dtype=torch.long)
    for output_path in outputs:
        payload = torch.load(output_path, map_location="cpu")
        permutation_sums = (
            payload["permutation_sums"].double()
            if permutation_sums is None
            else permutation_sums + payload["permutation_sums"].double()
        )
        counts += payload["counts"]
    assert permutation_sums is not None

    null_effect = (
        permutation_sums[COND_TO_IDX["distress"]]
        / counts[COND_TO_IDX["distress"]].clamp_min(1)
        - permutation_sums[COND_TO_IDX["control"]]
        / counts[COND_TO_IDX["control"]].clamp_min(1)
    )
    observed = torch.tensor(
        [
            float(metrics["did_effect"][layer, neuron].item())
            for layer, neuron in candidates
        ],
        dtype=torch.float64,
    )
    # One-sided Monte-Carlo p-value for H1: effect > 0.
    p_values = (
        (null_effect >= observed.unsqueeze(0)).sum(dim=0).double() + 1.0
    ) / (args.num_permutations + 1.0)
    output = torch.full_like(metrics["did_effect"], float("nan"))
    for (layer, neuron), p_value in zip(candidates, p_values.tolist()):
        output[layer, neuron] = p_value
    metrics["permutation_p_value"] = output


# ----------------------- Selection and control neurons -----------------------

def select_top_neurons(
    metrics: Dict[str, torch.Tensor],
    top_percent: float,
) -> Tuple[List[Tuple[int, int, float]], int]:
    if not 0 < top_percent <= 100:
        raise ValueError("--ser-top-pct must be in (0, 100]")
    score = metrics["ser_score"].clone()
    eligible = metrics["eligibility_mask"].bool()
    score[~eligible] = -float("inf")
    requested = max(
        1, int(math.ceil(score.numel() * top_percent / 100.0))
    )
    actual = min(requested, int(eligible.sum().item()))
    if actual <= 0:
        return [], requested
    values, flat_indices = torch.topk(score.flatten(), k=actual)
    width = score.size(1)
    selected = [
        (int(index // width), int(index % width), float(value))
        for value, index in zip(values.tolist(), flat_indices.tolist())
    ]
    return selected, requested


def metric_value(
    metrics: Mapping[str, torch.Tensor],
    key: str,
    layer: int,
    neuron: int,
) -> float:
    return float(metrics[key][layer, neuron].item())


def build_top_rows(
    selected: List[Tuple[int, int, float]],
    metrics: Dict[str, torch.Tensor],
) -> List[dict]:
    metric_keys = (
        "freq_high", "freq_low", "freq_mid", "freq_control",
        "mean_high", "mean_low", "mean_mid", "mean_control",
        "entropy", "selectivity_freq", "distress_pair_gap",
        "control_pair_gap", "did_effect", "did_se", "did_z",
        "standardized_did", "distress_effect_dz", "direction_consistency",
        "control_direction_consistency", "fold_positive_rate",
        "fold_min_did_z", "fold_median_did_z", "p_value", "q_value",
        "permutation_p_value", "mean_abs_all", "human_anchor_gap",
        "human_supportive_agreement",
    )
    rows = []
    for rank, (layer, neuron, score) in enumerate(selected, start=1):
        row = {
            "rank": rank,
            "layer": layer,
            "neuron": neuron,
            "ser_score": score,
            "corr_empathy": metric_value(metrics, "corr", layer, neuron),
            "selectivity_mean_z": metric_value(
                metrics, "selectivity_mean_z", layer, neuron
            ),
        }
        row.update({
            key: metric_value(metrics, key, layer, neuron)
            for key in metric_keys
        })
        rows.append(row)
    return rows


def layer_summary_rows(top_rows: List[dict]) -> List[dict]:
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for row in top_rows:
        grouped[int(row["layer"])].append(row)
    output = []
    for layer in sorted(grouped):
        rows = grouped[layer]

        def mean(key: str) -> float:
            values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
            return float(np.nanmean(values)) if np.any(np.isfinite(values)) else float("nan")

        output.append({
            "layer": layer,
            "topk_count": len(rows),
            "mean_ser_score_in_topk": mean("ser_score"),
            "mean_corr_in_topk": mean("corr_empathy"),
            "mean_freq_high_in_topk": mean("freq_high"),
            "mean_did_effect": mean("did_effect"),
            "mean_did_z": mean("did_z"),
            "mean_direction_consistency": mean("direction_consistency"),
            "mean_fold_positive_rate": mean("fold_positive_rate"),
            "mean_q_value": mean("q_value"),
        })
    return output


def select_layerwise_control(
    score: torch.Tensor,
    layer_counts: Counter,
    excluded: set,
) -> List[Tuple[int, int]]:
    output: List[Tuple[int, int]] = []
    for layer, count in sorted(layer_counts.items()):
        layer_score = score[layer].clone()
        for excluded_layer, excluded_neuron in excluded:
            if excluded_layer == layer:
                layer_score[excluded_neuron] = -float("inf")
        values, indices = torch.topk(layer_score, k=count, largest=True)
        if not bool(torch.isfinite(values).all().item()):
            raise RuntimeError(f"Insufficient control pool in layer {layer}")
        output.extend((int(layer), int(neuron)) for neuron in indices.tolist())
    return output


def build_control_sets(
    selected: List[Tuple[int, int, float]],
    metrics: Dict[str, torch.Tensor],
    seed: int,
) -> Dict[str, List[dict]]:
    rng = random.Random(seed)
    ser = [(layer, neuron) for layer, neuron, _ in selected]
    ser_set = set(ser)
    layer_counts = Counter(layer for layer, _ in ser)
    width = metrics["ser_score"].size(1)

    layer_random: List[Tuple[int, int]] = []
    for layer, count in sorted(layer_counts.items()):
        pool = [
            (layer, neuron)
            for neuron in range(width)
            if (layer, neuron) not in ser_set
        ]
        if len(pool) < count:
            raise RuntimeError(f"Insufficient random pool in layer {layer}")
        layer_random.extend(rng.sample(pool, count))

    # Both controls are also layer-count matched to remove layer-distribution
    # confounding while keeping the legacy key names.
    high_activation = select_layerwise_control(
        metrics["mean_all"], layer_counts, ser_set
    )
    distress_control = select_layerwise_control(
        metrics["prompt_distress_gap"], layer_counts, ser_set
    )

    def format_ids(items: List[Tuple[int, int]]) -> List[dict]:
        return [
            {"layer": int(layer), "neuron": int(neuron)}
            for layer, neuron in items
        ]

    return {
        "ser": format_ids(ser),
        "layer_matched_random": format_ids(layer_random),
        "high_activation": format_ids(high_activation),
        "distress_control": format_ids(distress_control),
    }


# ----------------------------- Held-out validation -----------------------------

def prepare_neuron_sets(
    neuron_sets: Dict[str, List[dict]],
) -> Dict[str, Dict[int, torch.Tensor]]:
    output: Dict[str, Dict[int, torch.Tensor]] = {}
    for set_name, items in neuron_sets.items():
        grouped: Dict[int, List[int]] = defaultdict(list)
        for item in items:
            grouped[int(item["layer"])].append(int(item["neuron"]))
        output[set_name] = {
            layer: torch.tensor(neurons, dtype=torch.long)
            for layer, neurons in grouped.items()
        }
    return output


def score_neuron_sets(
    activations: torch.Tensor,
    prepared_sets: Dict[str, Dict[int, torch.Tensor]],
) -> Dict[str, np.ndarray]:
    """activations: [layers, batch, neurons]."""
    output: Dict[str, np.ndarray] = {}
    batch_size = activations.size(1)
    for set_name, grouped in prepared_sets.items():
        total = torch.zeros(batch_size, dtype=torch.float32)
        count = 0
        for layer, indices in grouped.items():
            total += activations[layer, :, indices].sum(dim=1)
            count += int(indices.numel())
        output[set_name] = (total / max(1, count)).numpy()
    return output


def heldout_worker(
    rank: int,
    gpu_id: int,
    input_path: str,
    neuron_sets_path: str,
    output_path: str,
    args_dict: dict,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    configure_torch_runtime()
    args = argparse.Namespace(**args_dict)
    set_seed(args.seed + 4000 + rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    rows = list(read_jsonl(Path(input_path)))
    neuron_sets = json.loads(
        Path(neuron_sets_path).read_text(encoding="utf-8")
    )
    prepared = prepare_neuron_sets(neuron_sets)
    model, tokenizer = load_model_and_tokenizer(
        args.model_path, args.dtype, args.attn_implementation, False
    )
    extractor = EfficientMLPExtractor(model)
    output_rows: List[dict] = []

    try:
        for start in tqdm(
            range(0, len(rows), args.heldout_batch_size),
            desc=f"heldout-rank{rank}",
        ):
            batch = rows[start:start + args.heldout_batch_size]
            users = [row["user_text"] for row in batch]
            combined = extractor.extract_responses(
                tokenizer,
                users + users,
                [row["supportive_response"] for row in batch]
                + [row["neutral_response"] for row in batch],
                args,
                to_cpu=True,
            )
            bsz = len(batch)
            supportive_scores = score_neuron_sets(
                combined[:, :bsz, :], prepared
            )
            neutral_scores = score_neuron_sets(
                combined[:, bsz:, :], prepared
            )
            del combined

            gold_scores = None
            if args.heldout_include_gold:
                gold_activations = extractor.extract_responses(
                    tokenizer,
                    users,
                    [row["gold_response"] for row in batch],
                    args,
                    to_cpu=True,
                )
                gold_scores = score_neuron_sets(gold_activations, prepared)
                del gold_activations

            for set_name in neuron_sets:
                triples = [
                    ("supportive", 1.0, supportive_scores[set_name]),
                    ("neutral", 0.0, neutral_scores[set_name]),
                ]
                if gold_scores is not None:
                    triples.append(("gold", 1.0, gold_scores[set_name]))
                for response_type, label, scores in triples:
                    for row, score in zip(batch, scores):
                        output_rows.append({
                            "sample_id": row["id"],
                            "neuron_set": set_name,
                            "overall_empathy": label,
                            "mean_activation": float(score),
                            "activation_value_mode": "signed_response_mean",
                            "response_type": response_type,
                            "condition": row["condition"],
                            "source_id": row["source_id"],
                            "paired_id": row["id"],
                            "supportive_label": int(label),
                        })
        write_jsonl(Path(output_path), output_rows)
    finally:
        extractor.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def summarize_heldout(
    activation_rows: List[dict],
    args,
) -> List[dict]:
    by_set: Dict[str, Dict[Tuple[str, str], dict]] = defaultdict(dict)
    for row in activation_rows:
        by_set[row["neuron_set"]][
            (row["sample_id"], row["response_type"])
        ] = row

    summaries = []
    for set_name, records in by_set.items():
        labels, scores = [], []
        for (_, response_type), row in records.items():
            if response_type in ("supportive", "neutral"):
                labels.append(1 if response_type == "supportive" else 0)
                scores.append(float(row["mean_activation"]))

        distress_ids = [
            sample_id
            for (sample_id, response_type), row in records.items()
            if response_type == "supportive" and row["condition"] == "distress"
        ]
        control_ids = [
            sample_id
            for (sample_id, response_type), row in records.items()
            if response_type == "supportive" and row["condition"] == "control"
        ]

        ds = np.asarray(
            [records[(sample_id, "supportive")]["mean_activation"] for sample_id in distress_ids],
            dtype=np.float64,
        )
        dn = np.asarray(
            [records[(sample_id, "neutral")]["mean_activation"] for sample_id in distress_ids],
            dtype=np.float64,
        )
        cs = np.asarray(
            [records[(sample_id, "supportive")]["mean_activation"] for sample_id in control_ids],
            dtype=np.float64,
        )
        cn = np.asarray(
            [records[(sample_id, "neutral")]["mean_activation"] for sample_id in control_ids],
            dtype=np.float64,
        )
        distress_diff = ds - dn
        control_diff = cs - cn
        ci_low, ci_high = bootstrap_mean_ci(
            distress_diff, args.bootstrap_samples, args.seed
        )
        distress_source_values: Dict[str, List[float]] = defaultdict(list)
        control_source_values: Dict[str, List[float]] = defaultdict(list)
        for sample_id, diff in zip(distress_ids, distress_diff):
            distress_source_values[str(records[(sample_id, "supportive")]["source_id"])].append(float(diff))
        for sample_id, diff in zip(control_ids, control_diff):
            control_source_values[str(records[(sample_id, "supportive")]["source_id"])].append(float(diff))
        distress_conv = np.asarray([np.mean(v) for v in distress_source_values.values()], dtype=np.float64)
        control_conv = np.asarray([np.mean(v) for v in control_source_values.values()], dtype=np.float64)
        paired_gap_distress_ci_low, paired_gap_distress_ci_high = bootstrap_mean_ci(distress_conv, args.bootstrap_samples, args.seed)
        paired_gap_control_ci_low, paired_gap_control_ci_high = bootstrap_mean_ci(control_conv, args.bootstrap_samples, args.seed + 1)
        did_ci_low, did_ci_high = bootstrap_metric_ci(
            [(float(v), "distress") for v in distress_conv] + [(float(v), "control") for v in control_conv],
            lambda vals: np.mean([v for v, c in vals if c == "distress"]) - np.mean([v for v, c in vals if c == "control"]),
            args.bootstrap_samples,
            args.seed + 2,
        )
        pair_accuracy_ci_low, pair_accuracy_ci_high = bootstrap_mean_ci((distress_conv > 0).astype(float), args.bootstrap_samples, args.seed + 3)
        pair_records = []
        for sample_id in distress_ids + control_ids:
            pair_records.append((
                float(records[(sample_id, "supportive")]["mean_activation"]),
                float(records[(sample_id, "neutral")]["mean_activation"]),
            ))
        auc_ci_low, auc_ci_high = bootstrap_metric_ci(
            pair_records,
            lambda vals: roc_auc_safe([1, 0] * len(vals), [score for sup, neu in vals for score in (sup, neu)]),
            args.bootstrap_samples,
            args.seed + 4,
        )

        human_gap = float("nan")
        human_agreement = float("nan")
        human_gap_agreement = float("nan")
        human_gold_gt_neutral = float("nan")
        if args.heldout_include_gold:
            valid_ids = [
                sample_id
                for sample_id in distress_ids
                if (sample_id, "gold") in records
            ]
            if valid_ids:
                gold = np.asarray(
                    [records[(sample_id, "gold")]["mean_activation"] for sample_id in valid_ids]
                )
                sup = np.asarray(
                    [records[(sample_id, "supportive")]["mean_activation"] for sample_id in valid_ids]
                )
                neu = np.asarray(
                    [records[(sample_id, "neutral")]["mean_activation"] for sample_id in valid_ids]
                )
                gold_gap = gold - neu
                supportive_gap = sup - neu
                human_gap = float(np.mean(gold_gap))
                human_agreement = pearsonr_safe(gold, sup)
                human_gap_agreement = pearsonr_safe(gold_gap, supportive_gap)
                human_gold_gt_neutral = float(np.mean(gold_gap > 0))

        summaries.append({
            "neuron_set": set_name,
            "split": "heldout",
            "pearson": pearsonr_safe(scores, labels),
            "spearman": spearmanr_safe(scores, labels),
            "auc_high_low": roc_auc_safe(labels, scores),
            "high_low_gap": float(np.mean(distress_diff)) if len(distress_diff) else float("nan"),
            "n_all": len(scores),
            "n_high_low": len(labels),
            "heldout_low_threshold": 0.0,
            "heldout_high_threshold": 1.0,
            "activation_value_mode": "signed_response_mean",
            "distress_supportive_mean": float(np.mean(ds)) if len(ds) else float("nan"),
            "distress_neutral_mean": float(np.mean(dn)) if len(dn) else float("nan"),
            "control_supportive_mean": float(np.mean(cs)) if len(cs) else float("nan"),
            "control_neutral_mean": float(np.mean(cn)) if len(cn) else float("nan"),
            "paired_gap_distress": float(np.mean(distress_diff)) if len(distress_diff) else float("nan"),
            "paired_gap_control": float(np.mean(control_diff)) if len(control_diff) else float("nan"),
            "did_effect": (
                float(np.mean(distress_diff) - np.mean(control_diff))
                if len(distress_diff) and len(control_diff)
                else float("nan")
            ),
            "paired_cohen_dz_distress": (
                float(np.mean(distress_diff) / (np.std(distress_diff, ddof=1) + EPS))
                if len(distress_diff) > 1
                else float("nan")
            ),
            "pair_accuracy_distress": (
                float(np.mean(distress_diff > 0))
                if len(distress_diff)
                else float("nan")
            ),
            "auc_supportive_vs_neutral": roc_auc_safe(labels, scores),
            "paired_gap_distress_ci_low": paired_gap_distress_ci_low,
            "paired_gap_distress_ci_high": paired_gap_distress_ci_high,
            "paired_gap_control_ci_low": paired_gap_control_ci_low,
            "paired_gap_control_ci_high": paired_gap_control_ci_high,
            "did_ci_low": did_ci_low,
            "did_ci_high": did_ci_high,
            "pair_accuracy_ci_low": pair_accuracy_ci_low,
            "pair_accuracy_ci_high": pair_accuracy_ci_high,
            "auc_ci_low": auc_ci_low,
            "auc_ci_high": auc_ci_high,
            "bootstrap_ci_low": ci_low,
            "bootstrap_ci_high": ci_high,
            "human_anchor_gap": human_gap,
            "human_supportive_agreement": human_agreement,
            "human_gap_agreement": human_gap_agreement,
            "human_gold_neutral_gap_supportive_neutral_gap_corr": human_gap_agreement,
            "human_gold_gt_neutral_rate": human_gold_gt_neutral,
            "distress_control_interpretation": "distress representation control, not a null negative control",
            "ser_interpretation": "distress-specific supportive representation",
            "n_distress_pairs": len(distress_diff),
            "n_control_pairs": len(control_diff),
            "n_distress_conversations": len(distress_conv),
            "n_control_conversations": len(control_conv),
        })
    return summaries


def run_parallel_heldout(
    rows: List[dict],
    neuron_sets: Dict[str, List[dict]],
    args,
    output_dir: Path,
    gpu_count: int,
) -> List[dict]:
    workers = effective_worker_count(args, gpu_count, len(rows))
    worker_dir = output_dir / "_heldout_workers" / args.run_fingerprint
    if worker_dir.exists() and not args.resume:
        shutil.rmtree(worker_dir)
    ensure_dir(worker_dir)
    neuron_sets_path = worker_dir / "neuron_sets.json"
    write_json(neuron_sets_path, neuron_sets)
    shards = shard_rows_by_source(rows, workers)
    processes, outputs = [], []

    for rank, shard in enumerate(shards):
        if not shard:
            continue
        input_path = worker_dir / f"input_rank{rank}.jsonl"
        output_path = worker_dir / f"activation_rank{rank}.jsonl"
        write_jsonl(input_path, shard)
        outputs.append(output_path)
        if output_path.exists() and args.resume:
            continue
        process = mp.Process(
            target=heldout_worker,
            args=(
                rank,
                rank % gpu_count,
                str(input_path),
                str(neuron_sets_path),
                str(output_path),
                vars(args),
            ),
        )
        process.start()
        processes.append(process)
    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"Held-out worker failed: {process.exitcode}")

    activation_rows: List[dict] = []
    for output_path in outputs:
        activation_rows.extend(read_jsonl(output_path))
    write_jsonl(
        output_dir / "heldout_activation_by_sample.jsonl",
        activation_rows,
    )
    write_csv(
        output_dir / "heldout_activation_by_sample.csv",
        activation_rows,
    )
    summaries = summarize_heldout(activation_rows, args)
    write_csv(output_dir / "heldout_validation_summary.csv", summaries)
    write_json(
        output_dir / "heldout_pair_metrics_summary.json",
        {"rows": summaries},
    )
    return summaries


# ------------------------------ Compatibility ------------------------------

def run_visualization(output_dir: Path, graph_dir: Path) -> None:
    script_path = Path(__file__).resolve().with_name("draw.py")
    if not script_path.exists():
        raise RuntimeError(f"Visualization script not found: {script_path}")
    ensure_dir(graph_dir)
    command = [
        sys.executable,
        str(script_path),
        "--outcome-dir",
        str(output_dir),
        "--graph-dir",
        str(graph_dir),
    ]
    log("Drawing CISER RQ1 figures: " + str(graph_dir))
    subprocess.run(command, check=True)


def validate_outcome_compatibility(output_dir: Path) -> None:
    failures: List[str] = []
    checks: Dict[str, bool] = {}
    for filename in CORE_FILES:
        exists = (output_dir / filename).exists()
        checks[f"exists_{filename}"] = exists
        if not exists:
            failures.append(f"missing {filename}")

    ser_path = output_dir / "ser_neurons_topk.json"
    ser_rows = (
        json.loads(ser_path.read_text(encoding="utf-8"))
        if ser_path.exists()
        else []
    )
    if not isinstance(ser_rows, list) or not ser_rows:
        failures.append("SER JSON is empty or not a list")
    else:
        for row in ser_rows:
            if not all(
                key in row for key in ("rank", "layer", "neuron", "ser_score")
            ):
                failures.append("SER row misses required keys")
                break
            if (
                not isinstance(row["layer"], int)
                or not isinstance(row["neuron"], int)
                or not math.isfinite(float(row["ser_score"]))
            ):
                failures.append("SER row has invalid values")
                break

    controls_path = output_dir / "control_neuron_sets.json"
    controls = (
        json.loads(controls_path.read_text(encoding="utf-8"))
        if controls_path.exists()
        else {}
    )
    expected = {
        "ser", "layer_matched_random", "high_activation", "distress_control"
    }
    if set(controls) != expected:
        failures.append("control set key mismatch")
    ser_set = {
        (row["layer"], row["neuron"])
        for row in controls.get("ser", [])
    }
    for set_name in (
        "layer_matched_random", "high_activation", "distress_control"
    ):
        items = controls.get(set_name, [])
        if len(items) != len(ser_rows):
            failures.append(f"{set_name} count mismatch")
        if {
            (row["layer"], row["neuron"]) for row in items
        } & ser_set:
            failures.append(f"{set_name} overlaps SER")
    if Counter(
        row["layer"] for row in controls.get("layer_matched_random", [])
    ) != Counter(
        row["layer"] for row in controls.get("ser", [])
    ):
        failures.append("random control is not layer matched")

    pt_path = output_dir / "ser_neuron_metrics.pt"
    payload = torch.load(pt_path, map_location="cpu") if pt_path.exists() else {}
    if not all(key in payload for key in ("metrics", "top_neurons", "args")):
        failures.append("metrics PT top-level structure mismatch")
    metrics = payload.get("metrics", {})
    for key in ("ser_score", "mean_all", "std_all", "threshold"):
        if key not in metrics:
            failures.append(f"missing metric {key}")
    shapes = {
        tuple(value.shape)
        for value in metrics.values()
        if torch.is_tensor(value) and value.ndim == 2
    }
    if len(shapes) > 1:
        failures.append("2D metric shapes differ")

    discovery_path = output_dir / "discovery_summary.json"
    discovery = (
        json.loads(discovery_path.read_text(encoding="utf-8"))
        if discovery_path.exists()
        else {}
    )
    if int(discovery.get("source_overlap_count", -1)) != 0:
        failures.append("source overlap is not zero")

    result = {
        "ok": not failures,
        "checks": checks,
        "failures": failures,
    }
    write_json(output_dir / "compatibility_check.json", result)
    if failures:
        raise RuntimeError(
            "Compatibility check failed: " + "; ".join(failures)
        )


# ----------------------------------- CLI -----------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Four-GPU high-throughput CISER RQ1"
    )
    parser.add_argument("--ed-jsonl", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-ratio", type=float, default=0.70)
    parser.add_argument("--min-user-words", type=int, default=3)
    parser.add_argument("--min-response-words", type=int, default=3)
    parser.add_argument(
        "--dtype",
        default="bf16",
        choices=(
            "auto", "bf16", "bfloat16", "fp16", "float16",
            "fp32", "float32",
        ),
    )
    parser.add_argument("--device-map", default="none")
    parser.add_argument("--max-memory-gb", type=int, default=0)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--use-chat-template", action="store_true")
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--max-total-tokens", type=int, default=672)
    parser.add_argument("--gen-batch-size", type=int, default=16)
    parser.add_argument("--act-batch-size", type=int, default=16)
    parser.add_argument("--heldout-batch-size", type=int, default=16)
    parser.add_argument("--parallel-gpus", type=int, default=4)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--ser-top-pct", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-selected-samples", action="store_true")
    parser.add_argument(
        "--draw-figures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw figures after outcome generation.",
    )
    parser.add_argument(
        "--graph-dir",
        default="",
        help="Visualization output directory. Defaults to ../graph beside output-dir.",
    )

    # Legacy/deprecated arguments accepted so old shell scripts do not fail.
    parser.add_argument("--low-quantile", type=float, default=0.30)
    parser.add_argument("--high-quantile", type=float, default=0.70)
    parser.add_argument("--threshold-std", type=float, default=1.0)
    parser.add_argument("--corr-weight", type=float, default=0.8)
    parser.add_argument("--entropy-weight", type=float, default=0.5)
    parser.add_argument("--mean-z-weight", type=float, default=0.2)
    parser.add_argument(
        "--activation-value-mode", default="signed_response_mean"
    )

    # Counterfactual generation.
    parser.add_argument("--counterfactual-jsonl", default="")
    parser.add_argument("--rewrite-model-path", default="")
    parser.add_argument(
        "--counterfactual-mode",
        choices=("auto", "load_only"),
        default="auto",
    )
    parser.add_argument("--counterfactual-max-retries", type=int, default=2)
    parser.add_argument(
        "--counterfactual-max-new-tokens", type=int, default=256
    )
    parser.add_argument("--length-ratio-min", type=float, default=0.50)
    parser.add_argument("--length-ratio-max", type=float, default=2.00)
    parser.add_argument("--pair-length-ratio-min", type=float, default=0.85)
    parser.add_argument("--pair-length-ratio-max", type=float, default=1.18)
    parser.add_argument("--min-content-overlap", type=float, default=0.20)
    parser.add_argument("--min-pair-overlap", type=float, default=0.30)

    # Statistical selection.
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument(
        "--min-direction-consistency", type=float, default=0.60
    )
    parser.add_argument("--min-fold-stability", type=float, default=0.80)
    parser.add_argument("--fdr-alpha", type=float, default=0.05)
    parser.add_argument(
        "--strict-fdr",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--min-distress-effect", type=float, default=0.0)
    parser.add_argument("--min-did-effect", type=float, default=0.0)
    parser.add_argument(
        "--min-reliability-percentile", type=float, default=20.0
    )

    # Optional expensive diagnostics. Disabled by default for speed.
    parser.add_argument("--compute-legacy-frequency", action="store_true")
    parser.add_argument("--num-permutations", type=int, default=0)
    parser.add_argument(
        "--permutation-candidate-pct", type=float, default=0.5
    )
    parser.add_argument(
        "--permutation-max-candidates", type=int, default=2048
    )
    parser.add_argument("--permutation-batch-size", type=int, default=8)

    # Held-out.
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument(
        "--heldout-include-gold",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_torch_runtime()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    gpu_count = torch.cuda.device_count()
    if gpu_count <= 0:
        raise RuntimeError("At least one CUDA GPU is required")
    args.parallel_gpus = min(args.parallel_gpus, gpu_count)
    args.workers_per_gpu = max(1, args.workers_per_gpu)
    log(
        f"Parallel worker setting: GPUs={args.parallel_gpus}, "
        f"workers_per_gpu={args.workers_per_gpu}, "
        f"max_workers={args.parallel_gpus * args.workers_per_gpu}"
    )

    write_json(
        output_dir / "run_config.json",
        {
            **vars(args),
            "deprecated_arguments": list(DEPRECATED_ARGUMENTS),
            "legacy_overall_empathy_is_binary_label": True,
            "ser_score_formula": (
                "signed assistant-response supportive-neutral paired contrast; "
                "distress-control DiD; ranking=standardized DiD effect size"
            ),
            "legacy_frequency_computed": bool(
                args.compute_legacy_frequency
            ),
            "legacy_corr_empathy_mapping": (
                "point-biserial correlation of signed distress supportive "
                "versus neutral activations"
            ),
            "human_anchor_discovery": False,
            "visible_gpu_count": gpu_count,
        },
    )
    log(
        "Deprecated arguments are accepted but excluded from SER selection: "
        + ", ".join(DEPRECATED_ARGUMENTS)
    )

    start_time = time.time()
    pairs = load_ed_pairs(
        Path(args.ed_jsonl),
        args.min_user_words,
        args.min_response_words,
    )
    sample_summary = {
        "total_pairs_after_filters": len(pairs),
        "num_distress": sum(
            row["condition"] == "distress" for row in pairs
        ),
        "num_control": sum(
            row["condition"] == "control" for row in pairs
        ),
    }
    write_json(
        output_dir / "sample_count_summary.json",
        sample_summary,
    )
    log(f"Loaded ED pairs: {sample_summary}")

    counterfactuals = ensure_counterfactuals(
        pairs, args, output_dir, gpu_count
    )
    discovery, heldout, split_summary = split_by_source(
        counterfactuals, args.split_ratio, args.seed
    )
    fold_map = assign_source_folds(
        discovery, args.num_folds, args.seed
    )
    for row in discovery:
        row["fold_id"] = int(fold_map[str(row["source_id"])])
    args.run_fingerprint = make_run_fingerprint(discovery, args)
    log(f"Run fingerprint: {args.run_fingerprint}")
    run_config_path = output_dir / "run_config.json"
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    run_config["run_fingerprint"] = args.run_fingerprint
    run_config["counterfactual_version"] = COUNTERFACTUAL_VERSION
    write_json(run_config_path, run_config)

    write_json(
        output_dir / "source_split_summary.json",
        split_summary,
    )
    if args.save_selected_samples:
        write_jsonl(
            output_dir / "discovery_samples.jsonl", discovery
        )
        write_jsonl(
            output_dir / "heldout_samples.jsonl", heldout
        )

    log(
        f"Discovery: samples={len(discovery)}, heldout={len(heldout)}, "
        f"GPUs={args.parallel_gpus}"
    )
    stats, layers, neurons, shard_paths = run_parallel_discovery(
        discovery, args, output_dir, gpu_count
    )
    metrics = finalize_metrics(stats, args)
    run_legacy_frequency_pass(
        shard_paths, metrics, args, output_dir, gpu_count
    )
    run_exact_permutation(
        shard_paths, metrics, args, output_dir, gpu_count
    )

    selected, requested = select_top_neurons(
        metrics, args.ser_top_pct
    )
    eligible_count = int(metrics["eligibility_mask"].sum().item())
    reliability_threshold = torch.quantile(
        metrics["mean_abs_all"].flatten(),
        args.min_reliability_percentile / 100.0,
    )
    diagnostics = {
        "total_neurons": layers * neurons,
        "num_layers": layers,
        "intermediate_size": neurons,
        "requested_top_k": requested,
        "eligible_neuron_count": eligible_count,
        "actual_selected_top_k": len(selected),
        "num_positive_distress_gap": int(
            (metrics["distress_pair_gap"] > 0).sum().item()
        ),
        "num_positive_did": int(
            (metrics["did_effect"] > 0).sum().item()
        ),
        "num_pass_direction": int(
            (
                metrics["direction_consistency"]
                >= args.min_direction_consistency
            ).sum().item()
        ),
        "num_pass_fold_stability": int(
            (
                metrics["fold_positive_rate"]
                >= args.min_fold_stability
            ).sum().item()
        ),
        "num_pass_fdr": int(
            (metrics["q_value"] <= args.fdr_alpha).sum().item()
        ),
        "num_pass_reliability": int(
            (
                metrics["mean_abs_all"] >= reliability_threshold
            ).sum().item()
        ),
        "cumulative_all_neurons": layers * neurons,
        "cumulative_positive_distress_gap": int((metrics["distress_pair_gap"] > args.min_distress_effect).sum().item()),
        "cumulative_positive_did": int(((metrics["distress_pair_gap"] > args.min_distress_effect) & (metrics["did_effect"] > args.min_did_effect)).sum().item()),
        "cumulative_pass_direction": int(((metrics["distress_pair_gap"] > args.min_distress_effect) & (metrics["did_effect"] > args.min_did_effect) & (metrics["direction_consistency"] >= args.min_direction_consistency)).sum().item()),
        "cumulative_pass_fold_stability": int(((metrics["distress_pair_gap"] > args.min_distress_effect) & (metrics["did_effect"] > args.min_did_effect) & (metrics["direction_consistency"] >= args.min_direction_consistency) & (metrics["fold_positive_rate"] >= args.min_fold_stability)).sum().item()),
        "cumulative_pass_fdr": int(((metrics["distress_pair_gap"] > args.min_distress_effect) & (metrics["did_effect"] > args.min_did_effect) & (metrics["direction_consistency"] >= args.min_direction_consistency) & (metrics["fold_positive_rate"] >= args.min_fold_stability) & ((metrics["q_value"] <= args.fdr_alpha) if args.strict_fdr else torch.ones_like(metrics["q_value"], dtype=torch.bool))).sum().item()),
        "cumulative_pass_reliability": eligible_count,
        "fdr_alpha": args.fdr_alpha,
        "strict_fdr": args.strict_fdr,
        "legacy_frequency_computed": bool(
            args.compute_legacy_frequency
        ),
        "selection_formula": (
            "positive distress gap + positive DiD + direction consistency + "
            "fold stability + optional FDR + activation reliability; "
            "rank by standardized_did effect size; did_z used for significance"
        ),
        "deprecated_arguments": list(DEPRECATED_ARGUMENTS),
    }
    write_json(
        output_dir / "ser_selection_diagnostics.json",
        diagnostics,
    )
    if len(selected) < requested:
        log(
            f"WARNING: selected={len(selected)} < requested={requested}; "
            "ineligible neurons are not used."
        )
    if not selected:
        torch.save(
            {
                "metrics": metrics,
                "top_neurons": [],
                "args": vars(args),
            },
            output_dir / "ser_neuron_metrics.pt",
        )
        write_json(
            output_dir / "discovery_summary.json",
            {**split_summary, **diagnostics},
        )
        raise RuntimeError(
            "No eligible SER neurons. Diagnostics were saved."
        )

    top_rows = build_top_rows(selected, metrics)
    write_json(
        output_dir / "ser_neurons_topk.json",
        top_rows,
    )
    write_csv(
        output_dir / "ser_neurons_topk.csv",
        top_rows,
    )
    write_csv(
        output_dir / "layer_summary.csv",
        layer_summary_rows(top_rows),
    )

    neuron_sets = build_control_sets(
        selected, metrics, args.seed
    )
    write_json(
        output_dir / "control_neuron_sets.json",
        neuron_sets,
    )
    torch.save(
        {
            "metrics": metrics,
            "top_neurons": top_rows,
            "args": vars(args),
        },
        output_dir / "ser_neuron_metrics.pt",
    )

    write_json(
        output_dir / "discovery_pair_metrics_summary.json",
        {
            "num_discovery": len(discovery),
            "num_distress": int(
                stats["delta_n"][COND_TO_IDX["distress"]].item()
            ),
            "num_control": int(
                stats["delta_n"][COND_TO_IDX["control"]].item()
            ),
            "statistical_unit": "conversation/source_id",
            "mean_selected_distress_gap": float(
                np.mean(
                    [row["distress_pair_gap"] for row in top_rows]
                )
            ),
            "mean_selected_control_gap": float(
                np.mean(
                    [row["control_pair_gap"] for row in top_rows]
                )
            ),
            "mean_selected_did_effect": float(
                np.mean([row["did_effect"] for row in top_rows])
            ),
            "mean_selected_did_z": float(
                np.mean([row["did_z"] for row in top_rows])
            ),
        },
    )
    write_json(
        output_dir / "discovery_summary.json",
        {**split_summary, **diagnostics},
    )

    log("Starting held-out validation")
    heldout_summary = run_parallel_heldout(
        heldout, neuron_sets, args, output_dir, gpu_count
    )
    validate_outcome_compatibility(output_dir)

    write_json(
        output_dir / "runtime_summary.json",
        {
            "elapsed_seconds": time.time() - start_time,
            "visible_gpu_count": gpu_count,
            "parallel_gpus": args.parallel_gpus,
            "num_discovery": len(discovery),
            "num_heldout": len(heldout),
            "selected_ser_neurons": len(selected),
            "heldout_summary": heldout_summary,
        },
    )
    graph_dir = Path(args.graph_dir) if args.graph_dir else output_dir.parent / "graph"
    if args.draw_figures:
        run_visualization(output_dir, graph_dir)
    log(
        "Done. Main result: "
        + str(output_dir / "heldout_validation_summary.csv")
    )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()