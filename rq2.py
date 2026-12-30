#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast RQ2: frozen RQ1 SER DiD replication on external data.

Scope is intentionally small:
1. ESConv main experiment: four strategy cells only, first-8 response tokens only.
2. EPITOME validation: Emotional Reaction trend; Interpretation/Exploration as supplements.
3. No model training, no giant JSON activations, no merged activation file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

SEED = 42
EPS = 1e-6
PREPROCESSING_VERSION = "rq2_fast_first8_v1"
NEURON_SET_NAMES = ("ser", "layer_matched_random", "high_activation", "distress_control")
EPITOME_MECHS = ("emotional_reaction", "interpretation", "exploration")
AFFECTIVE = {"Reflection of Feelings", "Affirmation and Reassurance"}
INSTRUMENTAL = {"Providing Suggestions", "Information"}
MAIN_STRATEGIES = AFFECTIVE | INSTRUMENTAL
STRATEGY_MAP = {
    "reflection of feelings": "Reflection of Feelings",
    "reflection of feeling": "Reflection of Feelings",
    "affirmation and reassurance": "Affirmation and Reassurance",
    "affirmation/reassurance": "Affirmation and Reassurance",
    "providing suggestions": "Providing Suggestions",
    "providing suggestion": "Providing Suggestions",
    "suggestion": "Providing Suggestions",
    "information": "Information",
    "question": "Question",
    "self-disclosure": "Self-disclosure",
    "self disclosure": "Self-disclosure",
    "restatement or paraphrasing": "Restatement or Paraphrasing",
    "restatement/paraphrasing": "Restatement or Paraphrasing",
    "others": "Other",
    "other": "Other",
}


def log(msg: str) -> None:
    print(f"[RQ2-fast] {msg}", flush=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").replace("_comma_", ",")).strip()


def first_present(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str, allow_nan=True)


def sha(obj: Any) -> str:
    return hashlib.sha256(stable_json(obj).encode("utf-8")).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=True), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    ensure_dir(path.parent)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str, allow_nan=True) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: List[dict], fields: Optional[List[str]] = None) -> None:
    ensure_dir(path.parent)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def read_csv_rows(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def iter_files(root: Path, suffixes: Tuple[str, ...] = (".json", ".jsonl", ".csv")) -> Iterator[Path]:
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in suffixes:
            yield path


def as_float(value: Any) -> Optional[float]:
    try:
        if value is None or str(value).strip() == "":
            return None
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except Exception:
        return None


def as_int(value: Any) -> Optional[int]:
    try:
        if value is None or str(value).strip() == "":
            return None
        return int(float(value))
    except Exception:
        return None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def norm_set_name(value: Any) -> Optional[str]:
    name = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    aliases = {
        "ser": "ser", "ser_neurons": "ser", "rq1_ser": "ser",
        "layer_matched_random": "layer_matched_random", "layer_matched": "layer_matched_random",
        "matched_random": "layer_matched_random", "random": "layer_matched_random", "random_seed_42": "layer_matched_random",
        "high_activation": "high_activation", "high_act": "high_activation", "activation_control": "high_activation",
        "distress_control": "distress_control", "distress": "distress_control", "distress_neurons": "distress_control",
    }
    return aliases.get(name)


def infer_set_from_path(path: Path) -> Optional[str]:
    stem = re.sub(r"[^a-z0-9]+", "_", path.stem.lower())
    for name in NEURON_SET_NAMES:
        if name in stem:
            return name
    if "matched" in stem and "random" in stem:
        return "layer_matched_random"
    if "high" in stem and "activation" in stem:
        return "high_activation"
    if "distress" in stem and "control" in stem:
        return "distress_control"
    if re.search(r"(^|_)ser(_|$)", stem):
        return "ser"
    return None


def flatten_records(obj: Any) -> Iterator[dict]:
    if isinstance(obj, dict):
        keys = {str(key).lower().replace(" ", "_") for key in obj}
        if keys & {"layer", "layer_id"} and keys & {"neuron", "neuron_id", "neuron_index"}:
            yield obj
        for value in obj.values():
            if isinstance(value, (list, dict)):
                yield from flatten_records(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from flatten_records(value)


def parse_neuron_record(record: dict) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    keys = {str(key).lower().replace(" ", "_"): key for key in record}
    layer = as_int(first_present(record.get(keys.get("layer")), record.get(keys.get("layer_id"))))
    neuron = as_int(first_present(record.get(keys.get("neuron")), record.get(keys.get("neuron_id")), record.get(keys.get("neuron_index"))))
    did = None
    for candidate in ("rq1_did_score", "did", "did_score", "score"):
        if candidate in record:
            did = as_float(record.get(candidate))
            break
        if candidate in keys:
            did = as_float(record.get(keys[candidate]))
            break
    return layer, neuron, did


def load_rq1_neuron_sets(rq1_dir: Path) -> Tuple[Dict[str, List[dict]], dict]:
    if not rq1_dir.exists():
        raise FileNotFoundError(rq1_dir)
    found: Dict[str, Dict[Tuple[int, int], dict]] = {name: {} for name in NEURON_SET_NAMES}
    frozen_source: Optional[Path] = None
    for path in iter_files(rq1_dir):
        path_set = infer_set_from_path(path)
        try:
            if path.suffix.lower() == ".csv":
                records = read_csv_rows(path)
            elif path.suffix.lower() == ".jsonl":
                records = read_jsonl(path)
            else:
                obj = read_json(path)
                records = []
                if isinstance(obj, dict):
                    top_sets = {norm_set_name(key): key for key in obj}
                    if all(name in top_sets for name in NEURON_SET_NAMES):
                        frozen_source = path
                    for top_key, top_value in obj.items():
                        top_set = norm_set_name(top_key)
                        if top_set in found:
                            for item in flatten_records(top_value):
                                copied = dict(item)
                                copied.setdefault("neuron_set", top_set)
                                records.append(copied)
                    if not records:
                        records = list(flatten_records(obj))
                else:
                    records = list(flatten_records(obj))
        except Exception:
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            layer, neuron, did = parse_neuron_record(record)
            if layer is None or neuron is None:
                continue
            keys = {str(key).lower().replace(" ", "_"): key for key in record}
            set_name = None
            for candidate in ("neuron_set", "set", "group", "control", "name"):
                if candidate in keys:
                    set_name = norm_set_name(record.get(keys[candidate]))
                    break
            set_name = set_name or path_set
            if set_name in found:
                found[set_name][layer, neuron] = {"layer": layer, "neuron": neuron, "rq1_did_score": did, "source_file": str(path)}
    missing = [name for name in NEURON_SET_NAMES if not found[name]]
    if missing:
        raise RuntimeError(f"Cannot find required frozen neuron sets in {rq1_dir}: {missing}")
    sets = {name: sorted(rows.values(), key=lambda item: (item["layer"], item["neuron"])) for name, rows in found.items()}
    sizes = {name: len(rows) for name, rows in sets.items()}
    if len(set(sizes.values())) != 1:
        raise RuntimeError(f"All neuron sets must have equal counts, got {sizes}")
    summary = {"frozen_source": str(frozen_source) if frozen_source else None, "sets": {}}
    for name, rows in sets.items():
        summary["sets"][name] = {
            "neuron_count": len(rows),
            "layer_counts": dict(sorted(Counter(item["layer"] for item in rows).items())),
        }
    return sets, summary


def split_calibration_test(groups: Sequence[str], seed: int, calibration_groups: Optional[int]) -> Dict[str, str]:
    unique = sorted({str(group) for group in groups if str(group)})
    rng = random.Random(seed)
    rng.shuffle(unique)
    if not unique:
        raise RuntimeError("Cannot split empty groups")
    if calibration_groups is None:
        n_cal = max(1, int(round(len(unique) * 0.3)))
    else:
        n_cal = max(1, min(int(calibration_groups), len(unique) - 1 if len(unique) > 1 else 1))
    return {group: ("calibration" if index < n_cal else "test") for index, group in enumerate(unique)}


def read_any_table(path: Path) -> List[dict]:
    if path.suffix.lower() == ".csv":
        return read_csv_rows(path)
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    obj = read_json(path)
    if isinstance(obj, list):
        return [item for item in obj if isinstance(item, dict)]
    if isinstance(obj, dict):
        rows: List[dict] = []
        for value in obj.values():
            if isinstance(value, list):
                rows.extend(item for item in value if isinstance(item, dict))
        return rows
    return []


def find_files(root: Path, terms: Sequence[str]) -> List[Path]:
    return [path for path in iter_files(root) if all(term.lower() in str(path).lower() for term in terms)]


def norm_strategy(value: Any) -> str:
    return STRATEGY_MAP.get(clean_text(value).lower(), "Other")


def load_epitome(epitome_dir: Path, seed: int, max_samples: Optional[int], calibration_groups: Optional[int]) -> List[dict]:
    mech_terms = {"emotional_reaction": ["emotional", "reaction"], "interpretation": ["interpretation"], "exploration": ["exploration"]}
    merged: Dict[str, dict] = {}
    for mechanism, terms in mech_terms.items():
        files = find_files(epitome_dir, terms)
        if not files:
            raise FileNotFoundError(f"No EPITOME file for {mechanism} under {epitome_dir}")
        for path in files:
            for row in read_any_table(path):
                seeker = clean_text(first_present(row.get("seeker_text"), row.get("seeker"), row.get("seeker_post"), row.get("context"), row.get("prompt")))
                response = clean_text(first_present(row.get("response_text"), row.get("response"), row.get("response_post"), row.get("supporter_response"), row.get("text")))
                if not seeker or not response:
                    continue
                source = clean_text(first_present(row.get("source_id"), row.get("seeker_id"), row.get("sp_id"), row.get("conversation_id"), row.get("post_id"), sha(seeker)[:16]))
                response_id = clean_text(first_present(row.get("response_id"), row.get("rp_id"), sha(response)[:16]))
                key = sha([source, response_id, seeker, response])[:24]
                record = merged.setdefault(key, {"sample_id": f"epi_{key}", "source_id": source, "seeker_text": seeker, "response_text": response})
                label = None
                for candidate in (mechanism, "label", "score", "empathy", "level", "annotation"):
                    if candidate in row:
                        label = as_int(row.get(candidate))
                        break
                if label in (0, 1, 2):
                    record[mechanism] = label
    rows = [record for record in merged.values() if all(mech in record for mech in EPITOME_MECHS)]
    rows.sort(key=lambda row: row["sample_id"])
    if max_samples and len(rows) > max_samples:
        rows = rows[:max_samples]
    assignment = split_calibration_test([row["source_id"] for row in rows], seed, calibration_groups)
    for row in rows:
        row["split"] = assignment[row["source_id"]]
    return rows


def extract_esconv_conversations(obj: Any) -> List[dict]:
    if isinstance(obj, list):
        conversations: List[dict] = []
        for item in obj:
            if isinstance(item, dict) and set(item) == {"text"}:
                try:
                    conversations.extend(extract_esconv_conversations(json.loads(item["text"])))
                except Exception:
                    pass
            elif isinstance(item, dict):
                conversations.append(item)
        return conversations
    if isinstance(obj, dict):
        if set(obj) == {"text"}:
            try:
                return extract_esconv_conversations(json.loads(obj["text"]))
            except Exception:
                return []
        containers = []
        for key in ("train", "dev", "valid", "validation", "test", "data", "conversations", "dialogues"):
            if isinstance(obj.get(key), list):
                containers.extend(extract_esconv_conversations(obj[key]))
        if containers:
            return containers
        if any(key in obj for key in ("dialog", "dialogue", "messages", "turns")):
            return [obj]
    return []


def load_esconv(esconv_dir: Path, seed: int, max_samples: Optional[int], calibration_groups: Optional[int]) -> Tuple[List[dict], dict]:
    conversations: List[dict] = []
    for path in iter_files(esconv_dir):
        try:
            raw = read_csv_rows(path) if path.suffix.lower() == ".csv" else read_jsonl(path) if path.suffix.lower() == ".jsonl" else read_json(path)
            for index, conversation in enumerate(extract_esconv_conversations(raw)):
                copied = dict(conversation)
                copied.setdefault("_rq2_file_stem", path.stem)
                copied.setdefault("_rq2_file_index", index)
                conversations.append(copied)
        except Exception as exc:
            log(f"Skip unreadable ESConv file {path}: {exc}")
    rows: List[dict] = []
    counts = Counter()
    skipped_empty_context = 0
    skipped_empty_response = 0
    skipped_missing_intensity = 0
    for conv_index, conversation in enumerate(conversations):
        conv_id = clean_text(first_present(conversation.get("conversation_id"), conversation.get("dialog_id"), conversation.get("id"), f"{conversation.get('_rq2_file_stem', 'conv')}_{conversation.get('_rq2_file_index', conv_index)}"))
        survey = conversation.get("survey_score") if isinstance(conversation.get("survey_score"), dict) else {}
        seeker_survey = survey.get("seeker") if isinstance(survey.get("seeker"), dict) else {}
        intensity = as_float(first_present(conversation.get("initial_emotion_intensity"), conversation.get("emotion_intensity"), conversation.get("score"), seeker_survey.get("initial_emotion_intensity")))
        turns = first_present(conversation.get("dialog"), conversation.get("dialogue"), conversation.get("messages"), conversation.get("turns"), [])
        if not isinstance(turns, list):
            continue
        context_parts: List[str] = []
        for turn_index, turn in enumerate(turns):
            if not isinstance(turn, dict):
                continue
            speaker = clean_text(first_present(turn.get("speaker"), turn.get("role"), turn.get("author"))).lower()
            text = clean_text(first_present(turn.get("content"), turn.get("text"), turn.get("utterance")))
            strategy_raw = first_present(turn.get("strategy"), turn.get("annotation"), turn.get("strategy_name"))
            strategy = norm_strategy(strategy_raw)
            is_supporter = speaker in {"supporter", "assistant", "helper", "counselor"} or strategy_raw is not None
            if is_supporter:
                counts[strategy] += 1
                if strategy in MAIN_STRATEGIES:
                    if not text:
                        skipped_empty_response += 1
                    elif intensity is None:
                        skipped_missing_intensity += 1
                    elif not context_parts:
                        skipped_empty_context += 1
                    else:
                        context = "\n".join(context_parts).strip()
                        if context:
                            support_type = "Affective" if strategy in AFFECTIVE else "Instrumental"
                            rows.append({
                                "sample_id": f"esc_{sha([conv_id, turn_index, text])[:24]}",
                                "conversation_id": conv_id,
                                "turn_id": turn_index,
                                "context": context,
                                "current_response": text,
                                "strategy": strategy,
                                "support_type": support_type,
                                "initial_emotion_intensity": intensity,
                            })
                        else:
                            skipped_empty_context += 1
            if text:
                context_parts.append(f"{speaker or ('supporter' if is_supporter else 'user')}: {text}")
    rows.sort(key=lambda row: (row["conversation_id"], int(row["turn_id"])))
    if max_samples and len(rows) > max_samples:
        rows = rows[:max_samples]
    assignment = split_calibration_test([row["conversation_id"] for row in rows], seed, calibration_groups)
    for row in rows:
        row["split"] = assignment[row["conversation_id"]]
    cal_intensities = [row["initial_emotion_intensity"] for row in rows if row["split"] == "calibration"]
    if not cal_intensities:
        raise RuntimeError("No ESConv calibration samples for distress threshold")
    threshold = float(np.median(cal_intensities))
    for row in rows:
        row["distress_bin"] = "High" if row["initial_emotion_intensity"] > threshold else "Low"
    summary = {
        "kept_gpu_samples": len(rows),
        "strategy_counts_all_supporter_turns": dict(counts),
        "not_sent_to_gpu": {key: counts[key] for key in counts if key not in MAIN_STRATEGIES},
        "skipped_empty_context": skipped_empty_context,
        "skipped_empty_response": skipped_empty_response,
        "skipped_missing_intensity": skipped_missing_intensity,
        "distress_threshold_calibration_median": threshold,
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "cell_counts": dict(Counter(f"{row['distress_bin']}+{row['support_type']}" for row in rows)),
    }
    return rows, summary


def prepare(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out = Path(args.outcome_dir)
    ensure_dir(out)
    neuron_sets, neuron_summary = load_rq1_neuron_sets(Path(args.rq1_outcome_dir))
    write_json(out / "neuron_sets_frozen.json", neuron_sets)
    write_json(out / "neuron_sets_summary.json", neuron_summary)
    epitome_rows = load_epitome(Path(args.epitome_dir), args.seed, args.max_epitome_samples, args.calibration_groups)
    esconv_rows, esconv_summary = load_esconv(Path(args.esconv_dir), args.seed, args.max_esconv_samples, args.calibration_groups)
    if not epitome_rows or not esconv_rows:
        raise RuntimeError("No valid samples after preprocessing")
    write_jsonl(out / "epitome" / "samples.jsonl", epitome_rows)
    write_jsonl(out / "esconv" / "samples.jsonl", esconv_rows)
    data_summary = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "epitome_n": len(epitome_rows),
        "epitome_split_counts": dict(Counter(row["split"] for row in epitome_rows)),
        "esconv": esconv_summary,
    }
    write_json(out / "data_summary.json", data_summary)
    write_json(out / "run_config.json", vars(args) | {"preprocessing_version": PREPROCESSING_VERSION})
    log(f"Prepared EPITOME={len(epitome_rows)} ESConv-main={len(esconv_rows)} threshold={esconv_summary['distress_threshold_calibration_median']:.4g}")


def prompt_response(sample: dict, dataset: str) -> Tuple[str, str]:
    if dataset == "epitome":
        return sample["seeker_text"], sample["response_text"]
    return sample["context"], sample["current_response"]


def normalize_token_ids(value: Any) -> List[int]:
    if hasattr(value, "input_ids"):
        value = value.input_ids
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], (list, tuple, np.ndarray)):
        value = list(value[0])
    if not isinstance(value, list):
        raise TypeError(f"Expected token ids list, got {type(value).__name__}")
    return [int(item) for item in value]


def load_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_prefix_ids(tokenizer, prompt: str, use_chat_template: bool) -> List[int]:
    if use_chat_template:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
        return normalize_token_ids(ids)
    return normalize_token_ids(tokenizer(prompt, add_special_tokens=True))


def encode_sample(tokenizer, sample: dict, dataset: str, max_prompt_tokens: int, use_chat_template: bool) -> dict:
    prompt, response = prompt_response(sample, dataset)
    prompt = clean_text(prompt)
    response = clean_text(response)
    if not prompt or not response:
        raise ValueError(f"Empty prompt/response: {sample.get('sample_id')}")
    prefix_ids = build_prefix_ids(tokenizer, prompt, use_chat_template)[-max_prompt_tokens:]
    response_ids = normalize_token_ids(tokenizer(response, add_special_tokens=False))[:8]
    if not prefix_ids or not response_ids:
        raise ValueError(f"Zero token prompt/response: {sample.get('sample_id')}")
    full_ids = prefix_ids + response_ids
    prompt_index = len(prefix_ids) - 1
    first8_indices = list(range(len(prefix_ids) - 1, len(prefix_ids) + len(response_ids) - 1))
    return {"sample": sample, "full_ids": full_ids, "prompt_index": prompt_index, "first8_indices": first8_indices}


def parse_torch_dtype(name: str) -> torch.dtype:
    aliases = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16, "fp32": torch.float32, "float32": torch.float32}
    if name not in aliases:
        raise ValueError(f"Unsupported dtype {name}")
    return aliases[name]


def load_backbone(model_path: str, device: torch.device, dtype_name: str, attn_implementation: Optional[str]):
    kwargs = {"torch_dtype": parse_torch_dtype(dtype_name), "trust_remote_code": True, "low_cpu_mem_usage": True}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModel.from_pretrained(model_path, **kwargs).to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model


def get_transformer_layers(model) -> Sequence[Any]:
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError(f"Cannot locate transformer layers on {type(model).__name__}")


def coordinate_list(neuron_sets: Dict[str, List[dict]]) -> List[str]:
    coords = sorted({f"{item['layer']}:{item['neuron']}" for rows in neuron_sets.values() for item in rows}, key=lambda text: tuple(map(int, text.split(":"))))
    return coords


def save_coordinates(outcome_dir: Path, neuron_sets: Dict[str, List[dict]]) -> List[str]:
    coords = coordinate_list(neuron_sets)
    coord_to_index = {coord: index for index, coord in enumerate(coords)}
    sets = {name: [coord_to_index[f"{row['layer']}:{row['neuron']}"] for row in rows] for name, rows in neuron_sets.items()}
    by_layer: Dict[str, List[int]] = defaultdict(list)
    for index, coord in enumerate(coords):
        layer = coord.split(":", 1)[0]
        by_layer[layer].append(index)
    write_json(outcome_dir / "coordinates.json", {"coordinates": coords, "sets": sets, "layers": dict(by_layer)})
    return coords


def clear_shards(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    ensure_dir(path)


def extract_one_worker(rank: int, gpu: str, args_dict: dict, dataset: str, shard: List[dict], neuron_sets: dict, coords: List[str], shard_dir: str, error_path: str) -> None:
    args = argparse.Namespace(**args_dict)
    handles = []
    model = None
    try:
        torch.set_num_threads(1)
        set_seed(args.seed + rank)
        shard_path = Path(shard_dir)
        ensure_dir(shard_path)
        Path(error_path).unlink(missing_ok=True)
        if not shard:
            np.save(shard_path / "sample_ids.npy", np.asarray([], dtype=object), allow_pickle=True)
            np.save(shard_path / "delta.npy", np.zeros((0, len(coords)), dtype=np.float32))
            write_json(shard_path / "metadata.json", {"rank": rank, "rows": 0})
            return
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for extraction")
        device = torch.device(f"cuda:{int(gpu)}")
        torch.cuda.set_device(device)
        log(f"{dataset} worker={rank} gpu={gpu} samples={len(shard)} batch_size={args.batch_size} max_prompt_tokens={args.max_prompt_tokens}")
        tokenizer = load_tokenizer(args.model_path)
        encoded = [encode_sample(tokenizer, sample, dataset, args.max_prompt_tokens, args.use_chat_template) for sample in tqdm(shard, desc=f"tokenize {dataset} w{rank}")]
        encoded.sort(key=lambda item: len(item["full_ids"]))
        model = load_backbone(args.model_path, device, args.dtype, args.attn_implementation)
        layers = get_transformer_layers(model)
        wanted_by_layer: Dict[int, List[int]] = defaultdict(list)
        local_to_global: Dict[int, List[int]] = {}
        for global_idx, coord in enumerate(coords):
            layer, neuron = map(int, coord.split(":"))
            wanted_by_layer[layer].append(neuron)
            local_to_global.setdefault(layer, []).append(global_idx)
        for layer in wanted_by_layer:
            order = np.argsort(wanted_by_layer[layer]).tolist()
            wanted_by_layer[layer] = [wanted_by_layer[layer][i] for i in order]
            local_to_global[layer] = [local_to_global[layer][i] for i in order]
        neuron_tensors = {layer: torch.tensor(neurons, dtype=torch.long, device=device) for layer, neurons in wanted_by_layer.items()}
        prompt_mask: Optional[torch.Tensor] = None
        first8_mask: Optional[torch.Tensor] = None
        captures: Dict[int, torch.Tensor] = {}

        def make_hook(layer_idx: int):
            neuron_indices = neuron_tensors[layer_idx]

            def hook(_module, inputs, _output):
                assert prompt_mask is not None and first8_mask is not None
                activation = inputs[0].index_select(-1, neuron_indices)
                prompt = (activation * prompt_mask.unsqueeze(-1).to(activation.dtype)).sum(dim=1)
                denom = first8_mask.sum(dim=1, keepdim=True).clamp_min(1).to(activation.dtype)
                first8 = (activation * first8_mask.unsqueeze(-1).to(activation.dtype)).sum(dim=1) / denom
                captures[layer_idx] = (first8 - prompt).detach().float().cpu()
            return hook

        for layer in wanted_by_layer:
            if layer < 0 or layer >= len(layers):
                raise RuntimeError(f"Invalid layer index {layer}; model has {len(layers)} layers")
            handles.append(layers[layer].mlp.down_proj.register_forward_hook(make_hook(layer)))
        sample_ids: List[str] = []
        delta_blocks: List[np.ndarray] = []
        with torch.inference_mode():
            for start in tqdm(range(0, len(encoded), args.batch_size), desc=f"extract {dataset} w{rank}"):
                batch = encoded[start:start + args.batch_size]
                bs = len(batch)
                max_len = max(len(item["full_ids"]) for item in batch)
                input_ids = torch.full((bs, max_len), tokenizer.pad_token_id, dtype=torch.long, device=device)
                attention_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
                prompt_mask = torch.zeros((bs, max_len), dtype=torch.bool, device=device)
                first8_mask = torch.zeros((bs, max_len), dtype=torch.bool, device=device)
                for i, item in enumerate(batch):
                    ids = item["full_ids"]
                    left = max_len - len(ids)
                    input_ids[i, left:] = torch.tensor(ids, dtype=torch.long, device=device)
                    attention_mask[i, left:] = 1
                    prompt_mask[i, left + item["prompt_index"]] = True
                    first8_mask[i, [left + idx for idx in item["first8_indices"]]] = True
                captures.clear()
                _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=False)
                block = np.zeros((bs, len(coords)), dtype=np.float32)
                for layer, values in captures.items():
                    block[:, local_to_global[layer]] = values.numpy()
                sample_ids.extend(item["sample"]["sample_id"] for item in batch)
                delta_blocks.append(block)
                del input_ids, attention_mask, prompt_mask, first8_mask
        delta = np.concatenate(delta_blocks, axis=0) if delta_blocks else np.zeros((0, len(coords)), dtype=np.float32)
        np.save(shard_path / "sample_ids.npy", np.asarray(sample_ids, dtype=object), allow_pickle=True)
        np.save(shard_path / "delta.npy", delta)
        write_json(shard_path / "metadata.json", {"rank": rank, "gpu": gpu, "rows": len(sample_ids), "columns": len(coords)})
        log(f"{dataset} worker={rank} done rows={len(sample_ids)} delta_shape={delta.shape}")
    except Exception:
        text = traceback.format_exc()
        Path(error_path).write_text(text, encoding="utf-8")
        print(text, file=sys.stderr, flush=True)
        raise
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def extraction_fingerprint(args: argparse.Namespace, dataset: str, samples: List[dict], neuron_sets: dict, coords: List[str]) -> dict:
    return {
        "version": PREPROCESSING_VERSION,
        "dataset": dataset,
        "model_path": str(Path(args.model_path).resolve()),
        "sample_ids": sha([row["sample_id"] for row in samples]),
        "neuron_sets": sha(neuron_sets),
        "coordinates": sha(coords),
        "max_prompt_tokens": args.max_prompt_tokens,
        "use_chat_template": args.use_chat_template,
        "dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
    }


def extract_dataset(args: argparse.Namespace, dataset: str) -> None:
    out = Path(args.outcome_dir)
    samples = read_jsonl(out / dataset / "samples.jsonl")
    neuron_sets = read_json(out / "neuron_sets_frozen.json")
    coords = save_coordinates(out, neuron_sets)
    root = out / dataset / "activation_shards"
    meta_path = root / "metadata.json"
    fingerprint = extraction_fingerprint(args, dataset, samples, neuron_sets, coords)
    if args.overwrite:
        clear_shards(root)
    else:
        ensure_dir(root)
    if args.resume and meta_path.exists() and read_json(meta_path).get("fingerprint") == fingerprint:
        shard_dirs = sorted(root.glob("shard_*"))
        row_count = sum(int(read_json(path / "metadata.json")["rows"]) for path in shard_dirs if (path / "metadata.json").exists())
        if row_count == len(samples):
            log(f"Reuse {dataset} shards rows={row_count}")
            return
    devices = [item.strip() for item in args.cuda_devices.split(",") if item.strip()]
    if len(devices) != args.parallel_gpus:
        raise ValueError("--parallel-gpus must match --cuda-devices")
    if args.workers_per_gpu != 1:
        raise ValueError("This fast RQ2 keeps one full model worker per GPU; set --workers-per-gpu 1")
    total_workers = args.parallel_gpus
    ordered = sorted(samples, key=lambda sample: len(prompt_response(sample, dataset)[0]) + len(prompt_response(sample, dataset)[1]), reverse=True)
    shards: List[List[dict]] = [[] for _ in range(total_workers)]
    loads = [0 for _ in range(total_workers)]
    for sample in ordered:
        target = int(np.argmin(loads))
        shards[target].append(sample)
        prompt, response = prompt_response(sample, dataset)
        loads[target] += len(prompt) + len(response)
    import multiprocessing as mp
    context = mp.get_context("spawn")
    procs = []
    for rank, shard in enumerate(shards):
        shard_dir = root / f"shard_{rank:03d}"
        error_path = root / f"shard_{rank:03d}.error.log"
        proc = context.Process(target=extract_one_worker, args=(rank, devices[rank], vars(args), dataset, shard, neuron_sets, coords, str(shard_dir), str(error_path)))
        proc.start()
        procs.append((rank, proc, error_path))
    for _, proc, _ in procs:
        proc.join()
    failures = []
    for rank, proc, error_path in procs:
        if proc.exitcode != 0:
            failures.append(f"worker={rank} exit={proc.exitcode}\n{error_path.read_text(encoding='utf-8') if error_path.exists() else ''}")
    if failures:
        raise RuntimeError("\n\n".join(failures))
    row_count = 0
    for rank in range(total_workers):
        meta = read_json(root / f"shard_{rank:03d}" / "metadata.json")
        row_count += int(meta["rows"])
    if row_count != len(samples):
        raise RuntimeError(f"{dataset} shard row mismatch: {row_count} != {len(samples)}")
    write_json(meta_path, {"fingerprint": fingerprint, "rows": row_count, "shards": total_workers, "format": "sample_ids.npy + delta.npy"})


def extract(args: argparse.Namespace) -> None:
    extract_dataset(args, "esconv")
    extract_dataset(args, "epitome")


def load_sharded_delta(outcome_dir: Path, dataset: str) -> Tuple[List[str], np.ndarray]:
    root = outcome_dir / dataset / "activation_shards"
    ids: List[str] = []
    blocks: List[np.ndarray] = []
    for shard in sorted(root.glob("shard_*")):
        sid_path = shard / "sample_ids.npy"
        delta_path = shard / "delta.npy"
        if sid_path.exists() and delta_path.exists():
            ids.extend(np.load(sid_path, allow_pickle=True).astype(str).tolist())
            blocks.append(np.load(delta_path, mmap_mode=None).astype(np.float32, copy=False))
    if not blocks:
        raise RuntimeError(f"No activation shards for {dataset}")
    return ids, np.concatenate(blocks, axis=0)


def parse_int_list(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def mean_or_nan(values: Sequence[float]) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if len(finite) else np.nan


def group_folds(groups: Sequence[str], folds: int, seed: int) -> Dict[str, int]:
    unique = sorted({str(g) for g in groups})
    rng = random.Random(seed)
    rng.shuffle(unique)
    return {g: i % folds for i, g in enumerate(unique)}


def oof_scores(samples: List[dict], ids: List[str], delta: np.ndarray, coord_meta: dict, group_key: str, folds: int, seed: int) -> np.ndarray:
    by_id = {sid: i for i, sid in enumerate(ids)}
    order = [by_id[row["sample_id"]] for row in samples]
    x = delta[order].astype(np.float32, copy=False)
    fold_by_group = group_folds([row[group_key] for row in samples], folds, seed)
    sample_folds = np.asarray([fold_by_group[str(row[group_key])] for row in samples], dtype=np.int64)
    set_indices = {name: np.asarray(indices, dtype=np.int64) for name, indices in coord_meta["sets"].items()}
    scores = np.zeros((len(samples), len(NEURON_SET_NAMES)), dtype=np.float32)
    for fold in range(folds):
        held = sample_folds == fold
        cal = ~held
        mean = x[cal].mean(axis=0)
        std = x[cal].std(axis=0) + EPS
        z = (x[held] - mean) / std
        for j, name in enumerate(NEURON_SET_NAMES):
            scores[held, j] = z[:, set_indices[name]].mean(axis=1)
    return scores


def esconv_threshold_by_conversation(rows: List[dict], fold_by_group: Dict[str, int], held_fold: int) -> float:
    vals = {}
    for row in rows:
        cid = str(row["conversation_id"])
        if fold_by_group[cid] != held_fold:
            vals.setdefault(cid, float(row["initial_emotion_intensity"]))
    if not vals:
        vals = {str(row["conversation_id"]): float(row["initial_emotion_intensity"]) for row in rows}
    return float(np.median(list(vals.values())))


def with_esconv_seed_fields(rows: List[dict], scores: np.ndarray, seed: int, folds: int) -> List[dict]:
    fold_by_group = group_folds([row["conversation_id"] for row in rows], folds, seed)
    out = []
    for i, row in enumerate(rows):
        copied = dict(row)
        fold = fold_by_group[str(row["conversation_id"])]
        threshold = esconv_threshold_by_conversation(rows, fold_by_group, fold)
        copied["cv_seed"] = seed
        copied["fold"] = fold
        copied["distress_bin"] = "High" if float(row["initial_emotion_intensity"]) > threshold else "Low"
        copied["scores"] = {name: float(scores[i, j]) for j, name in enumerate(NEURON_SET_NAMES)}
        out.append(copied)
    return out


def with_epitome_seed_fields(rows: List[dict], scores: np.ndarray, seed: int, folds: int) -> List[dict]:
    fold_by_group = group_folds([row["source_id"] for row in rows], folds, seed)
    out = []
    for i, row in enumerate(rows):
        copied = dict(row)
        copied["cv_seed"] = seed
        copied["fold"] = fold_by_group[str(row["source_id"])]
        copied["scores"] = {name: float(scores[i, j]) for j, name in enumerate(NEURON_SET_NAMES)}
        out.append(copied)
    return out


def conv_aggregate(rows: List[dict], score_name: str) -> List[dict]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["conversation_id"])].append(row)
    out = []
    for cid, block in grouped.items():
        base = {"conversation_id": cid, "cv_seed": block[0]["cv_seed"]}
        for distress in ("High", "Low"):
            for support in ("Affective", "Instrumental"):
                vals = [r["scores"][score_name] for r in block if r["distress_bin"] == distress and r["support_type"] == support]
                base[f"{distress}_{support}"] = mean_or_nan(vals)
        av = [r["scores"][score_name] for r in block if r["support_type"] == "Affective"]
        iv = [r["scores"][score_name] for r in block if r["support_type"] == "Instrumental"]
        base["affective"] = mean_or_nan(av)
        base["instrumental"] = mean_or_nan(iv)
        base["within_contrast"] = base["affective"] - base["instrumental"] if np.isfinite(base["affective"]) and np.isfinite(base["instrumental"]) else np.nan
        out.append(base)
    return out


def es_metric(conv_rows: List[dict], metric: str) -> float:
    if metric == "affective_minus_instrumental":
        return mean_or_nan([r["affective"] for r in conv_rows]) - mean_or_nan([r["instrumental"] for r in conv_rows])
    if metric == "within_conversation_contrast":
        return mean_or_nan([r["within_contrast"] for r in conv_rows if np.isfinite(r["within_contrast"])])
    ha = mean_or_nan([r["High_Affective"] for r in conv_rows if np.isfinite(r["High_Affective"])])
    hi = mean_or_nan([r["High_Instrumental"] for r in conv_rows if np.isfinite(r["High_Instrumental"])])
    la = mean_or_nan([r["Low_Affective"] for r in conv_rows if np.isfinite(r["Low_Affective"])])
    li = mean_or_nan([r["Low_Instrumental"] for r in conv_rows if np.isfinite(r["Low_Instrumental"])])
    return ha - hi - la + li


def epi_metric(rows: List[dict], score_name: str, mechanism: str, metric: str) -> float:
    vals = np.asarray([r["scores"][score_name] for r in rows], dtype=np.float64)
    labels = np.asarray([int(r[mechanism]) for r in rows], dtype=np.int64)
    if metric == "spearman":
        return float(spearmanr(labels, vals, nan_policy="omit").statistic) if len(set(labels.tolist())) > 1 else np.nan
    hi = vals[labels == 2]
    lo = vals[labels == 0]
    return float(hi.mean() - lo.mean()) if len(hi) and len(lo) else np.nan


def cluster_boot_values(items: List[dict], cluster_key: str, fn, repeats: int, seed: int) -> Tuple[float, float, float]:
    observed = float(fn(items)) if items else np.nan
    if repeats <= 0:
        return observed, np.nan, np.nan
    clusters = sorted({str(x[cluster_key]) for x in items})
    by_cluster: Dict[str, List[dict]] = defaultdict(list)
    for item in items:
        by_cluster[str(item[cluster_key])].append(item)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in tqdm(range(repeats), desc="bootstrap", leave=False):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        vals.append(float(fn([row for c in sampled for row in by_cluster[c]])))
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return observed, np.nan, np.nan
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return observed, float(lo), float(hi)


def permutation_paired_delta(items: List[dict], cluster_key: str, fn_a, fn_b, repeats: int, seed: int) -> float:
    observed = float(fn_a(items) - fn_b(items))
    if repeats <= 0 or not np.isfinite(observed):
        return np.nan
    clusters = sorted({str(x[cluster_key]) for x in items})
    by_cluster = {c: [x for x in items if str(x[cluster_key]) == c] for c in clusters}
    rng = np.random.default_rng(seed)
    count = 0
    for _ in tqdm(range(repeats), desc="permutation", leave=False):
        swapped = []
        for c in clusters:
            for row in by_cluster[c]:
                copied = dict(row)
                if rng.random() < 0.5:
                    copied["scores"] = dict(copied["scores"])
                    copied["scores"]["ser"], copied["scores"]["_control"] = copied["scores"]["_control"], copied["scores"]["ser"]
                swapped.append(copied)
        val = float(fn_a(swapped) - fn_b(swapped))
        count += abs(val) >= abs(observed)
    return (count + 1) / (repeats + 1)


def summarize_seed_rows(rows: List[dict], group_fields: List[str], value_field: str) -> List[dict]:
    grouped: Dict[Tuple[Any, ...], List[float]] = defaultdict(list)
    example: Dict[Tuple[Any, ...], dict] = {}
    for row in rows:
        key = tuple(row[f] for f in group_fields)
        grouped[key].append(to_float(row[value_field]) if "to_float" in globals() else float(row[value_field]))
        example[key] = row
    out = []
    for key, vals in grouped.items():
        arr = np.asarray(vals, dtype=np.float64)
        rec = {f: v for f, v in zip(group_fields, key)}
        rec.update({"mean": float(np.nanmean(arr)), "std": float(np.nanstd(arr)), "seed_n": len(vals)})
        out.append(rec)
    return out


def analyze_esconv_all(rows_by_seed: Dict[int, List[dict]], outcome_dir: Path, args: argparse.Namespace) -> List[dict]:
    seed_rows: List[dict] = []
    cell_rows: List[dict] = []
    delta_rows: List[dict] = []
    metrics = ("affective_minus_instrumental", "did", "within_conversation_contrast")
    for seed, rows in rows_by_seed.items():
        for ns in NEURON_SET_NAMES:
            conv = conv_aggregate(rows, ns)
            for distress in ("Low", "High"):
                for support in ("Instrumental", "Affective"):
                    field = f"{distress}_{support}"
                    vals = [r[field] for r in conv if np.isfinite(r[field])]
                    cell_rows.append({"cv_seed": seed, "neuron_set": ns, "distress": distress, "support_type": support, "mean": mean_or_nan(vals), "conversation_n": len(vals), "sample_n": len(rows)})
            for metric in metrics:
                val, lo, hi = cluster_boot_values(conv, "conversation_id", lambda x, metric=metric: es_metric(x, metric), args.bootstrap_repeats, seed)
                seed_rows.append({"cv_seed": seed, "neuron_set": ns, "metric": metric, "effect": val, "ci_low": lo, "ci_high": hi, "cluster_n": len(conv), "sample_n": len(rows)})
        for control in NEURON_SET_NAMES[1:]:
            for metric in metrics:
                for r in rows:
                    r["scores"]["_control"] = r["scores"][control]
                conv_ser = conv_aggregate(rows, "ser")
                conv_ctl = conv_aggregate(rows, "_control")
                paired = [{"conversation_id": a["conversation_id"], "ser": a, "ctl": b} for a, b in zip(sorted(conv_ser, key=lambda x: x["conversation_id"]), sorted(conv_ctl, key=lambda x: x["conversation_id"]))]
                fn_ser = lambda x, metric=metric: es_metric([p["ser"] for p in x], metric)
                fn_ctl = lambda x, metric=metric: es_metric([p["ctl"] for p in x], metric)
                val, lo, hi = cluster_boot_values(paired, "conversation_id", lambda x: fn_ser(x) - fn_ctl(x), args.bootstrap_repeats, seed)
                delta_rows.append({"cv_seed": seed, "comparison": f"ser_minus_{control}", "metric": metric, "delta": val, "ci_low": lo, "ci_high": hi, "cluster_n": len(paired)})
    write_csv(outcome_dir / "esconv" / "cell_summary.csv", cell_rows)
    write_csv(outcome_dir / "esconv" / "seed_effects.csv", seed_rows)
    write_csv(outcome_dir / "esconv" / "ser_control_paired_deltas.csv", delta_rows)
    write_csv(outcome_dir / "esconv" / "effect_summary.csv", summarize_seed_rows(seed_rows, ["neuron_set", "metric"], "effect"))
    write_csv(outcome_dir / "esconv" / "delta_summary.csv", summarize_seed_rows(delta_rows, ["comparison", "metric"], "delta"))
    return seed_rows


def analyze_epitome_all(rows_by_seed: Dict[int, List[dict]], outcome_dir: Path, args: argparse.Namespace) -> List[dict]:
    seed_rows: List[dict] = []
    level_rows: List[dict] = []
    delta_rows: List[dict] = []
    for seed, rows in rows_by_seed.items():
        for ns in NEURON_SET_NAMES:
            for mech in EPITOME_MECHS:
                for level in (0, 1, 2):
                    vals = [r["scores"][ns] for r in rows if int(r[mech]) == level]
                    level_rows.append({"cv_seed": seed, "neuron_set": ns, "mechanism": mech, "level": level, "mean": mean_or_nan(vals), "sample_n": len(vals), "source_n": len({r["source_id"] for r in rows if int(r[mech]) == level})})
                for metric in ("spearman", "er2_minus_er0"):
                    val, lo, hi = cluster_boot_values(rows, "source_id", lambda x, ns=ns, mech=mech, metric=metric: epi_metric(x, ns, mech, metric), args.bootstrap_repeats, seed)
                    seed_rows.append({"cv_seed": seed, "neuron_set": ns, "mechanism": mech, "metric": metric, "effect": val, "ci_low": lo, "ci_high": hi, "cluster_n": len({r["source_id"] for r in rows}), "sample_n": len(rows)})
        for control in NEURON_SET_NAMES[1:]:
            for metric in ("spearman", "er2_minus_er0"):
                val, lo, hi = cluster_boot_values(rows, "source_id", lambda x, control=control, metric=metric: epi_metric(x, "ser", "emotional_reaction", metric) - epi_metric(x, control, "emotional_reaction", metric), args.bootstrap_repeats, seed)
                delta_rows.append({"cv_seed": seed, "comparison": f"ser_minus_{control}", "mechanism": "emotional_reaction", "metric": metric, "delta": val, "ci_low": lo, "ci_high": hi, "cluster_n": len({r["source_id"] for r in rows})})
    write_csv(outcome_dir / "epitome" / "level_summary.csv", level_rows)
    write_csv(outcome_dir / "epitome" / "seed_effects.csv", seed_rows)
    write_csv(outcome_dir / "epitome" / "ser_control_paired_deltas.csv", delta_rows)
    write_csv(outcome_dir / "epitome" / "effect_summary.csv", summarize_seed_rows(seed_rows, ["neuron_set", "mechanism", "metric"], "effect"))
    write_csv(outcome_dir / "epitome" / "delta_summary.csv", summarize_seed_rows(delta_rows, ["comparison", "mechanism", "metric"], "delta"))
    return seed_rows


def analyze(args: argparse.Namespace) -> None:
    out = Path(args.outcome_dir)
    coord_meta = read_json(out / "coordinates.json")
    esconv = read_jsonl(out / "esconv" / "samples.jsonl")
    epitome = read_jsonl(out / "epitome" / "samples.jsonl")
    es_ids, es_delta = load_sharded_delta(out, "esconv")
    ep_ids, ep_delta = load_sharded_delta(out, "epitome")
    seeds = parse_int_list(args.cv_seeds)
    es_by_seed: Dict[int, List[dict]] = {}
    ep_by_seed: Dict[int, List[dict]] = {}
    for seed in seeds:
        log(f"Cross-fit scores seed={seed} folds={args.cv_folds}")
        es_scores = oof_scores(esconv, es_ids, es_delta, coord_meta, "conversation_id", args.cv_folds, seed)
        ep_scores = oof_scores(epitome, ep_ids, ep_delta, coord_meta, "source_id", args.cv_folds, seed)
        es_by_seed[seed] = with_esconv_seed_fields(esconv, es_scores, seed, args.cv_folds)
        ep_by_seed[seed] = with_epitome_seed_fields(epitome, ep_scores, seed, args.cv_folds)
    es_rows = analyze_esconv_all(es_by_seed, out, args)
    ep_rows = analyze_epitome_all(ep_by_seed, out, args)
    write_json(out / "analysis_summary.json", {"cv_folds": args.cv_folds, "cv_seeds": seeds, "bootstrap_repeats": args.bootstrap_repeats, "permutation_repeats": args.permutation_repeats, "boundary": "Frozen RQ1 SER replication only; first8 delta; no training or causal claim.", "esconv_seed_rows": len(es_rows), "epitome_seed_rows": len(ep_rows)})


def smoke(args: argparse.Namespace) -> None:
    out = Path(args.outcome_dir)
    assert args.parallel_gpus == len([x for x in args.cuda_devices.split(",") if x.strip()])
    assert args.workers_per_gpu == 1
    assert args.cv_folds >= 2
    assert parse_int_list(args.cv_seeds)
    if (out / "coordinates.json").exists():
        meta = read_json(out / "coordinates.json")
        assert "coordinates" in meta and "sets" in meta
    log("Smoke passed")


def validate_cli(args: argparse.Namespace) -> None:
    if args.seed != 42:
        log(f"WARNING: expected fixed seed 42; got {args.seed}")
    if args.workers_per_gpu != 1:
        raise ValueError("Use --workers-per-gpu 1; one worker is one full model copy")
    parse_torch_dtype(args.dtype)
    if args.attn_implementation == "none":
        args.attn_implementation = None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "extract", "analyze", "all", "smoke"], default="all")
    parser.add_argument("--rq1-outcome-dir", required=True)
    parser.add_argument("--epitome-dir", required=True)
    parser.add_argument("--esconv-dir", required=True)
    parser.add_argument("--outcome-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda-devices", default="0,1,2,3")
    parser.add_argument("--parallel-gpus", type=int, default=4)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-prompt-tokens", type=int, default=768)
    parser.add_argument("--dtype", default="bfloat16", choices=["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"])
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--permutation-repeats", type=int, default=5000)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-seeds", default="42,3407,2027")
    parser.add_argument("--calibration-groups", type=int, default=None)
    parser.add_argument("--max-esconv-samples", type=int, default=None)
    parser.add_argument("--max-epitome-samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--layerwise", action="store_true")
    parser.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    validate_cli(args)
    set_seed(args.seed)
    if args.stage in ("prepare", "all"):
        prepare(args)
    if args.stage in ("extract", "all"):
        extract(args)
    if args.stage in ("analyze", "all"):
        analyze(args)
    if args.stage == "smoke":
        smoke(args)


if __name__ == "__main__":
    main()
