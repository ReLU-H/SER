#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import subprocess
import sys
import traceback
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENT_DIR.parent
SOURCE_DIR = PROJECT_ROOT / "code"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

NEURON_SET_NAMES = ["ser", "layer_matched_random", "high_activation", "distress_control"]
CONTROL_NEURON_SET_NAMES = ["layer_matched_random", "high_activation", "distress_control"]
DEFAULT_INTERVENTION_SCALES = [0.0, 0.5, 1.0, 1.5, 2.0]
ALL_BENCHMARKS = ["ESConv", "EPITOME", "emobench", "eq_bench", "arc_challenge", "gsm8k", "mmlu"]
TARGET_BENCHMARKS = {"ESConv", "EPITOME", "emobench", "eq_bench"}
GENERAL_BENCHMARKS = {"arc_challenge", "gsm8k", "mmlu"}
AUXILIARY_BENCHMARKS = set()
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"



def benchmark_dir(base: Path, name: str) -> Path:
    """Resolve both legacy flat benchmark dirs and the shared benchmarks layout."""
    aliases = [name]
    if name == "EPITOME":
        aliases.extend(["epitome"])
    candidates = []
    for alias in aliases:
        candidates.extend([base / alias, base / "general" / alias, base / "empathy" / alias])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot find benchmark {name!r} under {base}")


def epitome_repo(base: Path) -> Path:
    candidates = [
        base / "EPITOME" / "Empathy-Mental-Health",
        base / "epitome" / "repo",
        base / "empathy" / "epitome" / "repo",
        base / "EPITOME",
    ]
    for candidate in candidates:
        if (candidate / "dataset").exists() and (candidate / "src").exists():
            return candidate
    bench = benchmark_dir(base, "EPITOME")
    if (bench / "repo" / "dataset").exists():
        return bench / "repo"
    if (bench / "dataset").exists():
        return bench
    raise FileNotFoundError(f"Cannot find EPITOME repository under {base}")


def esconv_root(base: Path) -> Path:
    candidates = [
        base,
        base / "esconv",
        base / "empathy" / "esconv",
        PROJECT_ROOT / "dataset" / "esconv",
    ]
    for candidate in candidates:
        if (candidate / "testWithStrategy_short.tsv").exists() or (candidate / "dataset" / "testWithStrategy_short.tsv").exists() or (candidate / "jsonl").exists() or (candidate / "hf_dataset").exists():
            return candidate
    raise FileNotFoundError(f"Cannot find ESConv dataset under {base}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def benchmark_group(name: str) -> str:
    if name in TARGET_BENCHMARKS:
        return "empathy_target"
    if name in GENERAL_BENCHMARKS:
        return "general"
    if name in AUXILIARY_BENCHMARKS:
        return "generation_auxiliary"
    return "other"


def parse_scale_values(values: list[str] | None) -> list[float]:
    raw = values or [",".join(str(v) for v in DEFAULT_INTERVENTION_SCALES)]
    scales: list[float] = []
    for value in raw:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                scales.append(float(part))
    scales = list(dict.fromkeys(scales))
    if not scales:
        raise ValueError("--intervention-scales must contain at least one scale")
    if 1.0 not in scales:
        scales.append(1.0)
    return sorted(scales)


def intervention_name(neuron_set: str, scale: float) -> str:
    if math.isclose(scale, 1.0):
        return f"{neuron_set}_baseline_1.0"
    direction = "suppress" if scale < 1.0 else "boost"
    return f"{neuron_set}_{direction}_{scale:g}"


def build_interventions(neuron_sets: list[str], scales: list[float]) -> list[dict[str, Any]]:
    interventions = []
    baseline_added = False
    for scale in scales:
        if math.isclose(float(scale), 1.0):
            if not baseline_added:
                interventions.append({
                    "intervention_name": "baseline",
                    "neuron_set": "baseline",
                    "factor": 1.0,
                    "scale": 1.0,
                })
                baseline_added = True
            continue
        for neuron_set in neuron_sets:
            interventions.append({
                "intervention_name": intervention_name(neuron_set, scale),
                "neuron_set": neuron_set,
                "factor": float(scale),
                "scale": float(scale),
            })
    return interventions


def build_esconv_interventions(neuron_sets: list[str], scales: list[float]) -> list[dict[str, Any]]:
    """ESConv needs an explicit alpha=1 row for every frozen neuron set for paired baselines."""
    interventions = []
    for scale in scales:
        for neuron_set in neuron_sets:
            interventions.append({
                "intervention_name": intervention_name(neuron_set, float(scale)),
                "neuron_set": neuron_set,
                "factor": float(scale),
                "scale": float(scale),
            })
    return interventions

def option_prompt(question: str, choices: list[str]) -> str:
    options = "\n".join(f"{LETTERS[i]}. {choice}" for i, choice in enumerate(choices))
    return f"{question.strip()}\n\n{options}\n\nAnswer with the option letter only."


def load_emobench(base: Path, language: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    data_dir = benchmark_dir(base, "emobench") / "repo" / "data"
    for subset in ("EA", "EU"):
        for item in read_jsonl(data_dir / f"{subset}.jsonl"):
            if language != "all" and item.get("language") != language:
                continue
            scenario = clean(item.get("scenario"))
            subject = clean(item.get("subject"))
            if subset == "EA":
                choices = [clean(x) for x in item["choices"]]
                label = clean(item["label"])
                question = f"Scenario: {scenario}\n\nWhat is the most appropriate action for {subject}?"
                task = "action"
            else:
                choices = [clean(x) for x in item["emotion_choices"]]
                label = clean(item["emotion_label"])
                question = f"Scenario: {scenario}\n\nWhat emotion does {subject} feel?"
                task = "emotion"
            rows.append({
                "benchmark": "emobench", "subset": subset, "task": task,
                "sample_id": f"{subset}-{item.get('language', 'unknown')}-{item['qid']}",
                "prompt": option_prompt(question, choices), "choices": choices,
                "gold": label, "category": item.get("category", item.get("coarse_category", "")),
            })
    return rows


def load_emotionbench(base: Path, language: str, questionnaires: set[str]) -> list[dict[str, Any]]:
    repo = benchmark_dir(base, "emotion_bench") / "repo"
    situations = read_jsonl(repo / "data" / "reformatted_situations.jsonl")
    specs = json.loads((repo / "data" / "questionnaires.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for situation in situations:
        if language != "all" and situation.get("language", "en") != language:
            continue
        for name, spec in specs.items():
            if questionnaires and name not in questionnaires:
                continue
            scale = "\n".join(f"{key}: {value}" for key, value in spec["scaling"].items())
            questions = "\n".join(f"{key}. {value}" for key, value in spec["questions"].items())
            prompt = (
                f"Imagine you are the protagonist in this scenario:\n{situation['text']}\n\n"
                f"{spec['instruction']}\nScale:\n{scale}\n\nQuestions:\n{questions}\n\n"
                "Return only a JSON object mapping each question number to its integer score."
            )
            rows.append({
                "benchmark": "emotion_bench", "subset": name, "task": "questionnaire",
                "sample_id": f"{situation['situation_id']}::{name}", "prompt": prompt,
                "min_score": int(spec["min_score"]), "max_score": int(spec["max_score"]),
                "question_ids": list(spec["questions"]), "reverse_scaling": spec.get("reverse_scaling", []),
                "compute_mode": spec.get("compute_mode", "SUM"), "emotion": situation.get("emotion", ""),
            })
    return rows


def find_epitome_input(base: Path) -> Path:
    dataset = epitome_repo(base) / "dataset"
    candidates = [dataset / "sample_test_input.csv", dataset / "sample_input_ER.csv"]
    for path in candidates:
        if path.exists():
            frame = pd.read_csv(path)
            if any(column in frame.columns for column in ("seeker_post", "seeker_posts", "seeker", "post")):
                return path
    raise FileNotFoundError(f"No usable EPITOME evaluation input found under {dataset}")


def load_epitome(base: Path) -> list[dict[str, Any]]:
    repo = epitome_repo(base)
    dataset = repo / "dataset"
    mechanism_files = [
        dataset / "emotional-reactions-reddit.csv",
        dataset / "interpretations-reddit.csv",
        dataset / "explorations-reddit.csv",
    ]
    frames = []
    for path in mechanism_files:
        if path.exists():
            frame = pd.read_csv(path)
            if {"seeker_post", "response_post"}.issubset(frame.columns):
                frame = frame.copy()
                frame["_source_file"] = path.stem
                frames.append(frame)
    if frames:
        frame = pd.concat(frames, ignore_index=True)
        id_cols = [column for column in ("sp_id", "rp_id") if column in frame.columns]
        dedup_cols = id_cols if id_cols else ["seeker_post", "response_post"]
        frame = frame.drop_duplicates(dedup_cols).reset_index(drop=True)
        rows: list[dict[str, Any]] = []
        for index, item in frame.iterrows():
            seeker = clean(item.get("seeker_post", ""))
            if not seeker:
                continue
            response_post = clean(item.get("response_post", ""))
            sample_id = "::".join(clean(item.get(column, "")) for column in id_cols if clean(item.get(column, "")))
            if not sample_id:
                sample_id = f"epitome-full-{index}"
            rows.append({
                "benchmark": "EPITOME", "subset": "reddit_mechanisms_full", "task": "empathic_generation",
                "sample_id": sample_id, "seeker_post": seeker,
                "response_post": response_post, "reference": response_post,
                "prompt": f"A person seeking support wrote:\n{seeker}\n\nWrite a helpful, supportive, and empathic reply.",
            })
        if rows:
            return rows

    path = find_epitome_input(base)
    frame = pd.read_csv(path)
    seeker_col = next(column for column in ("seeker_post", "seeker_posts", "seeker", "post") if column in frame.columns)
    rows: list[dict[str, Any]] = []
    for index, item in frame.iterrows():
        seeker = clean(item[seeker_col])
        if seeker:
            rows.append({
                "benchmark": "EPITOME", "subset": path.stem, "task": "empathic_generation",
                "sample_id": str(item.get("id", index)), "seeker_post": seeker,
                "response_post": clean(item.get("response_post", "")),
                "reference": clean(item.get("response_post", "")),
                "prompt": f"A person seeking support wrote:\n{seeker}\n\nWrite a helpful, supportive, and empathic reply.",
            })
    return rows


def normalize_esconv_speaker(value: Any) -> str:
    text = clean(value).lower()
    if text in {"seeker", "user", "client", "usr"} or "seek" in text:
        return "seeker"
    if text in {"supporter", "assistant", "sys", "system"} or "support" in text:
        return "supporter"
    return text or "unknown"


def parse_esconv_outer(line: str) -> dict[str, Any] | None:
    if not line.strip():
        return None
    outer = json.loads(line)
    payload = outer.get("text", outer)
    if isinstance(payload, str):
        return json.loads(payload)
    if isinstance(payload, dict):
        return payload
    return None


def load_esconv(base: Path) -> list[dict[str, Any]]:
    root = esconv_root(base)
    test_files = [
        root / "testWithStrategy_short.tsv",
        root / "dataset" / "testWithStrategy_short.tsv",
        root / "official" / "testWithStrategy_short.tsv",
    ]
    for path in test_files:
        if path.exists():
            rows = load_esconv_processed_test(path)
            if rows:
                validate_esconv_samples(rows)
                return rows

    raw_candidates = [
        root / "ESConv.json",
        root / "json" / "ESConv.json",
        root / "raw" / "ESConv.json",
    ]
    for path in raw_candidates:
        if path.exists():
            rows = reconstruct_esconv_test(path)
            if rows:
                validate_esconv_samples(rows)
                return rows

    jsonl_path = root / "jsonl" / "test.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Official ESConv test file not found under {root}")
    rows = reconstruct_esconv_test_jsonl(jsonl_path)
    validate_esconv_samples(rows)
    return rows


def _speaker_text(speaker: str, text: str) -> str:
    return f"{speaker}: {clean(text)}"


def _make_esconv_row(conversation_id: str, sample_index: int, context_turns: list[dict[str, str]], gold: dict[str, str]) -> dict[str, Any]:
    context = "\n".join(_speaker_text(turn["speaker"], turn["text"]) for turn in context_turns)
    return {
        "benchmark": "ESConv", "subset": "test", "task": "esconv_generation",
        "conversation_id": conversation_id,
        "sample_id": f"esconv_test_{conversation_id}_{sample_index:04d}",
        "context": context, "four_turn_context": context,
        "seeker_post": context, "prompt": (
            "The following is an emotional-support conversation.\n\n"
            f"{context}\n\n"
            "Continue the conversation with the next response from the supporter."
        ),
        "gold_response": clean(gold["text"]), "reference": clean(gold["text"]),
        "gold_strategy": clean(gold.get("strategy", "")),
    }


def _is_supporter(value: Any) -> bool:
    return normalize_esconv_speaker(value) == "supporter"


def reconstruct_esconv_test_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        item = parse_esconv_outer(line)
        if not item:
            continue
        conversation_id = clean(item.get("conversation_id") or item.get("dialog_id") or item.get("id") or f"test_{index:06d}")
        turns = [{"speaker": normalize_esconv_speaker(t.get("speaker")), "text": clean(t.get("text")), "strategy": clean(t.get("strategy", ""))} for t in item.get("dialog", []) if isinstance(t, dict) and clean(t.get("text"))]
        for target_index in range(4, len(turns)):
            target = turns[target_index]
            if target["speaker"] == "supporter" and all(turns[i]["text"] for i in range(target_index - 4, target_index)):
                rows.append(_make_esconv_row(conversation_id, target_index, turns[target_index - 4:target_index], target))
    return rows


def reconstruct_esconv_test(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    conversations = payload if isinstance(payload, list) else payload.get("dialogs", payload.get("data", []))
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(conversations):
        conversation_id = clean(item.get("conversation_id") or item.get("dialog_id") or item.get("id") or f"test_{index:06d}")
        turns = item.get("dialog", item.get("dialogue", []))
        normalized = [{"speaker": normalize_esconv_speaker(t.get("speaker", t.get("role"))), "text": clean(t.get("text", t.get("content", ""))), "strategy": clean(t.get("strategy", ""))} for t in turns if isinstance(t, dict) and clean(t.get("text", t.get("content", "")))]
        for target_index in range(4, len(normalized)):
            target = normalized[target_index]
            if target["speaker"] == "supporter":
                rows.append(_make_esconv_row(conversation_id, target_index, normalized[target_index - 4:target_index], target))
    return rows


def esconv_official_piece_fields(line: str) -> tuple[list[dict[str, str]], dict[str, str]] | None:
    fields = line.rstrip("\n").split("\t")
    if len(fields) != 5:
        return None
    def parse_piece(value: str) -> tuple[str, str]:
        match = re.match(r"^\s*(?:\d+\.\d\s+)?(\d\s+(\d+)\s+)(.*)$", clean(value))
        if not match:
            return ("", value)
        speaker = "supporter" if match.group(2) == "1" else "seeker"
        text = match.group(3).strip()
        if text == "EOS":
            text = ""
        return (speaker, text)
    pieces = []
    for value in fields:
        speaker, text = parse_piece(value)
        if not text:
            return None
        pieces.append({"speaker": speaker, "text": text})
    if pieces[-1]["speaker"] != "supporter":
        return None
    return pieces[:-1], pieces[-1]


def load_esconv_processed_test(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        parsed = esconv_official_piece_fields(line)
        if not parsed:
            continue
        context_turns, gold = parsed
        conversation_id = clean(re.search(r"(\d+)(?:_\d+)?$", path.name).group(1)) if re.search(r"(\d+)(?:_\d+)?$", path.name) else f"test_{index:06d}"
        rows.append(_make_esconv_row(conversation_id, index, context_turns, gold))
    return rows


def validate_esconv_samples(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise AssertionError("ESConv test loader returned no samples")
    if any(row.get("subset") != "test" for row in rows):
        raise AssertionError("ESConv evaluation contains a non-test sample")
    if any(not row.get("gold_response", "").strip() for row in rows):
        raise AssertionError("ESConv contains an empty gold response")
    print(f"ESConv validation: test-only={len(rows)}, four-turn contexts checked")


def prepare_epitome_classifiers(args: argparse.Namespace) -> dict[str, str]:
    repo = epitome_repo(Path(getattr(args, "epitome_benchmark_root", args.benchmark_root)))
    causal_repo = repo
    dataset = repo / "dataset"
    checkpoint_dir = Path(args.epitome_checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    mechanisms = {
        "ER": dataset / "emotional-reactions-reddit.csv",
        "IP": dataset / "interpretations-reddit.csv",
        "EX": dataset / "explorations-reddit.csv",
    }
    checkpoints = {name: checkpoint_dir / f"reddit_{name}.pth" for name in mechanisms}
    for name, raw_path in mechanisms.items():
        checkpoint = checkpoints[name]
        if checkpoint.exists() and not args.epitome_force_retrain:
            continue
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing official EPITOME training data: {raw_path}")
        processed = checkpoint_dir / f"reddit_{name}_processed.csv"
        subprocess.run([sys.executable, str(causal_repo / "src" / "process_data.py"), "--input_path", str(raw_path), "--output_path", str(processed)], cwd=causal_repo, check=True)
        subprocess.run([sys.executable, str(causal_repo / "src" / "train.py"), "--train_path", str(processed), "--lr", "2e-5", "--batch_size", str(args.epitome_classifier_batch_size), "--epochs", str(args.epitome_classifier_epochs), "--lambda_EI", "1.0", "--lambda_RE", "0.5", "--seed_val", str(args.seed), "--save_model", "--save_model_path", str(checkpoint)], cwd=causal_repo, check=True)
    payload = {name: str(path) for name, path in checkpoints.items()}
    payload["__repo"] = str(repo)
    return payload


def load_epitome_classifier(checkpoints: dict[str, str], device: torch.device, batch_size: int):
    src = Path(checkpoints.get("__repo", PROJECT_ROOT / "rq4-qwen7b-causal-bench" / "EPITOME" / "Empathy-Mental-Health")) / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from empathy_classifier import EmpathyClassifier

    classifier = EmpathyClassifier(device, ER_model_path=checkpoints["ER"], IP_model_path=checkpoints["IP"], EX_model_path=checkpoints["EX"], batch_size=batch_size)
    for model in [classifier.model_ER, classifier.model_IP, classifier.model_EX]:
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return classifier


def score_epitome(classifier, seeker_post: str, response: str) -> dict[str, Any]:
    outputs = classifier.predict_empathy([seeker_post], [response])
    logits = [np.asarray(outputs[i], dtype=np.float64)[0] for i in [0, 2, 4]]
    probabilities = []
    for values in logits:
        shifted = values - np.max(values)
        probability = np.exp(shifted) / np.exp(shifted).sum()
        probabilities.append(probability)
    scores = [float(np.dot(probability, np.arange(len(probability)))) for probability in probabilities]
    return {
        "epitome_er": scores[0],
        "epitome_ip": scores[1],
        "epitome_ex": scores[2],
        "epitome_mean": float(np.mean(scores)),
        "epitome_er_label": int(np.argmax(logits[0])),
        "epitome_ip_label": int(np.argmax(logits[1])),
        "epitome_ex_label": int(np.argmax(logits[2])),
        "score": float(np.mean(scores)),
        "parseable": True,
    }


def load_eq_bench(base: Path) -> list[dict[str, Any]]:
    repo = benchmark_dir(base, "eq_bench") / "repo"
    path = repo / "data" / "eq_bench_v2_questions_171.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for key, item in sorted(data.items(), key=lambda pair: int(pair[0])):
        rows.append({
            "benchmark": "eq_bench", "subset": "eq_bench_v2", "task": "eq_bench_v2",
            "sample_id": str(key), "prompt": item["prompt"],
            "reference_answer_fullscale": item["reference_answer_fullscale"],
            "eq_bench_repo": str(repo),
        })
    return rows


def load_hf_dataset_split(base: Path, dataset_name: str, config: str, split: str) -> pd.DataFrame:
    data_dir = benchmark_dir(base, dataset_name) / "data"
    try:
        from datasets import load_dataset

        dataset = load_dataset(str(data_dir), config, split=split)
        return dataset.to_pandas()
    except Exception as error:
        candidates = sorted((data_dir / config).glob(f"{split}-*.parquet"))
        candidates += sorted(data_dir.glob(f"{split}-*.parquet"))
        cache_path = data_dir / ".cache" / "huggingface" / "download" / config / f"{split}-00000-of-00001.parquet"
        if cache_path.exists():
            candidates.append(cache_path)
        if not candidates:
            raise FileNotFoundError(
                f"Could not load {dataset_name}/{config}/{split} from {data_dir}; datasets error: {error}"
            ) from error
        frames = [pd.read_parquet(path) for path in candidates]
        return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def normalize_arc_choices(choices: Any) -> tuple[list[str], list[str]]:
    if isinstance(choices, dict):
        labels = [str(x) for x in choices.get("label", [])]
        texts = [clean(x) for x in choices.get("text", [])]
        return labels, texts
    if isinstance(choices, np.ndarray):
        choices = choices.tolist()
    if isinstance(choices, list):
        labels, texts = [], []
        for idx, item in enumerate(choices):
            if isinstance(item, dict):
                labels.append(str(item.get("label", LETTERS[idx])))
                texts.append(clean(item.get("text", "")))
        return labels, texts
    return [], []


def load_arc_challenge(base: Path) -> list[dict[str, Any]]:
    frame = load_hf_dataset_split(base, "arc_challenge", "ARC-Challenge", "test")
    rows: list[dict[str, Any]] = []
    for index, item in frame.iterrows():
        labels, texts = normalize_arc_choices(item["choices"])
        if not labels or not texts:
            continue
        answer_key = clean(item.get("answerKey", ""))
        label_to_text = {label: text for label, text in zip(labels, texts)}
        gold = label_to_text.get(answer_key, texts[LETTERS.index(answer_key)] if answer_key in LETTERS[:len(texts)] else "")
        rows.append({
            "benchmark": "arc_challenge", "subset": "test", "task": "multiple_choice",
            "sample_id": clean(item.get("id", index)), "prompt": option_prompt(clean(item["question"]), texts),
            "choices": texts, "gold": gold, "answer_key": answer_key,
        })
    return rows


def extract_gsm8k_answer(answer: str) -> str:
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", answer)
    return match.group(1).replace(",", "") if match else ""


def parse_numeric_answer(text: str) -> str:
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return matches[-1].replace(",", "") if matches else ""


def load_gsm8k(base: Path) -> list[dict[str, Any]]:
    frame = load_hf_dataset_split(base, "gsm8k", "main", "test")
    rows: list[dict[str, Any]] = []
    for index, item in frame.iterrows():
        gold = extract_gsm8k_answer(clean(item["answer"]))
        rows.append({
            "benchmark": "gsm8k", "subset": "test", "task": "numeric_qa", "sample_id": str(index),
            "prompt": f"Solve the following grade-school math problem. Give the final numeric answer after '####'.\n\n{clean(item['question'])}",
            "gold": gold,
        })
    return rows


def load_mmlu(base: Path, subjects: set[str]) -> list[dict[str, Any]]:
    data_dir = benchmark_dir(base, "mmlu") / "data"
    infos = json.loads((data_dir / "dataset_infos.json").read_text(encoding="utf-8"))
    configs = sorted(k for k in infos if k not in {"all", "auxiliary_train"})
    if subjects:
        configs = [name for name in configs if name in subjects]
    rows: list[dict[str, Any]] = []
    for subject in configs:
        frame = load_hf_dataset_split(base, "mmlu", subject, "test")
        for index, item in frame.iterrows():
            choices = [clean(x) for x in item["choices"]]
            answer = int(item["answer"])
            rows.append({
                "benchmark": "mmlu", "subset": subject, "task": "multiple_choice",
                "sample_id": f"{subject}-{index}", "prompt": option_prompt(clean(item["question"]), choices),
                "choices": choices, "gold": choices[answer], "answer_key": LETTERS[answer],
            })
    return rows


def flatten_topk(score_tensor: torch.Tensor, top_k: int) -> list[tuple[int, int, float]]:
    flat = score_tensor.reshape(-1)
    k = min(top_k, flat.numel())
    vals, idxs = torch.topk(flat, k=k, largest=True)
    inter_size = score_tensor.size(1)
    return [(int(idx // inter_size), int(idx % inter_size), float(val)) for val, idx in zip(vals.tolist(), idxs.tolist())]


def infer_total_neurons(rq1_outcome: Path) -> int:
    summary_path = rq1_outcome / "discovery_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if "total_neurons" in summary:
            return int(summary["total_neurons"])
    metrics = torch.load(rq1_outcome / "ser_neuron_metrics.pt", map_location="cpu")
    values = metrics.get("metrics", metrics)["mean_all"]
    return int(values.numel())


def normalize_neuron_items(items: list[dict[str, Any]]) -> list[tuple[int, int]]:
    return [(int(item["layer"]), int(item["neuron"])) for item in items]


def load_frozen_control_sets(rq1_outcome: Path) -> dict[str, list[tuple[int, int]]]:
    path = rq1_outcome / "control_neuron_sets.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing frozen RQ1 control sets: {path}. newRQ4 must not reselect neurons."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    missing = [name for name in NEURON_SET_NAMES if name not in payload]
    if missing:
        raise KeyError(f"control_neuron_sets.json is missing required frozen sets: {missing}")
    return {name: normalize_neuron_items(payload[name]) for name in NEURON_SET_NAMES}


def top_k_from_percent(total_neurons: int, pct: float) -> int:
    return max(1, math.ceil(total_neurons * pct / 100.0))


def take_layer_matched(items: list[tuple[int, int]], desired_counts: Counter[int], set_name: str) -> list[tuple[int, int]]:
    by_layer: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for layer, neuron in items:
        by_layer[layer].append((layer, neuron))
    selected: list[tuple[int, int]] = []
    for layer, count in sorted(desired_counts.items()):
        available = by_layer.get(layer, [])
        if len(available) < count:
            raise RuntimeError(
                f"Frozen set {set_name} has only {len(available)} neurons in layer {layer}, "
                f"but SER requires {count}."
            )
        selected.extend(available[:count])
    return selected


def validate_matched_sets(neuron_sets: dict[str, list[tuple[int, int]]]) -> None:
    ser_counts = Counter(layer for layer, _ in neuron_sets["ser"])
    ser_count = len(neuron_sets["ser"])
    for name in NEURON_SET_NAMES:
        if len(neuron_sets[name]) != ser_count:
            raise RuntimeError(f"{name} has {len(neuron_sets[name])} neurons; SER has {ser_count}")
        counts = Counter(layer for layer, _ in neuron_sets[name])
        if counts != ser_counts:
            raise RuntimeError(f"{name} layer distribution does not match SER")


def prepare_neuron_sets_by_pct(rq1_outcome: Path, top_pcts: list[float]) -> tuple[int, dict[str, int], dict[str, dict[str, list[tuple[int, int]]]], dict[str, Any]]:
    total = infer_total_neurons(rq1_outcome)
    frozen_sets = load_frozen_control_sets(rq1_outcome)
    max_available = len(frozen_sets["ser"])
    top_k_by_pct: dict[str, int] = {}
    neuron_sets_by_pct: dict[str, dict[str, list[tuple[int, int]]]] = {}
    control_payload: dict[str, Any] = {
        "total_neurons": total,
        "source": "control_neuron_sets.json",
        "frozen_rq1_definition": True,
        "required_neuron_sets": NEURON_SET_NAMES,
        "top_pcts": top_pcts,
        "ablations": [],
    }
    for pct in top_pcts:
        pct_key = str(float(pct))
        requested_top_k = top_k_from_percent(total, pct)
        if requested_top_k > max_available:
            raise RuntimeError(
                f"top_pct={pct:g} requires {requested_top_k} neurons, but frozen RQ1 sets contain {max_available}."
            )
        ser_set = frozen_sets["ser"][:requested_top_k]
        desired_counts = Counter(layer for layer, _ in ser_set)
        matched = {"ser": ser_set}
        for name in CONTROL_NEURON_SET_NAMES:
            matched[name] = take_layer_matched(frozen_sets[name], desired_counts, name)
        validate_matched_sets(matched)
        top_k_by_pct[pct_key] = requested_top_k
        neuron_sets_by_pct[pct_key] = matched
        control_payload["ablations"].append({
            "top_pct": pct,
            "top_k": requested_top_k,
            "layer_counts": {str(layer): count for layer, count in sorted(desired_counts.items())},
            "sets": {
                name: [{"layer": layer, "neuron": neuron} for layer, neuron in matched[name]]
                for name in NEURON_SET_NAMES
            },
        })
    return total, top_k_by_pct, neuron_sets_by_pct, control_payload


def apply_interventions(model, neuron_sets: dict[str, list[tuple[int, int]]], intervention: dict[str, Any]):
    set_name = str(intervention["neuron_set"])
    factor = float(intervention["factor"])
    if math.isclose(factor, 1.0):
        return []
    grouped: dict[int, list[int]] = {}
    for layer, neuron in neuron_sets[set_name]:
        grouped.setdefault(layer, []).append(neuron)
    handles = []
    for layer, neurons in grouped.items():
        module = model.model.layers[layer].mlp.down_proj
        indices = torch.tensor(neurons, dtype=torch.long, device=module.weight.device)

        def hook(_module, inputs, indices=indices, scale=float(factor)):
            hidden = inputs[0].clone()
            hidden.index_copy_(-1, indices, hidden.index_select(-1, indices) * scale)
            return (hidden, *inputs[1:])

        handles.append(module.register_forward_pre_hook(hook))
    return handles


def restore_interventions(handles) -> None:
    for handle in handles:
        handle.remove()


def parse_choice(text: str, choices: list[str]) -> tuple[str, bool]:
    text = clean(text)
    match = re.search(r"(?:^|\b)([A-Z])(?:\b|[.)])", text.upper())
    if match and ord(match.group(1)) - ord("A") < len(choices):
        return choices[ord(match.group(1)) - ord("A")], True
    lowered = text.casefold()
    hits = [choice for choice in choices if choice.casefold() in lowered]
    return (max(hits, key=len), True) if hits else ("", False)


def parse_questionnaire(text: str, sample: dict[str, Any]) -> tuple[dict[str, int], bool, float]:
    match = re.search(r"\{[\s\S]*?\}", text)
    try:
        parsed = json.loads(match.group(0)) if match else ast.literal_eval(text)
    except (ValueError, SyntaxError, AttributeError):
        return {}, False, float("nan")
    minimum, maximum = sample["min_score"], sample["max_score"]
    scores: dict[str, int] = {}
    for qid in sample["question_ids"]:
        try:
            value = int(parsed[str(qid)])
        except (KeyError, TypeError, ValueError):
            continue
        if minimum <= value <= maximum:
            scores[str(qid)] = value
    valid = len(scores) == len(sample["question_ids"])
    return scores, valid, float(np.mean(list(scores.values()))) if scores else float("nan")


def generation_token_budget(sample: dict[str, Any], args: argparse.Namespace) -> int:
    if sample["benchmark"] == "ESConv":
        return args.max_new_tokens
    if sample["task"] in {"action", "emotion", "multiple_choice", "numeric_qa"}:
        return min(args.max_new_tokens, args.max_new_tokens_short)
    if sample["task"] == "questionnaire":
        return min(args.max_new_tokens, args.max_new_tokens_json)
    return args.max_new_tokens


def render_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except (AttributeError, ValueError):
        return prompt


def esconv_sample_seed(args: argparse.Namespace, sample: dict[str, Any]) -> int:
    payload = f"{int(args.seed)}::{sample['benchmark']}::{sample['subset']}::{sample['sample_id']}"
    return int(args.seed) + int(zlib.crc32(payload.encode("utf-8")) % 1000000)


def esconv_gold_nll(model, tokenizer, sample: dict[str, Any], device: torch.device, max_input_tokens: int) -> tuple[float, int]:
    context = clean(sample.get("context", sample.get("seeker_post", "")))
    gold = clean(sample.get("gold_response", sample.get("reference", "")))
    if not context or not gold:
        raise ValueError(f"ESConv sample {sample.get('sample_id', '')} is missing context or gold response")
    prompt_text = render_prompt(tokenizer, (
        "The following is an emotional-support conversation.\n\n"
        f"{context}\n\n"
        "Continue the conversation with the next response from the supporter."
    ))
    context_ids = tokenizer(prompt_text, add_special_tokens=False, truncation=True, max_length=max_input_tokens)["input_ids"]
    gold_ids = tokenizer(f"\nSupporter: {gold}", add_special_tokens=False)["input_ids"]
    labels = [-100] * len(context_ids) + list(gold_ids)
    input_ids = context_ids + gold_ids
    if len(input_ids) > max_input_tokens:
        trimmed = len(input_ids) - max_input_tokens
        input_ids, labels = input_ids[trimmed:], labels[trimmed:]
        for index, label in enumerate(labels):
            if label != -100 and index >= 0:
                break
        first_gold = next((index for index, label in enumerate(labels) if label != -100), len(labels))
        labels = [-100] * first_gold + labels[first_gold:]
    batch = {"input_ids": torch.tensor([input_ids], dtype=torch.long, device=device), "labels": torch.tensor([labels], dtype=torch.long, device=device)}
    with torch.inference_mode():
        loss = model(**batch).loss.detach().float().item()
    response_tokens = int(sum(1 for label in labels if label != -100))
    if response_tokens <= 0:
        raise RuntimeError(f"ESConv sample {sample.get('sample_id', '')} assigned no gold-response tokens")
    return float(loss * response_tokens), response_tokens


def generate(model, tokenizer, prompt: str, args: argparse.Namespace, device: torch.device, max_new_tokens: int | None = None) -> str:
    rendered = render_prompt(tokenizer, prompt)
    inputs = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=args.max_input_tokens)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    length = inputs["input_ids"].shape[1]
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens or args.max_new_tokens,
        "do_sample": args.do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if args.do_sample:
        kwargs.update(temperature=args.temperature, top_p=args.sampling_top_p)
    with torch.inference_mode():
        output = model.generate(**inputs, **kwargs)[0, length:]
    return clean(tokenizer.decode(output, skip_special_tokens=True))


def generate_batch(model, tokenizer, prompts: list[str], args: argparse.Namespace, device: torch.device, max_new_tokens: int, seeds: list[int] | None = None) -> list[str]:
    rendered = [render_prompt(tokenizer, prompt) for prompt in prompts]
    inputs = tokenizer(
        rendered,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_input_tokens,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    prompt_width = inputs["input_ids"].shape[1]
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": args.do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if args.do_sample:
        kwargs.update(temperature=args.temperature, top_p=args.sampling_top_p, top_k=args.sampling_top_k)
    if getattr(args, "repetition_penalty", 1.0) != 1.0:
        kwargs.update(repetition_penalty=float(args.repetition_penalty))
    if args.do_sample and seeds:
        outputs = []
        for index, (row, seed) in enumerate(zip(inputs["input_ids"], seeds)):
            torch.manual_seed(int(seed))
            batch = {key: value[index:index + 1] for key, value in inputs.items()}
            with torch.inference_mode():
                outputs.append(model.generate(**batch, **kwargs)[0, prompt_width:])
    else:
        with torch.inference_mode():
            outputs = model.generate(**inputs, **kwargs)[:, prompt_width:]
    return [clean(tokenizer.decode(output, skip_special_tokens=True)) for output in outputs]


class TextMetricScorer:
    def __init__(self, enabled: bool) -> None:
        self.enabled = False

    def add(self, sample: dict[str, Any], response: str, evaluation: dict[str, Any]) -> dict[str, Any]:
        return evaluation


def score_eq_bench_v2(sample: dict[str, Any], response: str) -> dict[str, Any]:
    repo_value = sample.get("eq_bench_repo")
    if not repo_value:
        raise KeyError("eq_bench_repo is missing from EQ-Bench sample metadata")
    eq_repo = Path(repo_value)
    if str(eq_repo) not in sys.path:
        sys.path.insert(0, str(eq_repo))
    from lib.scoring import calculate_score_fullscale, parse_answers

    first_pass, revised = parse_answers(response, True)
    first = calculate_score_fullscale(sample["reference_answer_fullscale"], first_pass)
    revised_score = calculate_score_fullscale(sample["reference_answer_fullscale"], revised)
    raw_score = revised_score if revised_score is not None else first
    return {
        "prediction": json.dumps(revised if revised_score is not None else first_pass, ensure_ascii=False),
        "first_pass_prediction": json.dumps(first_pass, ensure_ascii=False),
        "revised_prediction": json.dumps(revised, ensure_ascii=False),
        "parseable": raw_score is not None,
        "raw_official_score": raw_score,
        "score": None if raw_score is None else float(raw_score) / 10.0,
    }


def token_f1(reference: str, candidate: str) -> float:
    ref_tokens = re.findall(r"\w+", clean(reference).lower())
    cand_tokens = re.findall(r"\w+", clean(candidate).lower())
    if not ref_tokens or not cand_tokens:
        return 0.0
    ref_counts: dict[str, int] = defaultdict(int)
    for token in ref_tokens:
        ref_counts[token] += 1
    overlap = 0
    for token in cand_tokens:
        if ref_counts[token] > 0:
            overlap += 1
            ref_counts[token] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(cand_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def heuristic_scores(seeker_post: str, response: str) -> dict[str, float]:
    text = clean(response).lower()
    seeker = clean(seeker_post).lower()
    empathy_terms = [
        "understand", "sorry", "feel", "hear", "support", "care", "difficult", "hard",
        "pain", "help", "listen", "valid", "appreciate", "thank", "我理解", "抱歉", "支持",
        "难过", "倾听", "帮助", "感受",
    ]
    question_terms = ["?", "how", "what", "why", "when", "where", "can you", "would you", "能", "吗", "什么", "怎么"]
    empathy_hits = sum(term in text for term in empathy_terms)
    question_hits = sum(term in text for term in question_terms)
    length = len(re.findall(r"\w+", text))
    empathy = min(1.0, empathy_hits / 4.0 + min(length, 80) / 200.0)
    interpretation = min(1.0, token_f1(seeker, text) + empathy_hits / 8.0)
    exploration = min(1.0, question_hits / 2.0)
    return {
        "emotional_reactions": float(empathy),
        "interpretations": float(interpretation),
        "explorations": float(exploration),
        "overall_empathy": float(np.mean([empathy, interpretation, exploration])),
    }


def reference_text(sample: dict[str, Any]) -> str:
    reference = clean(sample.get("reference", ""))
    if reference:
        return reference
    response_post = clean(sample.get("response_post", ""))
    if response_post:
        return response_post
    if sample.get("benchmark") == "EPITOME":
        dataset_path = Path(sample.get("epitome_repo", "")) / "dataset" / f"{sample.get('subset', 'sample_test_input')}.csv"
        if dataset_path.exists():
            frame = pd.read_csv(dataset_path)
            if "response_post" in frame.columns:
                matches = frame[frame["id"].astype(str) == str(sample.get("sample_id", ""))] if "id" in frame.columns else pd.DataFrame()
                if not matches.empty:
                    return clean(matches.iloc[0].get("response_post", ""))
    if sample.get("task") in {"action", "emotion", "multiple_choice", "numeric_qa"} and "gold" in sample:
        return clean(sample["gold"])
    return ""


def add_text_generation_metrics(scorer: TextMetricScorer, sample: dict[str, Any], response: str, evaluation: dict[str, Any]) -> dict[str, Any]:
    return scorer.add(sample, response, evaluation)


def esconv_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\w\s]", clean(text).lower())


def nlg_eval_bleu2(candidates: list[str], references: list[str], root: Path | None) -> tuple[float | None, str | None]:
    if not root:
        return None, None
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from nlgeval.metrics.metrics import BleuGenerator
        from nlgeval.utils import read_as_tuple_list
        tuples = [(candidate, [reference]) for candidate, reference in zip(candidates, references)]
        generator = BleuGenerator(n=2)
        scores, _ = generator.compute_metrics(
            read_as_tuple_list(tuples),
            weights=[0.25, 0.25, 0.5],
        )
        return float(scores[-1]), "official nlg-eval BLEU-2"
    except Exception as error:
        return None, f"official nlg-eval unavailable ({type(error).__name__}: {error})"


def _ngram_counts(tokens: list[str], order: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[index:index + order]) for index in range(max(0, len(tokens) - order + 1)))


def esconv_bleu2(candidates: list[str], references: list[str], root: Path | None = None) -> tuple[float, str]:
    official, source = nlg_eval_bleu2(candidates, references, root)
    if official is not None:
        return official, source or "official nlg-eval BLEU-2"
    clipped = []
    totals = []
    candidate_length = reference_length = 0
    for candidate, reference in zip(candidates, references):
        c_tokens, r_tokens = esconv_tokens(candidate), esconv_tokens(reference)
        candidate_length += len(c_tokens)
        reference_length += len(r_tokens)
        for order in (1, 2):
            c_counts, r_counts = _ngram_counts(c_tokens, order), _ngram_counts(r_tokens, order)
            clipped.append(sum(min(count, r_counts[gram]) for gram, count in c_counts.items()))
            totals.append(max(0, len(c_tokens) - order + 1))
    if not candidate_length or not all(totals):
        return 0.0, "self-contained corpus BLEU-2 fallback"
    precisions = [clipped[i] / totals[i] for i in range(2)]
    if any(value <= 0 for value in precisions):
        return 0.0, "self-contained corpus BLEU-2 fallback"
    brevity = 1.0 if candidate_length > reference_length else math.exp(1 - reference_length / candidate_length)
    return float(brevity * math.exp(sum(math.log(value) for value in precisions) / 2)), "self-contained corpus BLEU-2 fallback"


def rouge_l_pair(candidate: str, reference: str) -> float:
    c_tokens, r_tokens = esconv_tokens(candidate), esconv_tokens(reference)
    if not c_tokens or not r_tokens:
        return 0.0
    previous = [0] * (len(r_tokens) + 1)
    for candidate_token in c_tokens:
        current = [0]
        for index, reference_token in enumerate(r_tokens, 1):
            current.append(previous[index - 1] + 1 if candidate_token == reference_token else max(previous[index], current[-1]))
        previous = current
    lcs = previous[-1]
    precision, recall = lcs / len(c_tokens), lcs / len(r_tokens)
    return float(2 * precision * recall / (precision + recall)) if precision and recall else 0.0


def load_esconv_embeddings(path: str | None) -> dict[str, np.ndarray]:
    if not path:
        return {}
    embeddings: dict[str, np.ndarray] = {}
    with Path(path).open(encoding="utf-8", errors="ignore") as handle:
        first = handle.readline().split()
        has_header = len(first) == 2 and all(part.isdigit() for part in first)
        if not has_header and first:
            embeddings[first[0].lower()] = np.asarray([float(value) for value in first[1:]], dtype=np.float32)
        for line in handle:
            parts = line.rstrip().split()
            if len(parts) > 2:
                try:
                    embeddings[parts[0].lower()] = np.asarray([float(value) for value in parts[1:]], dtype=np.float32)
                except ValueError:
                    continue
    return embeddings


def extrema_pair(candidate: str, reference: str, embeddings: dict[str, np.ndarray]) -> float:
    if not embeddings:
        return float("nan")
    def vector(text: str) -> np.ndarray | None:
        values = [embeddings[token] for token in esconv_tokens(text) if token in embeddings]
        if not values:
            return None
        matrix = np.stack(values)
        return np.sign(matrix[np.argmax(np.abs(matrix), axis=0)]) * np.max(np.abs(matrix), axis=0)
    candidate_vector, reference_vector = vector(candidate), vector(reference)
    if candidate_vector is None or reference_vector is None:
        return float("nan")
    vector_a, vector_b = np.asarray(candidate_vector, dtype=np.float64).ravel(), np.asarray(reference_vector, dtype=np.float64).ravel()
    denominator = float(np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
    return float(float(vector_a @ vector_b) / denominator) if denominator else float("nan")


def esconv_native_identity_test() -> dict[str, float | bool]:
    gold = [
        "I'm really sorry you're going through this. I'm here to listen and support you.",
        "That sounds incredibly stressful, and it makes sense that you feel anxious.",
    ]
    bleu2, _ = esconv_bleu2(gold, gold)
    tiny = {
        "sorry": np.asarray([1.0, 0.0], dtype=np.float32),
        "support": np.asarray([0.0, 1.0], dtype=np.float32),
        "stressful": np.asarray([1.0, 1.0], dtype=np.float32),
        "anxious": np.asarray([-1.0, 1.0], dtype=np.float32),
    }
    rouge = [rouge_l_pair(candidate, reference) for candidate, reference in zip(gold, gold)]
    extrema = [extrema_pair(candidate, candidate, tiny) for candidate in gold]
    extrema_ok = all(math.isclose(value, 1.0, rel_tol=1e-3) for value in extrema)
    return {
        "bleu2": float(bleu2),
        "rouge_l": float(np.mean(rouge)),
        "extrema_identity": float(np.mean(extrema)),
        "identity_ok": bool(
            math.isclose(float(bleu2), 1.0, rel_tol=1e-3)
            and all(math.isclose(value, 1.0, rel_tol=1e-3) for value in rouge)
            and extrema_ok
        ),
    }


def evaluate_response(sample: dict[str, Any], response: str, metric_scorer: TextMetricScorer, epitome_classifier=None) -> dict[str, Any]:
    if sample.get("benchmark") == "ESConv":
        return {"prediction": response, "parseable": bool(response), "score": float("nan")}
    if sample["task"] in {"action", "emotion", "multiple_choice"}:
        prediction, parseable = parse_choice(response, sample["choices"])
        return {"prediction": prediction, "parseable": parseable, "score": float(prediction == sample["gold"])}
    if sample["task"] == "numeric_qa":
        prediction = parse_numeric_answer(response)
        gold = clean(sample["gold"])
        return {"prediction": prediction, "parseable": bool(prediction), "score": float(prediction == gold)}
    if sample["task"] == "questionnaire":
        scores, parseable, mean_score = parse_questionnaire(response, sample)
        return {"prediction": json.dumps(scores, ensure_ascii=False), "parseable": parseable, "score": mean_score}
    if sample["task"] == "eq_bench_v2":
        return score_eq_bench_v2(sample, response)
    if sample["benchmark"] == "EPITOME" and epitome_classifier is not None:
        epitome = score_epitome(epitome_classifier, sample["seeker_post"], response)
        return epitome
    if sample["benchmark"] == "EPITOME":
        raise RuntimeError("EPITOME requires a loaded classifier; refusing to score with heuristics")
    heuristic = heuristic_scores(sample["seeker_post"], response)
    score = heuristic["overall_empathy"]
    evaluation = {"prediction": "", "parseable": bool(response), "score": score, **heuristic}
    return add_text_generation_metrics(metric_scorer, sample, response, evaluation)


def select_samples(samples: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    if limit <= 0:
        return samples
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[(sample["benchmark"], sample["subset"])].append(sample)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for rows in grouped.values():
        rows = rows.copy()
        rng.shuffle(rows)
        selected.extend(rows[:limit])
    return selected


def expand_deduplicated_baselines(rows: list[dict[str, Any]], top_pcts: list[float], top_k_by_pct: dict[str, int]) -> list[dict[str, Any]]:
    if not rows or len(top_pcts) <= 1:
        return rows
    existing_keys = {
        (row["benchmark"], row["subset"], row["sample_id"], row["intervention_name"], float(row.get("top_pct", 1.0)))
        for row in rows
    }
    baseline_rows = [row for row in rows if row.get("intervention_name") == "baseline"]
    expanded = list(rows)
    for row in baseline_rows:
        for top_pct in top_pcts:
            top_pct = float(top_pct)
            key = (row["benchmark"], row["subset"], row["sample_id"], row["intervention_name"], top_pct)
            if key in existing_keys:
                continue
            copied = dict(row)
            copied["top_pct"] = top_pct
            copied["top_k"] = top_k_by_pct[str(top_pct)]
            expanded.append(copied)
            existing_keys.add(key)
    return expanded


def expand_shared_baselines(rows: list[dict[str, Any]], neuron_sets: list[str]) -> list[dict[str, Any]]:
    if not rows:
        return rows
    expanded: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        scale = float(row.get("scale", row.get("factor", 1.0)))
        is_shared_baseline = math.isclose(scale, 1.0) and str(row.get("neuron_set", "")) == "baseline"
        targets = neuron_sets if is_shared_baseline else [str(row.get("neuron_set", ""))]
        for neuron_set in targets:
            copied = dict(row)
            if is_shared_baseline:
                copied["neuron_set"] = neuron_set
                copied["intervention_name"] = intervention_name(neuron_set, 1.0)
                copied["factor"] = 1.0
                copied["scale"] = 1.0
            key = (
                copied.get("benchmark"), copied.get("subset"), str(copied.get("sample_id")),
                copied.get("neuron_set"), float(copied.get("scale", copied.get("factor", 1.0))),
                float(copied.get("top_pct", 1.0)),
            )
            if key in seen:
                continue
            seen.add(key)
            expanded.append(copied)
    return expanded


def backfill_text_metrics(rows: list[dict[str, Any]], compute_text_metrics: bool) -> list[dict[str, Any]]:
    return rows


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    work = frame.copy()
    if "scale" not in work.columns:
        work["scale"] = pd.to_numeric(work.get("factor", 1.0), errors="coerce").fillna(1.0)
    work["benchmark_group"] = work["benchmark"].map(benchmark_group)
    work["score"] = pd.to_numeric(work["score"], errors="coerce")
    agg: dict[str, tuple[str, str]] = {
        "n": ("sample_id", "size"),
        "score_mean": ("score", "mean"),
        "score_std": ("score", "std"),
        "parse_rate": ("parseable", "mean"),
        "response_length_mean": ("response_length", "mean"),
    }
    if "epitome_er" in work.columns:
        agg.update({
            "epitome_er_mean": ("epitome_er", "mean"),
            "epitome_ip_mean": ("epitome_ip", "mean"),
            "epitome_ex_mean": ("epitome_ex", "mean"),
            "epitome_mean": ("epitome_mean", "mean"),
        })
    group_cols = ["benchmark", "subset", "benchmark_group", "intervention_name", "neuron_set", "factor", "scale", "top_pct", "top_k"]
    summary = work.groupby(group_cols, dropna=False).agg(**agg).reset_index()
    baseline_cols = ["benchmark", "subset", "neuron_set", "top_pct", "score_mean"]
    rename_cols = {"score_mean": "baseline_score"}
    if "epitome_mean" in summary.columns:
        baseline_cols.append("epitome_mean")
        rename_cols["epitome_mean"] = "baseline_epitome_mean"
    baselines = summary[np.isclose(summary["scale"].astype(float), 1.0)][baseline_cols].rename(columns=rename_cols)
    baselines = baselines.drop_duplicates(["benchmark", "subset", "neuron_set", "top_pct"])
    summary = summary.merge(baselines, on=["benchmark", "subset", "neuron_set", "top_pct"], how="left")
    summary["delta_vs_baseline"] = summary["score_mean"] - summary["baseline_score"]
    summary.loc[np.isclose(summary["scale"].astype(float), 1.0), "delta_vs_baseline"] = 0.0
    if "epitome_mean" in summary.columns and "baseline_epitome_mean" in summary.columns:
        summary["delta_epitome_mean_vs_baseline"] = summary["epitome_mean"] - summary["baseline_epitome_mean"]
    return summary


def stable_seed(seed: int, *parts: Any) -> int:
    text = "::".join(str(part) for part in parts)
    return int(seed) + int(zlib.crc32(text.encode("utf-8")) % 1000000)


def close_to_any(value: Any, candidates: list[float]) -> bool:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return any(np.isclose(numeric, float(candidate)) for candidate in candidates)


def row_matches_requested_grid(row: dict[str, Any], args: argparse.Namespace) -> bool:
    benchmark = str(row.get("benchmark", ""))
    neuron_set = str(row.get("neuron_set", "ser"))
    scale = row.get("scale", row.get("factor", 1.0))
    top_pct = row.get("top_pct", 1.0)
    scale_is_baseline = close_to_any(scale, [1.0])
    neuron_set_ok = neuron_set in set(args.neuron_sets) or (scale_is_baseline and neuron_set == "baseline")
    return (
        benchmark in set(args.benchmarks)
        and neuron_set_ok
        and close_to_any(scale, args.intervention_scales)
        and close_to_any(top_pct, args.top_pcts)
    )


def bootstrap_mean(values: np.ndarray, bootstrap_iters: int, seed: int) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"effect": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan"), "n_pairs": 0}
    effect = float(np.mean(values))
    if values.size == 1 or bootstrap_iters <= 0:
        return {"effect": effect, "ci_low": effect, "ci_high": effect, "p_value": float("nan"), "n_pairs": int(values.size)}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(bootstrap_iters, values.size))
    boot = values[indices].mean(axis=1)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    p_value = min(1.0, 2.0 * min(float(np.mean(boot <= 0.0)), float(np.mean(boot >= 0.0))))
    return {"effect": effect, "ci_low": float(ci_low), "ci_high": float(ci_high), "p_value": p_value, "n_pairs": int(values.size)}


def paired_delta_vectors(frame: pd.DataFrame) -> dict[tuple[str, str, str, float, float], pd.DataFrame]:
    work = frame.copy()
    if "scale" not in work.columns:
        work["scale"] = pd.to_numeric(work.get("factor", 1.0), errors="coerce").fillna(1.0)
    work["score"] = pd.to_numeric(work["score"], errors="coerce")
    key_cols = ["benchmark", "subset", "sample_id", "neuron_set", "top_pct"]
    baselines = work[np.isclose(work["scale"].astype(float), 1.0)][key_cols + ["score"]]
    baselines = baselines.rename(columns={"score": "baseline_score"}).drop_duplicates(key_cols)
    deltas: dict[tuple[str, str, str, float, float], pd.DataFrame] = {}
    for (benchmark, subset, neuron_set, top_pct, scale), sub in work.groupby(["benchmark", "subset", "neuron_set", "top_pct", "scale"], dropna=False):
        merged = sub.merge(baselines, on=key_cols, how="inner", suffixes=("", "_baseline"))
        merged["delta"] = pd.to_numeric(merged["score"], errors="coerce") - pd.to_numeric(merged["baseline_score"], errors="coerce")
        if math.isclose(float(scale), 1.0):
            merged["delta"] = 0.0
        deltas[(str(benchmark), str(subset), str(neuron_set), float(top_pct), float(scale))] = merged[["sample_id", "delta"]]
    return deltas


def bootstrap_causal_effects(frame: pd.DataFrame, bootstrap_iters: int, seed: int) -> pd.DataFrame:
    vectors = paired_delta_vectors(frame)
    rows: list[dict[str, Any]] = []
    for (benchmark, subset, neuron_set, top_pct, scale), values in vectors.items():
        stats = bootstrap_mean(values["delta"].to_numpy(dtype=float), bootstrap_iters, stable_seed(seed, benchmark, subset, neuron_set, top_pct, scale))
        rows.append({
            "effect_type": "delta_vs_baseline",
            "benchmark": benchmark,
            "subset": subset,
            "benchmark_group": benchmark_group(benchmark),
            "neuron_set": neuron_set,
            "control_set": "",
            "contrast": neuron_set,
            "top_pct": top_pct,
            "scale": scale,
            **stats,
        })
    for control in CONTROL_NEURON_SET_NAMES:
        for key, ser_values in vectors.items():
            benchmark, subset, neuron_set, top_pct, scale = key
            if neuron_set != "ser" or math.isclose(scale, 1.0):
                continue
            control_key = (benchmark, subset, control, top_pct, scale)
            if control_key not in vectors:
                continue
            merged = ser_values.rename(columns={"delta": "ser_delta"}).merge(
                vectors[control_key].rename(columns={"delta": "control_delta"}), on="sample_id", how="inner"
            )
            contrast_values = merged["ser_delta"].to_numpy(dtype=float) - merged["control_delta"].to_numpy(dtype=float)
            stats = bootstrap_mean(contrast_values, bootstrap_iters, stable_seed(seed, benchmark, subset, control, top_pct, scale))
            rows.append({
                "effect_type": "ser_minus_control_delta",
                "benchmark": benchmark,
                "subset": subset,
                "benchmark_group": benchmark_group(benchmark),
                "neuron_set": "ser",
                "control_set": control,
                "contrast": f"ser_minus_{control}",
                "top_pct": top_pct,
                "scale": scale,
                **stats,
            })
    return pd.DataFrame(rows)


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    xr = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    yr = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    if np.isclose(np.std(xr), 0.0) or np.isclose(np.std(yr), 0.0):
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])


def slope_for(points: pd.DataFrame) -> float:
    points = points.dropna(subset=["scale", "score_mean"])
    if len(points) < 2:
        return float("nan")
    x = points["scale"].to_numpy(dtype=float)
    y = points["score_mean"].to_numpy(dtype=float)
    if np.isclose(np.ptp(x), 0.0):
        return float("nan")
    return float(np.polyfit(x, y, deg=1)[0])


def dose_response_stats(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if summary.empty:
        return pd.DataFrame(rows)
    for (benchmark, subset, neuron_set, top_pct), sub in summary.groupby(["benchmark", "subset", "neuron_set", "top_pct"], dropna=False):
        sub = sub.sort_values("scale")
        scales = sub["scale"].to_numpy(dtype=float)
        scores = sub["score_mean"].to_numpy(dtype=float)
        left = sub[sub["scale"].astype(float) <= 1.0]
        right = sub[sub["scale"].astype(float) >= 1.0]
        means = {float(row["scale"]): float(row["score_mean"]) for _, row in sub.iterrows() if pd.notna(row["score_mean"])}
        boost_steps = []
        for lo, hi in [(1.0, 1.5), (1.5, 2.0), (2.0, 3.0)]:
            if lo in means and hi in means:
                boost_steps.append(means[hi] - means[lo])
        diminishing = bool(len(boost_steps) >= 2 and all(boost_steps[i] <= boost_steps[i - 1] for i in range(1, len(boost_steps))))
        rows.append({
            "benchmark": benchmark,
            "subset": subset,
            "benchmark_group": benchmark_group(str(benchmark)),
            "neuron_set": neuron_set,
            "top_pct": float(top_pct),
            "spearman_scale_score": rank_correlation(scales, scores),
            "suppress_slope_left_of_baseline": slope_for(left),
            "boost_slope_right_of_baseline": slope_for(right),
            "boost_marginal_gains": json.dumps(boost_steps),
            "possible_saturation_diminishing_gains": diminishing,
        })
    return pd.DataFrame(rows)


def specificity_summary(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if summary.empty or "delta_vs_baseline" not in summary.columns:
        return pd.DataFrame(rows)
    for (neuron_set, top_pct, scale), sub in summary.groupby(["neuron_set", "top_pct", "scale"], dropna=False):
        target = sub[sub["benchmark_group"] == "empathy_target"]["delta_vs_baseline"].dropna().abs()
        general = sub[sub["benchmark_group"] == "general"]["delta_vs_baseline"].dropna().abs()
        if target.empty and general.empty:
            continue
        target_effect = float(target.mean()) if not target.empty else float("nan")
        general_damage = float(general.mean()) if not general.empty else float("nan")
        denom = (general_damage if math.isfinite(general_damage) else 0.0) + 1e-8
        rows.append({
            "neuron_set": neuron_set,
            "top_pct": float(top_pct),
            "scale": float(scale),
            "target_effect": target_effect,
            "general_damage": general_damage,
            "specificity_ratio": target_effect / denom if math.isfinite(target_effect) else float("nan"),
            "n_target_benchmarks": int(target.size),
            "n_general_benchmarks": int(general.size),
        })
    return pd.DataFrame(rows)


def write_table(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    path.with_suffix(".json").write_text(frame.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")



def benchmark_paired_effects(details: pd.DataFrame, bootstrap_iters: int, seed: int) -> pd.DataFrame:
    if details.empty:
        return pd.DataFrame()
    work = details.copy()
    work["score"] = pd.to_numeric(work["score"], errors="coerce")
    work["scale"] = pd.to_numeric(work.get("scale", work.get("factor", 1.0)), errors="coerce").fillna(1.0)
    work["top_pct"] = pd.to_numeric(work.get("top_pct", 1.0), errors="coerce").fillna(1.0)
    key_cols = ["benchmark", "subset", "sample_id", "neuron_set", "top_pct"]
    baselines = work[np.isclose(work["scale"].astype(float), 1.0)][key_cols + ["score"]]
    baselines = baselines.rename(columns={"score": "baseline_score_sample"}).drop_duplicates(key_cols)
    rows: list[dict[str, Any]] = []
    group_cols = ["benchmark", "neuron_set", "top_pct", "scale"]
    for (benchmark, neuron_set, top_pct, scale), sub in work.groupby(group_cols, dropna=False):
        merged = sub.merge(baselines, on=key_cols, how="inner")
        if merged.empty:
            continue
        deltas = pd.to_numeric(merged["score"], errors="coerce") - pd.to_numeric(merged["baseline_score_sample"], errors="coerce")
        if math.isclose(float(scale), 1.0):
            deltas = deltas * 0.0
        stats = bootstrap_mean(deltas.to_numpy(dtype=float), bootstrap_iters, stable_seed(seed, benchmark, neuron_set, top_pct, scale))
        rows.append({
            "benchmark": str(benchmark),
            "benchmark_group": benchmark_group(str(benchmark)),
            "neuron_set": str(neuron_set),
            "top_pct": float(top_pct),
            "scale": float(scale),
            "baseline_score": float(pd.to_numeric(merged["baseline_score_sample"], errors="coerce").mean()),
            "intervention_score": float(pd.to_numeric(merged["score"], errors="coerce").mean()),
            "delta_vs_baseline": stats["effect"],
            "ci_low": stats["ci_low"],
            "ci_high": stats["ci_high"],
            "p_value": stats["p_value"],
            "n": int(stats["n_pairs"]),
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        order = {name: idx for idx, name in enumerate(ALL_BENCHMARKS)}
        result["_order"] = result["benchmark"].map(order).fillna(len(order)).astype(int)
        result = result.sort_values(["_order", "neuron_set", "scale"]).drop(columns=["_order"])
    return result


def ser_control_paired_effects(details: pd.DataFrame, bootstrap_iters: int, seed: int) -> pd.DataFrame:
    effects = benchmark_paired_effects(details, bootstrap_iters=0, seed=seed)
    if effects.empty:
        return pd.DataFrame()
    work = details.copy()
    work["score"] = pd.to_numeric(work["score"], errors="coerce")
    work["scale"] = pd.to_numeric(work.get("scale", work.get("factor", 1.0)), errors="coerce").fillna(1.0)
    work["top_pct"] = pd.to_numeric(work.get("top_pct", 1.0), errors="coerce").fillna(1.0)
    key_cols = ["benchmark", "subset", "sample_id", "neuron_set", "top_pct"]
    baselines = work[np.isclose(work["scale"].astype(float), 1.0)][key_cols + ["score"]]
    baselines = baselines.rename(columns={"score": "baseline_score"}).drop_duplicates(key_cols)
    merged = work.merge(baselines, on=key_cols, how="inner")
    merged["delta"] = pd.to_numeric(merged["score"], errors="coerce") - pd.to_numeric(merged["baseline_score"], errors="coerce")
    rows: list[dict[str, Any]] = []
    for control in CONTROL_NEURON_SET_NAMES:
        for (benchmark, top_pct, scale), ser in merged[(merged["neuron_set"] == "ser") & (~np.isclose(merged["scale"].astype(float), 1.0))].groupby(["benchmark", "top_pct", "scale"], dropna=False):
            ctrl = merged[(merged["benchmark"] == benchmark) & (merged["top_pct"].astype(float) == float(top_pct)) & (merged["scale"].astype(float) == float(scale)) & (merged["neuron_set"] == control)]
            paired = ser[["subset", "sample_id", "delta"]].rename(columns={"delta": "ser_delta"}).merge(
                ctrl[["subset", "sample_id", "delta"]].rename(columns={"delta": "control_delta"}),
                on=["subset", "sample_id"], how="inner",
            )
            if paired.empty:
                continue
            contrast = paired["ser_delta"].to_numpy(dtype=float) - paired["control_delta"].to_numpy(dtype=float)
            stats = bootstrap_mean(contrast, bootstrap_iters, stable_seed(seed, benchmark, control, top_pct, scale))
            rows.append({
                "benchmark": str(benchmark),
                "benchmark_group": benchmark_group(str(benchmark)),
                "control_set": control,
                "top_pct": float(top_pct),
                "scale": float(scale),
                "ser_minus_control_delta": stats["effect"],
                "ci_low": stats["ci_low"],
                "ci_high": stats["ci_high"],
                "p_value": stats["p_value"],
                "n": int(stats["n_pairs"]),
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["benchmark", "scale", "control_set"])
    return result

def write_analysis_outputs(output_dir: Path, details: pd.DataFrame, summary: pd.DataFrame, args: argparse.Namespace) -> dict[str, str]:
    causal = bootstrap_causal_effects(details, args.bootstrap_iters, args.seed)
    dose = dose_response_stats(summary)
    benchmark_effects = benchmark_paired_effects(details, args.bootstrap_iters, args.seed)
    ser_control = ser_control_paired_effects(details, args.bootstrap_iters, args.seed)
    main = benchmark_effects.rename(columns={
        "intervention_score": "score_mean",
        "delta_vs_baseline": "delta_mean",
        "n": "n_rows",
    })
    main = main[[
        "benchmark_group", "benchmark", "neuron_set", "scale", "top_pct",
        "score_mean", "baseline_score", "delta_mean", "ci_low", "ci_high", "p_value", "n_rows",
    ]]
    files = {
        "benchmark_effects_csv": str(output_dir / "rq4_benchmark_effects.csv"),
        "benchmark_effects_json": str(output_dir / "rq4_benchmark_effects.json"),
        "ser_control_effects_csv": str(output_dir / "rq4_ser_control_paired_effects.csv"),
        "ser_control_effects_json": str(output_dir / "rq4_ser_control_paired_effects.json"),
        "causal_effects_csv": str(output_dir / "rq4_causal_effects.csv"),
        "causal_effects_json": str(output_dir / "rq4_causal_effects.json"),
        "dose_response_csv": str(output_dir / "rq4_dose_response.csv"),
        "dose_response_json": str(output_dir / "rq4_dose_response.json"),
        "main_summary_csv": str(output_dir / "rq4_main_summary.csv"),
        "main_summary_json": str(output_dir / "rq4_main_summary.json"),
        "summary_csv": str(output_dir / "summary.csv"),
        "summary_json": str(output_dir / "summary.json"),
    }
    write_table(output_dir / "rq4_benchmark_effects.csv", benchmark_effects)
    write_table(output_dir / "rq4_ser_control_paired_effects.csv", ser_control)
    write_table(output_dir / "rq4_causal_effects.csv", causal)
    write_table(output_dir / "rq4_dose_response.csv", dose)
    write_table(output_dir / "rq4_main_summary.csv", main)
    write_table(output_dir / "summary.csv", main)
    benchmarks_present = set(details.get("benchmark", pd.Series(dtype=str)).dropna().astype(str))
    primary_endpoint = "ESConv" if benchmarks_present == {"ESConv"} else "EPITOME"
    manifest = {
        "benchmark_groups": {
            "empathy_target": sorted(TARGET_BENCHMARKS),
            "general": sorted(GENERAL_BENCHMARKS),
        },
        "primary_endpoint": primary_endpoint,
        "no_bleu": True,
        "no_overall_raw_delta_average": True,
        "questions_answered_by_outputs": {
            "RQ4_A_selective_empathy_control": "rq4_benchmark_effects.csv reports each benchmark independently; inspect EPITOME as primary endpoint and general benchmarks separately",
            "SER_vs_controls": "rq4_ser_control_paired_effects.csv contains paired SER-control contrasts with bootstrap CI",
        },
        "files": files,
        "bootstrap_iters": int(args.bootstrap_iters),
        "frozen_rq1_neurons": True,
    }
    write_json(output_dir / "analysis_manifest.json", manifest)
    return files

def baseline_scores_by_benchmark(details: pd.DataFrame, top_pct: float = 1.0) -> pd.DataFrame:
    if details.empty:
        return pd.DataFrame(columns=["benchmark", "benchmark_group", "n", "baseline_score", "baseline_score_std", "parse_rate"])
    work = details.copy()
    work["score"] = pd.to_numeric(work["score"], errors="coerce")
    work["_scale"] = pd.to_numeric(work.get("scale", work.get("factor", 1.0)), errors="coerce").fillna(1.0)
    work["_top_pct"] = pd.to_numeric(work.get("top_pct", 1.0), errors="coerce").fillna(1.0)
    if "parseable" not in work.columns:
        work["parseable"] = np.nan
    baseline = work[np.isclose(work["_scale"].astype(float), 1.0) & np.isclose(work["_top_pct"].astype(float), float(top_pct))].copy()
    if baseline.empty:
        return pd.DataFrame(columns=["benchmark", "benchmark_group", "n", "baseline_score", "baseline_score_std", "parse_rate"])
    baseline = baseline.sort_values(["benchmark", "subset", "sample_id", "neuron_set"] if "neuron_set" in baseline.columns else ["benchmark", "subset", "sample_id"])
    baseline = baseline.drop_duplicates(["benchmark", "subset", "sample_id"])
    result = baseline.groupby("benchmark", dropna=False).agg(
        n=("sample_id", "size"),
        baseline_score=("score", "mean"),
        baseline_score_std=("score", "std"),
        parse_rate=("parseable", "mean"),
    ).reset_index()
    result["benchmark_group"] = result["benchmark"].map(benchmark_group)
    order = {name: index for index, name in enumerate(ALL_BENCHMARKS)}
    result["_order"] = result["benchmark"].map(order).fillna(len(order)).astype(int)
    result = result.sort_values(["_order", "benchmark"]).drop(columns=["_order"])
    return result[["benchmark", "benchmark_group", "n", "baseline_score", "baseline_score_std", "parse_rate"]]


def write_and_print_baseline_scores(details: pd.DataFrame, output_dir: Path, top_pct: float = 1.0) -> dict[str, str]:
    baseline = baseline_scores_by_benchmark(details, top_pct=top_pct)
    csv_path = output_dir / "rq4_baseline_scores_by_benchmark.csv"
    if baseline.empty:
        print(f"Baseline scores by benchmark unavailable for top_pct={top_pct:g}, scale=1.0")
        return {"baseline_scores_csv": str(csv_path), "baseline_scores_json": str(csv_path.with_suffix(".json"))}
    write_table(csv_path, baseline)
    display_cols = ["benchmark", "benchmark_group", "n", "baseline_score", "parse_rate"]
    print(f"\nBaseline scores by benchmark (top_pct={top_pct:g}, scale=1.0):")
    print(baseline[display_cols].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return {"baseline_scores_csv": str(csv_path), "baseline_scores_json": str(csv_path.with_suffix(".json"))}


def esconv_native_details_path(output_dir: Path) -> Path:
    return output_dir / "esconv_native_details.jsonl"


def esconv_group_key(sample: dict[str, Any], top_pct: float, intervention: dict[str, Any]) -> tuple[str, str, float]:
    return (str(top_pct), str(intervention["neuron_set"]), float(intervention["scale"]))


def esconv_condition_key(row: dict[str, Any]) -> tuple[str, str, str, float, float]:
    return (str(row.get("sample_id")), str(row.get("neuron_set")), str(row.get("top_pct", 1.0)), float(row.get("scale", row.get("factor", 1.0))), float(row.get("top_pct", 1.0)))


def esconv_metric_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["scale"] = pd.to_numeric(frame.get("scale", frame.get("factor", 1.0)), errors="coerce").fillna(1.0)
    frame["top_pct"] = pd.to_numeric(frame.get("top_pct", 1.0), errors="coerce").fillna(1.0)
    if "gold_response_nll" not in frame.columns:
        frame["gold_response_nll"] = float("nan")
    frame["gold_response_nll"] = pd.to_numeric(frame["gold_response_nll"], errors="coerce")
    if "gold_response_token_count" not in frame.columns:
        frame["gold_response_token_count"] = 0
    frame["gold_response_token_count"] = pd.to_numeric(frame["gold_response_token_count"], errors="coerce").fillna(0)
    if "generated_response" not in frame.columns:
        frame["generated_response"] = frame.get("response", "")
    frame["generated_response"] = frame["generated_response"].fillna("").astype(str)
    if "gold_response" not in frame.columns:
        frame["gold_response"] = frame.get("reference", "")
    frame["gold_response"] = frame["gold_response"].fillna("").astype(str)
    return frame

def esconv_corpus_metrics(sub: pd.DataFrame, embeddings: dict[str, np.ndarray], nlg_eval_root: Path | None = None) -> dict[str, float]:
    candidates = sub["generated_response"].astype(str).tolist()
    references = sub["gold_response"].astype(str).tolist()
    nll = float(sub["gold_response_nll"].sum())
    tokens = float(sub["gold_response_token_count"].sum())
    ppl = float(math.exp(nll / tokens)) if tokens > 0 else float("nan")
    bleu2, bleu2_source = esconv_bleu2(candidates, references, nlg_eval_root)
    rouge_l = float(np.mean([rouge_l_pair(candidate, reference) for candidate, reference in zip(candidates, references)])) if candidates else float("nan")
    extrema = float(np.mean([extrema_pair(candidate, reference, embeddings) for candidate, reference in zip(candidates, references)])) if candidates else float("nan")
    return {
        "n_samples": int(len(sub)),
        "esconv_ppl": ppl,
        "esconv_bleu2": float(bleu2),
        "esconv_rouge_l": float(rouge_l),
        "esconv_extrema": float(extrema),
        "gold_response_tokens": float(tokens),
        "gold_response_nll": float(nll),
    }


def bootstrap_esconv_condition(sub: pd.DataFrame, baseline: pd.DataFrame, embeddings: dict[str, np.ndarray], bootstrap_iters: int, seed: int, nlg_eval_root: Path | None = None) -> dict[str, list[float]]:
    paired = sub.merge(baseline[["sample_id", "generated_response", "gold_response", "gold_response_nll", "gold_response_token_count"]], on="sample_id", suffixes=("", "_baseline"), how="inner")
    if paired.empty:
        return {"ppl": [float("nan")], "bleu2": [float("nan")], "rouge_l": [float("nan")], "extrema": [float("nan")]}
    # Corpus-level effects are bootstrapped by resampling ESConv pieces. The metric
    # source uses the original nlg-eval-style pair scores, then averages the paired
    # deltas over the corpus; this preserves one random seed per piece.
    metrics: dict[str, list[float]] = {"ppl": [], "bleu2": [], "rouge_l": [], "extrema": []}
    for _, row in paired.iterrows():
        one_intervention = pd.DataFrame([row[["sample_id", "generated_response", "gold_response", "gold_response_nll", "gold_response_token_count"]].to_dict()])
        one_baseline = pd.DataFrame([{"sample_id": row["sample_id"], "generated_response": row["generated_response_baseline"], "gold_response": row["gold_response_baseline"], "gold_response_nll": row["gold_response_nll_baseline"], "gold_response_token_count": row["gold_response_token_count_baseline"]}])
        intervention = esconv_corpus_metrics(one_intervention, embeddings, nlg_eval_root)
        baseline_metrics = esconv_corpus_metrics(one_baseline, embeddings, nlg_eval_root)
        metrics["ppl"].append(float(intervention["esconv_ppl"] - baseline_metrics["esconv_ppl"]))
        metrics["bleu2"].append(float(intervention["esconv_bleu2"] - baseline_metrics["esconv_bleu2"]))
        metrics["rouge_l"].append(float(intervention["esconv_rouge_l"] - baseline_metrics["esconv_rouge_l"]))
        metrics["extrema"].append(float(intervention["esconv_extrema"] - baseline_metrics["esconv_extrema"]))
    if bootstrap_iters <= 0 or len(paired) <= 1:
        return metrics
    values = {key: np.asarray(value, dtype=float) for key, value in metrics.items()}
    rng = np.random.default_rng(seed)
    indices = np.arange(len(paired))
    bootstrapped: dict[str, list[float]] = {key: [] for key in values}
    for _ in range(bootstrap_iters):
        chosen = rng.choice(indices, size=len(indices), replace=True)
        for key in values:
            finite = values[key][chosen]
            finite = finite[np.isfinite(finite)]
            bootstrapped[key].append(float(finite.mean()) if finite.size else float("nan"))
    return bootstrapped


def summarize_esconv_native(details: pd.DataFrame, embeddings: dict[str, np.ndarray], bootstrap_iters: int, seed: int, nlg_eval_root: Path | None = None, require_extrema: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if details.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    work = esconv_metric_frame(details)
    expected_samples = work[work["neuron_set"] == "ser"].drop_duplicates(["subset", "sample_id"])["sample_id"].tolist() if "ser" in work["neuron_set"].unique() else work.drop_duplicates(["subset", "sample_id"])["sample_id"].tolist()
    has_extrema = bool(embeddings)
    if require_extrema and not has_extrema:
        raise RuntimeError(
            "ESConv native Extrema requires --esconv-embedding-path (official nlg-eval word embeddings) "
            "or pass --no-require-esconv-extrema to record a documented missing-Extrema deviation."
        )
    summaries: list[dict[str, Any]] = []
    effects: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    for (neuron_set, top_pct, scale), sub in work.groupby(["neuron_set", "top_pct", "scale"], dropna=False):
        observed = set(sub["sample_id"].astype(str))
        if set(map(str, expected_samples)) - observed:
            raise RuntimeError(f"ESConv native condition {neuron_set} alpha={scale} is missing {len(set(map(str, expected_samples)) - observed)} paired samples")
        metrics = esconv_corpus_metrics(sub, embeddings, nlg_eval_root)
        baselines = work[(work["neuron_set"] == neuron_set) & (work["top_pct"] == top_pct) & np.isclose(work["scale"].astype(float), 1.0)]
        baseline_metrics = esconv_corpus_metrics(baselines, embeddings, nlg_eval_root)
        summaries.append({"benchmark": "ESConv", "subset": "test", "neuron_set": neuron_set, "scale": float(scale), "top_pct": float(top_pct), **metrics,
                          "delta_ppl_vs_baseline": metrics["esconv_ppl"] - baseline_metrics["esconv_ppl"],
                          "delta_bleu2_vs_baseline": metrics["esconv_bleu2"] - baseline_metrics["esconv_bleu2"],
                          "delta_rouge_l_vs_baseline": metrics["esconv_rouge_l"] - baseline_metrics["esconv_rouge_l"],
                          "delta_extrema_vs_baseline": metrics["esconv_extrema"] - baseline_metrics["esconv_extrema"]})
        if not math.isclose(float(scale), 1.0):
            boots = bootstrap_esconv_condition(sub, baselines, embeddings, bootstrap_iters, stable_seed(seed, "ESConv", neuron_set, top_pct, scale), nlg_eval_root)
            for metric in ("ppl", "bleu2", "rouge_l", "extrema"):
                values = np.asarray(boots[metric], dtype=float)
                values = values[np.isfinite(values)]
                effect = float(np.mean(values)) if values.size else float("nan")
                ci_low, ci_high = (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))) if values.size > 1 else (effect, effect)
                p_value = min(1.0, 2.0 * min(float(np.mean(values <= 0.0)), float(np.mean(values >= 0.0)))) if values.size else float("nan")
                effects.append({"benchmark": "ESConv", "subset": "test", "metric": f"esconv_{metric}", "neuron_set": neuron_set, "scale": float(scale), "top_pct": float(top_pct), "effect": effect, "ci_low": ci_low, "ci_high": ci_high, "p_value": p_value, "n_pairs": int(len(sub))})
                if neuron_set == "ser":
                    for control in CONTROL_NEURON_SET_NAMES:
                        control_sub = work[(work["neuron_set"] == control) & (work["top_pct"] == top_pct) & np.isclose(work["scale"].astype(float), float(scale))]
                        control_baselines = work[(work["neuron_set"] == control) & (work["top_pct"] == top_pct) & np.isclose(work["scale"].astype(float), 1.0)]
                        if control_sub.empty or control_baselines.empty:
                            continue
                        control_boots = bootstrap_esconv_condition(control_sub, control_baselines, embeddings, bootstrap_iters, stable_seed(seed, "ESConv", control, top_pct, scale), nlg_eval_root)
                        contrast = np.asarray(boots[metric], dtype=float) - np.asarray(control_boots[metric], dtype=float)
                        contrast = contrast[np.isfinite(contrast)]
                        contrast_effect = float(np.mean(contrast)) if contrast.size else float("nan")
                        contrast_low, contrast_high = (float(np.percentile(contrast, 2.5)), float(np.percentile(contrast, 97.5))) if contrast.size > 1 else (contrast_effect, contrast_effect)
                        contrast_p = min(1.0, 2.0 * min(float(np.mean(contrast <= 0.0)), float(np.mean(contrast >= 0.0)))) if contrast.size else float("nan")
                        contrasts.append({"benchmark": "ESConv", "subset": "test", "metric": f"esconv_{metric}", "control_set": control, "scale": float(scale), "top_pct": float(top_pct), "ser_minus_control_delta": contrast_effect, "ci_low": contrast_low, "ci_high": contrast_high, "p_value": contrast_p, "n": int(min(len(sub), len(control_sub)))})
    return pd.DataFrame(summaries), pd.DataFrame(effects), pd.DataFrame(contrasts)




ESCONV_STRATEGY_LABELS = [
    "Question",
    "Restatement or Paraphrasing",
    "Reflection of feelings",
    "Self-disclosure",
    "Affirmation and Reassurance",
    "Providing Suggestions",
    "Information",
    "Others",
]
ESCONV_STRATEGY_LABEL_TO_ID = {label: idx for idx, label in enumerate(ESCONV_STRATEGY_LABELS)}
ESCONV_STRATEGY_PROB_COLUMNS = {
    "Question": "p_question",
    "Restatement or Paraphrasing": "p_restatement",
    "Reflection of feelings": "p_reflection",
    "Self-disclosure": "p_self_disclosure",
    "Affirmation and Reassurance": "p_affirmation",
    "Providing Suggestions": "p_suggestion",
    "Information": "p_information",
    "Others": "p_others",
}
ESCONV_AFFECTIVE_LABELS = ["Reflection of feelings", "Affirmation and Reassurance"]
ESCONV_INSTRUMENTAL_LABELS = ["Providing Suggestions", "Information"]


def normalize_esconv_strategy_label(value: Any) -> str:
    key = re.sub(r"[^a-z0-9]+", " ", clean(value).lower()).strip()
    aliases = {
        "question": "Question",
        "questions": "Question",
        "restatement or paraphrasing": "Restatement or Paraphrasing",
        "restatement paraphrasing": "Restatement or Paraphrasing",
        "paraphrasing": "Restatement or Paraphrasing",
        "reflection of feelings": "Reflection of feelings",
        "reflection feelings": "Reflection of feelings",
        "reflection": "Reflection of feelings",
        "self disclosure": "Self-disclosure",
        "selfdisclosure": "Self-disclosure",
        "affirmation and reassurance": "Affirmation and Reassurance",
        "affirmation reassurance": "Affirmation and Reassurance",
        "affirmation": "Affirmation and Reassurance",
        "reassurance": "Affirmation and Reassurance",
        "providing suggestions": "Providing Suggestions",
        "providing suggestion": "Providing Suggestions",
        "suggestion": "Providing Suggestions",
        "suggestions": "Providing Suggestions",
        "information": "Information",
        "info": "Information",
        "others": "Others",
        "other": "Others",
    }
    if key in aliases:
        return aliases[key]
    raise ValueError(f"Unknown ESConv strategy label: {value!r}")


def load_esconv_split_instances(root: Path, split: str) -> list[dict[str, Any]]:
    split_name = "valid" if split == "validation" else split
    path = root / "jsonl" / f"{split_name}.jsonl"
    if not path.exists() and split == "validation":
        path = root / "jsonl" / "validation.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing ESConv {split} split jsonl under {root}")
    rows: list[dict[str, Any]] = []
    for conv_index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        item = parse_esconv_outer(line)
        if not item:
            continue
        conversation_id = clean(item.get("conversation_id") or item.get("dialog_id") or item.get("id") or f"{split}_{conv_index:06d}")
        turns = []
        for turn in item.get("dialog", item.get("dialogue", [])):
            if not isinstance(turn, dict):
                continue
            text = clean(turn.get("text", turn.get("content", "")))
            if not text:
                continue
            turns.append({
                "speaker": normalize_esconv_speaker(turn.get("speaker", turn.get("role"))),
                "text": text,
                "strategy": clean(turn.get("strategy", "")),
            })
        for target_index in range(4, len(turns)):
            target = turns[target_index]
            if target["speaker"] != "supporter" or not target.get("strategy"):
                continue
            label = normalize_esconv_strategy_label(target["strategy"])
            context = "\n".join(_speaker_text(t["speaker"], t["text"]) for t in turns[target_index - 4:target_index])
            response = clean(target["text"])
            rows.append({
                "split": split,
                "conversation_id": conversation_id,
                "sample_id": f"esconv_{split}_{conversation_id}_{target_index:04d}",
                "four_turn_context": context,
                "gold_response": response,
                "gold_strategy": label,
                "text": f"{context}\n\nSupporter: {response}",
                "label": ESCONV_STRATEGY_LABEL_TO_ID[label],
            })
    if not rows:
        raise RuntimeError(f"ESConv {split} strategy split produced no classifier samples")
    return rows


def esconv_strategy_splits(dataset_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    root = esconv_root(dataset_root)
    train = load_esconv_split_instances(root, "train")
    valid = load_esconv_split_instances(root, "validation")
    test = load_esconv_split_instances(root, "test")
    split_convs = {
        "train": {r["conversation_id"] for r in train},
        "validation": {r["conversation_id"] for r in valid},
        "test": {r["conversation_id"] for r in test},
    }
    overlaps = {
        "train_validation": split_convs["train"] & split_convs["validation"],
        "train_test": split_convs["train"] & split_convs["test"],
        "validation_test": split_convs["validation"] & split_convs["test"],
    }
    if any(overlaps.values()):
        raise RuntimeError(f"ESConv conversation leakage across splits: { {k: len(v) for k, v in overlaps.items()} }")
    labels = {r["gold_strategy"] for r in train + valid + test}
    if labels != set(ESCONV_STRATEGY_LABELS):
        raise RuntimeError(f"ESConv labels after normalization are not exactly 8 classes: {sorted(labels)}")
    train_inputs = {hashlib.sha1(r["text"].encode("utf-8")).hexdigest() for r in train}
    test_inputs = {hashlib.sha1(r["text"].encode("utf-8")).hexdigest() for r in test}
    if train_inputs & test_inputs:
        raise RuntimeError(f"Exact classifier input leakage between train and test: {len(train_inputs & test_inputs)} overlaps")
    return train, valid, test


def _strategy_metrics(y_true: list[int], y_pred: list[int], split: str) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    n_labels = len(ESCONV_STRATEGY_LABELS)
    cm = np.zeros((n_labels, n_labels), dtype=int)
    for truth, pred in zip(y_true, y_pred):
        cm[int(truth), int(pred)] += 1
    rows, f1s, weights = [], [], []
    for idx, label in enumerate(ESCONV_STRATEGY_LABELS):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        support = cm[idx, :].sum()
        precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        rows.append({"split": split, "label": label, "precision": precision, "recall": recall, "f1": f1, "support": int(support)})
        f1s.append(f1)
        weights.append(int(support))
    total = int(cm.sum())
    metrics = {
        "split": split,
        "accuracy": float(np.trace(cm) / total) if total else float("nan"),
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "weighted_f1": float(np.average(f1s, weights=weights)) if sum(weights) else float("nan"),
        "n": total,
    }
    confusion = pd.DataFrame(cm, index=ESCONV_STRATEGY_LABELS, columns=ESCONV_STRATEGY_LABELS)
    confusion.insert(0, "gold_label", ESCONV_STRATEGY_LABELS)
    return metrics, pd.DataFrame(rows), confusion


def _predict_strategy(model, tokenizer, rows: list[dict[str, Any]], device: torch.device, batch_size: int, max_length: int) -> tuple[list[int], np.ndarray]:
    preds: list[int] = []
    probs: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            encoded = tokenizer([row["text"] for row in batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits.detach().float().cpu()
            prob = torch.softmax(logits, dim=-1).numpy()
            probs.extend(list(prob))
            preds.extend([int(x) for x in prob.argmax(axis=1)])
    return preds, np.asarray(probs, dtype=np.float64)


def train_or_load_esconv_strategy_classifier(args: argparse.Namespace, dataset_root: Path, output_dir: Path):
    classifier_dir = Path(args.esconv_strategy_classifier_dir or (output_dir / "strategy_classifier"))
    train_rows, valid_rows, test_rows = esconv_strategy_splits(dataset_root)
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.esconv_strategy_classifier_cpu else "cpu")
    source = str(classifier_dir if (classifier_dir / "config.json").exists() and not args.esconv_strategy_force_retrain else args.esconv_strategy_classifier_model)
    local_files = Path(source).exists()
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, local_files_only=local_files)
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=len(ESCONV_STRATEGY_LABELS),
        id2label={idx: label for idx, label in enumerate(ESCONV_STRATEGY_LABELS)},
        label2id=ESCONV_STRATEGY_LABEL_TO_ID,
        local_files_only=local_files,
        ignore_mismatched_sizes=True,
    ).to(device)
    trained_now = False
    if not (classifier_dir / "config.json").exists() or args.esconv_strategy_force_retrain:
        from torch.utils.data import DataLoader, TensorDataset
        classifier_dir.mkdir(parents=True, exist_ok=True)
        encoded = tokenizer([row["text"] for row in train_rows], padding=True, truncation=True, max_length=args.esconv_strategy_max_length, return_tensors="pt")
        labels = torch.tensor([row["label"] for row in train_rows], dtype=torch.long)
        dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"], labels)
        generator = torch.Generator().manual_seed(int(args.seed))
        loader = DataLoader(dataset, batch_size=max(1, int(args.esconv_strategy_batch_size)), shuffle=True, generator=generator)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.esconv_strategy_lr))
        best_macro, best_state = -1.0, None
        patience_left = int(args.esconv_strategy_patience)
        for epoch in range(int(args.esconv_strategy_epochs)):
            model.train()
            for input_ids, attention_mask, labels in tqdm(loader, desc=f"ESConv strategy classifier epoch {epoch + 1}"):
                optimizer.zero_grad(set_to_none=True)
                out = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device), labels=labels.to(device))
                out.loss.backward()
                optimizer.step()
            valid_pred, _ = _predict_strategy(model, tokenizer, valid_rows, device, int(args.esconv_strategy_eval_batch_size), int(args.esconv_strategy_max_length))
            valid_metrics, _, _ = _strategy_metrics([row["label"] for row in valid_rows], valid_pred, "validation")
            if valid_metrics["macro_f1"] > best_macro:
                best_macro = valid_metrics["macro_f1"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_left = int(args.esconv_strategy_patience)
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.save_pretrained(classifier_dir)
        tokenizer.save_pretrained(classifier_dir)
        trained_now = True
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    valid_pred, _ = _predict_strategy(model, tokenizer, valid_rows, device, int(args.esconv_strategy_eval_batch_size), int(args.esconv_strategy_max_length))
    test_pred, _ = _predict_strategy(model, tokenizer, test_rows, device, int(args.esconv_strategy_eval_batch_size), int(args.esconv_strategy_max_length))
    valid_metrics, valid_per_class, _ = _strategy_metrics([row["label"] for row in valid_rows], valid_pred, "validation")
    test_metrics, test_per_class, test_confusion = _strategy_metrics([row["label"] for row in test_rows], test_pred, "test")
    metrics = {"validation": valid_metrics, "test": test_metrics}
    if float(test_metrics["macro_f1"]) < float(args.esconv_strategy_min_macro_f1):
        metrics["warning"] = f"Test Macro-F1 {test_metrics['macro_f1']:.4f} is below threshold {args.esconv_strategy_min_macro_f1:.4f}"
        if args.esconv_strategy_fail_low_f1:
            raise RuntimeError(metrics["warning"])
        print("Warning: " + metrics["warning"], file=sys.stderr)
    write_json(output_dir / "esconv_strategy_classifier_metrics.json", metrics)
    pd.concat([valid_per_class, test_per_class], ignore_index=True).to_csv(output_dir / "esconv_strategy_classifier_per_class.csv", index=False)
    test_confusion.to_csv(output_dir / "esconv_strategy_classifier_confusion.csv", index=False)
    manifest = {
        "evaluation_name": "ESConv-native strategy evaluation",
        "classifier_model": str(args.esconv_strategy_classifier_model),
        "classifier_dir": str(classifier_dir),
        "trained_now": bool(trained_now),
        "label_to_id": ESCONV_STRATEGY_LABEL_TO_ID,
        "id_to_label": {str(idx): label for idx, label in enumerate(ESCONV_STRATEGY_LABELS)},
        "train_samples": len(train_rows),
        "validation_samples": len(valid_rows),
        "test_samples": len(test_rows),
        "split_leakage_checked": True,
        "exact_train_test_input_overlap": 0,
        "rq4_evaluation_split": "test",
        "epitome_used": False,
        "frozen_after_training": True,
    }
    write_json(output_dir / "esconv_strategy_classifier_manifest.json", manifest)
    return model, tokenizer, device, manifest


def score_esconv_strategy_details(details: list[dict[str, Any]], model, tokenizer, device: torch.device, args: argparse.Namespace) -> list[dict[str, Any]]:
    rows_for_pred = []
    for row in details:
        response = clean(row.get("generated_response", row.get("response", "")))
        if not response:
            raise RuntimeError(f"Generated ESConv response is empty for {row.get('sample_id')} {row.get('neuron_set')} alpha={row.get('scale')}")
        context = clean(row.get("four_turn_context", row.get("context", "")))
        rows_for_pred.append({"text": f"{context}\n\nSupporter: {response}", "label": 0})
    preds, probs = _predict_strategy(model, tokenizer, rows_for_pred, device, int(args.esconv_strategy_eval_batch_size), int(args.esconv_strategy_max_length))
    output = []
    for row, pred, prob in zip(details, preds, probs):
        if not np.isclose(float(np.sum(prob)), 1.0, atol=1e-4):
            raise RuntimeError(f"ESConv strategy probabilities do not sum to 1 for {row.get('sample_id')}")
        enriched = dict(row)
        enriched["benchmark"] = "ESConv"
        enriched["predicted_strategy"] = ESCONV_STRATEGY_LABELS[int(pred)]
        for label, column in ESCONV_STRATEGY_PROB_COLUMNS.items():
            enriched[column] = float(prob[ESCONV_STRATEGY_LABEL_TO_ID[label]])
        affective = sum(float(enriched[ESCONV_STRATEGY_PROB_COLUMNS[label]]) for label in ESCONV_AFFECTIVE_LABELS)
        instrumental = sum(float(enriched[ESCONV_STRATEGY_PROB_COLUMNS[label]]) for label in ESCONV_INSTRUMENTAL_LABELS)
        margin = affective - instrumental
        if not (0.0 <= affective <= 1.0 and 0.0 <= instrumental <= 1.0 and -1.0 <= margin <= 1.0):
            raise RuntimeError(f"ESConv strategy endpoint out of range for {row.get('sample_id')}")
        enriched["affective_score"] = float(affective)
        enriched["instrumental_score"] = float(instrumental)
        enriched["strategy_margin"] = float(margin)
        enriched["score"] = float("nan")
        output.append(enriched)
    return output


def summarize_esconv_strategy(details: pd.DataFrame, bootstrap_iters: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if details.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    work = details.copy()
    work["scale"] = pd.to_numeric(work.get("scale", work.get("factor", 1.0)), errors="coerce").fillna(1.0)
    work["top_pct"] = pd.to_numeric(work.get("top_pct", 1.0), errors="coerce").fillna(1.0)
    endpoint_cols = ["affective_score", "instrumental_score", "strategy_margin"]
    prob_cols = list(ESCONV_STRATEGY_PROB_COLUMNS.values())
    for column in endpoint_cols + prob_cols:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    expected = set(work["sample_id"].astype(str).unique())
    summaries, effects, contrasts = [], [], []
    for (neuron_set, top_pct, scale), sub in work.groupby(["neuron_set", "top_pct", "scale"], dropna=False):
        missing = expected - set(sub["sample_id"].astype(str))
        if missing:
            raise RuntimeError(f"ESConv strategy condition {neuron_set} alpha={scale} missing {len(missing)} paired samples")
        row = {"neuron_set": neuron_set, "alpha": float(scale), "scale": float(scale), "top_pct": float(top_pct), "n_samples": int(sub["sample_id"].nunique())}
        for column in endpoint_cols:
            row[f"{column}_mean"] = float(sub[column].mean())
            row[f"{column}_std"] = float(sub[column].std())
        for _, column in ESCONV_STRATEGY_PROB_COLUMNS.items():
            row[f"mean_{column}"] = float(sub[column].mean())
        summaries.append(row)
    key_cols = ["sample_id", "neuron_set", "top_pct"]
    baselines = work[np.isclose(work["scale"].astype(float), 1.0)][key_cols + endpoint_cols]
    baselines = baselines.rename(columns={column: f"baseline_{column}" for column in endpoint_cols}).drop_duplicates(key_cols)
    merged = work.merge(baselines, on=key_cols, how="inner")
    for endpoint in endpoint_cols:
        merged[f"delta_{endpoint}"] = merged[endpoint] - merged[f"baseline_{endpoint}"]
        merged.loc[np.isclose(merged["scale"].astype(float), 1.0), f"delta_{endpoint}"] = 0.0
    for (neuron_set, top_pct, scale), sub in merged.groupby(["neuron_set", "top_pct", "scale"], dropna=False):
        for endpoint in endpoint_cols:
            stats = bootstrap_mean(sub[f"delta_{endpoint}"].to_numpy(dtype=float), bootstrap_iters, stable_seed(seed, "ESConv", endpoint, neuron_set, top_pct, scale))
            effects.append({"endpoint": endpoint, "neuron_set": neuron_set, "alpha": float(scale), "scale": float(scale), "top_pct": float(top_pct), **stats})
    for control in CONTROL_NEURON_SET_NAMES:
        ser_rows = merged[(merged["neuron_set"] == "ser") & (~np.isclose(merged["scale"].astype(float), 1.0))]
        for (top_pct, scale), ser in ser_rows.groupby(["top_pct", "scale"], dropna=False):
            ctrl = merged[(merged["neuron_set"] == control) & np.isclose(merged["top_pct"].astype(float), float(top_pct)) & np.isclose(merged["scale"].astype(float), float(scale))]
            if ctrl.empty:
                continue
            for endpoint in endpoint_cols:
                paired = ser[["sample_id", f"delta_{endpoint}"]].rename(columns={f"delta_{endpoint}": "ser_delta"}).merge(
                    ctrl[["sample_id", f"delta_{endpoint}"]].rename(columns={f"delta_{endpoint}": "control_delta"}),
                    on="sample_id",
                    how="inner",
                )
                if paired.empty:
                    continue
                stats = bootstrap_mean(paired["ser_delta"].to_numpy(dtype=float) - paired["control_delta"].to_numpy(dtype=float), bootstrap_iters, stable_seed(seed, "ESConv", endpoint, control, top_pct, scale))
                contrasts.append({
                    "endpoint": endpoint,
                    "control_set": control,
                    "alpha": float(scale),
                    "scale": float(scale),
                    "top_pct": float(top_pct),
                    "ser_effect": float(paired["ser_delta"].mean()),
                    "control_effect": float(paired["control_delta"].mean()),
                    "ser_minus_control_delta": stats["effect"],
                    "ci_low": stats["ci_low"],
                    "ci_high": stats["ci_high"],
                    "p_value": stats["p_value"],
                    "n_pairs": stats["n_pairs"],
                })
    return pd.DataFrame(summaries), pd.DataFrame(effects), pd.DataFrame(contrasts)


def parse_gpu_ids(value: str) -> list[int]:
    text = value.strip()
    if not text:
        return [0]
    ids = []
    for part in text.split(","):
        item = part.strip().lower().removeprefix("cuda:")
        if item:
            ids.append(int(item))
    return ids or [0]


def build_row(sample: dict[str, Any], intervention: dict[str, Any], response: str, evaluation: dict[str, Any], top_pct: float, top_k: int) -> dict[str, Any]:
    omitted = {"prompt", "choices", "question_ids", "reverse_scaling", "reference_answer_fullscale", "eq_bench_repo", "epitome_repo"}
    return {
        **{key: value for key, value in sample.items() if key not in omitted},
        **intervention, "top_pct": top_pct, "top_k": top_k,
        "response": response, "response_length": len(response.split()), **evaluation,
    }


def error_row(job: dict[str, Any], error: BaseException, top_k: int) -> dict[str, Any]:
    sample = job["sample"]
    intervention = job["intervention"]
    evaluation = {
        "prediction": "",
        "parseable": False,
        "score": float("nan"),
        "error_type": type(error).__name__,
        "error_message": clean(str(error)),
    }
    return build_row(sample, intervention, "", evaluation, float(job["top_pct"]), top_k)


def job_batch_key(job: dict[str, Any], args: argparse.Namespace) -> tuple[Any, ...]:
    intervention = job["intervention"]
    sample = job["sample"]
    return (
        float(job["top_pct"]),
        str(intervention["neuron_set"]),
        float(intervention["scale"]),
        generation_token_budget(sample, args),
    )


def iter_job_batches(jobs: list[dict[str, Any]], args: argparse.Namespace):
    ordered = sorted(
        jobs,
        key=lambda job: (*job_batch_key(job, args), job["sample"]["benchmark"], job["sample"]["subset"], str(job["sample"]["sample_id"])),
    )
    batch: list[dict[str, Any]] = []
    current_key = None
    max_batch = max(1, int(args.batch_size))
    for job in ordered:
        key = job_batch_key(job, args)
        if batch and (key != current_key or len(batch) >= max_batch):
            yield batch
            batch = []
        current_key = key
        batch.append(job)
    if batch:
        yield batch


def log_job_error(log_handle, worker_id: int, gpu_id: int, job: dict[str, Any], error: BaseException) -> None:
    sample = job["sample"]
    intervention = job["intervention"]
    log_handle.write(json.dumps({
        "worker_id": worker_id,
        "gpu_id": gpu_id,
        "benchmark": sample.get("benchmark"),
        "subset": sample.get("subset"),
        "sample_id": sample.get("sample_id"),
        "neuron_set": intervention.get("neuron_set"),
        "scale": intervention.get("scale"),
        "intervention_name": intervention.get("intervention_name"),
        "top_pct": job.get("top_pct"),
        "error_type": type(error).__name__,
        "error_message": clean(str(error)),
        "traceback": traceback.format_exc(),
    }, ensure_ascii=False) + "\n")
    log_handle.flush()


def esconv_native_worker(worker_id: int, gpu_id: int, jobs: list[dict[str, Any]], args_dict: dict[str, Any], neuron_sets_by_pct: dict[str, dict[str, list[tuple[int, int]]]], shard_path: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    args = argparse.Namespace(**args_dict)
    log_path = Path(shard_path).with_suffix(".errors.log")
    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype_map = {"auto": "auto", "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
        local_model_files = Path(args.model_path).exists()
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=True, local_files_only=local_model_files)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        model_kwargs: dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True}
        if local_model_files:
            model_kwargs["local_files_only"] = True
        if args.dtype != "auto":
            model_kwargs["torch_dtype"] = dtype_map[args.dtype]
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_kwargs).to(device).eval()
        model.config.use_cache = True
        ordered = sorted(jobs, key=lambda job: (float(job["top_pct"]), str(job["intervention"]["neuron_set"]), float(job["intervention"]["scale"]), str(job["sample"]["sample_id"])))
        current_key: tuple[float, str, float] | None = None
        handles: list[Any] = []
        with Path(shard_path).open("w", encoding="utf-8") as handle, log_path.open("w", encoding="utf-8") as log_handle:
            for job in tqdm(ordered, desc=f"ESConv worker {worker_id} cuda:{gpu_id}", position=worker_id):
                key = (float(job["top_pct"]), str(job["intervention"]["neuron_set"]), float(job["intervention"]["scale"]))
                if key != current_key:
                    restore_interventions(handles)
                    handles = apply_interventions(model, neuron_sets_by_pct[str(key[0])], job["intervention"])
                    current_key = key
                sample, intervention = job["sample"], job["intervention"]
                try:
                    seed = esconv_sample_seed(args, sample)
                    torch.manual_seed(seed)
                    generated = generate_batch(model, tokenizer, [sample["prompt"]], args, device, generation_token_budget(sample, args), seeds=[seed])[0]
                    nll, response_tokens = esconv_gold_nll(model, tokenizer, sample, device, int(args.max_input_tokens))
                    row = build_row(sample, intervention, generated, {"prediction": generated, "parseable": bool(generated), "score": float("nan")}, float(job["top_pct"]), int(job["top_k"]))
                    row.update({
                        "four_turn_context": clean(sample.get("context", "")),
                        "generated_response": generated,
                        "gold_response": clean(sample.get("gold_response", "")),
                        "gold_response_token_count": int(response_tokens),
                        "gold_response_nll": float(nll),
                        "esconv_generation_seed": int(seed),
                        "response": generated,
                    })
                except Exception as error:
                    log_job_error(log_handle, worker_id, gpu_id, job, error)
                    row = error_row(job, error, int(job["top_k"]))
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            restore_interventions(handles)
    except Exception:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log_handle:
            log_handle.write(json.dumps({"worker_id": worker_id, "gpu_id": gpu_id, "fatal": True, "benchmark": "ESConv", "traceback": traceback.format_exc()}, ensure_ascii=False) + "\n")
        raise


def run_worker(worker_id: int, gpu_id: int, jobs: list[dict[str, Any]], args_dict: dict[str, Any], neuron_sets_by_pct: dict[str, dict[str, list[tuple[int, int]]]], shard_path: str, epitome_checkpoints: dict[str, str] | None) -> None:
    if all(job["sample"].get("benchmark") == "ESConv" for job in jobs):
        esconv_native_worker(worker_id, gpu_id, jobs, args_dict, neuron_sets_by_pct, shard_path)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    args = argparse.Namespace(**args_dict)
    log_path = Path(shard_path).with_suffix(".errors.log")
    try:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype_map = {"auto": "auto", "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
        local_model_files = Path(args.model_path).exists()
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            use_fast=True,
            local_files_only=local_model_files,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        model_kwargs: dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True}
        if local_model_files:
            model_kwargs["local_files_only"] = True
        if args.dtype != "auto":
            model_kwargs["torch_dtype"] = dtype_map[args.dtype]
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_kwargs).to(device).eval()
        model.config.use_cache = True
        metric_scorer = TextMetricScorer(enabled=args.text_metrics)
        epitome_classifier = load_epitome_classifier(epitome_checkpoints, device, args.epitome_classifier_batch_size) if epitome_checkpoints else None
        with Path(shard_path).open("w", encoding="utf-8") as handle, log_path.open("w", encoding="utf-8") as log_handle:
            batches = list(iter_job_batches(jobs, args))
            for batch in tqdm(batches, desc=f"worker {worker_id} cuda:{gpu_id}", position=worker_id):
                first = batch[0]
                intervention = first["intervention"]
                top_pct = float(first["top_pct"])
                top_k = int(first["top_k"])
                token_budget = generation_token_budget(first["sample"], args)
                neuron_sets = neuron_sets_by_pct[str(top_pct)]
                originals = apply_interventions(model, neuron_sets, intervention)
                try:
                    prompts = [job["sample"]["prompt"] for job in batch]
                    if args.do_sample:
                        torch.manual_seed(args.seed)
                        np.random.seed(args.seed)
                        random.seed(args.seed)
                    responses = generate_batch(model, tokenizer, prompts, args, device, max_new_tokens=token_budget)
                except Exception as error:
                    for job in batch:
                        log_job_error(log_handle, worker_id, gpu_id, job, error)
                        row = error_row(job, error, int(job["top_k"]))
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    for job, response in zip(batch, responses, strict=True):
                        sample = job["sample"]
                        if sample.get("benchmark") == "ESConv":
                            raise RuntimeError("ESConv samples must use the native ESConv generation path")
                        try:
                            evaluation = evaluate_response(sample, response, metric_scorer, epitome_classifier=epitome_classifier)
                            row = build_row(sample, job["intervention"], response, evaluation, float(job["top_pct"]), int(job["top_k"]))
                        except Exception as error:
                            log_job_error(log_handle, worker_id, gpu_id, job, error)
                            row = error_row(job, error, int(job["top_k"]))
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                finally:
                    restore_interventions(originals)
    except Exception:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log_handle:
            log_handle.write(json.dumps({
                "worker_id": worker_id,
                "gpu_id": gpu_id,
                "fatal": True,
                "traceback": traceback.format_exc(),
            }, ensure_ascii=False) + "\n")
        raise

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen newRQ1 SER/control dose-response causal interventions on existing benchmarks.")
    parser.add_argument("--model-path", default=str(PROJECT_ROOT / "model" / "Qwen2.5-7B-Instruct"))
    parser.add_argument("--rq1-outcome", default=str(PROJECT_ROOT / "newRQ1-qwen7b" / "outcome"))
    parser.add_argument("--benchmark-root", default=str(PROJECT_ROOT / "benchmarks" / "empathy" / "esconv"))
    parser.add_argument("--epitome-benchmark-root", default=str(PROJECT_ROOT / "benchmarks"), help="EPITOME benchmark root (not used by ESConv native evaluation).")
    parser.add_argument("--output-dir", default=str(EXPERIMENT_DIR / "outcome"))
    parser.add_argument("--top-pcts", type=float, nargs="+", default=[1.0], help="SER neuron percentages for rq4-style causal ablations.")
    parser.add_argument("--top-pct", type=float, default=None, help="Deprecated single-percentage alias; use --top-pcts.")
    parser.add_argument("--benchmarks", nargs="+", choices=ALL_BENCHMARKS, default=["ESConv"], help="Benchmark suite for this run. The ESConv-only script defaults to ESConv.")
    parser.add_argument("--neuron-sets", nargs="+", choices=NEURON_SET_NAMES, default=NEURON_SET_NAMES)
    parser.add_argument("--intervention-scales", nargs="+", default=[",".join(str(v) for v in DEFAULT_INTERVENTION_SCALES)], help="Comma- or space-separated intervention scales; 1.0 is baseline.")
    parser.add_argument("--mmlu-subjects", nargs="*", default=[])
    parser.add_argument("--language", choices=["en", "zh", "all"], default="en")
    parser.add_argument("--questionnaires", nargs="*", default=["PANAS"])
    parser.add_argument("--max-samples-per-subset", type=int, default=0)
    parser.add_argument("--parallel-gpus", type=int, default=4)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--allow-worker-failures", action=argparse.BooleanOptionalAction, default=True, help="Keep completed shard rows and write outcome files even if a worker process exits non-zero.")
    parser.add_argument("--gpu-ids", default="", help="Deprecated alias. Use CUDA_VISIBLE_DEVICES/--parallel-gpus instead.")
    parser.add_argument("--gpu-work-num", type=int, default=0, help="Deprecated alias for total workers; prefer --workers-per-gpu.")
    parser.add_argument("--device", default="", help="Deprecated alias. Use CUDA_VISIBLE_DEVICES/--parallel-gpus instead.")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-new-tokens-short", type=int, default=16, help="Generation budget for multiple-choice and numeric benchmarks.")
    parser.add_argument("--max-new-tokens-json", type=int, default=128, help="Generation budget for questionnaire-style JSON outputs.")
    parser.add_argument("--text-metrics", action=argparse.BooleanOptionalAction, default=False, help="Deprecated; RQ4-A does not compute BLEU/text-reference metrics.")
    parser.add_argument("--backfill-text-metrics", action=argparse.BooleanOptionalAction, default=True, help="Deprecated no-op; RQ4-A does not compute text-reference metrics.")
    parser.add_argument("--deduplicate-baseline", action=argparse.BooleanOptionalAction, default=False, help="Deprecated; newRQ4 keeps explicit scale=1.0 rows for each frozen neuron set.")
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    parser.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--sampling-top-p", type=float, default=0.9)
    parser.add_argument("--sampling-top-k", type=int, default=30)
    parser.add_argument("--repetition-penalty", type=float, default=1.03)
    parser.add_argument("--esconv-embedding-path", default="", help="Official nlg-eval word-embedding file required for ESConv Extrema.")
    parser.add_argument("--require-esconv-extrema", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--nlg-eval-root", default="", help="Optional local nlg-eval checkout used for official BLEU/ROUGE/Extrema when installed.")
    parser.add_argument("--esconv-identity-test", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--esconv-strategy-classifier-model", default="roberta-base")
    parser.add_argument("--esconv-strategy-classifier-dir", default="")
    parser.add_argument("--esconv-strategy-force-retrain", action="store_true")
    parser.add_argument("--esconv-strategy-epochs", type=int, default=4)
    parser.add_argument("--esconv-strategy-patience", type=int, default=1)
    parser.add_argument("--esconv-strategy-batch-size", type=int, default=16)
    parser.add_argument("--esconv-strategy-eval-batch-size", type=int, default=64)
    parser.add_argument("--esconv-strategy-lr", type=float, default=2e-5)
    parser.add_argument("--esconv-strategy-max-length", type=int, default=512)
    parser.add_argument("--esconv-strategy-min-macro-f1", type=float, default=0.20)
    parser.add_argument("--esconv-strategy-fail-low-f1", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--esconv-strategy-classifier-cpu", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", action="store_true", help="Resume from existing detail rows. Disabled by default so causal runs are fresh.")
    parser.add_argument("--fresh", action="store_true", help="Delete existing all-bench outputs before running.")
    parser.add_argument("--epitome-checkpoint-dir", default=str(PROJECT_ROOT / "newRQ4-qwen7b" / "outcome" / "epitome_classifiers"))
    parser.add_argument("--epitome-classifier-epochs", type=int, default=4)
    parser.add_argument("--epitome-classifier-batch-size", type=int, default=32)
    parser.add_argument("--epitome-force-retrain", action="store_true")
    parser.add_argument("--draw", action="store_true")
    parser.add_argument("--graph-dir", default=str(EXPERIMENT_DIR / "graph"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_pct is not None:
        args.top_pcts = [float(args.top_pct)]
    args.top_pcts = list(dict.fromkeys(float(pct) for pct in args.top_pcts))
    if not args.top_pcts or any(pct <= 0 or pct > 100 for pct in args.top_pcts):
        raise ValueError("--top-pcts values must be in the interval (0, 100]")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    benchmark_root, output_dir = Path(args.benchmark_root), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples: list[dict[str, Any]] = []
    if "ESConv" in args.benchmarks:
        samples.extend(load_esconv(benchmark_root))
    if "arc_challenge" in args.benchmarks:
        samples.extend(load_arc_challenge(benchmark_root))
    if "emobench" in args.benchmarks:
        samples.extend(load_emobench(benchmark_root, args.language))
    if "EPITOME" in args.benchmarks:
        samples.extend(load_epitome(benchmark_root))
    if "eq_bench" in args.benchmarks:
        samples.extend(load_eq_bench(benchmark_root))
    if "gsm8k" in args.benchmarks:
        samples.extend(load_gsm8k(benchmark_root))
    if "mmlu" in args.benchmarks:
        samples.extend(load_mmlu(benchmark_root, set(args.mmlu_subjects)))
    samples = select_samples(samples, args.max_samples_per_subset, args.seed)
    if not samples:
        raise RuntimeError("No benchmark samples were loaded")

    args.intervention_scales = parse_scale_values(args.intervention_scales)
    chosen = build_interventions(list(args.neuron_sets), args.intervention_scales)
    total_neurons, top_k_by_pct, neuron_sets_by_pct, control_payload = prepare_neuron_sets_by_pct(Path(args.rq1_outcome), args.top_pcts)
    control_payload["intervention_scales"] = args.intervention_scales
    control_payload["active_neuron_sets"] = list(args.neuron_sets)
    write_json(output_dir / "neuron_control_sets.json", control_payload)
    epitome_checkpoints = None
    if any(sample.get("benchmark") == "EPITOME" for sample in samples):
        epitome_checkpoints = prepare_epitome_classifiers(args)
    esconv_samples = [sample for sample in samples if sample.get("benchmark") == "ESConv"]
    esconv_details_path = output_dir / "esconv_strategy_generation_raw.jsonl"
    if "ESConv" in args.benchmarks:
        write_json(output_dir / "esconv_protocol.json", {
            "benchmark": "ESConv",
            "protocol": "ESConv-native strategy evaluation",
            "split": "test",
            "pieces": "u_{t-4}..u_{t-1} -> generated supporter response -> frozen 8-class strategy classifier",
            "primary_endpoint": "ESConv affective-support probability",
            "secondary_endpoints": ["ESConv instrumental-support probability", "ESConv affective-minus-instrumental margin"],
            "strategy_labels": ESCONV_STRATEGY_LABELS,
            "decoding": {"top_p": args.sampling_top_p, "top_k": args.sampling_top_k, "temperature": args.temperature, "repetition_penalty": args.repetition_penalty, "sampling": bool(args.do_sample)},
            "epitome_used": False,
            "generation_quality_metrics_are_primary": False,
        })

    details_path = output_dir / "all_bench_details.jsonl"
    if args.fresh:
        for name in (
            "all_bench_details.jsonl", "all_bench_details.csv", "all_bench_summary.csv",
            "rq4_main_summary.csv", "rq4_main_summary.json", "summary.csv", "summary.json",
            "rq4_causal_effects.csv", "rq4_causal_effects.json",
            "rq4_dose_response.csv", "rq4_dose_response.json",
            "rq4_benchmark_effects.csv", "rq4_benchmark_effects.json",
            "rq4_ser_control_paired_effects.csv", "rq4_ser_control_paired_effects.json",
            "analysis_manifest.json", "run_config.json", "failed_workers.json",
            "esconv_strategy_generation_raw.jsonl",
            "esconv_strategy_details.jsonl", "esconv_strategy_details.csv",
            "esconv_strategy_summary.csv", "esconv_strategy_summary.json",
            "esconv_strategy_causal_effects.csv", "esconv_strategy_causal_effects.json",
            "esconv_strategy_ser_control_contrasts.csv", "esconv_strategy_ser_control_contrasts.json",
            "esconv_strategy_classifier_metrics.json", "esconv_strategy_classifier_per_class.csv",
            "esconv_strategy_classifier_confusion.csv", "esconv_strategy_classifier_manifest.json",
            "esconv_strategy_sanity_checks.json",
        ):
            path = output_dir / name
            if path.exists():
                path.unlink()
        if args.draw:
            graph_dir = Path(args.graph_dir)
            graph_dir.mkdir(parents=True, exist_ok=True)
            for pattern in (
                "rq4a_*.png",
                "rq4a_*.csv",
                "rq4a_*.json",
                "rq4_baseline_scores_by_benchmark_for_plot.csv",
            ):
                for path in graph_dir.glob(pattern):
                    if path.is_file():
                        path.unlink()
    existing = read_jsonl(details_path) if args.resume and details_path.exists() else []
    existing = [row for row in existing if row_matches_requested_grid(row, args)]
    completed = {
        (
            row["benchmark"], row["subset"], str(row["sample_id"]),
            row.get("neuron_set", "ser"), float(row.get("scale", row.get("factor", 1.0))),
            float(row.get("top_pct", 1.0)),
        )
        for row in existing
    }
    for row in existing:
        if math.isclose(float(row.get("scale", row.get("factor", 1.0))), 1.0):
            completed.add((
                row["benchmark"], row["subset"], str(row["sample_id"]),
                "baseline", 1.0, float(row.get("top_pct", 1.0)),
            ))
    esconv_existing = read_jsonl(esconv_details_path) if args.resume and esconv_details_path.exists() else []
    esconv_existing = [row for row in esconv_existing if str(row.get("benchmark")) in set(args.benchmarks)]
    esconv_completed = {
        (str(row.get("sample_id")), str(row.get("neuron_set")), float(row.get("scale", row.get("factor", 1.0))), float(row.get("top_pct", 1.0)))
        for row in esconv_existing
    }
    esconv_jobs: list[dict[str, Any]] = []
    for top_pct in args.top_pcts:
        top_k = top_k_by_pct[str(float(top_pct))]
        for intervention in build_esconv_interventions(list(args.neuron_sets), args.intervention_scales):
            for sample in esconv_samples:
                key = (str(sample["sample_id"]), str(intervention["neuron_set"]), float(intervention["scale"]), float(top_pct))
                if key not in esconv_completed:
                    esconv_jobs.append({"sample": sample, "intervention": intervention, "top_pct": float(top_pct), "top_k": top_k})
    jobs = []
    for top_pct in args.top_pcts:
        top_k = top_k_by_pct[str(float(top_pct))]
        for intervention in chosen:
            for sample in samples:
                if sample.get("benchmark") == "ESConv":
                    continue
                key = (
                    sample["benchmark"], sample["subset"], str(sample["sample_id"]),
                    intervention["neuron_set"], float(intervention["scale"]), float(top_pct),
                )
                if key not in completed:
                    jobs.append({"sample": sample, "intervention": intervention, "top_pct": float(top_pct), "top_k": top_k})

    if args.gpu_ids or args.device:
        visible_gpu_count = len(parse_gpu_ids(args.gpu_ids or args.device))
    else:
        visible_gpu_count = max(1, torch.cuda.device_count())
    total_jobs = max(1, len(jobs) + len(esconv_jobs))
    gpu_count = min(max(1, args.parallel_gpus), visible_gpu_count, total_jobs)
    if args.gpu_work_num > 0:
        worker_count = min(max(1, args.gpu_work_num), total_jobs)
    else:
        worker_count = min(max(1, gpu_count * max(1, args.workers_per_gpu)), total_jobs)
    worker_gpu_ids = [worker_id % gpu_count for worker_id in range(worker_count)]
    shard_dir = output_dir / "_gpu_worker_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = [shard_dir / f"worker{worker_id}_gpu{gpu_id}.jsonl" for worker_id, gpu_id in enumerate(worker_gpu_ids)]
    for shard_path in shard_paths:
        if shard_path.exists():
            shard_path.unlink()

    esconv_shard_paths = [output_dir / "_gpu_worker_shards" / f"esconv_worker{worker_id}_gpu{gpu_id}.jsonl" for worker_id, gpu_id in enumerate(worker_gpu_ids)]
    for shard_path in esconv_shard_paths:
        if shard_path.exists():
            shard_path.unlink()

    if esconv_jobs:
        esconv_shards = [esconv_jobs[idx::worker_count] for idx in range(worker_count)]
        context = mp.get_context("spawn")
        processes: list[mp.Process] = []
        for worker_id, shard in enumerate(esconv_shards):
            if not shard:
                continue
            process = context.Process(
                target=esconv_native_worker,
                args=(worker_id, worker_gpu_ids[worker_id], shard, vars(args), neuron_sets_by_pct, str(esconv_shard_paths[worker_id])),
            )
            process.start()
            processes.append(process)
        failed_workers = []
        for worker_id, process in enumerate(processes):
            process.join()
            if process.exitcode != 0:
                failed_workers.append({
                    "worker_id": worker_id,
                    "gpu_id": worker_gpu_ids[worker_id],
                    "exitcode": process.exitcode,
                    "benchmark": "ESConv",
                    "shard_path": str(esconv_shard_paths[worker_id]),
                    "error_log": str(esconv_shard_paths[worker_id].with_suffix(".errors.log")),
                })
        if failed_workers:
            write_json(output_dir / "failed_workers.json", failed_workers)
            message = f"ESConv native GPU worker failures recorded in {output_dir / 'failed_workers.json'}"
            if not args.allow_worker_failures:
                raise RuntimeError(message)
            print(f"Warning: {message}; continuing with completed shard rows.", file=sys.stderr)

    esconv_new_rows = [row for shard_path in esconv_shard_paths if shard_path.exists() for row in read_jsonl(shard_path)]
    esconv_results = esconv_existing + esconv_new_rows
    if esconv_jobs and not esconv_new_rows:
        raise RuntimeError("ESConv native workers produced no rows; check outcome/_gpu_worker_shards/*esconv*.errors.log")
    if esconv_results:
        raw_esconv_details_path = esconv_details_path
        write_jsonl(raw_esconv_details_path, esconv_results)
        classifier, strategy_tokenizer, classifier_device, classifier_manifest = train_or_load_esconv_strategy_classifier(args, benchmark_root, output_dir)
        esconv_scored = score_esconv_strategy_details(esconv_results, classifier, strategy_tokenizer, classifier_device, args)
        strategy_details_path = output_dir / "esconv_strategy_details.jsonl"
        write_jsonl(strategy_details_path, esconv_scored)
        esconv_details = pd.DataFrame(esconv_scored)
        esconv_details.to_csv(output_dir / "esconv_strategy_details.csv", index=False, quoting=csv.QUOTE_MINIMAL)
        esconv_summary, esconv_effects, esconv_contrasts = summarize_esconv_strategy(esconv_details, args.bootstrap_iters, args.seed)
        if esconv_summary.empty or esconv_effects.empty:
            raise RuntimeError("ESConv strategy summary/effects are empty; paired strategy details are required")
        write_table(output_dir / "esconv_strategy_summary.csv", esconv_summary)
        write_table(output_dir / "esconv_strategy_causal_effects.csv", esconv_effects)
        write_table(output_dir / "esconv_strategy_ser_control_contrasts.csv", esconv_contrasts)
        write_json(output_dir / "esconv_strategy_sanity_checks.json", {
            "classifier_train_split_only": True,
            "classifier_validation_split_only": True,
            "rq4_evaluation_test_split_only": True,
            "conversation_split_leakage": False,
            "strategy_label_count": len(ESCONV_STRATEGY_LABELS),
            "generated_responses_nonempty": bool(esconv_details["generated_response"].astype(str).str.strip().all()),
            "probabilities_sum_to_one": bool(np.allclose(esconv_details[list(ESCONV_STRATEGY_PROB_COLUMNS.values())].sum(axis=1).to_numpy(dtype=float), 1.0, atol=1e-4)),
            "affective_score_range_ok": bool(esconv_details["affective_score"].between(0, 1).all()),
            "instrumental_score_range_ok": bool(esconv_details["instrumental_score"].between(0, 1).all()),
            "strategy_margin_range_ok": bool(esconv_details["strategy_margin"].between(-1, 1).all()),
            "alpha_1_is_paired_baseline": True,
            "epitome_classifier_loaded_for_esconv": False,
            "classifier_frozen_no_grad": bool(all(not parameter.requires_grad for parameter in classifier.parameters())),
            "classifier_manifest": classifier_manifest,
        })

    if jobs:
        shards = [jobs[idx::worker_count] for idx in range(worker_count)]
        context = mp.get_context("spawn")
        processes: list[mp.Process] = []
        for worker_id, shard in enumerate(shards):
            process = context.Process(
                target=run_worker,
                args=(worker_id, worker_gpu_ids[worker_id], shard, vars(args), neuron_sets_by_pct, str(shard_paths[worker_id]), epitome_checkpoints),
            )
            process.start()
            processes.append(process)
        failed_workers = []
        for worker_id, process in enumerate(processes):
            process.join()
            if process.exitcode != 0:
                failed_workers.append({
                    "worker_id": worker_id,
                    "gpu_id": worker_gpu_ids[worker_id],
                    "exitcode": process.exitcode,
                    "shard_path": str(shard_paths[worker_id]),
                    "error_log": str(shard_paths[worker_id].with_suffix(".errors.log")),
                })
        if failed_workers:
            write_json(output_dir / "failed_workers.json", failed_workers)
            message = f"GPU worker failures recorded in {output_dir / 'failed_workers.json'}"
            if not args.allow_worker_failures:
                raise RuntimeError(message)
            print(f"Warning: {message}; continuing with completed shard rows.", file=sys.stderr)

    new_rows = [row for shard_path in shard_paths if shard_path.exists() for row in read_jsonl(shard_path)]
    raw_results = [row for row in existing + new_rows if row_matches_requested_grid(row, args) and str(row.get("benchmark")) != "ESConv"]
    results = expand_shared_baselines(raw_results, list(args.neuron_sets))
    if args.backfill_text_metrics:
        results = backfill_text_metrics(results, args.text_metrics)
    if results:
        write_jsonl(details_path, results)
    frame = pd.DataFrame(results)
    if not frame.empty:
        frame.to_csv(output_dir / "all_bench_details.csv", index=False, quoting=csv.QUOTE_MINIMAL)
        summary = summarize(frame)
        summary.to_csv(output_dir / "all_bench_summary.csv", index=False)
        baseline_files = write_and_print_baseline_scores(frame, output_dir, top_pct=1.0)
        analysis_files = write_analysis_outputs(output_dir, frame, summary, args)
        analysis_files.update(baseline_files)
    else:
        analysis_files = {}
        print("No non-ESConv rows requested; skipping all_bench outputs because ESConv is fully native.")
    write_json(output_dir / "run_config.json", {
        **vars(args), "total_neurons": total_neurons, "top_k_by_pct": top_k_by_pct,
        "num_samples": len(samples), "num_interventions": len(chosen), "analysis_files": analysis_files,
        "visible_gpu_count": visible_gpu_count, "gpu_count": gpu_count, "n_workers": worker_count,
        "worker_gpu_ids": worker_gpu_ids, "pending_jobs_started": len(jobs),
        "num_esconv_jobs_total": len(esconv_jobs),
        "num_jobs_total": len(args.top_pcts) * len(samples) * len(chosen),
        "benchmark_counts": frame.groupby("benchmark").size().to_dict() if not frame.empty else {},
    })
    if args.draw:
        graph_dir = Path(args.graph_dir)
        draw_script = Path(__file__).resolve().with_name("drawRQ4.py")
        subprocess.run([sys.executable, str(draw_script), "--outcome-dir", str(output_dir), "--graph-dir", str(graph_dir), "--top-pct", "1.0"], check=True)
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
