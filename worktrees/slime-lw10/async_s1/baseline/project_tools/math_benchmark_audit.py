from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from typing import Any, Mapping, Sequence


PROMPT_PREFIX = (
    'Solve the following problem step by step.\n'
    'Give the final answer as an integer on its own line after "Answer:".'
)
_DAPO_PREFIX_RE = re.compile(
    r"^Solve the following math problem step by step\..*?\n\n",
    flags=re.IGNORECASE | re.DOTALL,
)
_DAPO_SUFFIX_RE = re.compile(
    r'\n\nRemember to put your answer on its own line after ["“]Answer:["”]\.?\s*$',
    flags=re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"\\[A-Za-z]+|[A-Za-z]+|\d+|[=+*/^<>-]")


def normalize_integer_label(value: Any) -> str:
    if value is None or isinstance(value, bool):
        raise ValueError("answer must be an integer")
    text = str(value).strip().replace(",", "")
    if not text:
        raise ValueError("answer must be an integer")
    try:
        number = Decimal(text)
    except InvalidOperation as error:
        raise ValueError("answer must be an integer") from error
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError("answer must be an integer")
    return str(int(number))


def _validate_revision(revision: str) -> str:
    normalized = str(revision).strip().lower()
    if len(normalized) != 40 or any(char not in "0123456789abcdef" for char in normalized):
        raise ValueError("revision must be a 40-character hexadecimal commit")
    return normalized


def _source_question(row: Mapping[str, Any]) -> str:
    value = row.get("question")
    if not isinstance(value, str) or not value.strip():
        value = row.get("problem")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("source row needs a non-empty question or problem")
    return value.strip()


def normalize_question(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text))
    value = value.replace("\\left", "").replace("\\right", "")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    return " ".join(value.split()).strip().lower()


def question_sha256(question: str) -> str:
    return hashlib.sha256(normalize_question(question).encode("utf-8")).hexdigest()


def build_prompt(question: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"{PROMPT_PREFIX}\n\n{question.strip()}"}]


def convert_benchmark_row(
    *,
    dataset: str,
    row: Mapping[str, Any],
    revision: str,
    source_repository: str,
) -> dict[str, Any]:
    dataset_name = str(dataset).strip().lower()
    if not dataset_name:
        raise ValueError("dataset is required")
    commit = _validate_revision(revision)
    question = _source_question(row)
    source_row_id = str(row.get("id", "")).strip()
    if not source_row_id:
        raise ValueError("source row id is required")
    source_url = str(row.get("url") or "").strip()
    return {
        "prompt": build_prompt(question),
        "label": normalize_integer_label(row.get("answer")),
        "metadata": {
            "rm_type": "math_benchmark_integer",
            "dataset": dataset_name,
            "split": "test",
            "source_id": f"{dataset_name}-{source_row_id}",
            "source_row_id": source_row_id,
            "source_repository": source_repository,
            "dataset_revision": commit,
            "source_url": source_url,
            "question_sha256": question_sha256(question),
        },
    }


def _prompt_content(row: Mapping[str, Any]) -> str:
    prompt = row.get("prompt")
    if not isinstance(prompt, Sequence) or isinstance(prompt, (str, bytes)) or not prompt:
        raise ValueError("prompt must be a non-empty message list")
    last = prompt[-1]
    if not isinstance(last, Mapping) or not isinstance(last.get("content"), str):
        raise ValueError("prompt message content must be a string")
    return last["content"]


def extract_question_from_prompt(row: Mapping[str, Any]) -> str:
    text = _prompt_content(row).strip()
    if text.startswith(PROMPT_PREFIX):
        return text[len(PROMPT_PREFIX) :].strip()
    stripped = _DAPO_PREFIX_RE.sub("", text)
    stripped = _DAPO_SUFFIX_RE.sub("", stripped).strip()
    if stripped != text:
        return stripped

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if (
        len(paragraphs) >= 3
        and "solve" in paragraphs[0].lower()
        and "answer" in paragraphs[-1].lower()
    ):
        return "\n\n".join(paragraphs[1:-1])
    return text


def validate_benchmark_rows(
    dataset: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_count: int,
) -> dict[str, Any]:
    if len(rows) != expected_count:
        raise ValueError(f"{dataset}: expected {expected_count} rows, got {len(rows)}")
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    labels: list[int] = []
    for index, row in enumerate(rows, start=1):
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError(f"{dataset}:{index}: metadata is required")
        source_id = str(metadata.get("source_id") or "").strip()
        if not source_id:
            raise ValueError(f"{dataset}:{index}: source_id is required")
        if source_id in seen_ids:
            raise ValueError(f"{dataset}: duplicate source_id {source_id}")
        seen_ids.add(source_id)
        question_key = normalize_question(extract_question_from_prompt(row))
        if question_key in seen_questions:
            raise ValueError(f"{dataset}: duplicate question at row {index}")
        seen_questions.add(question_key)
        label = normalize_integer_label(row.get("label"))
        labels.append(int(label))
        if "solution" in row:
            raise ValueError(f"{dataset}:{index}: solution leakage")
        prompt_text = _prompt_content(row)
        if any(key in prompt_text.lower() for key in ('"solution":', "'solution':")):
            raise ValueError(f"{dataset}:{index}: serialized solution leakage")
    return {
        "dataset": dataset,
        "count": len(rows),
        "unique_source_ids": len(seen_ids),
        "unique_questions": len(seen_questions),
        "label_min": min(labels),
        "label_max": max(labels),
        "ground_truth_parse_rate": 1.0,
        "solution_leakage_count": 0,
    }


def _similarity_tokens(text: str) -> list[str]:
    normalized = normalize_question(text)
    return _TOKEN_RE.findall(normalized)


def _token_dice(left: str, right: str) -> float:
    left_counts = Counter(_similarity_tokens(left))
    right_counts = Counter(_similarity_tokens(right))
    total = sum(left_counts.values()) + sum(right_counts.values())
    if total == 0:
        return 1.0 if left_counts == right_counts else 0.0
    overlap = sum((left_counts & right_counts).values())
    return 2.0 * overlap / total


def _pair_similarity(left: str, right: str) -> tuple[float, float, float]:
    left_normalized = normalize_question(left)
    right_normalized = normalize_question(right)
    sequence_ratio = SequenceMatcher(None, left_normalized, right_normalized, autojunk=False).ratio()
    token_dice = _token_dice(left, right)
    return sequence_ratio, token_dice, max(sequence_ratio, token_dice)


def audit_overlap(
    benchmarks: Mapping[str, Sequence[Mapping[str, Any]]],
    dapo_splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    fuzzy_threshold: float = 0.90,
) -> dict[str, Any]:
    if not 0.0 <= fuzzy_threshold <= 1.0:
        raise ValueError("fuzzy_threshold must be in [0, 1]")

    dapo_records: list[dict[str, Any]] = []
    exact_index: dict[str, list[int]] = {}
    for split, rows in dapo_splits.items():
        for row in rows:
            question = extract_question_from_prompt(row)
            metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
            normalized = normalize_question(question)
            record_index = len(dapo_records)
            dapo_records.append(
                {
                    "split": split,
                    "source_id": str(metadata.get("source_id") or ""),
                    "question": question,
                    "normalized": normalized,
                    "tokens": Counter(_similarity_tokens(question)),
                }
            )
            exact_index.setdefault(normalized, []).append(record_index)

    candidates: list[dict[str, Any]] = []
    best_matches: list[dict[str, Any]] = []
    summary = {
        "benchmark_questions": sum(len(rows) for rows in benchmarks.values()),
        "dapo_questions": len(dapo_records),
        "training_exact": 0,
        "training_fuzzy": 0,
        "reserved_exact": 0,
        "reserved_fuzzy": 0,
    }

    for dataset, rows in benchmarks.items():
        for row in rows:
            benchmark_question = extract_question_from_prompt(row)
            benchmark_normalized = normalize_question(benchmark_question)
            benchmark_tokens = Counter(_similarity_tokens(benchmark_question))
            metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}

            exact_matches = exact_index.get(benchmark_normalized, [])
            if exact_matches:
                best_index = next(
                    (index for index in exact_matches if dapo_records[index]["split"] == "train_pool"),
                    exact_matches[0],
                )
                scored = [(1.0, best_index)]
            else:
                token_scores: list[tuple[float, int]] = []
                benchmark_token_count = sum(benchmark_tokens.values())
                for index, dapo in enumerate(dapo_records):
                    total = benchmark_token_count + sum(dapo["tokens"].values())
                    overlap = sum((benchmark_tokens & dapo["tokens"]).values())
                    score = 2.0 * overlap / total if total else 0.0
                    token_scores.append((score, index))
                token_scores.sort(reverse=True)
                scored = token_scores[:32]

            best: dict[str, Any] | None = None
            for token_score, index in scored:
                dapo = dapo_records[index]
                is_exact = benchmark_normalized == dapo["normalized"]
                if is_exact:
                    sequence_ratio = token_dice = similarity = 1.0
                else:
                    sequence_ratio = SequenceMatcher(
                        None, benchmark_normalized, dapo["normalized"], autojunk=False
                    ).ratio()
                    token_dice = token_score
                    similarity = max(sequence_ratio, token_dice)
                if best is None or similarity > best["similarity"]:
                    scope = "training" if dapo["split"] == "train_pool" else "reserved"
                    match_type = "exact" if is_exact else "fuzzy"
                    best = {
                        "dataset": dataset,
                        "benchmark_source_id": str(metadata.get("source_id") or ""),
                        "dapo_source_id": dapo["source_id"],
                        "dapo_split": dapo["split"],
                        "classification": f"{scope}_{match_type}",
                        "exact": is_exact,
                        "sequence_ratio": round(sequence_ratio, 6),
                        "token_dice": round(token_dice, 6),
                        "similarity": round(similarity, 6),
                        "benchmark_question": benchmark_question,
                        "dapo_question": dapo["question"],
                    }
            if best is None:
                continue
            best_matches.append(best)
            if best["exact"] or best["similarity"] >= fuzzy_threshold:
                candidates.append(best)
                summary[best["classification"]] += 1

    candidates.sort(key=lambda row: (-row["similarity"], row["dataset"], row["benchmark_source_id"]))
    best_matches.sort(key=lambda row: (row["dataset"], row["benchmark_source_id"]))
    summary["candidate_count"] = len(candidates)
    summary["fuzzy_threshold"] = fuzzy_threshold
    return {"summary": summary, "candidates": candidates, "best_matches": best_matches}


def write_jsonl_text(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
