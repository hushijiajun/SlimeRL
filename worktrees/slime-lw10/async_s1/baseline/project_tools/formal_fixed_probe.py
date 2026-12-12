#!/usr/bin/env python3
"""Deterministic, resumable fixed-trajectory drift probes for the formal run."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable, Sequence


def _canonical_index(row: dict) -> str:
    try:
        value = row["metadata"]["official_extra_info"]["index"]
    except (KeyError, TypeError) as exc:
        raise ValueError("row has no canonical official index") from exc
    if not value:
        raise ValueError("row has empty canonical official index")
    return str(value)


def select_fixed_prompts(
    rows: Iterable[dict], count: int, seed: int, excluded_indices: set[str] | None = None
) -> list[dict]:
    """Select the lowest SHA256 identities, independent of source row order."""
    excluded_indices = excluded_indices or set()
    unique: dict[str, dict] = {}
    for row in rows:
        index = _canonical_index(row)
        if index in excluded_indices:
            continue
        if index in unique and unique[index] != row:
            raise ValueError(f"conflicting rows for canonical index {index}")
        unique[index] = row
    if count <= 0 or len(unique) < count:
        raise ValueError(f"cannot select {count} prompts from {len(unique)} eligible rows")
    ranked = sorted(unique, key=lambda index: (hashlib.sha256(f"{seed}:{index}".encode()).hexdigest(), index))
    return [{"canonical_index": index, "selection_rank": rank, "row": unique[index]} for rank, index in enumerate(ranked[:count])]


def build_teacher_forcing_payload(prompt_ids: Sequence[int], response_ids: Sequence[int]) -> dict:
    prompt_ids = [int(x) for x in prompt_ids]
    response_ids = [int(x) for x in response_ids]
    if not prompt_ids or not response_ids:
        raise ValueError("prompt_ids and response_ids must both be non-empty")
    return {
        "input_ids": prompt_ids + response_ids,
        "sampling_params": {"max_new_tokens": 0, "temperature": 0.0},
        "return_logprob": True,
        "logprob_start_len": 0,
        "top_logprobs_num": 0,
    }


def compute_sampled_metrics(
    initial_logprobs: Sequence[float], current_logprobs: Sequence[float], mask: Sequence[int | bool]
) -> dict:
    if not (len(initial_logprobs) == len(current_logprobs) == len(mask)):
        raise ValueError("shape mismatch between initial/current logprobs and mask")
    selected: list[float] = []
    for initial, current, keep in zip(initial_logprobs, current_logprobs, mask, strict=True):
        initial, current = float(initial), float(current)
        if not math.isfinite(initial) or not math.isfinite(current):
            raise ValueError("logprobs must be finite")
        if keep:
            selected.append(current - initial)
    if not selected:
        raise ValueError("no valid response tokens")
    n = len(selected)
    mean = math.fsum(selected) / n
    abs_mean = math.fsum(abs(x) for x in selected) / n
    # k3 estimator from Schulman: exp(r) - r - 1, r = log pi_u - log pi_0.
    low_var = math.fsum(math.exp(x) - x - 1.0 for x in selected) / n
    return {
        "valid_tokens": n,
        "sampled_log_ratio_mean": mean,
        "sampled_log_ratio_abs_mean": abs_mean,
        "sampled_reverse_kl": -mean,
        "sampled_low_var_kl_mean": low_var,
    }


def extract_teacher_forced_logprobs(body: dict, prompt_len: int, response_ids: Sequence[int]) -> list[float]:
    items = body.get("meta_info", {}).get("input_token_logprobs")
    if not isinstance(items, list):
        raise ValueError("missing input_token_logprobs")
    # SGLang versions differ: logprob_start_len may return the full input or
    # only the requested suffix. Support both, but never guess token alignment.
    if len(items) == len(response_ids):
        selected = items
    elif len(items) >= prompt_len + len(response_ids):
        selected = items[prompt_len : prompt_len + len(response_ids)]
    else:
        raise ValueError("input_token_logprobs shape does not cover response")
    ids = [int(item[1]) for item in selected]
    if ids != [int(x) for x in response_ids]:
        raise ValueError("teacher-forced token alignment failure")
    values = [float(item[0]) for item in selected]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("teacher-forced logprobs must be finite")
    return values


def _log_softmax(row: Sequence[float]) -> list[float]:
    values = [float(x) for x in row]
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("logits must be non-empty and finite")
    maximum = max(values)
    log_z = maximum + math.log(math.fsum(math.exp(x - maximum) for x in values))
    return [x - log_z for x in values]


def exact_kl_from_logits(initial_logits: Sequence[Sequence[float]], current_logits: Sequence[Sequence[float]], mask: Sequence[int | bool]) -> dict:
    if not (len(initial_logits) == len(current_logits) == len(mask)):
        raise ValueError("shape mismatch between logits and mask")
    p_to_q, q_to_p, js = [], [], []
    for initial_row, current_row, keep in zip(initial_logits, current_logits, mask, strict=True):
        if not keep:
            continue
        lp, lq = _log_softmax(initial_row), _log_softmax(current_row)
        if len(lp) != len(lq):
            raise ValueError("vocabulary shape mismatch")
        p, q = [math.exp(x) for x in lp], [math.exp(x) for x in lq]
        p_to_q.append(math.fsum(px * (lpx - lqx) for px, lpx, lqx in zip(p, lp, lq, strict=True)))
        q_to_p.append(math.fsum(qx * (lqx - lpx) for qx, lpx, lqx in zip(q, lp, lq, strict=True)))
        lm = [math.log((px + qx) / 2.0) for px, qx in zip(p, q, strict=True)]
        js.append(0.5 * math.fsum(px * (lpx - lmx) for px, lpx, lmx in zip(p, lp, lm, strict=True)) + 0.5 * math.fsum(qx * (lqx - lmx) for qx, lqx, lmx in zip(q, lq, lm, strict=True)))
    if not p_to_q:
        raise ValueError("no valid response positions")
    return {
        "valid_positions": len(p_to_q),
        "exact_initial_to_current_kl": math.fsum(p_to_q) / len(p_to_q),
        "exact_current_to_initial_kl": math.fsum(q_to_p) / len(q_to_p),
        "exact_js": math.fsum(js) / len(js),
    }


def _scheduled_updates(terminal_update: int, gate_updates: Sequence[int], interval: int) -> list[int]:
    if terminal_update < 0 or interval <= 0:
        raise ValueError("terminal_update must be non-negative and interval positive")
    updates = {int(x) for x in gate_updates if 0 <= int(x) <= terminal_update}
    updates.update(range(interval, terminal_update + 1, interval))
    return sorted(updates)


def calibration_updates(terminal_update: int, gate_updates=(0, 1, 3, 16), interval: int = 32) -> list[int]:
    return _scheduled_updates(terminal_update, gate_updates, interval)


def t1_probe_updates(terminal_update: int, gate_updates=(0, 1, 3, 16), interval: int = 64) -> list[int]:
    return _scheduled_updates(terminal_update, gate_updates, interval)


def _fingerprint(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_write_shard(path: str | Path, payload: dict) -> str:
    """Atomically commit one immutable update shard; safe under resume/retry."""
    path = Path(path)
    if "fingerprint" not in payload:
        raise ValueError("payload must contain fingerprint")
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("fingerprint") != payload["fingerprint"]:
            raise RuntimeError(f"fingerprint collision at {path}")
        if existing != payload:
            raise RuntimeError(f"same fingerprint has different payload at {path}")
        return "already-complete"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return "written"


def pending_updates(produced_update: int, completed_updates: set[int], max_lag: int) -> list[int]:
    pending = [u for u in range(produced_update + 1) if u not in completed_updates]
    # Lag is measured over the current contiguous tail, not historical holes.
    if pending and len(pending) > max_lag:
        raise RuntimeError(f"probe backlog {pending} exceeds max lag {max_lag}")
    return pending


def aggregate_request_metrics(rows: Sequence[dict]) -> dict:
    total = sum(int(row["valid_tokens"]) for row in rows)
    if total <= 0:
        raise ValueError("no valid response tokens")
    keys = (
        "sampled_log_ratio_mean",
        "sampled_log_ratio_abs_mean",
        "sampled_reverse_kl",
        "sampled_low_var_kl_mean",
    )
    out = {key: math.fsum(float(row[key]) * int(row["valid_tokens"]) for row in rows) / total for key in keys}
    out.update({"valid_tokens": total, "requests": len(rows)})
    return out


def canonical_fingerprint(rows: Sequence[dict], config_fingerprint: str) -> str:
    return _fingerprint({"config_fingerprint": config_fingerprint, "rows": rows})
