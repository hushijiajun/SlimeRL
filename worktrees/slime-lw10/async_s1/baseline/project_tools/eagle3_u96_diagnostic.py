from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable


class DiagnosticConfigError(ValueError):
    pass


def stable_prompt_id(row: dict[str, Any]) -> str:
    try:
        value = row["metadata"]["official_extra_info"]["index"]
    except (KeyError, TypeError) as exc:
        raise DiagnosticConfigError("missing official stable prompt id") from exc
    value = str(value)
    if not value:
        raise DiagnosticConfigError("empty official stable prompt id")
    return value


def prompt_sha256(prompt: Any) -> str:
    return hashlib.sha256(json.dumps(prompt, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def select_prompt_sets(rows: Iterable[dict[str, Any]], *, count: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if count <= 0:
        raise DiagnosticConfigError("prompt set count must be positive")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        prompt_id = stable_prompt_id(row)
        if prompt_id in seen:
            raise DiagnosticConfigError(f"duplicate prompt_id: {prompt_id}")
        seen.add(prompt_id)
        normalized.append({
            "prompt_id": prompt_id,
            "logical_index_ordinal": int(row["metadata"]["logical_index_ordinal"]),
            "prompt_hash": prompt_sha256(row["prompt"]),
            "prompt": row["prompt"],
            "label": row.get("label"),
            "metadata": row["metadata"],
        })
    if len(normalized) < count * 2:
        raise DiagnosticConfigError(f"need at least {count * 2} unique prompts, found {len(normalized)}")
    ranked = sorted(normalized, key=lambda row: hashlib.sha256(f"{seed}:{row['prompt_id']}".encode()).hexdigest())
    return ranked[:count], ranked[count : count * 2]


def build_request_manifest(
    prompts: Iterable[dict[str, Any]], *, samples_per_prompt: int, engine_count: int, seed_base: int, set_name: str
) -> list[dict[str, Any]]:
    prompts = list(prompts)
    if not prompts or samples_per_prompt <= 0 or engine_count <= 0:
        raise DiagnosticConfigError("prompts, samples_per_prompt, and engine_count must be positive")
    result: list[dict[str, Any]] = []
    for prompt_rank, source in enumerate(prompts):
        engine_index = prompt_rank % engine_count
        for sample_rank in range(samples_per_prompt):
            request_id = f"{set_name}-p{prompt_rank:03d}-s{sample_rank:02d}"
            result.append({
                **source,
                "set_name": set_name,
                "prompt_rank": prompt_rank,
                "sample_rank": sample_rank,
                "request_id": request_id,
                "engine_index": engine_index,
                "sampling_seed": int(seed_base) + prompt_rank * samples_per_prompt + sample_rank,
            })
    return result


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != 1 or config.get("phase") != "D0-D1":
        raise DiagnosticConfigError("schema_version=1 and phase=D0-D1 are required")
    workload, serving, smoke = config.get("workload", {}), config.get("serving", {}), config.get("smoke", {})
    required_workload = (
        int(workload.get("prompt_groups_per_set", 0)) > 0,
        int(workload.get("responses_per_prompt", 0)) > 0,
        float(workload.get("temperature", -1)) == 1.0,
        float(workload.get("top_p", -1)) == 1.0,
        int(workload.get("max_response_length", 0)) == 8192,
        workload.get("enable_thinking") is False,
    )
    if not all(required_workload):
        raise DiagnosticConfigError("formal workload must use T=1, top_p=1, L8K, and thinking disabled")
    required_serving = (
        int(serving.get("engine_count", 0)) == 3,
        int(serving.get("concurrency_per_engine", 0)) == 32,
        serving.get("speculative_algorithm") == "EAGLE3",
        int(serving.get("speculative_num_steps", 0)) == 5,
        int(serving.get("speculative_topk", 0)) == 4,
        int(serving.get("speculative_num_draft_tokens", 0)) == 8,
        serving.get("attention_backend") == "fa3",
        serving.get("disable_radix_cache") is True,
        serving.get("deterministic_inference") is True,
    )
    if not all(required_serving):
        raise DiagnosticConfigError("serving settings differ from the audited EAGLE3 rollout contract")
    if (int(smoke.get("prompt_groups", 0)), int(smoke.get("responses_per_prompt", 0))) != (3, 1):
        raise DiagnosticConfigError("D1 smoke requires exactly 3 prompts x 1 response")
    if not 1 <= int(smoke.get("max_response_length", 0)) <= 8192:
        raise DiagnosticConfigError("invalid smoke max_response_length")
    return {
        "status": "PASS",
        "formal_requests_per_set": int(workload["prompt_groups_per_set"]) * int(workload["responses_per_prompt"]),
        "smoke_requests": int(smoke["prompt_groups"]) * int(smoke["responses_per_prompt"]),
    }


def build_specforge_rows(outputs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows=[]
    for row in outputs:
        if row.get("error"):
            raise DiagnosticConfigError(f"cannot convert failed request: {row.get('request_id')}")
        response = row.get("response_text")
        ids = row.get("output_ids")
        if not isinstance(response, str) or not isinstance(ids, list) or not ids:
            raise DiagnosticConfigError(f"missing committed response for {row.get('request_id')}")
        metadata = {
            "sample_id": row["request_id"],
            "prompt_id": row["prompt_id"],
            "prompt_rank": int(row.get("prompt_rank", -1)),
            "sample_rank": int(row.get("sample_rank", -1)),
            "set_name": row["set_name"],
            "engine_index": row["engine_index"],
            "sampling_seed": row["sampling_seed"],
            "response_length": len(ids),
            "output_ids": [int(x) for x in ids],
            "status": "completed",
            "source": row.get("source", "u96_t1_diagnostic_smoke"),
            "target_version_used": "u96",
            "draft_version_used": "official-dflash-b16",
        }
        for key in (
            "raw_reward", "overlong_penalty", "shaped_reward", "parser_acc",
            "parser_prediction", "spec_accept_length", "spec_accept_rate",
            "spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts",
        ):
            if key in row:
                metadata[key] = row[key]
        rows.append({
            "id": row["request_id"],
            "conversations": [*row["prompt"], {"role": "assistant", "content": response}],
            "metadata": metadata,
        })
    return rows


def summarize_smoke_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows=list(rows)
    if not rows:
        raise DiagnosticConfigError("smoke produced no responses")
    accepts=[]; verifies=[]; latencies=[]; tokens=0
    for row in rows:
        rid=row.get("request_id", "unknown")
        if row.get("error"):
            raise DiagnosticConfigError(f"request failed: {rid}: {row['error']}")
        output_ids=row.get("output_ids")
        completion=int(row.get("completion_tokens", -1))
        if not isinstance(output_ids,list) or completion <= 0 or len(output_ids) != completion:
            raise DiagnosticConfigError(f"invalid committed output_ids for {rid}")
        for key, sink in (("spec_accept_length",accepts),("spec_verify_ct",verifies)):
            value=row.get(key)
            if value is None or not math.isfinite(float(value)):
                raise DiagnosticConfigError(f"missing or invalid {key} for {rid}")
            sink.append(float(value))
        latencies.append(float(row["elapsed_s"])); tokens += completion
    return {
        "status":"PASS", "request_count":len(rows), "completion_tokens":tokens,
        "spec_accept_length_mean":statistics.fmean(accepts),
        "spec_accept_length_min":min(accepts), "spec_accept_length_max":max(accepts),
        "spec_verify_ct_total":int(sum(verifies)), "spec_verify_ct_mean":statistics.fmean(verifies),
        "latency_mean_s":statistics.fmean(latencies), "latency_max_s":max(latencies),
    }


def validate_seeded_replay(
    first: Iterable[dict[str, Any]], replay: Iterable[dict[str, Any]]
) -> dict[str, Any]:
    first_by_id = {row.get("request_id"): row for row in first}
    replay_by_id = {row.get("request_id"): row for row in replay}
    if None in first_by_id or None in replay_by_id or set(first_by_id) != set(replay_by_id):
        raise DiagnosticConfigError("seeded replay request identity mismatch")
    mismatches = []
    for request_id in sorted(first_by_id):
        left, right = first_by_id[request_id], replay_by_id[request_id]
        if left.get("sampling_seed") != right.get("sampling_seed"):
            raise DiagnosticConfigError(f"seeded replay request identity mismatch: {request_id}")
        if left.get("error") or right.get("error"):
            raise DiagnosticConfigError(f"seeded replay request failed: {request_id}")
        left_ids, right_ids = left.get("output_ids"), right.get("output_ids")
        if left_ids != right_ids:
            first_difference = next(
                (index for index, pair in enumerate(zip(left_ids or [], right_ids or [])) if pair[0] != pair[1]),
                min(len(left_ids or []), len(right_ids or [])),
            )
            mismatches.append({
                "request_id": request_id,
                "sampling_seed": left.get("sampling_seed"),
                "first_length": len(left_ids or []),
                "replay_length": len(right_ids or []),
                "first_difference": first_difference,
            })
    return {
        "status": "WARN" if mismatches else "PASS",
        "warning": "SGLang EAGLE3 at T=1 is not token-exact under seeded replay" if mismatches else None,
        "request_count": len(first_by_id),
        "exact_output_id_matches": len(first_by_id) - len(mismatches),
        "mismatches": mismatches,
    }


def validate_formal_manifest(
    rows: Iterable[dict[str, Any]], *, prompt_groups: int,
    responses_per_prompt: int, engine_count: int,
) -> dict[str, Any]:
    rows = list(rows)
    expected = prompt_groups * responses_per_prompt
    if len(rows) != expected:
        raise DiagnosticConfigError(f"formal manifest has {len(rows)} requests, expected {expected}")
    request_ids = [row.get("request_id") for row in rows]
    seeds = [row.get("sampling_seed") for row in rows]
    if None in request_ids or len(set(request_ids)) != expected:
        raise DiagnosticConfigError("formal manifest request IDs are missing or duplicated")
    if None in seeds or len(set(seeds)) != expected:
        raise DiagnosticConfigError("formal manifest seeds are missing or duplicated")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("prompt_id")), []).append(row)
    if len(groups) != prompt_groups:
        raise DiagnosticConfigError(f"formal manifest has {len(groups)} prompt groups, expected {prompt_groups}")
    engine_totals = {index: 0 for index in range(engine_count)}
    for prompt_id, group in groups.items():
        if len(group) != responses_per_prompt:
            raise DiagnosticConfigError(f"prompt {prompt_id} has {len(group)} responses")
        if {int(row.get("sample_rank", -1)) for row in group} != set(range(responses_per_prompt)):
            raise DiagnosticConfigError(f"prompt {prompt_id} has incomplete sample ranks")
        engines = {int(row.get("engine_index", -1)) for row in group}
        if len(engines) != 1:
            raise DiagnosticConfigError(f"prompt {prompt_id} must stay on a single engine")
        engine = next(iter(engines))
        if engine not in engine_totals:
            raise DiagnosticConfigError(f"prompt {prompt_id} has invalid engine {engine}")
        engine_totals[engine] += len(group)
    expected_per_engine = expected // engine_count
    if expected % engine_count or set(engine_totals.values()) != {expected_per_engine}:
        raise DiagnosticConfigError(f"formal manifest is not engine-balanced: {engine_totals}")
    return {
        "status": "PASS",
        "prompt_groups": len(groups),
        "request_count": len(rows),
        "requests_per_engine": {str(key): value for key, value in engine_totals.items()},
    }


def split_rows_by_prompt_group(
    rows: Iterable[dict[str, Any]], *, train_prompt_groups: int,
    valid_prompt_groups: int, seed: int,
) -> dict[str, Any]:
    rows = list(rows)
    prompt_ids = sorted({str(row["prompt_id"]) for row in rows})
    expected_groups = train_prompt_groups + valid_prompt_groups
    if len(prompt_ids) != expected_groups:
        raise DiagnosticConfigError(f"group split needs {expected_groups} prompts, found {len(prompt_ids)}")
    ranked = sorted(prompt_ids, key=lambda prompt_id: hashlib.sha256(f"{seed}:{prompt_id}".encode()).hexdigest())
    train_ids = set(ranked[:train_prompt_groups])
    valid_ids = set(ranked[train_prompt_groups:])
    train = [row for row in rows if str(row["prompt_id"]) in train_ids]
    valid = [row for row in rows if str(row["prompt_id"]) in valid_ids]
    if len(train) + len(valid) != len(rows) or train_ids & valid_ids:
        raise DiagnosticConfigError("group split lost rows or overlaps prompts")
    return {
        "status": "PASS", "train": train, "valid": valid,
        "train_prompt_ids": sorted(train_ids), "valid_prompt_ids": sorted(valid_ids),
    }


def validate_response_token_parity(
    committed_ids: Iterable[int], retokenized_ids: Iterable[int], *, request_id: str,
    terminal_token_id: int | None = None,
) -> int:
    committed, retokenized = list(committed_ids), list(retokenized_ids)
    terminal_only_difference = (
        terminal_token_id is not None
        and committed == [*retokenized, int(terminal_token_id)]
    )
    if committed != retokenized and not terminal_only_difference:
        first_difference = next(
            (index for index, pair in enumerate(zip(committed, retokenized)) if pair[0] != pair[1]),
            min(len(committed), len(retokenized)),
        )
        raise DiagnosticConfigError(
            f"response token mismatch for {request_id}: committed={len(committed)} "
            f"retokenized={len(retokenized)} first_difference={first_difference}"
        )
    return len(committed)


def build_pretokenized_capture_record(
    *, prompt_ids: Iterable[int], committed_output_ids: Iterable[int], sample_id: str
) -> dict[str, Any]:
    prompt = [int(value) for value in prompt_ids]
    response = [int(value) for value in committed_output_ids]
    if not prompt or not response:
        raise DiagnosticConfigError(
            f"pretokenized capture requires non-empty prompt and response: {sample_id}"
        )
    return {
        "id": str(sample_id),
        "input_ids": [*prompt, *response],
        "loss_mask": [0] * len(prompt) + [1] * len(response),
    }


def classify_response_roundtrip(
    *,
    committed_ids: Iterable[int],
    retokenized_ids: Iterable[int],
    decoded_visible_text: str,
    response_text: str,
    request_id: str,
    terminal_token_id: int | None = None,
) -> str:
    committed = [int(value) for value in committed_ids]
    retokenized = [int(value) for value in retokenized_ids]
    if committed == retokenized:
        return "exact"
    if (
        terminal_token_id is not None
        and committed == [*retokenized, int(terminal_token_id)]
    ):
        return "declared_terminal_only"
    if decoded_visible_text != response_text:
        raise DiagnosticConfigError(
            f"visible response mismatch for {request_id}: "
            f"decoded={decoded_visible_text!r} response={response_text!r}"
        )
    return "bpe_noninjective_text_equivalent"


def summarize_formal_rows(rows: Iterable[dict[str, Any]], *, wall_s: float) -> dict[str, Any]:
    rows = list(rows)
    if not rows or wall_s <= 0:
        raise DiagnosticConfigError("formal rollout summary requires rows and positive wall time")
    for row in rows:
        if row.get("error"):
            raise DiagnosticConfigError(f"formal request failed: {row.get('request_id')}: {row['error']}")
        required = (
            "completion_tokens", "output_ids", "spec_accept_length", "spec_verify_ct",
            "spec_num_correct_drafts", "spec_num_proposed_drafts", "raw_reward",
            "overlong_penalty", "shaped_reward", "parser_prediction",
        )
        missing = [key for key in required if row.get(key) is None]
        if missing:
            raise DiagnosticConfigError(f"formal request {row.get('request_id')} lacks {missing}")
        if int(row["completion_tokens"]) != len(row["output_ids"]):
            raise DiagnosticConfigError(f"formal request {row.get('request_id')} token count mismatch")
    completion_tokens = sum(int(row["completion_tokens"]) for row in rows)
    correct_drafts = sum(int(row["spec_num_correct_drafts"]) for row in rows)
    proposed_drafts = sum(int(row["spec_num_proposed_drafts"]) for row in rows)
    if proposed_drafts <= 0:
        raise DiagnosticConfigError("formal rollout proposed no draft tokens")
    def finish_type(row: dict[str, Any]) -> str:
        value = row.get("finish_reason")
        return str(value.get("type")) if isinstance(value, dict) else str(value)
    engine_counts: dict[str, int] = {}
    for row in rows:
        key = str(row["engine_index"])
        engine_counts[key] = engine_counts.get(key, 0) + 1
    def percentile(values: Iterable[float], fraction: float) -> float:
        ordered = sorted(float(value) for value in values)
        position = (len(ordered) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    accepts = [float(row["spec_accept_length"]) for row in rows]
    verifies = [float(row["spec_verify_ct"]) for row in rows]
    verify_total = sum(verifies)
    return {
        "status": "PASS", "request_count": len(rows),
        "prompt_groups": len({str(row["prompt_id"]) for row in rows}),
        "requests_per_engine": engine_counts,
        "completion_tokens": completion_tokens,
        "spec_accept_length_mean": statistics.fmean(accepts),
        "spec_accept_length_min": min(accepts),
        "spec_accept_length_p5": percentile(accepts, 0.05),
        "spec_accept_length_p50": percentile(accepts, 0.50),
        "spec_accept_length_p95": percentile(accepts, 0.95),
        "spec_accept_length_max": max(accepts),
        "spec_num_correct_drafts_total": correct_drafts,
        "spec_num_proposed_drafts_total": proposed_drafts,
        "global_weighted_accept_rate": correct_drafts / proposed_drafts,
        "spec_verify_ct_total": int(verify_total),
        "spec_verify_ct_mean": statistics.fmean(verifies),
        "spec_verify_ct_p50": percentile(verifies, 0.50),
        "spec_verify_ct_p95": percentile(verifies, 0.95),
        "spec_verify_ct_max": max(verifies),
        "verify_per_completion_token": verify_total / completion_tokens,
        "raw_reward_mean": statistics.fmean(float(row["raw_reward"]) for row in rows),
        "shaped_reward_mean": statistics.fmean(float(row["shaped_reward"]) for row in rows),
        "accuracy": sum(float(row["raw_reward"]) > 0 for row in rows) / len(rows),
        "parser_invalid_rate": sum(row["parser_prediction"] in (None, "[INVALID]") for row in rows) / len(rows),
        "truncation_rate": sum(finish_type(row) == "length" for row in rows) / len(rows),
        "wall_s": float(wall_s), "tokens_per_second": completion_tokens / float(wall_s),
    }


def audit_cross_draft_token_parity(
    baseline: Iterable[dict[str, Any]], candidate: Iterable[dict[str, Any]]
) -> dict[str, Any]:
    left = {str(row["request_id"]): row for row in baseline}
    right = {str(row["request_id"]): row for row in candidate}
    if set(left) != set(right):
        raise DiagnosticConfigError("cross-draft token audit request IDs differ")
    mismatches = []
    for request_id in sorted(left):
        baseline_ids = [int(value) for value in left[request_id].get("output_ids", [])]
        candidate_ids = [int(value) for value in right[request_id].get("output_ids", [])]
        if baseline_ids == candidate_ids:
            continue
        first_difference = next(
            (index for index, pair in enumerate(zip(baseline_ids, candidate_ids)) if pair[0] != pair[1]),
            min(len(baseline_ids), len(candidate_ids)),
        )
        mismatches.append({
            "request_id": request_id,
            "first_difference": first_difference,
            "baseline_length": len(baseline_ids),
            "candidate_length": len(candidate_ids),
        })
    return {
        "status": "PASS" if not mismatches else "WARN",
        "request_count": len(left),
        "exact_match_count": len(left) - len(mismatches),
        "exact_match_rate": (len(left) - len(mismatches)) / len(left) if left else 1.0,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "blocking": False,
    }


def smoke_request_subset(requests: Iterable[dict[str, Any]], *, prompt_groups: int) -> list[dict[str, Any]]:
    rows=[row for row in requests if int(row["prompt_rank"]) < prompt_groups and int(row["sample_rank"]) == 0]
    if len(rows) != prompt_groups:
        raise DiagnosticConfigError(f"smoke subset has {len(rows)} requests, expected {prompt_groups}")
    if len({int(row["engine_index"]) for row in rows}) != prompt_groups:
        raise DiagnosticConfigError("smoke prompts must cover distinct engines")
    return rows


def server_argv(config: dict[str, Any], *, port: int) -> list[str]:
    validate_config(config)
    paths, serving = config["paths"], config["serving"]
    return [
        paths["python"], "-m", "sglang.launch_server",
        "--model-path", paths["target"], "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--tp-size", "1",
        "--mem-fraction-static", str(serving["mem_fraction_static"]),
        "--context-length", str(serving["context_length"]),
        "--attention-backend", serving["attention_backend"],
        "--sampling-backend", serving["sampling_backend"],
        "--disable-radix-cache", "--disable-prefill-cuda-graph",
        "--max-running-requests", str(serving["concurrency_per_engine"]),
        "--cuda-graph-max-bs", str(serving["concurrency_per_engine"]),
        "--random-seed", str(config["workload"]["rollout_seed_base"]),
        "--enable-deterministic-inference",
        "--speculative-algorithm", serving["speculative_algorithm"],
        "--speculative-draft-model-path", paths["draft"],
        "--speculative-num-steps", str(serving["speculative_num_steps"]),
        "--speculative-eagle-topk", str(serving["speculative_topk"]),
        "--speculative-num-draft-tokens", str(serving["speculative_num_draft_tokens"]),
        "--speculative-draft-attention-backend", serving["attention_backend"],
    ]


def normalize_input_ids(value: Any) -> list[int]:
    if hasattr(value, "data") and isinstance(value.data, dict):
        value = value.data
    if isinstance(value, dict):
        if "input_ids" not in value:
            raise DiagnosticConfigError("tokenized mapping lacks input_ids")
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or not all(isinstance(x, int) for x in value):
        raise DiagnosticConfigError(f"cannot normalize token IDs: {type(value).__name__}")
    return value
