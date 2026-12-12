from __future__ import annotations

from typing import Any, Iterable

from .contracts import deterministic_group_split


class FullResponseLengthError(ValueError):
    pass


def resolve_full_response_lengths(
    rows: Iterable[dict[str, Any]],
    *,
    response_hard_cap: int,
    model_context_length: int,
    capture_headroom: int,
) -> dict[str, Any]:
    rows = list(rows)
    if not rows:
        raise FullResponseLengthError("tokenized rows must not be empty")
    if response_hard_cap <= 0 or model_context_length <= 0 or capture_headroom < 0:
        raise FullResponseLengthError("length limits must be positive")
    usable = model_context_length - capture_headroom
    if usable <= 0:
        raise FullResponseLengthError("capture headroom leaves no usable sequence limit")

    normalized = []
    seen = set()
    for ordinal, row in enumerate(rows):
        sample_id = str(row.get("sample_id", ordinal))
        if sample_id in seen:
            raise FullResponseLengthError(f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        input_length = int(row["input_length"])
        response_length = int(row["response_length"])
        loss_tokens = int(row.get("loss_tokens", response_length))
        if input_length <= 0 or response_length < 0 or loss_tokens <= 0:
            raise FullResponseLengthError(f"invalid token lengths for {sample_id}")
        if response_length > response_hard_cap:
            raise FullResponseLengthError(
                f"{sample_id} exceeds response hard cap: {response_length}>{response_hard_cap}"
            )
        if input_length > usable:
            raise FullResponseLengthError(
                f"{sample_id} exceeds usable sequence limit: {input_length}>{usable}"
            )
        if input_length < response_length:
            raise FullResponseLengthError(
                f"{sample_id} input length is shorter than response length"
            )
        normalized.append(
            {
                "sample_id": sample_id,
                "input_length": input_length,
                "response_length": response_length,
                "loss_tokens": loss_tokens,
                "draft_truncated": False,
            }
        )

    input_lengths = sorted(row["input_length"] for row in normalized)
    response_lengths = sorted(row["response_length"] for row in normalized)
    resolved = input_lengths[-1]
    return {
        "status": "PASS",
        "length_policy": "full_response_dynamic",
        "record_count": len(normalized),
        "resolved_max_length": resolved,
        "sglang_context_length": resolved + capture_headroom,
        "model_context_length": model_context_length,
        "capture_headroom": capture_headroom,
        "usable_sequence_limit": usable,
        "response_hard_cap": response_hard_cap,
        "input_length_min": input_lengths[0],
        "input_length_max": input_lengths[-1],
        "response_length_min": response_lengths[0],
        "response_length_max": response_lengths[-1],
        "draft_truncation_count": 0,
        "rows": normalized,
    }


def split_rollout_groups(
    rows: Iterable[dict[str, Any]],
    *,
    train_prompt_groups: int,
    valid_prompt_groups: int,
    seed: int,
) -> dict[str, list[str]]:
    rows = list(rows)
    if train_prompt_groups <= 0 or valid_prompt_groups <= 0:
        raise FullResponseLengthError("train and valid prompt groups must be positive")
    groups = {str(row["prompt_id"]) for row in rows}
    if len(groups) != train_prompt_groups + valid_prompt_groups:
        raise FullResponseLengthError(
            f"prompt group count mismatch: {len(groups)} != "
            f"{train_prompt_groups}+{valid_prompt_groups}"
        )
    result = deterministic_group_split(rows, valid_groups=valid_prompt_groups, seed=seed)
    if len(result["train_prompt_ids"]) != train_prompt_groups:
        raise FullResponseLengthError("resolved train prompt group count mismatch")
    return result


def validate_jpt3_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != 1 or config.get("phase") != "JPT-3":
        raise FullResponseLengthError("JPT-3 schema and phase are required")
    if config.get("resources") != {
        "actor_gpus": [0, 1, 2, 3],
        "rollout_gpus": [4, 5, 6],
        "shadow_gpu": 7,
    }:
        raise FullResponseLengthError("JPT-3 requires the 4+3+1 GPU layout")
    rollout = config.get("rollout", {})
    expected = int(rollout.get("prompt_groups", 0)) * int(rollout.get("responses_per_prompt", 0))
    if (int(rollout.get("prompt_groups", 0)), int(rollout.get("responses_per_prompt", 0)), expected) != (144, 8, 1152):
        raise FullResponseLengthError("JPT-3 requires exactly 144x8=1152 responses")
    if int(rollout.get("expected_responses", -1)) != expected:
        raise FullResponseLengthError("expected response count mismatch")
    if rollout.get("dynamic_sampling") is not False:
        raise FullResponseLengthError("dynamic sampling must be disabled")
    if int(rollout.get("max_response_length", 0)) != 8192:
        raise FullResponseLengthError("JPT-3 requires max response length 8192")
    shadow = config.get("shadow", {})
    if shadow.get("length_policy") != "full_response_dynamic":
        raise FullResponseLengthError("length_policy must be full_response_dynamic")
    if "max_length" in shadow:
        raise FullResponseLengthError("fixed max_length is forbidden in JPT-3")
    if int(shadow.get("num_anchors", 0)) != 128:
        raise FullResponseLengthError("JPT-3 requires 128 anchors")
    if int(shadow.get("batch_size", 0)) != 1:
        raise FullResponseLengthError("JPT-3 requires draft batch_size=1")
    if (int(shadow.get("train_prompt_groups", 0)), int(shadow.get("valid_prompt_groups", 0))) != (128, 16):
        raise FullResponseLengthError("JPT-3 requires 128/16 prompt-group split")
    usable = int(shadow.get("model_context_length", 0)) - int(shadow.get("capture_headroom", -1))
    if usable != 40953:
        raise FullResponseLengthError("JPT-3 usable sequence limit must be 40953")
    return {
        "status": "PASS",
        "expected_responses": expected,
        "usable_sequence_limit": usable,
        "num_anchors": 128,
    }
