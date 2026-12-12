from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def _sum_metric(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, dict)):
        return sum(_sum_metric(item) for item in value)
    raise TypeError(f"unsupported speculative metric value: {type(value).__name__}")


def normalize_speculative_metrics(meta_info: dict[str, Any]) -> dict[str, int | float]:
    if "spec_num_correct_drafts" in meta_info:
        accepted = _sum_metric(meta_info["spec_num_correct_drafts"])
    else:
        accepted = _sum_metric(meta_info.get("spec_accept_token_num", 0))
    if "spec_num_proposed_drafts" in meta_info:
        drafted = _sum_metric(meta_info["spec_num_proposed_drafts"])
    else:
        drafted = _sum_metric(meta_info.get("spec_draft_token_num", 0))
    verify = _sum_metric(meta_info.get("spec_verify_ct", 0))
    return {
        "spec_accept_token_num": accepted,
        "spec_draft_token_num": drafted,
        "spec_accept_rate": accepted / drafted if drafted else 0.0,
        "spec_verify_ct": verify,
    }

