from __future__ import annotations

from typing import Any


class ConfigDriftError(ValueError):
    pass


_MISSING = object()


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    flattened: dict[str, Any] = {}
    if not value:
        flattened[prefix] = {}
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        flattened.update(_flatten(child, path))
    return flattened


def assert_allowed_config_diff(
    frozen: dict[str, Any],
    online: dict[str, Any],
    *,
    allowed_paths: set[str],
) -> dict[str, Any]:
    left = _flatten(frozen)
    right = _flatten(online)
    changed = sorted(
        path
        for path in set(left) | set(right)
        if left.get(path, _MISSING) != right.get(path, _MISSING)
    )
    forbidden = [path for path in changed if path not in allowed_paths]
    if forbidden:
        raise ConfigDriftError(
            "forbidden config drift: " + ", ".join(forbidden)
        )
    return {
        "status": "PASS",
        "changed_paths": changed,
        "allowed_paths": sorted(allowed_paths),
    }

