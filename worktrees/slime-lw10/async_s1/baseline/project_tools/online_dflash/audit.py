from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable


class FrozenBaselineChangedError(RuntimeError):
    pass


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def build_file_manifest(paths: Iterable[str | Path]) -> dict[str, dict[str, int | str]]:
    manifest: dict[str, dict[str, int | str]] = {}
    for value in paths:
        path = Path(value)
        payload = path.read_bytes()
        manifest[str(path)] = {
            "size_bytes": len(payload),
            "sha256": sha256_bytes(payload),
        }
    return manifest


def verify_frozen_patch(archived_path: str | Path, current_patch: bytes) -> dict[str, str]:
    archived = Path(archived_path).read_bytes()
    archived_sha256 = sha256_bytes(archived)
    current_sha256 = sha256_bytes(current_patch)
    if archived_sha256 != current_sha256:
        raise FrozenBaselineChangedError(
            "frozen Slime patch changed: "
            f"archived={archived_sha256} current={current_sha256}"
        )
    return {"status": "PASS", "sha256": archived_sha256}


def build_gate(
    *,
    tests_passed: bool,
    frozen_patch_verified: bool,
    config_diff_passed: bool,
) -> dict[str, object]:
    checks = {
        "cpu_contract_tests": tests_passed,
        "frozen_patch_verified": frozen_patch_verified,
        "config_diff_allowlist": config_diff_passed,
    }
    return {
        "phase": "JPT-0",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "gpu_work_performed": False,
        "next_phase": "JPT-1" if all(checks.values()) else None,
    }

