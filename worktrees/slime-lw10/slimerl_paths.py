"""Resolve runtime paths relative to this bundle, with an explicit override."""
import os
from pathlib import Path

def root_path(suffix=""):
    root = Path(os.environ.get("SLIMERL_ROOT", Path(__file__).resolve().parents[2])).resolve()
    return root / suffix.lstrip("/")
