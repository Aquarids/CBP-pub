#!/usr/bin/env python3
"""Reproduce the continuous-score primary and delayed panels."""
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "exp")]

from scripts.primary import run


if __name__ == "__main__":
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = ROOT / "runs" / "primary" / stamp
    run(folder, workers=min(4, os.cpu_count() or 1))
    print(folder)
