#!/usr/bin/env python3
"""Replay the public GSM8K and TriviaQA peer reviews."""
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "exp")]

from scripts.peers import run


if __name__ == "__main__":
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = ROOT / "runs" / "peers" / stamp
    run(folder)
    print(folder)
