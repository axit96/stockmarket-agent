"""Thin CLI shim — real logic lives in src/stock_agent/ (env/data/tools/agent/eval)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from stock_agent.agent.controller import main

if __name__ == "__main__":
    raise SystemExit(main())
