"""Stable output paths independent of the current working directory."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPARISON_CAPTURES = PROJECT_ROOT / "comparison_captures"
