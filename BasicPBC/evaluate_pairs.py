"""Compatibility entry point for the shared PaintBucket evaluator"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_pairs import Scores, evaluate, main, packed_channels, read_png, score_pair


if __name__ == "__main__":
    raise SystemExit(main())
