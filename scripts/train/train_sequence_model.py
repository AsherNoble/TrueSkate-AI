"""Compatibility launcher; use scripts/policy/train_sequence_model.py."""
from pathlib import Path
import sys

_target = Path(__file__).resolve().parents[2] / 'scripts/policy/train_sequence_model.py'
__file__ = str(_target)
exec(compile(_target.read_bytes(), str(_target), "exec"), globals())
