"""Compatibility launcher; use scripts/idm/train_temporal_trace_extractor.py."""
from pathlib import Path
import sys

_target = Path(__file__).resolve().parents[2] / 'scripts/idm/train_temporal_trace_extractor.py'
__file__ = str(_target)
exec(compile(_target.read_bytes(), str(_target), "exec"), globals())
