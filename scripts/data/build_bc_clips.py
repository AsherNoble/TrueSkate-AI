"""Compatibility launcher; use scripts/policy/build_bc_clips.py."""
from pathlib import Path
import sys

_target = Path(__file__).resolve().parents[2] / 'scripts/policy/build_bc_clips.py'
__file__ = str(_target)
exec(compile(_target.read_bytes(), str(_target), "exec"), globals())
