"""Compatibility launcher; use scripts/idm/estimate_idm_scaling_cost.py."""
from pathlib import Path
import sys

_target = Path(__file__).resolve().parents[2] / 'scripts/idm/estimate_idm_scaling_cost.py'
__file__ = str(_target)
exec(compile(_target.read_bytes(), str(_target), "exec"), globals())
