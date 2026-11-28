from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from xr2_timed_paths.direct_touch_clock import score


def contact(gid, start, solo, jump_ms=0):
    board = start + np.array([0., .002, .004, .006])
    phone = 300. + 1.00003 * board
    phone[1] += jump_ms / 1000
    return gid, solo, np.column_stack([board, phone])


def test_only_four_anchor_edges_fit_the_clock():
    sample = [contact(1, 1, True, 20), contact(2, 2, False, 3), contact(3, 3, True, 40)]
    result = score(sample)
    assert result['anchors'] == [1, 3]
    assert result['withheld_samples'] == 4
    assert result['slope'] == pytest.approx(1.00003)
    assert result['worst_absolute_ms'] == pytest.approx(3.)
    assert result['worst_edge_ms'] < 1e-8
    with pytest.raises(ValueError, match='no complete matched gesture'):
        score([sample[0], sample[-1]])
