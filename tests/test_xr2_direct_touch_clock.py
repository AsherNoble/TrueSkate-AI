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


def test_stock_clock_uses_only_two_outer_taps_and_checks_the_game_boot(tmp_path, monkeypatch):
    from xr2_timed_paths import direct_touch_clock as direct
    from xr2_timed_paths.touch_anchors import build

    boot = 13
    ledger = {'summary': {'board_boot_challenge': boot}}
    def read(path):
        values = {
            'touch-anchors.json': dict(schema='xr2-same-boot-touch-anchors-v1', recording_uuid='run',
                                       before='anchors-before', after='anchors-after', board_boot_challenge=boot),
            'recording.json': {'uuid':'run'}, 'plan.json':build(), 'player.json':{'board_boot_challenge':boot},
            'receipts.json':ledger if path.parent==tmp_path else {'summary':{'board_boot_challenge':boot}},
        }
        return values[path.name]
    monkeypatch.setattr(direct, 'load', read)
    seen = []
    def exchange(paths, *, expected_boot):
        seen.append((len(paths), expected_boot))
    monkeypatch.setattr(direct, 'usb_exchanges', exchange)
    monkeypatch.setattr(direct, 'match_contacts', lambda path, *,require_complete:
        ([contact(i, i+(70 if path.name=='anchors-after' else 0), True) for i in range(1,5)], {}))
    monkeypatch.setattr(direct, 'source_contacts', lambda *args:
        [dict(path=[(0, 5_000_000)], lift=(0, 65_000_000))])
    result = direct.score_stock_brackets(tmp_path)
    assert result['anchors'] == ['before-1','after-4']
    assert result['withheld_gestures'] == 6
    assert result['supported_board_s'] == pytest.approx([4.006, 71.])
    assert seen == [(6, boot)]
    ledger['summary']['board_boot_challenge'] = 14
    with pytest.raises(ValueError, match='different board boot'):
        direct.score_stock_brackets(tmp_path)
