import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "paired_player", Path(__file__).parents[1] / "scripts/ops/record_pico_kickflips.py")
player = importlib.util.module_from_spec(spec)
spec.loader.exec_module(player)


def test_comparison_pairs_equal_phase_and_alternates_order():
    attempts = list(player.paired_attempts())
    assert len(attempts) == 10
    for index in range(0, 10, 2):
        first, second = attempts[index:index + 2]
        assert first[:2] == second[:2]
        assert {first[2], second[2]} == {"legacy", "timed"}
    assert [r[2] for r in attempts[::2]] == ["legacy", "timed", "legacy", "timed", "legacy"]


def test_settled_reference_uses_capture_time_and_requires_all_contacts():
    edges = (1, 6.6, 7.0, 7.4, 7.7, 7.9, 8.5)
    rows = []
    for t in edges:
        for delta, down in ((0, True), (.02, True), (.08, False)):
            rows.append(dict(kind="Submission", state=[[down, 900, 800]],
                             received_at_host_ns=int((t + delta) * 1e9)))
    frames = [(5.5, b"too early"), (6.1, b"older"), (6.2, b"settled"), (6.7, b"motion")]
    assert player.settled_frame(frames, {"execution_receipts": rows}) == b"settled"
    with pytest.raises(ValueError, match="missing video"):
        player.settled_frame(frames[-1:], {"execution_receipts": rows})
    with pytest.raises(ValueError, match="six contacts"):
        player.settled_frame(frames, {"execution_receipts": rows[:-3]})
