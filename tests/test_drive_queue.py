from pathlib import Path
import sys
from threading import Barrier, Event, get_ident

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from drive_queue import copy_group


def test_width_and_coordinator_events():
    gate = Barrier(2, timeout=3)
    records = []
    owner = get_ident()
    def copy(key):
        gate.wait()
    def notify(state, key):
        assert get_ident() == owner
        records.append((state, key))
    assert copy_group(range(4), copy, notify, width=2) == ({}, [])
    assert sorted(k for state, k in records if state == "verified") == list(range(4))


def test_stop_on_error_and_drain_started_child():
    signal = Event()
    drained = []
    def copy(key):
        if key == "a":
            raise ValueError("interrupted")
        assert signal.wait(3)
        drained.append(key)
    def notify(state, key):
        if state == "interrupted":
            signal.set()
    errors, remaining = copy_group("abcd", copy, notify, width=2)
    assert list(errors) == ["a"] and remaining == ["c", "d"] and drained == ["b"]


@pytest.mark.parametrize("keys,width", [(["a", "a"], 2), (["b"], 4)])
def test_reject_collisions_and_unbounded_width(keys, width):
    with pytest.raises(ValueError):
        copy_group(keys, lambda _: None, lambda *_: None, width=width)
