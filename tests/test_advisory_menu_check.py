from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'ops'))
import collect_pico_gestures as gestures
import collect_timed_pico_capture as capture
from trueskate_ai.collection import reset_menu
from trueskate_ai.collection.skateboards import PARKS


@pytest.fixture
def shot(tmp_path, monkeypatch):
    path = tmp_path / 'shot.png'
    path.write_bytes(b'png')
    monkeypatch.setattr(gestures, 'menu_flags', lambda image, **kw: ['menu'])
    monkeypatch.setattr(reset_menu, 'is_reset_menu', lambda image: False)
    return path


def test_strict_check_still_refuses_a_flagged_frame(shot):
    with pytest.raises(ValueError, match='menu or editor'):
        gestures.verify_gameplay(shot)


def test_advisory_check_records_instead_of_refusing(shot):
    assert gestures.verify_gameplay(shot, menu_check=False)


def test_advisory_check_keeps_reset_menu_refusal(shot, monkeypatch):
    monkeypatch.setattr(reset_menu, 'is_reset_menu', lambda image: True)
    with pytest.raises(ValueError, match='RESET'):
        gestures.verify_gameplay(shot, menu_check=False)


def test_advisory_option_is_opt_in_and_limited_to_recursive_parks():
    assert capture.menu_check_options(SimpleNamespace(park=PARKS[0])) == {}
    assert capture.menu_check_options(SimpleNamespace(park=PARKS[0], advisory_menu_check=True)) == {'menu_check': False}
    assert capture.menu_check_options(SimpleNamespace(park='The Workshop', advisory_menu_check=True)) == {}


def test_validate_scene_records_advisory_flags(shot, monkeypatch):
    monkeypatch.setattr(capture, 'verify_workshop', lambda *a, **kw: dict(screenshot_sha256='x', menu_check=kw['menu_check']))
    proof = capture.validate_scene(shot, shot, PARKS[1], None, None, menu_check=False)
    assert proof['park']['menu_check'] == dict(mode='advisory', flags=['menu'])
