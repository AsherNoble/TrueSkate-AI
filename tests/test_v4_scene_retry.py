"""Synthetic scene selection, including the two independent scenery checks."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import collect_pico_gestures as gestures
import record_pico_kickflips as recorder
import v4_runtime as rt
from v4_device import scene

PARIS, NEWARK, INBOUND = "SLS 2025 Paris", "SLS 2016 Newark", "Skatepark: Inbound"


def setup_retry(park=PARIS, board=2):
    rows = [dict(id=str(i), park=park, skateboard=board) for i in range(2)]
    campaign = dict(recordings=rows, quotas=[dict(park=park, skateboard=board, clips=73)])
    book = dict(
        owner="fixture", scene_retry="newark-current", rolling_pair=True, target=73,
        plans={r["id"]: "a" * 64 for r in rows}, reserved_ids=[],
    )
    return book, campaign, rows[0]


def test_only_explicit_first_paris_booking_changes_the_route():
    book, campaign, first = setup_retry()
    assert scene.first_park(book, campaign, first) == INBOUND
    for change in (
        dict(scene_retry=None), dict(scene_retry="other"), dict(rolling_pair=1),
        dict(target=74), dict(withheld={}), dict(plans={}), dict(reserved_ids=["0"]),
    ):
        with pytest.raises(rt.Blocked):
            scene.first_park(dict(book, **change), campaign, first)
    with pytest.raises(rt.Blocked):
        scene.first_park(book, campaign, campaign["recordings"][1])
    for args in ((NEWARK, 2), (PARIS, 1)):
        with pytest.raises(rt.Blocked):
            scene.first_park(*setup_retry(*args))
    del book["scene_retry"]
    assert scene.first_park(book, campaign, first) == NEWARK
    assert scene.first_park({}, campaign, dict(park=NEWARK)) == INBOUND


def run_scene(tmp_path, monkeypatch, fail, retry=True):
    root = tmp_path / "release-root"
    (root / "controller").mkdir(parents=True)
    pilot = tmp_path / scene.PILOT / "inbound-load-and-pilot-01/third-capture-transaction"
    pilot.mkdir(parents=True)
    rt.write(pilot / "command.json", ["--phone-ip", "", "--runner", "", "--tunnel-python", ""])
    book, campaign, first = setup_retry()
    via = INBOUND if retry else NEWARK
    if not retry:
        del book["scene_retry"]
    refs = {PARIS: tmp_path / "paris", via: tmp_path / "via"}
    for park, path in refs.items():
        path.write_text(park)
    if fail == "same-ref":
        refs[via] = refs[PARIS]
    inputs = {park: dict(park_reference=str(path)) for park, path in refs.items()}
    for row in campaign["recordings"]:
        row.update(inputs[PARIS])
    manifest = root / "manifest.json"
    rt.write(manifest, campaign)
    rt.write(root / "controller/park-inputs.json", inputs)
    lease = root / "lease"
    lease.write_text(book["owner"])
    out = root / "heals/before-batch"
    events = []

    def shot(name):
        path = out / "selector" / (name + ".png")
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (414, 896)).save(path)
        return dict(path=str(path.relative_to(out)), sha256=rt.sha(path))

    def select(park):
        events.append(park)
        return dict(target=park, gameplay=shot(park))

    def verify(path, reference, **kwargs):
        park = events[-1]
        assert reference == refs[park]
        if fail == park:
            raise ValueError("refused")
        events.append("verified " + park)
        return dict(screenshot_sha256=rt.sha(path), reference_sha256=rt.sha(reference))

    selector = SimpleNamespace(
        profile=dict(skateboards=[dict(skateboard=2, moves=[], select=(100, 100))],
                     board_open=[], board_home=[], board_close=[], board_settle=0),
        shot=shot, select_park=select, execute=lambda actions: events.append("board"),
        check_idle=lambda: None, sleep=lambda seconds: None,
    )
    monkeypatch.setattr(sys, "argv", ["scene", "before-batch", first["id"], str(manifest)])
    monkeypatch.setattr(scene, "active_root", lambda: root)
    monkeypatch.setattr(scene, "supervised", lambda root: book)
    monkeypatch.setattr(scene, "LEASE", lease)
    monkeypatch.setattr(scene, "connection", lambda *a: nullcontext())
    monkeypatch.setattr(scene, "seed_state", lambda _, p, *a: scene.save(p, {"ready": True}))
    monkeypatch.setattr(scene, "Selector", lambda *a, **kw: selector)
    monkeypatch.setattr(recorder, "http", lambda *a, **kw: {"value": {"bundleId": "com.trueaxis.skate"}})
    monkeypatch.setattr(scene, "reviewed_reset_exit", lambda *args: args[-1])
    monkeypatch.setattr(scene, "reviewed_park_list_exit", lambda *args: args[-1])
    monkeypatch.setattr(scene, "references", lambda profile: "refs")
    monkeypatch.setattr(scene, "hidden_navigation_exit", lambda *args: args[-2])
    monkeypatch.setattr(scene, "require_tabs", lambda *a: events.append("tabs"))
    monkeypatch.setattr(gestures, "verify_workshop", verify)
    monkeypatch.setattr(scene, "validate_scene", lambda *a, **kw: events.append("final") or {})
    with pytest.raises(SystemExit) as result:
        scene.main()
    return root, out, events, result.value.code


@pytest.mark.parametrize("fail", [None, "same-ref", INBOUND, PARIS])
def test_exactly_two_verified_parks_before_board(tmp_path, monkeypatch, fail):
    root, out, events, code = run_scene(tmp_path, monkeypatch, fail)
    assert code == (0 if fail is None else 1)
    assert rt.read(root / "selector-state.json")["ready"] is (fail is None)
    expected = ["tabs", INBOUND, "verified " + INBOUND, PARIS, "verified " + PARIS,
                "board", "board", "final"]
    assert events == expected[:{"same-ref": 1, INBOUND: 2, PARIS: 4, None: 8}[fail]]
    if fail in (INBOUND, PARIS):
        checks = rt.read(out / "heal.json")["steps"][-1]["scenery_checks"]
        assert len(checks) == 5 and all("refused" in check for check in checks)


@pytest.mark.parametrize("fail", [None, NEWARK, PARIS, "both"])
def test_unverified_intermediate_park_still_needs_the_target(tmp_path, monkeypatch, fail):
    """Selecting the park the phone already shows cannot reload it; the target must verify."""
    failing = {NEWARK, PARIS} if fail == "both" else {fail}
    original = scene.confirm_park

    def confirm(selector, out, receipt, reference):
        if receipt["target"] in failing:
            raise ValueError(scene.UNREACHED)
        return original(selector, out, receipt, reference)

    monkeypatch.setattr(scene, "confirm_park", confirm)
    root, out, events, code = run_scene(tmp_path, monkeypatch, None, retry=False)
    steps = rt.read(out / "heal.json")["steps"]
    if fail in (None, NEWARK):
        assert code == 0 and rt.read(root / "selector-state.json")["ready"] is True
        assert events[-3:] == ["board", "board", "final"] and PARIS in events
        assert ({"via_unverified": NEWARK} in steps) is (fail == NEWARK)
    else:
        assert code == 1 and rt.read(root / "selector-state.json")["ready"] is False
        assert "board" not in events
