"""No phone, USB, Drive or training data."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_predispatch as p
import v4_runtime as rt
from test_v4_runtime import rig
from v4_device import context, navigation, transaction

# Imported fixtures must remain visible to pytest.
__all__ = ["rig"]

RID = "recursive-v2-3m155-123456"


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    rt.write(path, value)
    return path


@pytest.fixture
def live(rig, monkeypatch):
    root = rig.evidence / "M1-RECURSIVE-ROUND4I-20261214"
    m = put(root / "manifest.json", {"recordings": [{"id": RID}]})
    control = root / "controller"
    control.mkdir()
    lease = rt.Lease(rig, control)
    row = lease.acquire("codex round4i-20261214", "fixture", 120)
    owner = row["who"]
    book = {
        "owner": owner,
        "manifest_sha256": rt.sha(m),
        "token": row["v4_token"],
        "until": row["until"],
        "physical_deadline": time.time() + 3600,
    }
    put(control / "booking.json", book)
    put(
        control / "supervision.json",
        {
            "booking": rt.sha(control / "booking.json"),
            "time": time.time(),
            "token": row["v4_token"],
        },
    )
    put(root / "decode-threads", b"2\n")
    put(root / "captures/PAUSE", b"")
    monkeypatch.setattr(context, "Rig", lambda: rig)
    monkeypatch.setattr(rig, "free", lambda: 80 * 2**30)
    return root, book, lease


def test_controller_permit_does_not_replace_marker_or_pause(live):
    root, book, lease = live
    assert context.guard(root, paused=True) == book
    with pytest.raises(rt.Blocked):
        context.guard(root)
    (root / "captures/PAUSE").unlink()
    assert context.guard(root) == book
    permit = root / "controller/supervision.json"
    rt.replace(permit, dict(rt.read(permit), time=time.time() - 71))
    with pytest.raises(rt.Blocked, match="supervisor"):
        context.guard(root)
    assert context.marker(root) == book["owner"]  # Restore can still run.
    lease.release("done")
    with pytest.raises(FileNotFoundError):
        context.marker(root)


def test_campaign_cannot_enable_the_completed_transport_pilot(monkeypatch):
    for name in (
        "TRUESKATE_WDA_FOREGROUND_TAKE",
        "TRUESKATE_WDA_FOREGROUND_TIMING_TAKE",
    ):
        monkeypatch.setenv(name, RID)
    monkeypatch.setenv("TRUESKATE_V4_ROLLING_SHOT", "1")
    env = transaction.capture_env()
    assert "TRUESKATE_V4_ROLLING_SHOT" not in env
    assert "TRUESKATE_WDA_FOREGROUND_TAKE" not in env
    assert "TRUESKATE_WDA_FOREGROUND_TIMING_TAKE" not in env
    assert env["TRUESKATE_V4_GAME_RETURN"] == "1"


def test_rolling_shot_only_uses_a_bounded_booking(monkeypatch):
    key = "TRUESKATE_V4_ROLLING_SHOT"
    monkeypatch.setenv(key, "inherited")
    book = dict(rolling_pair=True, target=73, plans={str(i): "b" * 64 for i in range(3)})
    assert transaction.capture_env(book)[key] == "1"
    assert key not in transaction.capture_env({})
    for change in (dict(rolling_pair=1), dict(target=74), dict(plans={}),
                   dict(plans=dict(book["plans"], other="c" * 64))):
        with pytest.raises(rt.Blocked, match="rolling"):
            transaction.capture_env(dict(book, **change))


@pytest.fixture
def refusal(live, monkeypatch):
    import fixed_scene_selector
    import run_timed_pico_capture_ahead as ahead
    import supervise_recursive_bulk

    root, book, lease = live
    cap = root / "captures"
    ledger = put(
        cap / "campaign.json",
        {
            "manifest_sha256": book["manifest_sha256"],
            "retry_clean_faults": 3,
            "recordings": {RID: p.REFUSAL},
            "capture_failures": {},
            "pending_exports": [],
        },
    )
    put(root / "selector-state.json", {"ready": False})
    txn = root / "batch-01/restore-transaction"
    put(txn / "persistent-label-worker/worker-status.json", {"status": "stopped"})
    last = txn / "tunnel-batch-001"
    stopped = {"status": "blocked", "reason": p.STOPPED + RID, "attempts": 0}
    put(last / "result.json", dict(stopped, returncode=1))
    put(
        last / "capture-ahead/supervisor.json",
        dict(
            stopped,
            config={
                "manifest_sha256": book["manifest_sha256"],
                "forward": ["--rig-owner", book["owner"]],
            },
        ),
    )
    for name in (
        "campaign.lock",
        "offline-label-worker.lock",
        "attachment-transition.lock",
    ):
        put(cap / name, b"")
    for name in (
        "clock-menu-preflight.bin",
        "clock-menu-preflight.json",
        "scene-selection/00008-session-marker-menu.png",
    ):
        put(cap / RID / name, b"evidence")
    put(cap / RID / "events.jsonl", {"event": "stopped", "error": p.MENU})
    monkeypatch.setattr(fixed_scene_selector, "LEASE", lease.rig.marker)
    monkeypatch.setattr(
        supervise_recursive_bulk, "restore_verified", lambda *a: {"restored": True}
    )
    monkeypatch.setattr(ahead, "rows_for", lambda path: rt.read(path)["recordings"])

    def withhold():
        return p.withhold(
            root / "manifest.json",
            cap,
            txn,
            book["owner"],
            lambda: context.guard(root, paused=True),
        )

    return cap, ledger, withhold


def test_exact_refusal_preserves_tree_and_ledger_and_never_retries(refusal):
    cap, ledger, withhold = refusal
    before = rt.sha(ledger)
    inode = (cap / RID).stat().st_ino
    proof = withhold()
    saved = Path(proof["preserved"])
    assert proof["dispatch"] is proof["retry"] is False
    assert (
        rt.sha(ledger) == before
        and not (cap / RID).exists()
        and saved.stat().st_ino == inode
    )
    assert withhold() == proof
    (saved / "clock-menu-preflight.bin").write_bytes(b"changed")
    with pytest.raises(rt.Blocked):
        withhold()


@pytest.mark.parametrize(
    "name",
    [
        "native.mp4",
        "receipts.json",
        "player.log",
        "start-intent.json",
        "recording.json",
        "scene.json",
        "scene-selection/unknown.dat",
        "events.jsonl",
    ],
)
def test_never_dispatch_refuses_other_evidence(refusal, name):
    cap, ledger, withhold = refusal
    before = rt.sha(ledger)
    (cap / RID / name).write_bytes(rt.encode({"event": "player-started"}))
    with pytest.raises(rt.Blocked):
        withhold()
    assert rt.sha(ledger) == before and (cap / RID).exists()


def test_still_running_worker_refuses(refusal):
    cap, _, withhold = refusal
    rt.replace(
        cap.parent
        / "batch-01/restore-transaction/persistent-label-worker/worker-status.json",
        {"status": "running"},
    )
    with pytest.raises(rt.Blocked):
        withhold()


def test_never_dispatch_does_not_move_locked_evidence(refusal):
    cap, _, withhold = refusal
    with rt.locked(cap / "offline-label-worker.lock"), pytest.raises(BlockingIOError):
        withhold()
    assert (cap / RID).exists()


def test_no_blind_close_of_reset_overlay(tmp_path, monkeypatch):
    from trueskate_ai.collection import reset_menu

    out = tmp_path / "heals/before-batch"
    img = put(out / "selector/menu.png", b"fixture")
    shot = {"path": "selector/menu.png", "sha256": rt.sha(img)}
    monkeypatch.setattr(reset_menu, "is_reset_menu", lambda path: True)
    with pytest.raises((FileNotFoundError, ValueError)):
        navigation.reviewed_reset_exit(SimpleNamespace(), tmp_path, out, {}, shot)


def test_reset_menu_matches_over_any_park_but_not_moved_options():
    """Run 4a078e37's heal found the Reset menu over another park and refused
    it: the option rows show the scenery through the panel."""
    import numpy as np

    def menu(background, shift=0, glyph=255.0):
        a = np.full((896, 414, 3), background, dtype=np.float32)
        a[25:50, 12:40] = glyph  # close glyph
        a[95:120, 15:95] = (200, 20, 40)  # RESET title
        for y in (160, 242, 360):  # option text
            a[y + shift:y + shift + 16, 35:200:6] = 240
        return [a[y0:y1, x0:x1] for x0, y0, x1, y1 in (
            (6, 19, 47, 59), (10, 84, 105, 129), (29, 152, 243, 183),
            (29, 234, 265, 269), (29, 350, 213, 387))]

    def scenic(regions, level):
        # Scenery shows through the panel; text pixels stay light and neutral.
        out = [r.copy() for r in regions]
        for r in out[2:]:
            dark = r.min(-1) < 200
            r[dark] = (level, level * 0.6, level * 0.3)
        return out

    reference = menu(30)
    errors, text = navigation.reset_match(scenic(menu(30), 90), reference)
    assert max(errors) < 6 and max(text) < navigation.TEXT_LIMIT
    # The old raw comparison refused this same screen.
    assert max(navigation.score(scenic(menu(30), 90), reference)) >= 6
    for wrong in (menu(30, shift=6), menu(30, shift=20), menu(30, glyph=60.0)):
        with pytest.raises(ValueError, match="inspected reset menu"):
            navigation.reset_match(wrong, reference)
    blank = menu(30)
    for r in blank[2:]:
        r[:] = 30
    with pytest.raises(ValueError, match="inspected reset menu"):
        navigation.reset_match(blank, reference)


@pytest.mark.parametrize(
    "case",
    [
        "background",
        "stopped",
        "locked",
        "unknown",
        "recorder",
        "prior",
        "no_foreground",
        "alert",
        "error",
        "declined",
        "wrong_scene",
        "hold",
    ],
)
def test_opening_game_return_is_single_and_requires_idle_cold_scene(
    live, case, monkeypatch
):
    from urllib.error import HTTPError

    import collect_timed_pico_capture as stock

    root, book, _lease = live
    take = root / "captures" / RID
    folder = take / "anchors-before"
    put(folder / "player.json", {"status": "passed"})
    (root / "captures/PAUSE").unlink()
    (root / "heals").mkdir()
    if case == "prior":
        put(take / "start-intent.json", {})
    if case == "hold":
        put(root / "PAUSE", b"operator")
    manifest = root / "manifest.json"
    rt.replace(manifest, {"recordings": [{"id": RID, "park": "park", "skateboard": 1}]})
    book.update(plans={RID: "plan"}, manifest_sha256=rt.sha(manifest))
    signature = rt.replace(root / "controller/booking.json", book)
    path = root / "controller/supervision.json"
    rt.replace(path, dict(rt.read(path), booking=signature))
    monkeypatch.setattr(context, "active_root", lambda: root)
    monkeypatch.setattr(time, "sleep", lambda _: None)

    def validate(shot, ref, park, *_, **opts):
        if case == "wrong_scene":
            raise ValueError("wrong scene")
        assert (
            park == "park" and shot.read_bytes() == b"game" and opts["skateboard"] == 1
        )
        assert (
            ref == take / "park-reference.png"
            and opts["skateboard_reference"] == take / "skateboard-reference.png"
        )
        return {"valid": True}

    monkeypatch.setattr(stock, "validate_scene", validate)
    actions = []

    def request(url, data=None, timeout=None):
        key = url.rsplit("/", 1)[-1]
        if key == "text":
            if case == "alert":
                return {"value": "update"}
            raise HTTPError(url, 500 if case == "error" else 404, "no alert", {}, None)
        if key in ("activate", "launch"):
            assert data == {"bundleId": stock.GAME}
            actions.append(key)
            if case == "declined":
                raise RuntimeError("app command failed")
            return {}
        selected = (
            "other"
            if case == "no_foreground"
            else stock.GAME
            if actions
            else "com.apple.springboard"
        )
        state = {"background": 2, "unknown": 0}.get(case, 1)
        return {
            "value": {
                "locked": case == "locked",
                "video": "active" if case == "recorder" else None,
                "activeAppInfo": {"bundleId": selected},
                "state": state,
                "screenshot": "Z2FtZQ==",
            }[key]
        }

    def run():
        navigation.return_after_anchors(folder, "phone", "session", request)

    if case in ("background", "stopped"):
        run()
        assert actions == (["activate"] if case == "background" else ["launch"])
        if case == "stopped":
            assert (root / "heals" / ("return-" + RID) / "verified.json").exists()
    else:
        with pytest.raises((RuntimeError, HTTPError, ValueError)):
            run()
        assert actions == (["launch"] if case in ("wrong_scene", "declined") else [])


def test_identity_check_follows_any_v4_booking(monkeypatch):
    key = "TRUESKATE_V4_IDENTITY_CHECK"
    monkeypatch.setenv(key, "1")
    book = dict(rolling_pair=True, target=73, plans={"0": "b" * 64}, identity_check=True)
    assert transaction.capture_env(book)[key] == "1"
    assert transaction.capture_env(dict(identity_check=True))[key] == "1"
    for plain in (None, {}, {k: v for k, v in book.items() if k != "identity_check"}):
        assert key not in transaction.capture_env(plain)
    for bad in (dict(book, identity_check=1), dict(book, identity_check=False)):
        with pytest.raises(rt.Blocked, match="identity"):
            transaction.capture_env(bad)


def _screen(seed, red=True):
    """A native screenshot of noise, with a red title bar when it is a menu."""
    import numpy as np

    a = np.random.default_rng(seed).integers(0, 256, (1792, 828, 3), dtype=np.uint8)
    if red:
        a[168:258, 16:340] = (220, 30, 30)
    return a


def _vary(a, y0, y1, x0, x1, seed):
    import numpy as np

    b = a.copy()
    b[y0:y1, x0:x1] = np.random.default_rng(seed).integers(0, 256, b[y0:y1, x0:x1].shape, dtype=np.uint8)
    return b


@pytest.fixture
def park_list(tmp_path, monkeypatch):
    from PIL import Image

    from collect_timed_pico_capture import file_hash

    base = _screen(1)
    prior = tmp_path / navigation.PARK_LIST_RUN
    ref = prior / navigation.PARK_LIST_SHOT
    ref.parent.mkdir(parents=True)
    Image.fromarray(base).save(ref)
    put(prior / "failed.json", {})
    monkeypatch.setattr(navigation, "REVIEWED_PARK_LIST", file_hash(ref))
    root = tmp_path / "M1-RECURSIVE-X"
    out = root / "heals/before-batch"
    (out / "selector").mkdir(parents=True)
    screens = {
        # The same list with other park cards and another coin count.
        "list": _vary(_vary(base, 400, 1600, 0, 828, 2), 90, 140, 600, 800, 3),
        "other_tab": _vary(base, 266, 360, 420, 620, 4),
        # Another full-screen menu: a red title bar with its own title text.
        "other_menu": _vary(_screen(5), 190, 230, 30, 200, 7),
        "gameplay": _screen(6, red=False),
    }

    class Phone:
        def __init__(self):
            self.frames, self.taps, self.n = [], [], 0

        def sleep(self, _):
            pass

        def check_idle(self):
            pass

        def execute(self, moves):
            self.taps.append(moves)

        def shot(self, name):
            self.n += 1
            path = out / "selector" / f"{self.n:05d}-{name}.png"
            Image.fromarray(screens[self.frames.pop(0)]).save(path)
            return {"path": f"selector/{path.name}", "sha256": file_hash(path)}

    def run(first, *later):
        phone = Phone()
        phone.frames = [first, *later]
        shot = phone.shot("heal-before")
        record = {"steps": []}
        result = navigation.reviewed_park_list_exit(phone, root, out, record, shot)
        return phone, shot, result, record

    return run, ref, prior


def test_reviewed_park_list_is_closed_once_and_never_chooses_a_park(park_list):
    run, *_ = park_list
    phone, _, after, record = run("list", "list", "gameplay")
    assert phone.taps == [[["tap", 26, 40]]] and not phone.frames
    assert after["path"].endswith("after-reviewed-park-list-close.png")
    assert [max(step["errors"]) < 6 for step in record["steps"][:2]] == [True, True]
    assert record["steps"][2]["closed"] == [26, 40]


@pytest.mark.parametrize("screen", ["gameplay", "other_menu"])
def test_other_screens_pass_through_untouched(park_list, screen):
    run, ref, _ = park_list
    if screen == "gameplay":
        ref.unlink()  # gameplay never needs the reference
    phone, shot, result, record = run(screen)
    assert result == shot and not phone.taps and not record["steps"]


@pytest.mark.parametrize(
    "frames",
    [("other_tab",), ("list", "other_tab"), ("list", "gameplay"), ("list", "list", "list")],
)
def test_park_list_exit_refuses_anything_unreviewed(park_list, frames):
    run, *_ = park_list
    with pytest.raises(ValueError) as err:
        run(*frames)
    closed = frames == ("list", "list", "list")
    assert ("did not close" if closed else "differs") in str(err.value)


@pytest.mark.parametrize("change", ["hash", "open", "missing"])
def test_park_list_exit_needs_the_closed_reviewed_reference(park_list, change):
    run, ref, prior = park_list
    if change == "hash":
        ref.write_bytes(ref.read_bytes() + b"x")
    elif change == "open":
        (prior / "failed.json").unlink()
    else:
        ref.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        run("list", "list", "gameplay")


@pytest.fixture
def hidden_bar(tmp_path):
    """Idle navigation matches a black reference; ME navigation is white."""
    import numpy as np
    from PIL import Image

    from collect_timed_pico_capture import file_hash

    black = np.zeros((1792, 828, 3), dtype=np.uint8)
    refs = [navigation.regions(black.astype(np.float32)[::2, ::2]),
            navigation.regions(np.full((896, 414, 3), 255, dtype=np.float32))]
    root = tmp_path / "M1-RECURSIVE-X"
    out = root / "heals/before-batch"
    (out / "selector").mkdir(parents=True)
    screens = {"bar": black, "hidden": _screen(8, red=False), "menu": _screen(9)}

    class Phone:
        def __init__(self, frames):
            self.frames, self.taps, self.n = list(frames), [], 0

        def sleep(self, _):
            pass

        def check_idle(self):
            pass

        def execute(self, moves):
            self.taps.append(moves)

        def shot(self, name):
            self.n += 1
            path = out / "selector" / f"{self.n:05d}-{name}.png"
            Image.fromarray(screens[self.frames.pop(0)]).save(path)
            return {"path": f"selector/{path.name}", "sha256": file_hash(path)}

    def run(*frames, where=out):
        phone = Phone(frames)
        shot = phone.shot("heal-before")
        record = {"steps": []}
        return phone, shot, navigation.hidden_navigation_exit(phone, root, where, record, shot, refs), record

    return run


def test_hidden_bar_gets_one_reset_tap(hidden_bar):
    phone, shot, after, record = hidden_bar("hidden", "hidden", "bar")
    assert phone.taps == [[["tap", 207, 50]]] and not phone.frames
    assert after["path"].endswith("after-hidden-navigation-reset.png") and after != shot
    assert record["steps"] == [{"hidden_navigation": shot, "reset": [207, 50]}, {"after": after}]


@pytest.mark.parametrize("screen", ["bar", "menu"])
def test_visible_bar_or_menu_passes_untouched(hidden_bar, screen):
    phone, shot, after, record = hidden_bar(screen)
    assert after == shot and not phone.taps and not record["steps"]


def test_still_hidden_after_reset_is_left_to_the_tab_check(hidden_bar):
    # Four looks, one tap, never a second reset; require_tabs then refuses it.
    phone, shot, after, record = hidden_bar(*["hidden"] * 5)
    assert phone.taps == [[["tap", 207, 50]]] and phone.n == 5 and not phone.frames
    assert record["steps"][-1] == {"after": after}


def test_hidden_bar_exit_only_runs_in_the_heal(hidden_bar, tmp_path):
    with pytest.raises(ValueError, match="wrong entry"):
        hidden_bar("hidden", where=tmp_path / "elsewhere")
