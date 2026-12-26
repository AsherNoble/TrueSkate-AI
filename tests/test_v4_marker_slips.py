"""One-refresh native PTS slips against the real helper marker gate.

Every number is synthetic. Marker codes are supplied as already decoded, so the
production log, grouping, withholding and fit code runs without a movie.
"""

import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from xr2_timed_paths import game_witness as gw
from xr2_timed_paths.workshop_bookends import lifecycle_windows

REFRESH = 1 / 60
REFRESH_MS = 1000 * REFRESH
BUDGET_US = 5000
OPENING, CLOSING = 129, 71
OPENING_CODE, CLOSING_CODE = 40, 400
OPENING_S, CLOSING_S = 1.0, 161.0
PHONE_S = 5000.0


def middle(first, count):
    return set(range(first + count // 3, first + 2 * count // 3))


WITHHELD = middle(OPENING_CODE, OPENING) | middle(CLOSING_CODE, CLOSING)


def recording(folder, opening_early=0, closing_early=0, jitter_ms=0.0):
    """Write one take. The first N codes of a bookend get PTS one refresh early."""
    rng = np.random.default_rng(129071)
    movie = [(t, None) for t in np.arange(10.0, 150.0, 10.0)]
    rows = [{"kind": "started", "uptime_s": PHONE_S}]
    for first, count, start, early in (
        (OPENING_CODE, OPENING, OPENING_S, opening_early),
        (CLOSING_CODE, CLOSING, CLOSING_S, closing_early),
    ):
        shown = start + np.arange(count + 1) * REFRESH
        rows.append({"kind": "active", "uptime_s": PHONE_S + start - 0.1})
        # The extra presentation ends the last code's span. It is not in the movie.
        rows += [
            {
                "kind": "presented",
                "frame_id": first + i,
                "presented_uptime_s": PHONE_S + t,
            }
            for i, t in enumerate(shown)
        ]
        rows.append({"kind": "inactive", "uptime_s": PHONE_S + shown[-1] + 0.1})
        pts = shown[:count] + rng.uniform(-jitter_ms, jitter_ms, count) / 1000
        pts[:early] -= REFRESH
        movie += [(t, first + i) for i, t in enumerate(pts)]
    movie.sort(key=lambda frame: frame[0])
    times, codes = [float(t) for t, _ in movie], [c for _, c in movie]

    log = folder / "phone.jsonl"
    log.write_text("".join(json.dumps(dict(r, run="r")) + "\n" for r in rows))
    for name, data in {
        "native_pts.json": times,
        "recording.json": {"uuid": "synthetic"},
        "marker-bookends.json": {
            "schema": "timed-helper-marker-bookends-v1",
            "run": "r",
            "recording_uuid": "synthetic",
            "windows": lifecycle_windows(log, "r"),
        },
    }.items():
        (folder / name).write_text(json.dumps(data))
    return times, codes


@pytest.fixture
def fits(monkeypatch):
    """Keep each production fit, including one the gate goes on to reject."""
    seen, real = [], gw.marker_fit

    def spy(frames, withheld):
        seen.append((frames, withheld, real(frames, withheld)))
        return seen[-1][-1]

    monkeypatch.setattr(gw, "marker_fit", spy)
    return seen


@pytest.mark.parametrize("jitter_ms", [0.0, 0.5])
def test_clean_clock_is_accepted(tmp_path, jitter_ms):
    decoded = recording(tmp_path, jitter_ms=jitter_ms)
    report, _ = gw.fit_bookends(tmp_path, BUDGET_US, decoded=decoded)
    assert (report["opening_matches"], report["closing_matches"]) == (OPENING, CLOSING)
    model = report["marker_fit"]
    assert model["heldout_codes"] == len(WITHHELD) == 67
    assert model["fit_codes"] == 133
    assert model["all_unique_max_absolute_ms"] < 2 * jitter_ms + 1e-3


def test_slipped_fitting_codes_fail_the_untouched_withheld_codes(tmp_path, fits):
    decoded = recording(tmp_path, opening_early=28, closing_early=22)
    with pytest.raises(
        ValueError, match="marker presentation fit exceeds clock budget"
    ):
        gw.fit_bookends(tmp_path, BUDGET_US, decoded=decoded)
    ((frames, withheld, model),) = fits
    slipped = {f[2] for f in frames if f[3] - PHONE_S - f[1] > REFRESH / 2}
    assert len(slipped) == 50
    assert withheld == WITHHELD and not slipped & withheld
    # The line absorbs the slipped share of each bookend's fitting codes, so the
    # error appears on clean withheld codes and is smaller than one refresh.
    assert model["heldout_median_signed_ms"] == pytest.approx(
        28 / 86 * REFRESH_MS, abs=0.1
    )
    assert model["heldout_max_absolute_ms"] == pytest.approx(
        22 / 47 * REFRESH_MS, abs=0.1
    )


@pytest.mark.parametrize(
    "opening_early,closing_early",
    [(28, 0), (43, 0), (64, 0), (86, 0), (0, 22), (0, 35), (0, 47), (64, 35)],
)
def test_phase_step_inside_a_bookend_is_rejected(
    tmp_path, opening_early, closing_early
):
    decoded = recording(tmp_path, opening_early, closing_early)
    with pytest.raises(
        ValueError, match="marker presentation fit exceeds clock budget"
    ):
        gw.fit_bookends(tmp_path, BUDGET_US, decoded=decoded)


@pytest.mark.parametrize("early", [(10, 0), (0, 10), (0, CLOSING)])
def test_slips_small_in_withheld_error_stay_visible_in_the_fit(tmp_path, fits, early):
    """Withheld error alone misses a short edge slip or a whole shifted bookend.

    This checks the fit's evidence only. It does not require the gate to accept
    these takes, so a stricter gate can reject them without changing this test.
    """
    decoded = recording(tmp_path, *early)
    with contextlib.suppress(ValueError):
        gw.fit_bookends(tmp_path, BUDGET_US, decoded=decoded)
    ((_, _, model),) = fits
    assert model["heldout_max_absolute_ms"] * 1000 < BUDGET_US
    if early == (0, CLOSING):
        # One refresh over the 160 s between bookends becomes a false clock rate.
        drift_ms = (model["phone_seconds_per_video_second"] - 1) * 160_000
        assert drift_ms == pytest.approx(REFRESH_MS, abs=0.2)
    else:
        assert model["all_unique_max_absolute_ms"] * 1000 > BUDGET_US


def rejected_with_targets(folder, *, duplicate=False):
    decoded = recording(folder, 28, 22)
    log = folder / "phone.jsonl"
    events = [json.loads(row) for row in log.read_text().splitlines()]
    slow = set(range(OPENING_CODE, OPENING_CODE + 28)) | set(range(CLOSING_CODE, CLOSING_CODE + 22))
    # The last closing presentation is real but outside the matched movie.
    slow.add(CLOSING_CODE + CLOSING)
    requests = [
        dict(kind="display_request", run="r", frame_id=r["frame_id"],
             link_target_s=r["presented_uptime_s"] - REFRESH * (1 + (r["frame_id"] in slow)))
        for r in events if r["kind"] == "presented"
    ]
    if duplicate:
        requests.append(requests[-1])
    with log.open("a") as f:
        for r in requests:
            f.write(json.dumps(r) + "\n")
    with pytest.raises(gw.MarkerFitError, match="marker presentation fit exceeds clock budget") as err:
        gw.fit_bookends(folder, BUDGET_US, decoded=decoded)
    return err.value


def test_failed_fit_keeps_distinct_logged_and_matched_counts(tmp_path):
    detail = rejected_with_targets(tmp_path).diagnostic()
    assert detail["heldout_codes"] == 67 and detail["fit_codes"] == 133
    assert detail["all_unique_max_absolute_ms"] >= detail["heldout_max_absolute_ms"] > 5
    for name, count, lost in (("opening", OPENING, 28), ("closing", CLOSING, 22)):
        window = detail[name]
        assert window["presented"] == count + 1 and window["matched"] == count
        assert window["two_refresh_presentations"] == lost + int(name == "closing")
        assert window["two_refresh_matches"] == lost and window["jumps"] == 1
        jump, = window["first_jumps"]
        assert jump["target_to_display_ms"] == pytest.approx([REFRESH_MS*2, REFRESH_MS], abs=.001)
        assert jump["pts_minus_display_interval_ms"] == pytest.approx(REFRESH_MS, abs=.001)
        assert jump["pts_minus_target_interval_ms"] == pytest.approx(0, abs=.001)
    json.dumps(detail, allow_nan=False)


def test_ambiguous_targets_never_change_the_refusal(tmp_path):
    assert rejected_with_targets(tmp_path, duplicate=True).diagnostic() is None


@pytest.mark.parametrize("fresh", [True, False])
def test_marker_detail_only_attached_to_a_new_refusal(tmp_path, monkeypatch, fresh):
    import collect_timed_pico_capture as acquisition
    from xr2_timed_paths import export_game_labels as export
    from xr2_timed_paths.frame_witness import cadence

    failure = rejected_with_targets(tmp_path)
    def reject(*_args, **_kwargs):
        raise failure
    monkeypatch.setattr(cadence, "verify_stock", reject)
    monkeypatch.setattr(acquisition, "verify_plan", lambda p: None)
    (tmp_path / "native.mp4").write_bytes(b"fixture")
    fixtures = {
        "scene.json": {}, "receipts.json": {},
        "capture.json": dict(status="captured", touch_anchors=True, frame_witness_source=cadence.SOURCE),
        "plan.json": dict(schema=export.SCHEDULE, timing_profile="continuous-155s-stock-v1"),
    }
    for name, data in fixtures.items():
        (tmp_path / name).write_text(json.dumps(data))
    proof, labels = export.compute(tmp_path, tmp_path, fresh_transfer={"verified": True} if fresh else None)
    assert proof["status"] == "withheld" and proof["reason"] == str(failure) and labels is None
    assert proof.get("marker_diagnostic") == (failure.diagnostic() if fresh else None)
