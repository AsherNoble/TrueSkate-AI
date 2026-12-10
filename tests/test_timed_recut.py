import numpy as np

from trueskate_ai.idm.timed_contacts import SCHEMA
from trueskate_ai.idm.timed_dataset import (OVERLAP_PROFILE, select_episodes, select_overlapping_episodes,
                                            validate_episode_spans)
from trueskate_ai.idm.timed_recut import TRAIL_FADE_US, _quota_options, recut_episodes, trail_clear

FPS = 60


def frames_us(count):
    return np.rint(np.arange(count)/FPS*1e6).astype(np.int64)


def labels(contacts, intervals):
    rows = [dict(track=0, down_us=a, up_us=b, samples=[[a, .3, .4]], lift_xy=[.3, .4]) for a, b in contacts]
    return dict(schema=SCHEMA, timebase="native-video-us",
                source={"kind": "pico-usb-completion", "admission": "passed", "video_sha256": "1"*64,
                        "receipts_sha256": "2"*64, "clock_evidence_sha256": "3"*64},
                tracks_known=[True]*3, roles_known=[True]*2, contacts=rows, valid_intervals_us=intervals)


def frame(i):
    return int(round(i/FPS*1e6))


def test_trail_rule_rejects_recent_lift_and_interval_head():
    t = frames_us(2000)
    lab = labels([(frame(100), frame(110))], [[frame(50), frame(1900)]])
    fade_frames = int(np.ceil(TRAIL_FADE_US/1e6*FPS))
    # inside the fade after a labelled lift
    assert not trail_clear(t, lab, 111)
    assert not trail_clear(t, lab, 110+fade_frames-1)
    assert trail_clear(t, lab, 110+fade_frames+1)
    # a start before the earlier contact touched down is clear of it
    assert trail_clear(t, lab, 50+fade_frames+1)
    # valid interval starting right after an unlabelled contact
    assert not trail_clear(t, lab, 51)
    # outside every valid interval
    assert not trail_clear(t, lab, 1950)


def test_selectors_without_rule_are_unchanged_and_rule_moves_starts():
    t = np.arange(1500)/FPS
    contacts = [(frame(s), frame(s+8)) for s in range(40, 1450, 100)]
    lab = labels(contacts, [[0, frame(1499)]])
    plain = select_episodes(t, lab, {120: 2, 300: 1})
    assert plain == select_episodes(t, lab, {120: 2, 300: 1}, admit=None)
    ruled = select_episodes(t, lab, {120: 2, 300: 1}, admit=lambda tu, lb, a, n: trail_clear(tu, lb, a))
    tu = frames_us(len(t))
    assert any(not trail_clear(tu, lab, a) for a, _ in plain)
    assert all(trail_clear(tu, lab, a) for a, _ in ruled)
    sel = dict(profile=OVERLAP_PROFILE, stride_frames=30)
    over = select_overlapping_episodes(t, lab, sel, 6, admit=lambda tu, lb, a, n: trail_clear(tu, lb, a))
    assert len(over) == 6 and all(trail_clear(tu, lab, a) for a, _ in over)


def test_recut_keeps_count_contract_and_reports_changes():
    t = np.arange(3000)/FPS
    tu = frames_us(len(t))
    contacts = [(frame(s), frame(s+8)) for s in range(60, 2900, 90)]
    lab = labels(contacts, [[frame(20), frame(2999)]])
    # Disjoint admission as the original selector made it (no rule): starts on trails.
    old = select_episodes(t, lab, {600: 1, 300: 1, 120: 2})
    new, selection, summary = recut_episodes(t, lab, old)
    assert selection is None and summary["old"] == 4 and summary["new"] == 4
    assert sorted(n for _, n in new) == sorted(n for _, n in old)
    assert all(trail_clear(tu, lab, a) for a, _ in new)
    validate_episode_spans(dict(episodes=new), len(t))
    # Overlap admission keeps its stride and count.
    sel = dict(profile=OVERLAP_PROFILE, stride_frames=60)
    old = select_overlapping_episodes(t, lab, sel, 10)
    new, selection, summary = recut_episodes(t, lab, old, sel)
    assert selection == sel and summary["new"] == 10
    assert all(trail_clear(tu, lab, a) for a, _ in new)
    validate_episode_spans(dict(episodes=new, episode_selection=selection), len(t))


def test_quota_options_shorten_before_dropping():
    options = _quota_options([600, 300, 120])
    assert options[0] == {600: 1, 300: 1, 120: 1}
    assert all(sum(q.values()) == 3 for q in options[:5])
    assert {120: 3} in options[:5]
    assert all(q.get(600, 0) <= 1 for q in options)


def test_start_rule_rejects_contact_active_at_first_frame():
    t = frames_us(2000)
    lab = labels([(frame(300), frame(500))], [[0, frame(1900)]])
    assert not trail_clear(t, lab, 400)          # down < first < up
    assert trail_clear(t, lab, 300)              # touches down on the first frame: inside the clip


def test_end_rule_rejects_cut_contacts_and_late_starts():
    from trueskate_ai.idm.timed_recut import END_MARGIN_US, clip_clear, end_clear
    t = frames_us(2000)
    m = int(np.ceil(END_MARGIN_US/1e6*FPS))
    lab = labels([(frame(300), frame(400))], [[0, frame(1900)]])
    assert not end_clear(t, lab, 100, 250)       # active at the last frame (last 349)
    assert not end_clear(t, lab, 100, 201)       # touches down on the last frame
    assert not end_clear(t, lab, 100, 300)       # lifts after the last frame
    assert not end_clear(t, lab, 100, 300+m)     # lifts inside the end margin
    assert end_clear(t, lab, 100, 301+m)         # finished and drawn before the end
    assert end_clear(t, lab, 100, 200)           # ends before it touches down
    spin = labels([(frame(300), frame(400))], [[0, frame(1900)]])
    spin["contacts"][0]["track"] = 2             # spin holds are contacts too
    assert not end_clear(t, spin, 100, 250)
    assert clip_clear(t, lab, 30, 120) and not clip_clear(t, lab, 250, 120)


def test_recut_applies_end_rule():
    from trueskate_ai.idm.timed_recut import end_clear
    t = np.arange(3000)/FPS
    tu = frames_us(len(t))
    contacts = [(frame(s), frame(s+20)) for s in range(60, 2900, 90)]
    lab = labels(contacts, [[frame(20), frame(2999)]])
    old = select_episodes(t, lab, {300: 1, 120: 2})
    new, _, _ = recut_episodes(t, lab, old)
    assert new and all(trail_clear(tu, lab, a) and end_clear(tu, lab, a, n) for a, n in new)
    sel = dict(profile=OVERLAP_PROFILE, stride_frames=60)
    old = select_overlapping_episodes(t, lab, sel, 8)
    new, selection, _ = recut_episodes(t, lab, old, sel)
    assert new and all(trail_clear(tu, lab, a) and end_clear(tu, lab, a, n) for a, n in new)
    validate_episode_spans(dict(episodes=new, episode_selection=selection), len(t))


def test_close_gaps_finds_short_same_board_finger_gaps_only():
    from trueskate_ai.idm.timed_recut import close_gaps
    lab = labels([(frame(100), frame(110)), (frame(110)+10_000, frame(130)),   # 10 ms: too short
                  (frame(130)+30_000, frame(150))], [[0, frame(1900)]])        # 30 ms: fine
    assert close_gaps(lab) == [(frame(110), frame(110)+10_000, 0)]
    assert close_gaps(lab, 35_000) == [(frame(110), frame(110)+10_000, 0), (frame(130), frame(130)+30_000, 0)]
    other = labels([(frame(100), frame(110)), (frame(110)+10_000, frame(130))], [[0, frame(1900)]])
    other["contacts"][1]["track"] = 1                                          # different finger
    assert close_gaps(other) == []
    spin = labels([(frame(100), frame(110)), (frame(110)+10_000, frame(130))], [[0, frame(1900)]])
    for c in spin["contacts"]:
        c["track"] = 2                                                         # spin is not a board finger
    assert close_gaps(spin) == []


def test_gap_rule_drops_clips_touching_a_short_gap_without_replacing_them():
    from trueskate_ai.idm.timed_recut import gap_clear
    t = np.arange(3000)/FPS
    tu = frames_us(len(t))
    contacts = [(frame(s), frame(s+8)) for s in range(60, 2900, 90)]
    lift = frame(1508)
    contacts = [c for c in contacts if c[0] != frame(1500)] + [(frame(1500), lift), (lift+10_000, frame(1530))]
    lab = labels(sorted(contacts), [[frame(20), frame(2999)]])
    assert not gap_clear(tu, lab, 1400, 120) and gap_clear(tu, lab, 1200, 120) and gap_clear(tu, lab, 1520, 120)
    sel = dict(profile=OVERLAP_PROFILE, stride_frames=60)
    old = select_overlapping_episodes(t, lab, sel, 30)
    ruled, _, summary = recut_episodes(t, lab, old, sel)
    plain, _, _ = recut_episodes(t, lab, old, sel, min_gap_us=0)
    assert summary["close_gaps"] == 1 and summary["gap_dropped"]
    assert ruled == [e for e in plain if e not in summary["gap_dropped"]]
    assert all(gap_clear(tu, lab, a, n) for a, n in ruled)
    assert not any(gap_clear(tu, lab, a, n) for a, n in summary["gap_dropped"])
