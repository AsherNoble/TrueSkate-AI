import numpy as np
import torch

import pytest

from trueskate_ai.model2.chunk_player import FRAME_S, UP, Player, Timeline, binarize, to_fingers
from trueskate_ai.model2.chunk_policy import ChunkPolicy, Config
from trueskate_ai.model2.touch_dataset import CHUNK


def test_timeline_replaces_from_the_new_plan_and_lifts_after_it_ends():
    t = Timeline()
    a = np.zeros(7, np.float32); a[0] = 1
    b = np.zeros(7, np.float32); b[3] = 1
    t.plan(1.0, [a]*6)
    t.plan(1.0+3*FRAME_S, [b]*6)
    assert t.at(1.0)[0] == 1 and t.at(1.0+3*FRAME_S)[3] == 1 and t.at(1.0+3*FRAME_S)[0] == 0
    assert t.at(.5) is UP and t.at(1.0+20*FRAME_S) is UP


def test_to_fingers_thresholds_and_clips():
    fingers, spin = to_fingers(np.array([.9, 1.2, -.1, .2, .5, .5, .7]))
    assert fingers == [(1, 1.0, 0.0), (0, .5, .5)] and spin


def test_player_feeds_back_what_took_effect_and_plans_lag_frames_ahead():
    torch.manual_seed(0)
    model = ChunkPolicy(Config(width=32, layers=1, heads=2, dropout=0.))
    p = Player(model, lag=10)
    chunk = [(2.0+i*FRAME_S, i, np.zeros((448, 207, 3), np.uint8)) for i in range(CHUNK)]
    row = p.decide(chunk)
    assert abs(row['effect_start_s']-(chunk[-1][0]+11*FRAME_S)) < 1e-9
    assert len(p.states) == 1 and float(p.states[0].abs().sum()) == 0     # nothing was planned before
    nxt = [(chunk[-1][0]+(i+1)*FRAME_S, CHUNK+i, chunk[0][2]) for i in range(CHUNK)]
    p.decide(nxt)
    assert len(p.tokens) == 2 and p.states[1].shape == (CHUNK, 7)
    # Cached incremental decisions equal a full forward over the same inputs.
    frames = torch.stack([torch.from_numpy(np.stack([np.zeros((224, 104, 3), np.uint8)]*CHUNK)).permute(0, 3, 1, 2).float()/255]*2)[None]
    full = torch.sigmoid(model(frames, torch.stack(p.states)[None]))[0, -1].detach().numpy()
    assert np.allclose(full, np.array(p.decisions[-1]['states']), atol=2e-3)
    p.reset(); assert p.decisions == [] and p.tokens == []


def test_fed_back_states_match_the_training_layout():
    # A lifted finger's position is 0, 0 in touch_states; live feedback must say the same.
    assert binarize(np.array([.3, .6, .7, .8, .2, .4, .1])).tolist() == pytest.approx([0, 0, 0, 1, .2, .4, 0])


def test_refused_frames_are_fed_back_as_lifted():
    t = Timeline(); s = np.zeros(7, np.float32); s[:3] = 1, .5, .5; s[6] = 1
    t.plan(1.0, [s]*6)
    t.lift_fingers(1.0+2*FRAME_S)
    assert t.at(1.0+2*FRAME_S)[:6].sum() == 0 and t.at(1.0+2*FRAME_S)[6] == 1 and t.at(1.0+3*FRAME_S)[0] == 1


def test_player_refuses_context_beyond_training():
    model = ChunkPolicy(Config(width=32, layers=1, heads=2, dropout=0.))
    p = Player(model, lag=10, max_chunks=1)
    chunk = [(i*FRAME_S, i, np.zeros((448, 207, 3), np.uint8)) for i in range(CHUNK)]
    p.decide(chunk)
    with pytest.raises(RuntimeError):
        p.decide(chunk)


def test_three_frame_binned_player_plans_its_chunk():
    torch.manual_seed(0)
    model = ChunkPolicy(Config(width=32, layers=1, heads=2, dropout=0., chunk=3, bins=32))
    p = Player(model, lag=10)
    chunk = [(i*FRAME_S, i, np.zeros((448, 207, 3), np.uint8)) for i in range(3)]
    row = p.decide(chunk)
    assert len(row['states']) == 3 and len(row['states'][0]) == 7
    assert all(0 <= v <= 1 for s in row['states'] for v in s)


def test_release_keeps_a_hesitant_finger_down():
    player = Player.__new__(Player); player.threshold, player.release = .5, .3
    planned = np.zeros((4, 7), np.float32); planned[:, 0] = [.6, .45, .35, .2]
    held = player.hold(planned, np.zeros(7, np.float32))
    assert held[:, 0].tolist() == [1, 1, 1, 0]
    player.release = .5
    assert player.hold(planned, np.zeros(7, np.float32))[:, 0].tolist() == [1, 0, 0, 0]
    player.release = .3; planned[:, 0] = .4  # already down before this plan: stays down
    assert player.hold(planned, np.ones(7, np.float32))[:, 0].tolist() == [1, 1, 1, 1]


def test_timeline_lookups_at_summed_frame_times_get_that_frame():
    tl, t0 = Timeline(), 12345.678
    tl.plan(t0+11*FRAME_S, [np.full(7, j, np.float32) for j in range(20)])
    t = t0
    for _ in range(11):
        t += FRAME_S                       # live ticks are sums, not products
    for j in range(20):
        assert tl.at(t)[0] == j, j
        t += FRAME_S


def test_reset_check_looks_again_before_stopping(monkeypatch):
    import importlib.util
    from pathlib import Path
    from trueskate_ai.model2 import live_guard
    path = Path(__file__).parents[2]/'scripts/model2/play_chunk_live.py'
    spec = importlib.util.spec_from_file_location('play_chunk_live', path); live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    seen = iter([False, False, True])
    monkeypatch.setattr(live_guard, 'gameplay_visible', lambda rgb: next(seen))
    reader = type('R', (), {'latest': lambda self: (0, 0, None)})()
    assert live.visible_within(reader, 2., sleep=lambda s: None)      # one bad frame no longer stops the run
    monkeypatch.setattr(live_guard, 'gameplay_visible', lambda rgb: False)
    assert not live.visible_within(reader, 0., sleep=lambda s: None)  # a screen that stays wrong still stops it


def test_unconfirmed_reset_climbs_the_recovery_ladder(monkeypatch):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).parents[2]/'scripts/model2/play_chunk_live.py'
    spec = importlib.util.spec_from_file_location('play_chunk_live', path); live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)

    class Touch:
        def __init__(self, log): self.log = log
        def frame(self, f): self.log.append('lift')
        def _ask(self, line): self.log.append(line)
        def reset_tap(self, slot=0): self.log.append(f'reset{slot}'); screen['moved'] = screen['works']
        def __exit__(self, *a): self.log.append('close')

    still, moved = np.zeros((4, 4, 3), np.uint8), np.full((4, 4, 3), 50, np.uint8)
    screen = dict(moved=False, works=False)
    reader = type('R', (), {'latest': lambda self: (0, 0, still),
                            'since': lambda self, t: [(t+1, 0, moved if screen['moved'] else still)]})()
    log = []
    touch, rows = live.reset_board(Touch(log), reader, lambda: Touch(log), sleep=lambda s: None)
    assert [r['step'] for r in rows] == ['reset', 'lifts+upall', 'new session', 'slot 1'] and 'UPALL' in log and 'close' in log
    assert log[-1] == 'reset1'                                  # last try uses the other contact slot
    screen['works'] = True; log.clear()
    _, rows = live.reset_board(Touch(log), reader, lambda: Touch(log), sleep=lambda s: None)
    assert [r['step'] for r in rows] == ['reset'] and rows[0]['change'] >= live.RESET_CHANGE


def test_dead_input_recovery_tries_each_step_until_a_test_tap_glows():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).parents[2]/'scripts/model2/play_chunk_live.py'
    spec = importlib.util.spec_from_file_location('play_chunk_live', path); live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    glowing = np.zeros((40, 40, 3), np.uint8); glowing[:10, :10] = (255, 120, 0)   # True Skate's orange touch glow
    dark = np.zeros((40, 40, 3), np.uint8)
    state = dict(sessions=0, works_from=2)

    class Touch:
        def frame(self, f): pass
        def _ask(self, line): pass
        def __exit__(self, *a): pass

    def open_touch():
        state['sessions'] += 1; return Touch()
    reader = type('R', (), {'since': lambda self, t: [(t, 0, glowing if state['sessions'] >= 1 and state['works_from'] <= 2 else dark)]})()
    _, rows, alive = live.revive(Touch(), reader, open_touch, sleep=lambda s: None)
    assert alive and [r['step'] for r in rows] == ['lifts+upall', 'new session']
    state.update(sessions=0, works_from=9)
    _, rows, alive = live.revive(Touch(), reader, open_touch, sleep=lambda s: None)
    assert not alive and [r['step'] for r in rows] == ['lifts+upall', 'new session', 'slot 1', 'slot 0 after slot 1']


def test_play_waits_for_the_view_to_settle_after_a_reset():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).parents[2]/'scripts/model2/play_chunk_live.py'
    spec = importlib.util.spec_from_file_location('play_chunk_live', path); live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    clock = dict(t=0.)
    def frame(t):                                  # camera swings for 1 s, then still; reset trail until 1.5 s
        f = np.full((40, 40, 3), 0 if t >= 1 else int(t*200) % 255, np.uint8)
        if t < 1.5: f[:10, :10] = (255, 120, 0)
        return f
    reader = type('R', (), {'latest': lambda self: (clock['t'], 0, frame(clock['t'])),
                            'since': lambda self, t: [(t, 0, frame(max(t, 0)))]})()
    def sleep(s): clock['t'] += s
    waited = live.wait_settled(reader, sleep=sleep, clock=lambda: clock['t'])
    assert 1.5+live.SETTLE["still_s"] <= waited < 2.2      # the fading trail is change too: still from about 1.75 s
    clock['t'] = 0.
    reader.latest = lambda: (clock['t'], 0, frame(.5))  # never settles: give up after max_s, play anyway
    assert live.wait_settled(reader, sleep=sleep, clock=lambda: clock['t']) is None
