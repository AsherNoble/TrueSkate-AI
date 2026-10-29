import numpy as np
import torch

from trueskate_ai.model2.chunk_player import FRAME_S, UP, Player, Timeline, to_fingers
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
    assert len(p.frames) == 2 and p.states[1].shape == (CHUNK, 7)
