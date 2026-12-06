import json

import numpy as np
import torch

from trueskate_ai.policy.plan_policy import PlanConfig, PlanPolicy, load, load_any, plan_loss, plan_targets, save


def small(**kw):
    torch.manual_seed(0)
    return PlanPolicy(PlanConfig(width=32, layers=1, heads=2, dropout=0., image_hw=(64, 32), chunk=3, bins=16,
                                 horizon=24, **kw)).eval()


def touch(t0, t1, n=60):
    states = np.zeros((n, 7), np.float32)
    states[t0:t1, 0] = 1; states[t0:t1, 1] = .8; states[t0:t1, 2] = np.linspace(.3, .8, t1-t0)
    return states


def test_plan_runs_through_the_end_of_the_next_touch():
    lag, chunk = 4, 3
    given, target, mask, end, valid = plan_targets(touch(20, 28), lag, chunk, horizon=24)
    k = 4                                          # last frame e = 14; the touch (frames 20-27) starts at step 6
    assert valid[k] and end[k].argmax() == 28-14-1 # step j = frame e+j sits at index j-1; frame 28 is lifted
    assert not mask[k, :lag].any() and mask[k, lag:28-14].all() and not mask[k, 28-14:].any()
    assert (given[k, 1:] == target[k, :-1]).all()  # each step is given the previous frame's state
    assert end[2].argmax() == lag+chunk-1          # e = 8: the touch is 12 frames off, so not planned yet


def test_plan_without_a_touch_due_is_short_and_ends_lifted():
    lag, chunk = 4, 3
    _, target, mask, end, valid = plan_targets(np.zeros((60, 7), np.float32), lag, chunk, horizon=24)
    assert valid[0] and mask[0].sum() == chunk and end[0].argmax() == lag+chunk-1 and target[0].sum() == 0


def test_plan_in_a_long_touch_stops_at_the_horizon_and_near_the_clip_end():
    lag, chunk = 4, 3
    _, _, mask, end, valid = plan_targets(touch(5, 60), lag, chunk, horizon=24)
    assert end[0].argmax() == 23 and mask[0, lag:].all()
    assert not valid[-1]                           # no room for lag+chunk frames


def test_planner_never_sees_later_chunks_and_trains():
    m = small(); m.train()
    frames = torch.rand(1, 5, 3, 3, 64, 32); states = torch.zeros(1, 5, 3, 7)
    context = m(frames, states)
    f2 = frames.clone(); f2[:, 3:] = torch.rand_like(f2[:, 3:])
    assert torch.allclose(context[:, :3], m(f2, states)[:, :3], atol=1e-5)
    given, target, mask, end, valid = (torch.from_numpy(x) for x in plan_targets(touch(20, 28)[:15], 4, 3, 24))
    raw = m.plan_raw(context[0, :len(valid)], given)
    value, parts = plan_loss(raw, target, mask, end, 16)
    value.backward()
    assert raw.shape == (5, 24, 3+4*16+1) and torch.isfinite(value) and set(parts) == {'down_bce', 'end_bce', 'xy_ce'}


def test_generate_continues_after_the_committed_prefix():
    m = small()
    plan, probs = m.generate(torch.rand(32), torch.zeros(7), torch.zeros(4, 7))
    assert 1 <= len(plan) <= 24-4 and plan.shape[1] == 7 and probs.shape == (len(plan), 3)
    assert set(plan[:, [0, 3, 6]].flatten().tolist()) <= {0., 1.}
    lifted = plan[:, 0] == 0
    assert (plan[lifted][:, 1:3] == 0).all()       # a lifted finger has no position, as in training


def test_player_plans_after_the_committed_frames(tmp_path):
    from trueskate_ai.policy.chunk_player import FRAME_S, Player
    m = PlanPolicy(PlanConfig(width=32, layers=1, heads=2, dropout=0., chunk=3, bins=16, horizon=24)).eval()
    save(m, tmp_path/'p.pt', lag=4)
    model, meta = load_any(tmp_path/'p.pt')
    p = Player(model, meta['lag'])
    chunk = [(1.+i*FRAME_S, i, np.zeros((448, 207, 3), np.uint8)) for i in range(3)]
    row = p.decide(chunk)
    assert abs(row['effect_start_s']-(chunk[-1][0]+5*FRAME_S)) < 1e-9 and 1 <= len(row['states']) <= 20


def test_training_runs_and_keeps_best_and_last(tmp_path):
    from trueskate_ai.policy.plan_training import train
    d = tmp_path/'ds'; d.mkdir(); rows = []
    for i, split in enumerate(['train', 'train', 'validation']):
        np.savez(d/f'c{i}.npz', frames=np.random.randint(0, 255, (60, 64, 32, 3), np.uint8), times=np.arange(60)/60,
                 states=touch(20, 30))
        rows.append(dict(id=f'c{i}', split=split))
    (d/'manifest.json').write_text(json.dumps(dict(lag=4, recordings=rows)))
    cfg = PlanConfig(width=32, layers=1, heads=2, image_hw=(64, 32), chunk=3, bins=16, horizon=24)
    best, history = train(d, tmp_path/'run', epochs=2, batch_size=2, cfg=cfg, still=True, log=lambda s: None)
    assert len(history) == 2 and 0 <= best['val_down_f1'] <= 1 and 0 <= best['val_end_exact'] <= 1 and 0 <= best['val_change_f1'] <= 1
    model, meta = load(tmp_path/'run'/'best.pt')
    assert (tmp_path/'run'/'last.pt').exists() and meta['lag'] == 4 and model.cfg.horizon == 24


def test_plans_always_cover_the_next_decision():
    _, _, mask, end, valid = plan_targets(touch(20, 21), 4, 3, horizon=24)
    assert ((end.argmax(1)+1)[valid] >= 4+3).all()
    m = small()
    with torch.no_grad():
        m.out.bias[-1] = 50.                         # end logit says "stop" at every step
    plan, _ = m.generate(torch.rand(32), torch.zeros(7), torch.zeros(4, 7))
    assert len(plan) == m.cfg.chunk


def test_outcome_input_changes_the_context_and_live_play_asks_for_landed():
    m = small(outcomes=True)
    frames = torch.rand(1, 3, 3, 3, 64, 32); states = torch.zeros(1, 3, 3, 7)
    landed, failed = m(frames, states, outcome=torch.tensor([1])), m(frames, states, outcome=torch.tensor([0]))
    assert not torch.allclose(landed, failed) and torch.allclose(m(frames, states), landed)
    plain = small()
    assert torch.equal(plain.condition(torch.ones(1, 2, 32)), torch.ones(1, 2, 32))


def test_training_mixes_landed_and_failed_clips(tmp_path):
    from trueskate_ai.policy.plan_training import train
    d = tmp_path/'ds'; d.mkdir(); rows = []
    for i, (split, outcome) in enumerate([('train', 'landed'), ('train', 'failed'), ('validation', 'landed')]):
        np.savez(d/f'c{i}.npz', frames=np.random.randint(0, 255, (60, 64, 32, 3), np.uint8), times=np.arange(60)/60,
                 states=touch(20, 30))
        rows.append(dict(id=f'c{i}', split=split, outcome=outcome))
    (d/'manifest.json').write_text(json.dumps(dict(lag=4, recordings=rows)))
    cfg = PlanConfig(width=32, layers=1, heads=2, image_hw=(64, 32), chunk=3, bins=16, horizon=24, outcomes=True)
    train(d, tmp_path/'run', epochs=1, batch_size=2, cfg=cfg, log=lambda s: None)
    assert load(tmp_path/'run'/'best.pt')[0].cfg.outcomes


def test_blank_hides_whole_chunks_of_frames_but_not_touches(tmp_path):
    from trueskate_ai.policy.chunk_training import load_clips
    from trueskate_ai.policy.plan_training import batch, train
    d = tmp_path/'ds'; d.mkdir(); rows = []
    for i, split in enumerate(['train', 'validation']):
        np.savez(d/f'c{i}.npz', frames=np.full((60, 64, 32, 3), 200, np.uint8), times=np.arange(60)/60, states=touch(20, 30))
        rows.append(dict(id=f'c{i}', split=split))
    (d/'manifest.json').write_text(json.dumps(dict(lag=4, recordings=rows)))
    cfg = PlanConfig(width=32, layers=1, heads=2, image_hw=(64, 32), chunk=3, bins=16, horizon=24)
    _, clips = load_clips(d, 'train', 3)
    frames, states, *_ = batch(clips*8, cfg, 'cpu', augment=True, blank=True, rng=np.random.default_rng(0))
    per_chunk = frames.flatten(2).amax(-1)
    assert (per_chunk == 0).any() and (per_chunk > 0).any()            # whole chunks blanked, others kept
    assert torch.equal(states, batch(clips*8, cfg, 'cpu')[1])           # touch history untouched
    train(d, tmp_path/'run', epochs=1, batch_size=2, cfg=cfg, blank=True, log=lambda s: None)
    assert load(tmp_path/'run'/'best.pt')[1]['blank']


def test_training_resumes_after_an_interruption(tmp_path):
    from trueskate_ai.policy.plan_training import train
    d = tmp_path/'ds'; d.mkdir(); rows = []
    for i, split in enumerate(['train', 'train', 'validation']):
        np.savez(d/f'c{i}.npz', frames=np.random.randint(0, 255, (60, 64, 32, 3), np.uint8), times=np.arange(60)/60,
                 states=touch(20, 30))
        rows.append(dict(id=f'c{i}', split=split))
    (d/'manifest.json').write_text(json.dumps(dict(lag=4, recordings=rows)))
    cfg = PlanConfig(width=32, layers=1, heads=2, image_hw=(64, 32), chunk=3, bins=16, horizon=24)
    whole = train(d, tmp_path/'a', epochs=3, batch_size=2, cfg=cfg, log=lambda s: None)[1]
    done = []
    def preempt():
        done.append(1)
        if len(done) == 2:
            raise KeyboardInterrupt                    # the container dies after epoch 1's files are saved
    try:
        train(d, tmp_path/'b', epochs=3, batch_size=2, cfg=cfg, log=lambda s: None, saved=preempt)
    except KeyboardInterrupt:
        pass
    calls = []
    resumed = train(d, tmp_path/'b', epochs=3, batch_size=2, cfg=cfg, log=calls.append, saved=lambda: calls.append('saved'))[1]
    assert calls[0] == 'resumed after epoch 1' and calls.count('saved') == 1
    assert [r['epoch'] for r in resumed] == [0, 1, 2]
    assert abs(resumed[-1]['train_loss']-whole[-1]['train_loss']) < 1e-4        # same as never stopping


def test_live_readout_step_matches_the_full_readout():
    m = small(outcomes=True)
    frames = torch.rand(1, 6, 3, 3, 64, 32); states = torch.rand(1, 6, 3, 7)
    tokens = m.condition(m.tokens(frames, states))
    with torch.no_grad():
        full = m.readout(tokens)[0]
    cache = []
    steps = torch.stack([m.readout_step(tokens[0, k], cache) for k in range(6)])
    assert torch.allclose(steps, full, atol=1e-5) and len(cache[0]) == 6


def test_live_plans_stop_after_max_steps():
    m = small()
    with torch.no_grad():
        m.out.bias[-1] = -50.                        # end logit never says stop: the plan would run to the horizon
    plan, _ = m.generate(torch.rand(32), torch.zeros(7), torch.zeros(4, 7), max_steps=12)
    assert len(plan) == 12
    assert len(m.generate(torch.rand(32), torch.zeros(7), torch.zeros(4, 7))[0]) == 24-4


def test_motion_moves_a_held_finger_from_its_previous_position():
    from trueskate_ai.policy.plan_policy import MOTION_RANGE, decode_plan
    m = small(motion=True)
    cfg = m.cfg; n = 3+4*cfg.bins
    raw = torch.full((1, n+4*cfg.motion_bins+1), -20.)
    raw[0, 0] = 20.                                       # finger 0 down
    raw[0, 3+2] = raw[0, 3+cfg.bins+12] = 20.             # absolute cells: x ~ 0.16, y ~ 0.78
    move = raw[0, n:-1].view(4, cfg.motion_bins)
    move[0, cfg.motion_bins//2+6] = move[1, cfg.motion_bins//2-6] = 20.   # +x, -y
    held, pressed = torch.zeros(1, 7), torch.zeros(1, 7)
    held[0, :3] = torch.tensor([1., .5, .5])
    a, b = decode_plan(raw, held, cfg)[0], decode_plan(raw, pressed, cfg)[0]
    step = 2*MOTION_RANGE/cfg.motion_bins
    assert abs(a[1]-(.5+6.5*step)) < 1e-4 and abs(a[2]-(.5-5.5*step)) < 1e-4   # moved from the held position
    assert abs(b[1]-2.5/16) < 1e-4 and abs(b[2]-12.5/16) < 1e-4                # a press uses the absolute cells


def test_motion_training_and_generation_run(tmp_path):
    from trueskate_ai.policy.plan_training import train
    d = tmp_path/'ds'; d.mkdir(); rows = []
    for i, split in enumerate(['train', 'train', 'validation']):
        np.savez(d/f'c{i}.npz', frames=np.random.randint(0, 255, (60, 64, 32, 3), np.uint8), times=np.arange(60)/60,
                 states=touch(20, 30))
        rows.append(dict(id=f'c{i}', split=split))
    (d/'manifest.json').write_text(json.dumps(dict(lag=4, recordings=rows)))
    cfg = PlanConfig(width=32, layers=1, heads=2, image_hw=(64, 32), chunk=3, bins=16, horizon=24, motion=True)
    best, _ = train(d, tmp_path/'run', epochs=1, batch_size=2, cfg=cfg, log=lambda s: None)
    model, _ = load(tmp_path/'run'/'best.pt')
    assert model.cfg.motion and np.isfinite(best['val_xy_error'])
    plan, _ = model.eval().generate(torch.rand(32), torch.tensor([1., .5, .5, 0, 0, 0, 0]), torch.tensor([[1., .5, .5, 0, 0, 0, 0]]*4))
    assert plan.shape[1] == 7


def test_flow_targets_follow_the_committed_frames_and_fill_lifted_positions():
    from trueskate_ai.policy.plan_policy import fill_lifted, flow_targets
    s = touch(20, 30)
    s[40:50, :3] = [1., .2, .8]                                   # a second touch elsewhere
    filled = fill_lifted(s)
    assert np.allclose(filled[35, 1:3], s[29, 1:3]+(s[40, 1:3]-s[29, 1:3])*6/11)   # slides between the touches
    assert np.allclose(filled[:20, 1:3], s[20, 1:3]) and np.allclose(filled[:, 4:6], .5)
    given, target, mask, _, valid = flow_targets(s, 4, 3, 8)
    k = 3                                                         # last frame 11: committed 12..15, plan 16..23
    assert np.array_equal(given[k], s[11:16]) and np.array_equal(target[k], filled[16:24])
    assert mask[k].all() and not mask[-1].any() and valid[k] and not valid[-1]
    assert mask[15].sum() == 60-(16*3+4)                          # frames past the clip's end carry no loss


def test_flow_plan_is_written_at_once_without_its_previous_answer():
    m = small(flow=8).eval()
    assert not hasattr(m, 'planner')
    context, prefix = torch.rand(2, 32), torch.rand(2, 5, 7)
    target = torch.zeros(2, 8, 7); target[:, 3:, :3] = torch.tensor([1., .4, .6])
    loss = m.flow.loss(context, prefix, target, torch.ones(2, 8, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(loss) and m.flow.out.weight.grad.abs().sum() > 0
    plan, probs = m.generate(torch.rand(32), torch.tensor([1., .5, .5, 0, 0, 0, 0]),
                             torch.tensor([[1., .5, .5, 0, 0, 0, 0]]*4), sample=torch.Generator().manual_seed(3), max_steps=6)
    assert plan.shape == (6, 7) and probs.shape == (6, 3)
    assert set(plan[:, [0, 3, 6]].unique().tolist()) <= {0., 1.}
    assert (plan[:, 1:3][plan[:, 0] == 0] == 0).all()             # a lifted finger has no position


def test_flow_training_loads_and_plays(tmp_path):
    from trueskate_ai.policy.plan_training import train
    d = tmp_path/'ds'; d.mkdir(); rows = []
    for i, split in enumerate(['train', 'train', 'validation']):
        np.savez(d/f'c{i}.npz', frames=np.random.randint(0, 255, (60, 64, 32, 3), np.uint8), times=np.arange(60)/60,
                 states=touch(20, 30))
        rows.append(dict(id=f'c{i}', split=split))
    (d/'manifest.json').write_text(json.dumps(dict(lag=4, recordings=rows)))
    cfg = PlanConfig(width=32, layers=1, heads=2, image_hw=(64, 32), chunk=3, bins=16, flow=8, flow_layers=1,
                     outcomes=True)
    best, history = train(d, tmp_path/'run', epochs=2, batch_size=2, cfg=cfg, blank=True, log=lambda s: None)
    assert len(history) == 2 and 0 <= best['val_change_f1'] <= 1 and np.isfinite(best['val_loss'])
    model, meta = load(tmp_path/'run'/'best.pt')
    assert model.cfg.flow == 8 and meta['lag'] == 4


def test_player_plays_a_flow_plan():
    from trueskate_ai.policy.chunk_player import FRAME_S, PLAN_AHEAD, Player
    m = PlanPolicy(PlanConfig(width=32, layers=1, heads=2, dropout=0., chunk=3, bins=16, flow=16, flow_layers=1)).eval()
    p = Player(m, 4, seed=1)
    for c in range(3):
        row = p.decide([(1.+(3*c+i)*FRAME_S, 3*c+i, np.zeros((448, 207, 3), np.uint8)) for i in range(3)])
    assert len(row['states']) == PLAN_AHEAD*3 and len(row['states'][0]) == 7


def test_relative_flow_plans_a_held_finger_as_offsets_from_where_it_is():
    from trueskate_ai.policy.plan_policy import from_flow, to_flow
    m = small(flow=8, flow_relative=True)
    prefix = torch.zeros(2, 5, 7); prefix[0, -1, :3] = torch.tensor([1., .7, .2])   # held in clip 0, lifted in 1
    target = torch.rand(2, 8, 7)
    shift = m.flow.shift(prefix)
    x = to_flow(target, shift)
    assert torch.allclose(x[0, :, 1:3], 2*(target[0, :, 1:3]-torch.tensor([.7, .2])))     # offsets
    assert torch.allclose(x[1], 2*target[1]-1) and torch.allclose(x[0, :, 0], 2*target[0, :, 0]-1)
    assert torch.allclose(from_flow(x, shift), target)
    assert torch.isfinite(m.flow.loss(torch.rand(2, 32), prefix, target, torch.ones(2, 8, dtype=torch.bool)))


def test_player_continues_a_flow_plan_from_its_shifted_noise():
    from trueskate_ai.policy.chunk_player import FRAME_S, Player
    m = PlanPolicy(PlanConfig(width=32, layers=1, heads=2, dropout=0., chunk=3, bins=16, flow=16, flow_layers=1)).eval()
    frames = lambda c: [(1.+(3*c+i)*FRAME_S, 3*c+i, np.zeros((448, 207, 3), np.uint8)) for i in range(3)]
    shared, fresh = Player(m, 4, seed=1), Player(m, 4, seed=1, keep_tau=None)
    for p in (shared, fresh):
        p.decide(frames(0)); first = p.previous[2].clone(); p.decide(frames(1))
        assert torch.equal(p.previous[2][:13], first[3:]) == (p is shared)
