import torch

from trueskate_ai.policy.chunk_policy import ChunkPolicy, Config, decode, load, loss, save
from trueskate_ai.policy.touch_dataset import CHUNK, STATE_DIM


def small():
    torch.manual_seed(0)
    return ChunkPolicy(Config(width=32, layers=2, heads=2, dropout=0., image_hw=(64, 32))).eval()


def inputs(b=2, k=5):
    return torch.rand(b, k, CHUNK, 3, 64, 32), torch.rand(b, k, CHUNK, STATE_DIM)


def test_shapes_and_decoded_range():
    m = small(); f, s = inputs()
    raw = m(f, s)
    assert raw.shape == (2, 5, CHUNK, STATE_DIM)
    out = decode(raw)
    assert ((out >= 0) & (out <= 1)).all()


def test_outputs_never_see_later_chunks():
    m = small(); f, s = inputs(1, 6)
    a = m(f, s)
    f2, s2 = f.clone(), s.clone(); f2[:, 4:] = torch.rand_like(f2[:, 4:]); s2[:, 4:] = 0
    b = m(f2, s2)
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-5) and not torch.allclose(a[:, 4:], b[:, 4:])


def test_loss_ignores_positions_of_lifted_fingers_and_invalid_chunks():
    raw = torch.zeros(1, 2, CHUNK, STATE_DIM)
    target = torch.zeros(1, 2, CHUNK, STATE_DIM)
    target[0, 0, :, 0] = 1; target[0, 0, :, 1:3] = .5          # finger 0 down at the centre: sigmoid(0)=.5
    target[0, 0, :, 4:6] = .9                                    # finger 1 up: its position must not count
    valid = torch.tensor([[True, False]])
    total, parts = loss(raw, target, valid)
    assert parts['xy_l1'] == 0
    target[0, 1, :, 0] = 1; target[0, 1, :, 1:3] = 1.            # invalid chunk: ignored too
    assert loss(raw, target, valid)[1]['xy_l1'] == 0


def test_checkpoint_round_trip(tmp_path):
    m = small(); f, s = inputs()
    save(m, tmp_path/'m.pt', lag=10)
    m2, meta = load(tmp_path/'m.pt')
    assert meta == dict(lag=10) and torch.allclose(m(f, s), m2.eval()(f, s))


def test_training_runs_and_selects_on_validation(tmp_path):
    import json
    import numpy as np
    from trueskate_ai.policy.chunk_training import train
    d = tmp_path/'ds'; d.mkdir()
    rows = []
    for i, split in enumerate(['train', 'train', 'validation']):
        states = np.zeros((60, 7), np.float32); states[20:30, 0] = 1; states[20:30, 1:3] = .4
        np.savez(d/f'c{i}.npz', frames=np.random.randint(0, 255, (60, 64, 32, 3), np.uint8), times=np.arange(60)/60, states=states)
        rows.append(dict(id=f'c{i}', split=split))
    (d/'manifest.json').write_text(json.dumps(dict(lag=4, recordings=rows)))
    best, history = train(d, tmp_path/'run', epochs=2, batch_size=2, cfg=Config(width=32, layers=1, heads=2, image_hw=(64, 32)),
                          log=lambda s: None)
    assert len(history) == 2 and (tmp_path/'run'/'best.pt').exists() and 0 <= best['val_down_f1'] <= 1
    assert load(tmp_path/'run'/'best.pt')[1]['max_chunks'] == 10    # 60 frames / CHUNK


def test_still_start_holds_the_board_before_the_first_touch():
    import numpy as np
    from trueskate_ai.policy.chunk_training import STILL_FRAMES, still_start
    frames = np.arange(40, dtype=np.uint8)[:, None, None, None].repeat(2, 1)
    states = np.zeros((40, 7), np.float32); states[20:25, 0] = 1
    for seed in range(8):
        f, s = still_start(frames, states, np.random.default_rng(seed))
        t0 = int(np.argmax(s[:, 0] > 0))
        assert f[0, 0, 0, 0] in (0, 19) and STILL_FRAMES[0] <= (f[:t0, 0, 0, 0] == 19).sum() <= STILL_FRAMES[1]+1
        assert (s[:t0] == 0).all() and (f[t0:, 0, 0, 0] == frames[20:, 0, 0, 0]).all() and (s[t0:] == states[20:]).all()


def test_lr_ends_at_zero_and_time_cap_counts_as_progress():
    from trueskate_ai.policy.chunk_training import lr_factor
    assert lr_factor(0) < .1 and lr_factor(.1) == 1 and lr_factor(1.) == 0 and lr_factor(1.5) == 0


def test_training_with_augmentations_runs(tmp_path):
    import json
    import numpy as np
    from trueskate_ai.policy.chunk_training import train
    d = tmp_path/'ds'; d.mkdir()
    rows = []
    for i, split in enumerate(['train', 'train', 'validation']):
        states = np.zeros((60, 7), np.float32); states[20:30, 0] = 1; states[20:30, 1:3] = .4
        np.savez(d/f'c{i}.npz', frames=np.random.randint(0, 255, (60, 64, 32, 3), np.uint8), times=np.arange(60)/60, states=states)
        rows.append(dict(id=f'c{i}', split=split))
    (d/'manifest.json').write_text(json.dumps(dict(lag=4, recordings=rows)))
    best, _ = train(d, tmp_path/'run', epochs=3, batch_size=2, cfg=Config(width=32, layers=1, heads=2, image_hw=(64, 32)),
                    log=lambda s: None, still=True, strong=True)
    meta = load(tmp_path/'run'/'best.pt')[1]
    assert meta['still'] and meta['strong'] and meta['max_chunks'] == 10+31


def test_binned_positions_commit_to_one_place_instead_of_averaging():
    from trueskate_ai.policy.chunk_policy import decode
    bins = 16
    raw = torch.full((3+4*bins,), -20.)
    raw[3+2] = raw[3+13] = 5.; raw[3+13] += .1        # finger 0 x: two alternatives, cell 13 slightly ahead
    x = float(decode(raw[None], bins)[0, 1])
    assert abs(x-13.5/bins) < .02                       # not the 0.5 an average would give


def test_soft_targets_peak_on_the_true_cell():
    from trueskate_ai.policy.chunk_policy import soft_targets
    t = soft_targets(torch.tensor([.265]), 100)[0]
    assert int(t.argmax()) == 26 and abs(float(t.sum())-1) < 1e-5


def test_three_frame_binned_model_trains_and_loads(tmp_path):
    from trueskate_ai.policy.chunk_policy import ChunkPolicy, Config, load, save
    cfg = Config(width=32, layers=1, heads=2, dropout=0., chunk=3, bins=32)
    model = ChunkPolicy(cfg)
    frames = torch.rand(1, 4, 3, 3, 224, 104); states = torch.zeros(1, 4, 3, 7)
    target = torch.zeros(1, 4, 3, 7); target[..., 0] = 1; target[..., 1] = .3; target[..., 2] = .7
    valid = torch.ones(1, 4, dtype=torch.bool)
    raw = model(frames, states)
    assert raw.shape == (1, 4, 3, 3+4*32)
    value, parts = loss(raw, target, valid, bins=32)
    value.backward()
    assert 'xy_ce' in parts and torch.isfinite(value)
    save(model, tmp_path/'m.pt', lag=10); loaded, _ = load(tmp_path/'m.pt')
    assert loaded.cfg.chunk == 3 and loaded.cfg.bins == 32


def test_checkpoints_from_before_chunk_and_bins_still_load(tmp_path):
    from dataclasses import asdict
    from trueskate_ai.policy.chunk_policy import ChunkPolicy, Config, load
    model = ChunkPolicy(Config(width=32, layers=1, heads=2))
    old = {k: v for k, v in asdict(model.cfg).items() if k not in ('chunk', 'bins')}
    torch.save(dict(config=old, state=model.state_dict(), meta={}), tmp_path/'old.pt')
    loaded, _ = load(tmp_path/'old.pt')
    assert loaded.cfg.chunk == 6 and loaded.cfg.bins == 0


def test_binned_models_are_selected_on_decoded_touches_not_loss():
    from trueskate_ai.policy.chunk_training import selection
    early = dict(loss=3.5, down_f1=.56, xy_error=.106)
    late = dict(loss=4.3, down_f1=.70, xy_error=.096)
    assert selection(late, 128) > selection(early, 128)
    assert selection(early, 0) > selection(late, 0)
