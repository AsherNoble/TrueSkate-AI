import torch

from trueskate_ai.model2.chunk_policy import ChunkPolicy, Config, decode, load, loss, save
from trueskate_ai.model2.touch_dataset import CHUNK, STATE_DIM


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
    from trueskate_ai.model2.chunk_training import train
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
