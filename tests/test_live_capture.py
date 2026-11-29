import io

import numpy as np

from trueskate_ai.model2.live_capture import HEADER, CaptureReader, StuckMonitor


def packet(t_ns, index, rgb):
    h, w, _ = rgb.shape
    bgra = np.concatenate([rgb[..., ::-1], np.full((h, w, 1), 255, np.uint8)], axis=2)
    return HEADER.pack(t_ns, index, w, h)+bgra.tobytes()


def test_reader_parses_frames_in_order_and_converts_to_rgb():
    a = np.zeros((4, 3, 3), np.uint8); a[..., 0] = 200            # red
    b = np.zeros((4, 3, 3), np.uint8); b[..., 2] = 100            # blue
    data = packet(1_000_000_000, 0, a)+packet(1_500_000_000, 1, b)+b'\x00\x01'  # truncated tail
    reader = CaptureReader('x', opener=lambda *a, **k: io.BytesIO(data)).start()
    reader.thread.join(1)
    assert reader.closed.is_set() and reader.error is None
    (t0, i0, f0), (t1, i1, f1) = reader.frames
    assert (t0, i0, t1, i1) == (1.0, 0, 1.5, 1)
    assert f0[0, 0].tolist() == [200, 0, 0] and f1[0, 0].tolist() == [0, 0, 100]
    assert [f[1] for f in reader.since(1.2)] == [1]


def frame(v):
    return (0., 0, np.full((8, 8, 3), v, np.uint8))


def test_touch_without_visible_change_is_stuck_and_change_clears_it():
    m = StuckMonitor(gameplay_visible=lambda rgb: True, response_s=.5)
    still = frame(50)[2]
    m.touched(10., still)
    assert m.check(10.3, (10.2, 1, still), [(10.2, 1, still)]) is None
    assert 'no visible response' in m.check(10.6, (10.2, 1, still), [(10.2, 1, still)])
    m2 = StuckMonitor(gameplay_visible=lambda rgb: True, response_s=.5)
    m2.touched(10., still)
    moved = (10.1, 2, frame(60)[2])
    assert m2.check(10.6, moved, [moved]) is None and m2.pending is None


def test_game_off_screen_stops_play():
    m = StuckMonitor(gameplay_visible=lambda rgb: False)
    assert m.check(1., frame(0), []) == 'True Skate not on screen'
    assert StuckMonitor(gameplay_visible=lambda rgb: True).check(1., None, []) == 'no frames'
