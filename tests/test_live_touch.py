import socket

import pytest

from trueskate_ai.control.live_touch import LiveTouch, SPIN_POINT, frame_line


class FakeSocket:
    """Replies OK (or a scripted reply) to each command line."""
    def __init__(self, replies=None):
        self.lines, self.replies, self.buffer, self.closed = [], dict(replies or {}), b'', False

    def setsockopt(self, *a): pass
    def settimeout(self, t): pass
    def close(self): self.closed = True

    def sendall(self, data):
        line = data.decode().strip(); self.lines.append(line)
        reply = self.replies.get(line, 'HELLO T1' if line == 'HELLO T1' else 'OK')
        self.buffer += (reply+'\n').encode()

    def recv(self, n):
        out, self.buffer = self.buffer, b''
        if not out: raise socket.timeout()
        return out


def driver(sock):
    return LiveTouch(connect=lambda *a, **k: sock)


def test_frame_line_scales_and_places_spin_at_the_button():
    line = frame_line([(1, .5, .25), (0, .9, .9)], spin=True)
    d = line.split()[1:]
    assert d[:6] == ['1', '5000', '2500', '0', '0', '0']
    assert d[6:] == ['1', str(round(SPIN_POINT[0]*10000)), str(round(SPIN_POINT[1]*10000))]
    assert frame_line([(0, 0, 0), (0, 0, 0)], False) == 'F '+' '.join(['0']*9)
    for bad in ([(1, .5, .5)], [(1, 1.2, .5), (0, 0, 0)], [(2, .5, .5), (0, 0, 0)]):
        with pytest.raises(ValueError): frame_line(bad, False)


def test_handshake_frames_and_lift_on_exit():
    sock = FakeSocket()
    with driver(sock) as touch:
        touch.frame([(1, .5, .6), (1, .7, .6)], spin=True)
        touch.frame([(1, .5, .62), (0, 0, 0)])
    assert sock.lines[:2] == ['HELLO T1', 'UPALL'] and sock.lines[-1] == 'UPALL' and sock.closed
    assert sock.lines[2].startswith('F 1 5000 6000 1 7000 6000 1 ') and len(touch.sent) == 2


def test_fingers_must_stay_in_the_usable_region_including_the_segment():
    sock = FakeSocket()
    with driver(sock) as touch:
        with pytest.raises(ValueError, match='usable'):
            touch.frame([(1, .05, .40), (0, 0, 0)])      # on the spin button
        touch.frame([(1, .05, .50), (0, 0, 0)])           # left edge below spin: usable
        with pytest.raises(ValueError, match='usable'):
            touch.frame([(1, .50, .13), (0, 0, 0)])       # endpoints usable, segment crosses spin
    assert sum(l.startswith('F') for l in sock.lines) == 1


def test_board_abort_breaks_the_driver_and_skips_further_commands():
    line = frame_line([(1, .5, .6), (0, 0, 0)], False)
    sock = FakeSocket({line: 'ABORT live-timeout'})
    with pytest.raises(RuntimeError, match='ABORT'):
        with driver(sock) as touch:
            touch.frame([(1, .5, .6), (0, 0, 0)])
    assert touch.broken and sock.lines[-1] == line and sock.closed


def test_reset_tap_presses_only_the_reset_button_then_lifts():
    sock = FakeSocket()
    with driver(sock) as touch:
        touch.frame([(1, .5, .6), (0, 0, 0)])
        touch.reset_tap(sleep=lambda s: None)
        touch.frame([(1, .3, .7), (0, 0, 0)])      # no segment from before the reset
    presses = [l for l in sock.lines if l.startswith('F 1 5000 547 ')]
    last = max(i for i, l in enumerate(sock.lines) if l in presses)
    assert len(presses) == 2 and sock.lines[last+1] == 'F '+' '.join(['0']*9)


def test_reset_tap_can_press_with_the_other_slot():
    sock = FakeSocket()
    with driver(sock) as touch:
        touch.reset_tap(sleep=lambda s: None, slot=1)
    assert sock.lines.count('F 0 0 0 1 5000 547 0 0 0') == 2
