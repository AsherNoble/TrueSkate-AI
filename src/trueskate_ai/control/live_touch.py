"""Live per-frame touches through the ESP32 BLE digitizer (hardware/hid_digitizer).

Two finger contacts plus the spin button, each sent as one whole-frame `F` line via
hid_bridge.py. Requires XR Accessibility Zoom ON at 1x (iOS ignores the digitizer
otherwise) and AssistiveTouch off. Positions are normalized to the XR 414x896 layout.

Fingers stay inside the operator-approved usable region, including the straight
segment from their previous position; the spin contact only ever holds the spin
button, and reset_tap() only ever presses True Skate's reset button (WDA cannot be
used for resets while the 60 fps capture runs). The board lifts everything after 100 ms without a command, so callers send
a frame every step (send the same state again to hold still). Any ERR/ABORT reply
breaks the driver; leaving the context lifts all contacts.
"""
from __future__ import annotations

import socket
import time

from trueskate_ai.data.control_hitboxes import EFFECTIVE_CONTROL_HITBOXES
from trueskate_ai.data.usable_region import path_is_usable

SCALE = 10000
FINGERS = 2
_SPIN = next(h for h in EFFECTIVE_CONTROL_HITBOXES if h.name == 'spin')
SPIN_POINT = ((_SPIN.rect[0]+_SPIN.rect[2])/2, (_SPIN.rect[1]+_SPIN.rect[3])/2)
RESET_POINT = (207/414, 49/896)    # the reset tap the WDA sessions use


def frame_line(fingers, spin: bool) -> str:
    """`F d0 x0 y0 d1 x1 y1 d2 x2 y2`; fingers is FINGERS (down, x, y) tuples."""
    if len(fingers) != FINGERS:
        raise ValueError(f'{FINGERS} finger states required')
    parts = []
    for down, x, y in list(fingers)+[(spin, *SPIN_POINT)]:
        if down not in (0, 1, True, False) or not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError('finger state must be (down, x, y) with normalized x, y')
        parts += (['1', str(round(x*SCALE)), str(round(y*SCALE))] if down else ['0', '0', '0'])
    return 'F '+' '.join(parts)


class LiveTouch:
    def __init__(self, port=8765, *, connect=socket.create_connection, clock=time.monotonic, reply_timeout_s=.5):
        self.sock = connect(('127.0.0.1', port), timeout=2)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.clock, self.reply_timeout_s = clock, reply_timeout_s
        self.pending, self.broken = b'', False
        self.previous = [None]*FINGERS     # last down position per finger
        self.sent = []                     # (sent_s, ok_s, line) for every frame
        self.run_sent_s = None             # clock time the last play() sent RUN

    def __enter__(self):
        self._ask('HELLO T1', 'HELLO T1')
        self._ask('UPALL')
        return self

    def __exit__(self, *exc):
        try:
            if not self.broken: self._ask('UPALL')
        finally:
            self.sock.close()
        return False

    def _ask(self, line, expect='OK', timeout_s=None, prefix=False):
        """Send a command and wait for the reply `expect` (or one starting with it); returns that reply."""
        if self.broken: raise RuntimeError('live touch driver is broken; contacts were lifted by the board')
        self.sock.sendall((line+'\n').encode('ascii'))
        end = self.clock()+(self.reply_timeout_s if timeout_s is None else timeout_s)
        while self.clock() < end:
            while b'\n' in self.pending:
                raw, self.pending = self.pending.split(b'\n', 1)
                reply = raw.decode('ascii', 'replace').strip()
                if reply == expect or (prefix and reply.startswith(expect)): return reply
                if reply.startswith(('ERR', 'ABORT')):
                    self.broken = True
                    raise RuntimeError(f'digitizer refused {line!r}: {reply}')
            self.sock.settimeout(max(.001, end-self.clock()))
            try:
                chunk = self.sock.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                self.broken = True
                raise ConnectionError('digitizer bridge closed')
            self.pending += chunk
        self.broken = True
        raise TimeoutError(f'no {expect!r} for {line!r}')

    def frame(self, fingers, spin=False):
        """Send one whole frame; refuse anything leaving the usable region."""
        line = frame_line(fingers, spin)
        for i, (down, x, y) in enumerate(fingers):
            if down:
                path = [p for p in (self.previous[i], (x, y)) if p is not None]
                if not path_is_usable(path):
                    raise ValueError(f'finger {i} would leave the usable region')
        sent = self.clock()
        self._ask(line)
        self.sent.append((sent, self.clock(), line))
        self.previous = [(x, y) if down else None for down, x, y in fingers]

    def play(self, frames, step_s, *, lead_frames=0):
        """Play whole frames (each FINGERS (down, x, y) tuples) from the board's own clock, one every step_s, then
        lift: the rig's per-frame sends ran up to ~30 ms late under load, the board's clock doesn't. lead_frames
        no-finger frames go first: a quiet Bluetooth link wakes late (onset sd 25 ms cold vs 11 ms warm, XR1).
        Returns the board's worst lateness in microseconds."""
        up = [(0, 0., 0.)]*FINGERS
        previous, lines = [None]*FINGERS, []
        for fingers in [up]*lead_frames+list(frames):
            for i, (down, x, y) in enumerate(fingers):
                if down and not path_is_usable([p for p in (previous[i], (x, y)) if p is not None]):
                    raise ValueError(f'finger {i} would leave the usable region')
            previous = [(x, y) if down else None for down, x, y in fingers]
            lines.append('Q'+frame_line(fingers, False)[1:])
        if not lines: raise ValueError('nothing to play')
        self._ask('QCLEAR')
        for line in lines:
            self._ask(line)
        self.run_sent_s = self.clock()            # playback starts when the board reads this line
        self.sock.sendall(f'RUN {round(step_s*1e6)}\n'.encode('ascii'))
        reply = self._ask_reply('PLAYED', len(lines)*step_s+1.)
        self.previous = [None]*FINGERS
        return int(reply.split('late_max_us=')[1])

    def _ask_reply(self, expect, timeout_s):
        """Wait for a reply starting with `expect` after a command already sent (RUN answers OK, then PLAYED)."""
        end = self.clock()+timeout_s
        while self.clock() < end:
            while b'\n' in self.pending:
                raw, self.pending = self.pending.split(b'\n', 1)
                reply = raw.decode('ascii', 'replace').strip()
                if reply.startswith(expect): return reply
                if reply.startswith(('ERR', 'ABORT')):
                    self.broken = True
                    raise RuntimeError(f'digitizer refused playback: {reply}')
            self.sock.settimeout(max(.001, end-self.clock()))
            try:
                chunk = self.sock.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                self.broken = True
                raise ConnectionError('digitizer bridge closed')
            self.pending += chunk
        self.broken = True
        raise TimeoutError(f'no {expect!r} after playback')

    def reset_tap(self, hold_s=.05, sleep=time.sleep, slot=0):
        """Tap True Skate's reset button: press, hold ~50 ms (re-sent inside the board's lift window), lift.
        slot: the contact slot to press with (a recovery tries the other one)."""
        x, y = (round(v*SCALE) for v in RESET_POINT)
        contacts = [['0', '0', '0'] for _ in range(3)]; contacts[slot] = ['1', str(x), str(y)]
        press = 'F '+' '.join(v for c in contacts for v in c)
        self._ask(press)
        sleep(hold_s)
        self._ask(press)
        self._ask('F '+' '.join(['0']*9))
        self.previous = [None]*FINGERS
