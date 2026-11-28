"""Bounded native-only observation of a Metal marker in an iOS Picture in Picture window."""
import base64
import hashlib
import time

from collect_timed_pico_capture import save
from record_pico_kickflips import GAME, http


def capture_phases(args, phone, marks, recording, expires, expired, event, push):
    scenes = []

    def guard():
        if (expired.is_set() or args.pause_file.exists() or time.monotonic() >= expires
                or recording.get('recovered_start')):
            raise RuntimeError('PiP diagnostic lost its recording or time budget')

    def scene(phase, bundle):
        guard()
        if marks.foreground() != bundle:
            raise RuntimeError('PiP diagnostic scene lost foreground before screenshot')
        begin = time.monotonic()
        pixels = base64.b64decode(http(phone+'/screenshot', timeout=4)['value'], validate=True)
        end = time.monotonic()
        if marks.foreground() != bundle:
            raise RuntimeError('PiP diagnostic scene lost foreground during screenshot')
        path = args.out/f'pip-{phase}.png'
        path.write_bytes(pixels)
        scenes.append(dict(phase=phase, bundle=bundle, recording_uuid=recording['uuid'], run=marks.run,
                           screenshot=path.name, sha256=hashlib.sha256(pixels).hexdigest(),
                           host_begin_s=begin, host_end_s=end))
        save(args.out/'pip-scenes.json', scenes)

    scene('opening', marks.helper)
    marks.opening()
    scene('game', GAME)
    if args.one_workshop_push:
        guard()
        push(args,phone,recording,expires,expired,event)
    for _ in range(12):
        guard()
        if marks.foreground() != GAME:
            raise RuntimeError('PiP diagnostic lost foreground gameplay')
        time.sleep(.5)
    marks.closing()
    scene('closing', marks.helper)


def verify_push_clear(path, gesture):
    import cv2
    from .pip_clock import decode_marker

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('missing recent Workshop scene image')
    h, w = image.shape[:2]
    scaled = cv2.resize(image, (414, round(414*h/w)), interpolation=cv2.INTER_AREA)
    found = decode_marker(scaled)
    if not found:
        raise ValueError('PiP marker not visible in verified pre-dispatch scene')
    h, w = scaled.shape[:2]
    x0, y0, x1, y1 = found['window_box']
    # Keep the entire fixed push bounding box away from the actual PiP window and its controls.
    xs, ys = zip(*gesture['points'])
    if (max(xs)*w >= x0-.035*w and min(xs)*w <= x1+.035*w
            and max(ys)*h >= y0-.035*h and min(ys)*h <= y1+.035*h):
        raise ValueError('verified Workshop push overlaps the visible PiP window')
    return found
