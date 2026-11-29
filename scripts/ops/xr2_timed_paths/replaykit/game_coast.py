"""Record a bounded interval during which the stock game stays in the foreground."""
import base64
import hashlib
import time
import uuid

from collect_timed_pico_capture import save
from record_pico_kickflips import GAME, http


def guard_game(args, phone, receiver, deadline):
    if (args.pause_file.exists() or (receiver is not None and receiver.poll() is not None) or time.monotonic() >= deadline
            or http(phone+'/wda/activeAppInfo',timeout=2)['value']['bundleId'] != GAME):
        raise RuntimeError('game lost foreground, operator paused or diagnostic ended')


def record_coast(args, phone, marks, recording, receiver, deadline):
    seconds = getattr(args, 'game_coast_seconds', 4)
    if not 4 <= seconds <= 20:
        raise ValueError('game coast must last between 4 and 20 seconds')
    # Reserve time for the closing helper, even when a WDA request takes its full timeout.
    end_by = deadline - 4
    if recording is None:
        start = time.monotonic()
        while time.monotonic()-start < seconds:
            guard_game(args, phone, receiver, end_by)
            time.sleep(.5)
        return
    uid = str(uuid.UUID(recording['uuid']))
    output = dict(run=marks.run, recording_uuid=uid, game=GAME, coast_seconds=seconds, checks=[])
    def scene(phase):
        guard_game(args, phone, receiver, end_by)
        begin = time.monotonic()
        data = base64.b64decode(http(phone+'/screenshot',timeout=3)['value'],validate=True)
        end = time.monotonic()
        guard_game(args, phone, receiver, end_by)
        path = args.out/f'game-coast-{phase}.png'
        path.write_bytes(data)
        return dict(host_begin_s=begin,host_end_s=end,image=path.name,sha256=hashlib.sha256(data).hexdigest())

    output['opening'] = scene('opening')
    until = time.monotonic()+seconds
    if until >= end_by:
        raise RuntimeError('insufficient remaining game coast before closing markers')
    while time.monotonic() < until:
        guard_game(args, phone, receiver, end_by)
        output['checks'].append(time.monotonic())
        time.sleep(max(0,min(.5,until-time.monotonic())))
    output['closing'] = scene('closing')
    active = http(phone+'/wda/video',timeout=2)['value']
    if not active or str(uuid.UUID(active['uuid'])) != uid:
        raise RuntimeError('game coast ended outside the original recording')
    save(args.out/'game-coast.json',output)
