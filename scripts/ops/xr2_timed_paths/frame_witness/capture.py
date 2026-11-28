"""Persist same-recording on-device screenshot bursts and their measured uncertainty."""
import base64
import hashlib
import math
import statistics
import uuid

from collect_timed_pico_capture import save
from record_pico_kickflips import GAME, http
from xr2_touch_timeline.capture_utils import is_timeline_helper


BURST = 'xr2-device-screenshot-burst-v1'
CLOCK = 'device-system-uptime'
CAPTURE = 'XCUIScreen.main.screenshot'


def check_route(phone):
    if http(phone+'/wda/frameWitness', timeout=3)['value'].get('schema') != BURST:
        raise RuntimeError('on-device screenshot route is unavailable')


class Witnesses:
    def __init__(self, folder, uid, run):
        self.folder = folder
        self.uid = str(uuid.UUID(uid))
        self.run = run
        self.shots = []
        self.path = folder/'frame-witnesses.json'
        if self.path.exists():
            raise ValueError('witness manifest already exists')
        self.images = folder/'frame-witness-images'
        self.images.mkdir()

    def collect(self, phone, stage, bundle, count=8, *, timeout=12):
        app = 'game' if stage == 'game' else 'helper'
        if (stage not in ('opening','game','closing') or not 1 <= count <= 8
                or (bundle != GAME if app == 'game' else not is_timeline_helper(bundle))):
            raise ValueError('unexpected screenshot stage, count or foreground bundle')
        reply = http(phone+'/wda/frameWitness', dict(
            run=self.run, bundleId=bundle, recording_uuid=self.uid, count=count,
        ), timeout=timeout)['value']
        if (reply['schema'] != BURST or reply['clock'] != CLOCK or reply['capture'] != CAPTURE
                or str(uuid.UUID(reply['recording_uuid'])) != self.uid or reply['run'] != self.run
                or reply['bundleId'] != bundle or not 1 <= len(reply['shots']) <= count):
            raise ValueError('on-device burst identity, count or source changed')
        last = self.shots[-1]['end_uptime_s'] if self.shots else 0
        rows = []
        for i, shot in enumerate(reply['shots'], start=len(self.shots)):
            lo, hi = float(shot['start_uptime_s']), float(shot['end_uptime_s'])
            if not math.isfinite(lo+hi) or not (0 < lo <= hi and lo >= last):
                raise ValueError('nonmonotonic on-device screenshot interval')
            last = hi
            png = base64.b64decode(shot['png_base64'], validate=True)
            if not png.startswith(b'\x89PNG\r\n\x1a\n'):
                raise ValueError('device screenshot did not return PNG pixels')
            path = self.images/f'{i:03d}-{stage}.png'
            row = dict(path=str(path.relative_to(self.folder)),sha256=hashlib.sha256(png).hexdigest(),
                       app=app,stage=stage,start_uptime_s=lo,end_uptime_s=hi)
            rows.append((path,png,row))
        for path,png,_ in rows:
            with path.open('xb') as image:
                image.write(png)
        self.shots.extend(row for _,_,row in rows)
        save(self.path, dict(schema='xr2-device-screenshot-brackets-v1', clock=CLOCK, capture=CAPTURE,
                             run=self.run, recording_uuid=self.uid, shots=self.shots))

    def timing(self, budget_us):
        stages = {}
        for stage in ('opening','game','closing'):
            rows = [s for s in self.shots if s['stage'] == stage]
            if not rows:
                continue
            widths = [1000*(s['end_uptime_s']-s['start_uptime_s']) for s in rows]
            pairs = [1000*(b['end_uptime_s']-a['start_uptime_s']) for a,b in zip(rows,rows[1:])]
            stages[stage] = dict(count=len(rows), min_call_ms=min(widths),
                                 median_call_ms=statistics.median(widths),max_call_ms=max(widths),
                                 min_pair_span_ms=min(pairs,default=None),
                                 pairs_within_twice_budget=sum(p <= 2*budget_us/1000 for p in pairs))
        return stages
