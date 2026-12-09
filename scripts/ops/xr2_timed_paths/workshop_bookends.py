"""Recorder bookends from the same signed helper process, with the Pico disarmed."""
import json
import math
import secrets
import socket
import time
from pathlib import Path

from record_pico_kickflips import GAME, http, is_reply_timeout
from xr2_touch_timeline.capture_utils import accept_helper_log, is_timeline_helper, wait_for_foreground
from xr2_touch_timeline.clock_probe import sample


def lifecycle_windows(path, run):
    with Path(path).open() as f:
        rows = [json.loads(line) for line in f]
    if not rows or any(r.get('run') != run for r in rows):
        raise ValueError('missing or unrelated helper log')
    if sum(r.get('kind') == 'started' for r in rows) != 1 or any(r.get('kind') == 'touch' for r in rows):
        raise ValueError('helper restarted or received contacts during a marker window')
    lifecycle = [r for r in rows if r['kind'] in ('active','inactive')]
    if [r['kind'] for r in lifecycle] != ['active','inactive','active','inactive']:
        raise ValueError('expected two complete independently logged foreground periods')
    times = [float(r['uptime_s']) for r in lifecycle]
    if not all(math.isfinite(t) and t >= 0 for t in times) or not all(a<b for a,b in zip(times,times[1:])):
        raise ValueError('invalid helper lifecycle clock')
    presentations = [(int(r['frame_id']),float(r['presented_uptime_s']))
                     for r in rows if r['kind']=='presented' and float(r['presented_uptime_s'])>0]
    windows = []
    for role, start, end in zip(('opening','closing'), times[::2],times[1::2]):
        ids = [i for i,t in presentations if start <= t <= end]
        if len(set(ids)) < 4:
            raise ValueError('missing independent Metal presentations in '+role)
        windows.append(dict(role=role,start_uptime_s=start,end_uptime_s=end,
                            min_presented_id=min(ids),max_presented_id=max(ids)))
    if windows[0]['max_presented_id']>=windows[1]['min_presented_id']:
        raise ValueError('helper marker IDs overlap across foreground periods')
    return windows


class Bookends:
    def __init__(self, phone_ip, base, helper, out, service):
        if not is_timeline_helper(helper):
            raise ValueError('expected the signed project touch helper')
        self.phone_ip = phone_ip
        self.phone = 'http://'+phone_ip+':8100'
        self.base, self.helper, self.out, self.service = base,helper,out,service
        self.run = 'timed-'+secrets.token_hex(10)
        self.token = secrets.token_hex(24)
        self.sequence = 0
        self.launched = False
        self.picker_nonce = None
        self.preterminated = False

    def foreground(self):
        try:
            return http(self.phone+'/wda/activeAppInfo',timeout=2)['value']['bundleId']
        except Exception as exc:
            # A late reply is 'unknown', never the expected app: wait_for_foreground
            # keeps polling to its own unchanged deadline; other checks still fail.
            if is_reply_timeout(exc):
                return None
            raise

    def activate(self, app):
        # Returning from the pre-recording touch anchor can cold-start the
        # game after an extended idle period. Give that non-recording switch
        # time to settle; keep the existing tight bound inside a native take.
        pre_record = app == GAME and not self.launched
        if pre_record and http(self.phone+'/wda/video',timeout=3)['value'] is not None:
            raise RuntimeError('pre-record game activation requires idle recorder')
        http(self.base+'/wda/apps/activate',{'bundleId':app},timeout=4)
        wait_for_foreground(self.foreground,app,timeout=10 if pre_record else 3)

    def probes(self, stage):
        valid = 0
        deadline = time.monotonic()+8
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock, (self.out/'phone-clock.jsonl').open('a') as log:
            sock.connect((self.phone_ip,39817))
            while valid<8 and time.monotonic()<deadline:
                row = sample(sock,self.run,self.token,self.sequence)
                self.sequence += 1
                log.write(json.dumps(dict(row,stage=stage,run=self.run))+'\n')
                valid += not row.get('timeout',False)
                time.sleep(.08)
        if valid<8:
            raise RuntimeError('insufficient authenticated phone clock exchanges at '+stage)

    def preterminate(self):
        """Prove this signed helper is stopped while the disarmed game is foreground."""
        if self.launched or self.foreground()!=GAME:
            raise RuntimeError('helper pretermination needs an unused marker run and foreground game')
        http(self.base+'/wda/apps/terminate',{'bundleId':self.helper},timeout=4)
        state=http(self.base+'/wda/apps/state',{'bundleId':self.helper},timeout=3)['value']
        if state!=1 or self.foreground()!=GAME:
            raise RuntimeError('unable to confirm stopped helper and foreground game before native start')
        self.preterminated=True

    def prepare(self, *, pip_clock=False):
        if not self.preterminated:
            http(self.base+'/wda/apps/terminate',{'bundleId':self.helper})
        self.preterminated=False
        self._launch_marker(pip_clock=pip_clock)

    def _launch_marker(self, *, pip_clock=False):
        self.launched = True
        arguments = ['--timeline-run', self.run, '--timeline-token', self.token, '--timeline-metal']
        if pip_clock:
            arguments.append('--timeline-pip-clock')
        http(self.base+'/wda/apps/launch',{'bundleId':self.helper,'shouldWaitForQuiescence':False,
             'arguments':arguments})
        wait_for_foreground(self.foreground,self.helper)
        self.probes('opening')

    def prepare_broadcast(self):
        """Enter marker mode without terminating a running broadcast's host."""
        if self.picker_nonce is None:
            # A Control Center broadcast can start while the host app is stopped.
            # WDA ignores new launch arguments when an app is already running.
            state=http(self.base+'/wda/apps/state',{'bundleId':self.helper},timeout=3)['value']
            if state!=1:
                raise RuntimeError('running broadcast host has no armed picker; use the in-app picker')
            self._launch_marker()
            return
        url='trueskate-timeline://marker/start?nonce='+self.picker_nonce+'&run='+self.run+'&token='+self.token
        self.picker_nonce=None
        self.launched=True
        http(self.base+'/url',{'url':url,'bundleId':self.helper},timeout=5)
        wait_for_foreground(self.foreground,self.helper)
        self.probes('opening')

    def opening(self, collect_screenshots=None):
        if self.foreground() != self.helper:
            raise RuntimeError('opening marker lost foreground')
        # Recording starts on an already visible helper (42 opening codes in the first stock run).
        if collect_screenshots is None:
            time.sleep(.25)
        else:
            settled_at = time.monotonic() + .25
            collect_screenshots()
            time.sleep(max(0, settled_at - time.monotonic()))
        self.activate(GAME)
        # App activation completes before iOS finishes its screen transition.
        time.sleep(.50)

    def closing(self):
        self.activate(self.helper)
        # Allow the incoming view to settle and retain multiple full-screen marker refreshes.
        time.sleep(.80)

    def export(self, recording):
        if self.foreground()==self.helper:
            try:
                self.probes('closing')
            finally:
                self.activate(GAME)
        staged = self.out/'phone.partial.jsonl'
        path = self.out/'phone.jsonl'
        report = self.service('pull_phone_file.py','--identifier',self.helper,'--path',
                              'Documents/timeline-'+self.run+'.jsonl','--output',str(staged))
        accept_helper_log(staged,path,self.run,report['bytes'])
        result = dict(run=self.run,phone_log=path.name,windows=lifecycle_windows(path,self.run))
        if recording is None:
            return dict(result,schema='standalone-helper-marker-windows-v1')
        return dict(result,schema='timed-helper-marker-bookends-v1',recording_uuid=recording['uuid'],
                    status='pending-independent-interior-evidence')
