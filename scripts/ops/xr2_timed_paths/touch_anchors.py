"""Acquire four isolated signed-helper taps outside each end of the stock recording."""
import json
from pathlib import Path
import secrets
import subprocess
import sys

from xr2_timed_paths.clock_envelope import usb_exchanges
from trueskate_ai.control import pico_timed_path as timed

OPS = Path(__file__).resolve().parents[1]
PHASE = 'xr2-isolated-clock-anchors'


def build(*, report_step_us=timed.STEP_US):
    from trueskate_ai.collection.pico_training_schedule import preflight
    points = ((.31,.51),(.69,.49),(.35,.71),(.65,.67))
    taps = []
    for i, ((x,y), onset, duration) in enumerate(zip(points, (500,1050,1650,2300), (80,110,65,130), strict=True)):
        taps.append(dict(gesture_id=i+1, finger=i%2, onset_ms=onset, condition='isolated-tap',
                         family='hold', phase_ms=0, xs=[x,x], ys=[y,y], times_ms=[0,duration]))
    preflight(taps, 3000, report_step_us=report_step_us)
    plan = dict(version=2, phase=PHASE, target='standalone-touch-receiver', seconds=3,
                board_phase_us=942, reset=False, gestures=taps)
    return timed.retime_plan(plan, report_step_us)


def capture(args, rsd, stage, expected_boot=None, *, session_id=None, report_step_us=timed.STEP_US):
    from xr2_timed_paths.analyze import analyze_trace
    if stage not in ('before','after') or not args.marker_helper or args.pause_file.exists():
        raise ValueError('touch anchors need a signed helper, a valid stage and an unpaused rig')
    folder = args.out/f'anchors-{stage}'
    plan = args.out/f'anchors-{stage}-plan.json'
    with plan.open('x') as stream:
        json.dump(build(report_step_us=report_step_us), stream)
    run = f'anchors-{stage}-{secrets.token_hex(8)}'
    cmd = [sys.executable,str(OPS/'xr2_touch_timeline/run_helper_pilot.py'),'--out',str(folder),
           '--plan',str(plan),'--run',run,'--helper',args.marker_helper,'--phase-anchors',
           '--path-mode','timed','--port',args.port,'--phone-ip',args.phone_ip,'--rsd',*map(str,rsd),
           '--tunnel-python',args.tunnel_python,'--scene-ops',str(OPS),'--pause-file',str(args.pause_file)]
    if session_id is not None:
        cmd.extend(('--wda-session',session_id))
    if expected_boot is not None:
        cmd.extend(('--expected-boot',str(expected_boot)))
    subprocess.run(cmd,check=True,timeout=110)
    check = analyze_trace(folder)
    if (not check['usb_matches_schedule'] or not check['raw_lifts_match'] or
            not check['phone_endpoints_within_tolerance'] or not check['all_usb_positions_resolved']):
        raise ValueError(f'{stage} signed-helper touch anchors failed identity, endpoints or USB verification')
    boot = json.loads((folder/'player.json').read_text())['board_boot_challenge']
    if expected_boot is not None and expected_boot != boot:
        raise ValueError('closing anchor playback belongs to another Pico boot')
    usb_exchanges([folder/f'clock-{side}.json' for side in ('preflight','postflight')], expected_boot=boot)
    with (folder/'anchor-check.json').open('x') as stream:
        json.dump(dict(run=run,board_boot_challenge=boot,observations=check['observations']),stream)
    return boot
