"""Prepare, but never deploy, the explicit 5 ms phone-receiver qualification.

This tool performs no serial/USB/phone or cloud operations. It creates fresh
plans; it cannot change the source geometry, admission gates or quota ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from trueskate_ai.control import pico_timed_path as timed
from trueskate_ai.collection import pico_training_schedule as sched
from xr2_timed_paths import overlap_motion, reviewed_motion, touch_anchors

STEP=5000
FQBN='rp2040:rp2040:rpipico2:usbstack=tinyusb'
FLAGS=('PICO_STREAM_CDC_TELEMETRY=0','PICO_STREAM_ADMISSION_BENCH=0',
       'PICO_STREAM_UART_BAUD=1000000','PICO_STREAM_OPTICAL_MARKER=1',
       'PICO_STREAM_DISTINCT_INACTIVE_IDS=1','PICO_STREAM_OMIT_NEUTRAL_REPEATS=1',
       'PICO_STREAM_REPORT_STEP_US=5000')
LAYOUTS={(0,),(1,),(2,),(0,1),(0,2),(1,2)}


def save(path,value):
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False,indent=2)+'\n')


def prepare(stock_paths,out):
    from collect_timed_pico_capture import verify_plan
    out=Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    sources=sorted({Path(p).resolve() for p in stock_paths})
    if len({p.name for p in sources})!=len(sources):
        raise ValueError('distinct stock-plan filenames required')
    report=dict(schema='pico-5ms-qualification-prep-v1',status='offline-ready-not-qualified',
                trajectory_version=timed.VERSION_5MS,report_step_us=STEP,model_query_step_us=2000,
                fqbn=FQBN,compiler_cpp_extra_flags=' '.join('-D'+f for f in FLAGS),
                stock=[],rejected=[])
    with TemporaryDirectory(dir=out.parent) as staging:
        root=Path(staging)/'prepared'
        root.mkdir()
        for name,base in (('moving-pairs',overlap_motion.build(overlap_motion.PAIRS)),
                          ('reviewed-motion',reviewed_motion.build())):
            # The approved helper runner independently reconstructs the same source.
            plan=timed.retime_plan(base,STEP)
            timed.verify_retimed_source(plan)
            save(root/f'receiver-{name}-5ms.json',plan)
        save(root/'touch-anchors-5ms.json',touch_anchors.build(report_step_us=STEP))
        (root/'stock').mkdir()
        for source in sources:
            raw=source.read_bytes()
            try:
                plan=json.loads(raw)
                verify_plan(plan)
                if (plan['duration_ms']!=sched.COMPACT_DURATION_MS
                        or plan.get('timing_profile') not in sched.COMPACT_PROFILES):
                    raise ValueError('compact the original 2 ms source before retiming for the stock recorder')
                coarse=timed.retime_plan(plan,STEP)
                verify_plan(coarse)
                save(root/'stock'/source.name,coarse)
                report['stock'].append(dict(source=str(source),source_file_sha256=hashlib.sha256(raw).hexdigest(),
                                            path='stock/'+source.name,source_plan_sha256=coarse['source_plan_sha256']))
            except (ValueError,KeyError) as exc:
                report['rejected'].append(dict(source=str(source),reason=str(exc)))
        save(root/'preparation.json',report)
        root.rename(out)
    return report


def check_receiver(folder):
    """Require fresh exact profile, every expected two-active layout and motion bound."""
    from xr2_timed_paths.analyze import analyze_trace
    from xr2_timed_paths.export_game_labels import receiver_capabilities
    folder=Path(folder)
    plan=json.loads((folder/'plan.json').read_text())
    if plan!=timed.retime_plan(overlap_motion.build(overlap_motion.PAIRS),STEP):
        raise ValueError('not the fresh approved 5 ms moving-pairs helper schedule')
    checked=analyze_trace(folder)
    if not all(checked.get(k) for k in ('usb_matches_schedule','raw_lifts_match',
            'phone_matched_all_edges','phone_endpoints_within_tolerance','all_usb_positions_resolved')):
        raise ValueError('5 ms receiver failed actual USB/phone identity or path checks')
    profiles=receiver_capabilities(folder,direct=True,expected_report_step_us=STEP)
    if set(profiles)!=LAYOUTS:
        raise ValueError('missing independently qualified contact layouts')
    for layout,profile in profiles.items():
        direct=profile.get('direct_motion',{})
        if (not profile['ok'] or set(direct)!={str(f) for f in layout}
                or any(not 0<=row['worst_residual_us']<=5000 or
                       (int(f)<2 and row['max_speed']<=0) for f,row in direct.items())):
            raise ValueError('5 ms receiver lacks direct moving-sample clock qualification')
    return dict(status='receiver-qualified-not-gameplay-admitted',report_step_us=STEP,
                layouts={','.join(map(str,k)):v for k,v in profiles.items()})


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    prep=sub.add_parser('prepare')
    prep.add_argument('--out',type=Path,required=True)
    prep.add_argument('--stock-plan',type=Path,action='append',default=[])
    prep.add_argument('--stock-directory',type=Path,action='append',default=[],
                      help='read only recursive-*.json directly inside this directory')
    ready=sub.add_parser('check-receiver')
    ready.add_argument('folder',type=Path)
    args=p.parse_args(argv)
    if args.action=='prepare':
        sources=[*args.stock_plan,*(f for directory in args.stock_directory for f in directory.glob('recursive-*.json'))]
        result=prepare(sources,args.out)
    else:
        result=check_receiver(args.folder)
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
