#!/usr/bin/env python3
"""Bounded rig-local menu-only qualification. Record evidence for manual review.

A successful WDA call is not a passed transition. An inspecting reviewer marks
each raw row passed only after checking the numbered card/park and gameplay.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback

from bench_pico_disarmed_link import run as check_board
from collect_timed_pico_capture import board_port
from fixed_scene_selector import (Selector, LEASE, INTEGRATION_CASES,
                                  profile_digest, read_profile, required_cases, save)
from trueskate_ai.collection.skateboards import PARKS, SLOTS
from xr2_timed_paths.run_comparison import connection


def next_case(pending, kind, current, visited):
    # Prefer a contiguous route through the first occurrence of every target,
    # then use every outstanding ordered pair, with short source setups only
    # when needed. No randomness beyond the agreed seeded case set.
    choices = [c for c in pending if c[0] == kind]
    return min(choices, key=lambda c: (c[1] != current, c[2] in visited, c[3],
                                       str(c[1]), str(c[2]))) if choices else None


def run(args):
    out, profile = args.out, args.profile
    identity = profile_digest(profile)
    available = set(read_profile(profile)['parks'])
    required = required_cases()
    accessible = {c for c in required if (args.kind is None or c[0] == args.kind)
                  and (c[0]=='skateboard' or {c[1],c[2]} <= available)}
    report_path = out/'qualification.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else dict(
        profile_sha256=identity, transitions=[], integration=[], setups=[])
    if report['profile_sha256'] != identity:
        raise ValueError('qualification profile changed')
    if any(r.get('command_completed') is not True or r.get('passed') is False
           for r in report['transitions']+report['integration']+report['setups']):
        raise ValueError('previous failure requires manual investigation')
    save(report_path, report)
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None:
        raise ValueError('deadline must have timezone')
    def guard():
        if LEASE.read_text().strip()!=args.owner:
            raise RuntimeError('lost rig reservation')
        if datetime.now(timezone.utc)>=deadline or (out/'STOP').exists():
            raise RuntimeError('menu qualification stopped or deadline expired')
    def board_check(path):
        guard()
        with board_port(args) as port:
            if check_board(port,mode='paced',count=8,output=path)['status']!='passed':
                raise RuntimeError('Pico not confirmed disarmed')
    def record(bucket, row, execute):
        start=time.monotonic()
        try:
            row.update(execute())
            row['command_completed']=True
            row['passed']=None
        except Exception as e:
            row.update(command_completed=False,passed=False,error=str(e))
            raise
        finally:
            row['seconds']=time.monotonic()-start
            # Review may update earlier rows while this run is active.
            latest=json.loads(report_path.read_text())
            latest[bucket].append(row)
            save(report_path,latest)
            report.clear();report.update(latest)
            print(bucket, row.get('case',row.get('order',row.get('target'))),
                  row['command_completed'], round(row['seconds'],1), flush=True)
    completed=0
    try:
        for chunk in range(1,100):
            guard()
            done={tuple(r['case']) for r in report['transitions'] if r['command_completed']}
            pending=accessible-done
            integrated={(tuple(r['order']),r['park'],r['skateboard']) for r in report['integration'] if r['command_completed']}
            integrations=[c for c in INTEGRATION_CASES if args.kind is None and c[1] in available and c not in integrated]
            if not pending and not integrations:
                break
            if args.max_cases is not None and completed>=args.max_cases:
                break
            label=f'chunk-{time.time_ns()}'
            conn=out/(label+'-connection');conn.mkdir()
            board_check(out/(label+'-disarmed.json'))
            with connection(args,conn):
                sel=Selector('http://'+args.phone_ip+':8100',profile,out/(label+'-screenshots'),
                             guard,state=args.state)
                limit=time.monotonic()+560
                while time.monotonic()<limit-70:
                    guard()
                    if args.max_cases is not None and completed>=args.max_cases:
                        break
                    done={tuple(r['case']) for r in report['transitions'] if r['command_completed']}
                    pending=accessible-done
                    kind='skateboard' if any(c[0]=='skateboard' for c in pending) else 'park'
                    state=sel.current()
                    if pending:
                        # Hold the other condition constant throughout each matrix.
                        other,fixed=('park',PARKS[1]) if kind=='skateboard' else ('skateboard',0)
                        if state[other]!=fixed:
                            record('setups',dict(kind=other,target=fixed),lambda:sel.select(other,fixed))
                            state=sel.current()
                        visited={r['case'][2] for r in report['transitions'] if r['case'][0]==kind}
                        case=next_case(pending,kind,state[kind],visited)
                        _,source,target,repeat=case
                        if state[kind]!=source:
                            record('setups',dict(kind=kind,target=source),lambda:sel.select(kind,source))
                        def transition():
                            assert sel.current()[kind]==source
                            return dict(destination=sel.select(kind,target), state=sel.current(),
                                        retained=sel.verify_game(other,fixed))
                        record('transitions',dict(case=list(case)),transition)
                    else:
                        integrated={(tuple(r['order']),r['park'],r['skateboard']) for r in report['integration'] if r['command_completed']}
                        integrations=[c for c in INTEGRATION_CASES if args.kind is None and c[1] in available and c not in integrated]
                        if not integrations:
                            break
                        order,park,board=integrations[0]
                        desired=dict(park=park,skateboard=board)
                        def integration():
                            steps=[sel.select(k,desired[k]) for k in order]
                            return dict(steps=steps,state=sel.current(),retained=[sel.verify_game(k,desired[k]) for k in order])
                        record('integration',dict(order=list(order),park=park,skateboard=board),integration)
                    completed+=1
            print('chunk finished',len(report['transitions']),len(report['integration']),flush=True)
        else:
            raise RuntimeError('finite connection cap reached')
    finally:
        current=json.loads(report_path.read_text())
        done={tuple(r['case']) for r in current['transitions'] if r['command_completed']}
        save(out/'progress.json',dict(command_completed=len(done),manually_passed=sum(r.get('passed') is True for r in current['transitions']),
                 accessible_remaining=len(accessible-done),all_remaining=len(required-done),
                 integration_completed=sum(r['command_completed'] for r in current['integration']),
                 finished_utc=datetime.now(timezone.utc).isoformat()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('profile','state','out'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('phone-ip','tunnel-python','runner','device-id-file','port','owner','deadline'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--max-cases',type=int)
    p.add_argument('--kind',choices=('park','skateboard'),help='bounded single-kind smoke pass')
    args=p.parse_args();args.rsd=None
    run(args)


if __name__=='__main__':
    main()
