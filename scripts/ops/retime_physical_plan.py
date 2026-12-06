"""Explicitly retag an unchanged 2 ms authored plan for a 5 ms physical receiver."""
import argparse
import json
from pathlib import Path

from trueskate_ai.control.pico_timed_path import retime_plan
from trueskate_ai.collection import pico_training_schedule as sched


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--report-step-us', type=int, choices=(5000,), required=True)
    args = p.parse_args()
    plan = retime_plan(json.loads(args.plan.read_text()), args.report_step_us)
    if plan.get('schema') == sched.SCHEMA:
        from collect_timed_pico_capture import verify_plan
        verify_plan(plan)
    with args.out.open('x') as f:
        json.dump(plan, f, sort_keys=True)
        f.write('\n')


if __name__ == '__main__':
    main()
