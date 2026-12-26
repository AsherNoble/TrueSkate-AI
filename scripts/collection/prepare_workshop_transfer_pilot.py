"""Freeze and review a bounded XR2 Workshop plan, entirely offline.

There is intentionally no ``run`` command. This script never contacts a rig or
creates an Appium/WDA session. A pending RIG-BOARD request is not approval.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

from trueskate_ai.research.workshop_transfer_pilot import (  # noqa: E402
    freeze, inventory_attempts, preflight, verify_manifest,
)


def _json(path: Path | None):
    return json.loads(path.read_text()) if path is not None else None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('freeze', help='freeze six reviewed gestures into 24 hashed trial plans')
    build.add_argument('--candidates', required=True, type=Path)
    build.add_argument('--manifest', required=True, type=Path)
    build.add_argument('--wda-revision', required=True)
    check = commands.add_parser('preflight', help='check local evidence, never authorize live execution')
    check.add_argument('--manifest', required=True, type=Path)
    check.add_argument('--board-evidence', type=Path)
    check.add_argument('--timing-qualification', type=Path)
    inspect = commands.add_parser('inventory', help='probe retained native MOV PTS on the laptop')
    inspect.add_argument('--manifest', required=True, type=Path)
    inspect.add_argument('--attempts-root', required=True, type=Path)
    inspect.add_argument('--report', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'freeze':
        value = freeze(args.candidates, args.manifest, repo=REPO,
                       wda_revision=args.wda_revision)
        result = dict(manifest=str(args.manifest), sha256=value['sha256'],
                      trials=len(value['trials']), live_ready=False,
                      training_admission=False)
    else:
        value = verify_manifest(_json(args.manifest), repo=REPO)
        if args.command == 'preflight':
            result = preflight(value, repo=REPO, board_evidence=_json(args.board_evidence),
                               timing_qualification=_json(args.timing_qualification))
        else:
            result = inventory_attempts(value, repo=REPO, attempts_root=args.attempts_root)
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open('x') as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write('\n')
            result = {key: result[key] for key in ('manifest_sha256', 'attempts_reserved',
                                                   'exact_pts_valid_count', 'complete',
                                                   'training_admission')}
    print(json.dumps(result, indent=2))
    if args.command == 'preflight' and not result['live_ready']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
