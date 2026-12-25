"""Record an agent-approved deck appearance after a visual review (operator instruction 2026-12-08).

Usage: approve_deck.py CAPTURE_ROOT RID [--screenshot NAME] --reason TEXT

Only run this after looking at RID's rejected screenshot next to its
skateboard-reference.png and seeing the same deck (rotated or lit differently).
A different deck must not be approved. The pre-dispatch deck check then passes
for that park and board, recorded as deck_check "agent-approved".
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

SCHEMA = 'deck-check-agent-approval-v1'
INSTRUCTION = ('just skip the check for this one and treat it as if it has passed. this can be a '
               "sort've agentic fall back when the safety check fails.")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def approve(root, rid, reason, screenshot=None, approved_by='agent visual review under operator instruction 2026-12-08'):
    root, take = Path(root), Path(root) / rid
    shots = sorted(take.glob('before-dispatch-rejected-*.png'), key=lambda p: int(p.stem.rsplit('-', 1)[1]))
    shot = take / screenshot if screenshot else shots[-1]
    scene = json.loads((take / 'scene.json').read_text())
    park, board = scene['park']['park'], scene['skateboard']['id']
    store = root / 'deck-approvals'
    store.mkdir(exist_ok=True)
    digest = sha(shot)
    copy = store / f'{rid}-{shot.name}'
    shutil.copyfile(shot, copy)
    ref = store / f'{rid}-skateboard-reference.png'
    shutil.copyfile(take / 'skateboard-reference.png', ref)
    path = root / 'deck-check-approvals.json'
    data = json.loads(path.read_text()) if path.is_file() else dict(schema=SCHEMA, approvals=[])
    entry = dict(park=park, skateboard=board, take=rid, approved_screenshot=str(copy.relative_to(root)),
                 approved_screenshot_sha256=digest, reference_screenshot=str(ref.relative_to(root)),
                 reference_sha256=sha(ref), reason=reason, approved_by=approved_by,
                 operator_instruction=INSTRUCTION, epoch_s=int(time.time()))
    data['approvals'].append(entry)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)
    pending = root / 'deck-review-queue' / rid / 'pending.json'
    if pending.is_file():
        pending.rename(pending.with_name('approved.json'))
    return entry


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('root', type=Path)
    a.add_argument('rid')
    a.add_argument('--screenshot')
    a.add_argument('--reason', required=True)
    x = a.parse_args()
    print(json.dumps(approve(x.root, x.rid, x.reason, x.screenshot), indent=1))
