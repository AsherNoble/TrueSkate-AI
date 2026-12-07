"""Shadow-compare the display-phase proof with and without the compositor hold change.

Read-only on the rig: lists finished round-2 captures (those with a
clock-evidence.json), copies each once at nice 19 into a local evidence folder,
then runs the proof three ways on the copy:

  baseline     the round-2 release exactly as deployed
  gate         + bookend-agreement gate on every absolute path
  gate+filter  + corroborated compositor-double hold filter

Disagreements (rig verdict vs local baseline, baseline vs gate, gate vs
gate+filter) are printed and every result is appended to shadow.jsonl. Nothing
is written on the rig and nothing is deployed.

  python scripts/ops/shadow_compositor_hold_filter.py --patch PATCH [--watch 600]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOST = 'training-server@training-server'
ROOT = '/Users/training-server/trueskate-evidence/M1-RECURSIVE-ROUND2-20261207'
LOCAL = Path('/Users/ashernoble/TrueSkate-evidence/HELD-FRAMES-20261207/round2-shadow')
RUNNER = r'''
import json,sys,os
from pathlib import Path
R=sys.argv[1]; sys.path[:0]=[R,R+'/src',R+'/scripts/ops']
os.environ.setdefault('TRUESKATE_LAZY_SCOPE_GRIDS','1')
import scripts.ops.xr2_timed_paths.frame_witness.cadence as cad
folder=Path(sys.argv[2]); out=dict(id=folder.name,variant=sys.argv[3])
try:
    prof=json.load(open(folder/'display-cadence-witness.json'))['alignment_profile']
    m=cad.measure(folder,5000,stock=True,alignment_profile=prof); mt=m['match']
    out.update(ok=True,offset=mt['offset_s'],windows=m['available_window_lengths'],
               regions=[(r['first_frame'],r['last_frame']) for r in m['regions']],
               bound_ms=max(mt['max_difference_ms'],mt['opposite_anchor_ms'])+m['display_max_residual_ms'],
               bookends=mt.get('bookend_agreement'),invisible=mt.get('recorder_invisible_holds'))
except Exception as e:
    out.update(ok=False,error=f'{type(e).__name__}: {e}')
print(json.dumps(out,default=str),flush=True)
'''


def remote(cmd, **kw):
    # bash -c avoids the rig's zsh word-splitting rules.
    return subprocess.run(['tailscale', 'ssh', HOST, f"nice -n 19 bash -c {json.dumps(cmd)}"], check=True, **kw)


def fetch(rel, dest):
    dest.mkdir(parents=True, exist_ok=True)
    tar = subprocess.Popen(['tailscale', 'ssh', HOST, f"cd {ROOT} && nice -n 19 tar cf - --exclude='*.npy' --exclude=admitted-bundle {rel}"],
                           stdout=subprocess.PIPE)
    subprocess.run(['tar', 'xf', '-'], cwd=dest, stdin=tar.stdout, check=True)
    if tar.wait():
        raise RuntimeError(f'copy failed: {rel}')


def code_trees(release, patch):
    base, patched = LOCAL/'release', LOCAL/'release-patched'
    if not base.exists():
        fetch(f'{release}/scripts {release}/src', LOCAL/'_release')
        shutil.move(str(LOCAL/'_release'/release), base)
    if not patched.exists():
        shutil.copytree(base, patched, ignore=shutil.ignore_patterns('__pycache__'))
        subprocess.run(['patch', '-sp1', '-i', str(Path(patch).resolve())], cwd=patched, check=True)
    return base, patched


def run(tree, folder, label, filter_on):
    env = dict(os.environ, TRUESKATE_COMPOSITOR_HOLD_FILTER='1' if filter_on else '0',
               TRUESKATE_NATIVE_DECODE_CACHE=str(LOCAL/'decode-cache'))
    (LOCAL/'decode-cache').mkdir(parents=True, exist_ok=True)
    out = subprocess.run([sys.executable, '-c', RUNNER, str(tree), str(folder), label], env=env,
                         capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if l.startswith('{')]
    return json.loads(lines[-1]) if lines else dict(id=folder.name, variant=label, ok=False, error=out.stderr[-300:])


def same(a, b):
    if a['ok'] != b['ok']:
        return False
    return not a['ok'] or (abs(a['offset']-b['offset']) < 1e-4 and a['regions'] == b['regions'])


def once(args):
    listing = remote(f"cd {ROOT} && find . -maxdepth 5 -name clock-evidence.json",
                     capture_output=True, text=True).stdout.split()
    done = set()
    log = LOCAL/'shadow.jsonl'
    if log.exists():
        done = {json.loads(l)['rel'] for l in log.read_text().splitlines()}
    base, patched = code_trees(args.release, args.patch)
    for path in sorted(listing):
        rel = str(Path(path).parent).lstrip('./')
        if rel in done:
            continue
        fetch(rel, LOCAL/'captures')
        folder = LOCAL/'captures'/rel
        if not (folder/'display-cadence-witness.json').exists():
            continue  # failed before the display proof; nothing to compare
        rig = json.loads((folder/'clock-evidence.json').read_text())
        rows = dict(baseline=run(base, folder, 'baseline', False), gate=run(patched, folder, 'gate', False),
                    filter=run(patched, folder, 'gate+filter', True))
        rig_ok = rig.get('status') != 'withheld'
        flags = []
        if rig_ok != rows['baseline']['ok']:
            flags.append('rig-vs-baseline')
        if not same(rows['baseline'], rows['gate']):
            flags.append('gate-changes-result')
        if not same(rows['gate'], rows['filter']):
            flags.append('filter-changes-result')
        rec = dict(rel=rel, rig=rig.get('status'), rig_reason=rig.get('reason'), flags=flags, **rows)
        with log.open('a') as f:
            f.write(json.dumps(rec, default=str)+'\n')
        print(rel, rig.get('status'), 'baseline', rows['baseline']['ok'], 'gate', rows['gate']['ok'],
              'filter', rows['filter']['ok'], 'DISAGREE '+','.join(flags) if flags else 'agree', flush=True)
        if not args.keep_movies:
            (folder/'native.mp4').unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--patch', required=True, help='diff of cadence.py to shadow (git diff against origin/main)')
    ap.add_argument('--release', default='release-01', help='round-2 release folder under the campaign root')
    ap.add_argument('--watch', type=int, default=0, help='repeat every N seconds')
    ap.add_argument('--keep-movies', action='store_true')
    args = ap.parse_args()
    while True:
        once(args)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == '__main__':
    main()
