#!/bin/bash
# Label round-3 human footage with a timed IDM checkpoint, N parallel shards on the laptop CPU.
# Usage: run_labels.sh <checkpoint.pt> <out-dir> [shards=3] [recordings.json]
set -euo pipefail
CKPT="$1"; OUT="$2"; N="${3:-3}"
REC="${4:-/Users/ashernoble/TrueSkate-evidence/HUMAN-FOOTAGE-20261209/recordings.json}"
WT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/.venv/bin/python"
mkdir -p "$OUT/shards"
"$PY" -I - "$REC" "$OUT/shards" "$N" <<'PY'
import json,sys
rec,out,n=sys.argv[1],sys.argv[2],int(sys.argv[3])
rs=sorted(json.load(open(rec))["recordings"],key=lambda r:-r["duration_s"])
sh=[[] for _ in range(n)];load=[0]*n
for r in rs:
    i=load.index(min(load));sh[i].append(r);load[i]+=r["duration_s"]
for i,s in enumerate(sh):
    json.dump(dict(recordings=s),open(f"{out}/shard{i}.json","w"),indent=1)
print("shard hours",[round(x/3600,2) for x in load])
PY
pids=()
for i in $(seq 0 $((N-1))); do
  TRUESKATE_NATIVE_HWACCEL="${TRUESKATE_NATIVE_HWACCEL:-}" TRUESKATE_NATIVE_DECODE_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH="$WT/src" \
    "$PY" "$WT/scripts/idm/timed_teacher.py" export --recordings "$OUT/shards/shard$i.json" \
    --checkpoint "$CKPT" --out "$OUT/shard$i" --device cpu > "$OUT/shard$i.log" 2>&1 &
  pids+=($!)
done
caffeinate -i -s -w "${pids[0]}" &
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
"$PY" -I - "$OUT" "$N" <<'PY'
import json,sys
out,n=sys.argv[1],int(sys.argv[2]);files={};ck=set()
for i in range(n):
    try: r=json.load(open(f"{out}/shard{i}/raw.json"))
    except FileNotFoundError: continue
    files.update(r["gesture_files"]);ck.add(r["checkpoint"])
assert len(ck)<=1
json.dump(dict(schema="pico-timed-expert-export-v1",checkpoint=ck.pop() if ck else None,gesture_files=files),open(f"{out}/raw.json","w"),indent=2)
print("labelled recordings:",len(files))
PY
exit $fail
