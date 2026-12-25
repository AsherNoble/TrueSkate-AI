"""Inventory human footage: ffprobe metadata + sha256 + packet-timing stats. Writes JSONL then CSV."""
import csv, hashlib, json, subprocess, sys, statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC = Path(sys.argv[1]); OUT = Path(sys.argv[2])
VIDEXT = {".mp4", ".mov", ".m4v"}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(8 << 20): h.update(b)
    return h.hexdigest()

def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(p)],
                       capture_output=True, text=True)
    return json.loads(r.stdout or "{}")

def pkt_times(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                        "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    ts = sorted(float(x) for x in r.stdout.split() if x.strip() not in ("", "N/A"))
    return ts

def one(p):
    j = probe(p); fmt = j.get("format", {}); vs = [s for s in j.get("streams", []) if s.get("codec_type") == "video"]
    v = vs[0] if vs else {}
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd: rot = int(sd["rotation"])
    if "rotate" in (v.get("tags") or {}): rot = int(v["tags"]["rotate"])
    ts = pkt_times(p)
    d = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    rec = dict(file=p.name, size_bytes=p.stat().st_size, sha256=sha(p),
               duration_s=float(fmt.get("duration", 0) or 0), codec=v.get("codec_name"),
               width=v.get("width"), height=v.get("height"), rotation=rot,
               avg_fps=round(eval(v.get("avg_frame_rate", "0/1")) if v.get("avg_frame_rate", "0/0") != "0/0" else 0, 3),
               r_fps=v.get("r_frame_rate"), nb_frames=len(ts),
               dt_median_ms=round(statistics.median(d) * 1000, 2) if d else None,
               dt_p05_ms=round(sorted(d)[len(d) // 20] * 1000, 2) if d else None,
               dt_p95_ms=round(sorted(d)[len(d) * 19 // 20] * 1000, 2) if d else None,
               dt_max_ms=round(max(d) * 1000, 1) if d else None,
               creation_time=(fmt.get("tags") or {}).get("creation_time") or (v.get("tags") or {}).get("creation_time"),
               encoder=(fmt.get("tags") or {}).get("encoder") or (v.get("tags") or {}).get("encoder"),
               handler=(v.get("tags") or {}).get("handler_name"),
               major_brand=(fmt.get("tags") or {}).get("major_brand"),
               apple_software=(fmt.get("tags") or {}).get("com.apple.quicktime.software"),
               apple_model=(fmt.get("tags") or {}).get("com.apple.quicktime.model"),
               has_audio=any(s.get("codec_type") == "audio" for s in j.get("streams", [])),
               bitrate=int(fmt.get("bit_rate", 0) or 0))
    print(rec["file"], rec["duration_s"], flush=True)
    return rec

files = sorted(p for p in SRC.iterdir() if p.suffix.lower() in VIDEXT)
with ThreadPoolExecutor(6) as ex: recs = list(ex.map(one, files))
(OUT / "inventory.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
with open(OUT / "inventory.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)
print("DONE", len(recs))
