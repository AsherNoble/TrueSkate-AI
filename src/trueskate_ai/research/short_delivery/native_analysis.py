"""Summarize buffered UIKit batches, keeping delivery and callback clocks separate.

The receipts must explicitly bind each frozen request to a unique logger batch.
No video pixels or glow enter input-delivery measurements. Linear resampling is
an analysis assumption; native samples and same-timestamp conflicts are retained.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def summary(values):
    a=np.asarray(values,dtype=float)
    if not len(a): return dict(n=0)
    return dict(n=len(a),median=float(np.median(a)),mean=float(np.mean(a)),
        sd_population=float(np.std(a)),min=float(np.min(a)),max=float(np.max(a)),
        p05=float(np.quantile(a,.05)),p95=float(np.quantile(a,.95)))


def read_batches(log):
    header=None; batches={}; current=None
    for n,line in enumerate(Path(log).read_text().splitlines(),1):
        row=json.loads(line)
        if row.get("kind")=="launch":
            if header is not None: raise ValueError("one app launch per input log required")
            header=row
        elif row.get("kind")=="batch":
            current=row["batch"]
            if current in batches: raise ValueError("duplicate batch")
            batches[current]=dict(marker=row,events=[])
        else:
            if current is None: raise ValueError(f"sample before batch at line {n}")
            batches[current]["events"].append(row)
    if not header or header.get("schema")!="physical-touch-v1":
        raise ValueError("wrong/missing logger schema")
    if [header.get("w"),header.get("h")] != [414,896]:
        raise ValueError("wrong device geometry")
    return header,batches


def measure(events,path):
    native=[e for e in events if e["kind"]=="T"]
    begins=[e for e in native if e["phase"]=="B"]
    ends=[e for e in native if e["phase"]=="E"]
    if len(begins)!=1 or len(ends)!=1 or any(e["phase"]=="C" for e in native):
        raise ValueError("requires one complete, uncancelled contact")
    begin,end=begins[0],ends[0]
    if end["ts"] < begin["ts"]: raise ValueError("negative duration")
    if len({e["tid"] for e in native})!=1: raise ValueError("multiple contacts")
    raw=[e for e in events if e["kind"] in ("T","C")]
    for e in raw:
        if not np.isfinite([e[k] for k in ("ts","now","x","y")]).all():
            raise ValueError("non-finite sample")
        if not begin["ts"]-1e-9 <= e["ts"] <= end["ts"]+1e-9:
            raise ValueError("sample outside B/E timestamp span")
    # T and coalesced arrays may repeat a sample. Do not inflate its weight.
    unique={(float(e["ts"]),float(e["x"]),float(e["y"])):e for e in raw}
    rows=sorted(unique)
    ts=np.asarray([r[0]-begin["ts"] for r in rows])
    xy=np.asarray([r[1:] for r in rows])
    conflicts=len(ts)-len(set(ts.tolist()))
    command=np.asarray(path["gesture"]["command_points"])*[414,896]
    times=np.asarray(path["gesture"]["times_ms"])/1000
    wanted=np.stack([np.interp(ts,times,command[:,k]) for k in range(2)],axis=1)
    deviations=np.linalg.norm(xy-wanted,axis=1)
    callback_age=[1000*(e["now"]-e["ts"]) for e in native]
    waypoints=[]
    for i,(point,time) in enumerate(zip(command,times)):
        distances=np.linalg.norm(xy-point,axis=1)
        near=np.flatnonzero(distances<=.5)
        closest=int(np.argmin(distances))
        waypoints.append(dict(index=i,command_time_ms=float(time*1000),
            nearest_observed_time_ms=float(ts[closest]*1000),
            nearest_distance_pt=float(distances[closest]),
            first_within_half_point_ms=float(ts[near[0]]*1000) if len(near) else None,
            last_within_half_point_ms=float(ts[near[-1]]*1000) if len(near) else None,
            interpretation="sampled occupancy only; holds/repeated coordinates are ambiguous"))
    result=dict(delivered_duration_ms=1000*(end["ts"]-begin["ts"]),
        requested_duration_ms=int(times[-1]*1000),
        release_error_ms=1000*(end["ts"]-begin["ts"]-times[-1]),
        callback_span_ms=1000*(end["now"]-begin["now"]),
        callback_minus_touch_timestamp_ms=summary(callback_age),
        start_error_pt=float(np.linalg.norm(np.array([begin["x"],begin["y"]])-command[0])),
        end_error_pt=float(np.linalg.norm(np.array([end["x"],end["y"]])-command[-1])),
        callback_count=len(native),unique_touch_samples=len(rows),coalesced_rows=len(raw)-len(native),
        same_timestamp_extra_positions=conflicts,
        sampled_command_deviation_pt=summary(deviations),waypoints=waypoints,
        touch_times_from_B_ms=(ts*1000).tolist(),positions_pt=xy.tolist(),
        display_callback_count=sum(e["kind"]=="D" for e in events),
        display_interpretation="CADisplayLink scheduling only; no measured photon onset")
    return result

