"""Measure the XR2 input-coordinate mapping on each side of the hardware Zoom gesture."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .analyze import PHONE_XY_TOLERANCE, delta_ms, phone_contacts
from .clock_envelope import fit, phone_exchanges, read_lines, usb_exchanges
from .export_game_labels import load, source_contacts
from .overlap_motion import ZOOM, build


def summarize(points):
    if len(points) != 4:
        raise ValueError("expected four independent solo points per measurement")
    src = np.array([row["usb_xy"] for row in points])
    observed = np.array([row["phone_xy"] for row in points])
    design = np.column_stack((src, np.ones(len(points))))
    transform, _, rank, _ = np.linalg.lstsq(design, observed, rcond=None)
    if rank != 3:
        raise ValueError("point set cannot determine a two-dimensional affine map")
    return dict(points=points, affine_output_rows=transform.T.tolist(),
                maximum_fit_error=float(np.linalg.norm(design @ transform - observed, axis=1).max()),
                maximum_identity_error=max(p["max_identity_error"] for p in points),
                identity_within_receiver_tolerance=all(
                    p["max_identity_error"] <= PHONE_XY_TOLERANCE for p in points))


def score(folder):
    plan = load(folder / "plan.json")
    if plan != build(ZOOM):
        raise ValueError("expected the bounded hardware Zoom double-tap plan")
    observed = read_lines(folder / "phone.jsonl")
    if {(r["width"], r["height"]) for r in observed if r.get("kind") == "geometry"} != {(414, 896)}:
        raise ValueError("invalid XR2 view dimensions")
    if any(r.get("touch_type") != 0 for r in observed if r.get("kind") == "touch"):
        raise ValueError("unexpected touch source")
    pc = fit(phone_exchanges(folder / "phone-clock.jsonl"))
    bc = fit(usb_exchanges([folder / "clock-preflight.json", folder / "clock-postflight.json"]))
    events = phone_contacts(observed, {})
    rows = {"before": [], "after": []}
    used = set()
    for c in source_contacts(load(folder / "receipts.json"), plan):
        tag = c["gesture"]["condition"]
        if tag not in rows:
            continue
        _, down, x, y = c["path"][0]
        candidates = []
        for key, trace in events.items():
            d0, d1 = delta_ms(pc, bc, trace[0]["sample_uptime_s"], down)
            u0, u1 = delta_ms(pc, bc, trace[-1]["sample_uptime_s"], c["lift"][1])
            if max(d0, u0) <= 100 and min(d1, u1) >= -100 and key not in used:
                candidates.append((key, trace))
        if len(candidates) != 1:
            raise ValueError(f"expected one completed phone contact near {tag} press and lift")
        key, trace = candidates[0]
        used.add(key)
        xy = (x / 10000, y / 10000)
        pts = [(r["x"], r["y"]) for r in trace]
        rows[tag].append(dict(gesture=c["gesture"]["gesture_id"], phone_id=key, usb_xy=xy,
                              phone_xy=np.mean(pts, axis=0).tolist(),
                              max_identity_error=max(math.dist(xy, p) for p in pts)))
    return {name: summarize(pts) for name, pts in rows.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(score(parser.parse_args().folder), indent=2))
