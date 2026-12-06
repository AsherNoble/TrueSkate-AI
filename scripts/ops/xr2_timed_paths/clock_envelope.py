"""Bound affine device-to-rig-monotonic mappings with four-timestamp exchanges."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np


def read_lines(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def usb_exchanges(paths, *, expected_boot=None):
    from trueskate_ai.control import pico_link_protocol as link
    rows = []
    boots = set()
    for path in paths:
        payload = json.loads(path.read_text())
        if payload["summary"]["status"] != "passed":
            raise ValueError(f"failed disarmed clock probe {path.name}")
        received = {r["seq"]: r["clock"] for r in payload["replies"]}
        rec = link.Receiver()
        for msg in rec.feed(path.with_suffix(".bin").read_bytes()):
            if msg.error:
                raise ValueError(f"malformed serial clock probe {path.name}")
            m = msg.message
            if m.kind != link.Type.PONG:
                continue
            boots.add(m.boot_challenge)
            c = received.pop(m.seq)
            h4 = c["measured_at_host_us"]
            if h4 + c["minimum_offset_us"] != m.device_tx_us or c["maximum_offset_us"] != m.device_rx_us - m.host_tx_us:
                raise ValueError("PONG and host log disagree")
            h1, d2, d3, h4 = (v / 1e6 for v in (m.host_tx_us, m.device_rx_us, m.device_tx_us, h4))
            rows.append((h1, d2, d3, h4, (m.seq-2) % 5 == 2))
        if received:
            raise ValueError("missing raw serial exchanges")
    if len(boots)!=1 or (expected_boot is not None and boots!={expected_boot}):
        raise ValueError("disarmed clock probes span multiple board boot generations")
    return rows


def phone_exchanges(path):
    return [(r["host_send_s"], r["phone_receive_s"], r["phone_send_s"],
             r["host_receive_s"], bool(r["holdout"])) for r in read_lines(path) if not r.get("timeout")]


@dataclass
class Clock:
    # Host(D)=host_origin+(D-device_origin)+a+b*(D-device_origin).
    d0: float
    h0: float
    vertices: np.ndarray
    support: tuple
    metrics: dict
    event_pad: float = 0.0

    def bounds(self, device):
        x = device - self.d0
        values = self.h0 + x + self.vertices[:,0] + self.vertices[:,1]*x
        return np.array([values.min()-self.event_pad, values.max()+self.event_pad])

    def bounds_many(self, device):
        """Exactly the scalar affine vertex operations, broadcast over device times."""
        x = np.asarray(device)[...,None] - self.d0
        values = self.h0 + x + self.vertices[:,0] + self.vertices[:,1]*x
        return np.stack((values.min(axis=-1)-self.event_pad,
                         values.max(axis=-1)+self.event_pad),axis=-1)


    def inverse(self, host):
        values = self.d0 + (host - self.h0 - self.vertices[:,0]) / (1+self.vertices[:,1])
        return np.array([values.min(), values.max()])

    def covers(self, device):
        return self.support[0] <= device <= self.support[1]


def clip_halfplane(poly, x, y, c):
    out = []
    previous = poly[-1]
    step = lambda v: x*v[0]+y*v[1]-c
    vs = step(previous)
    for current in poly:
        vt = step(current)
        if (vt <= 0) != (vs <= 0):
            ratio = vs / (vs-vt)
            out.append(previous + ratio*(current-previous))
        if vt <= 0:
            out.append(current)
        previous, vs = current, vt
    return out


def fit(rows):
    train = np.asarray([r[:4] for r in rows if not r[-1]], dtype=float)
    test = np.asarray([r[:4] for r in rows if r[-1]], dtype=float)
    if len(train) < 2 or not len(test):
        raise ValueError("independent clock-fit and check exchanges required")
    if any(not np.isfinite(r[:4]).all() or r[0] > r[3] or r[1] > r[2] for r in rows):
        raise ValueError("invalid four-timestamp clock exchange")
    d0, h0 = train[0,1], train[0,0]
    lo_x, hi_x = train[:,1]-d0, train[:,2]-d0
    lo_y, hi_y = train[:,0]-h0-lo_x, train[:,3]-h0-hi_x
    # Lower(y_l - b*x_l) <= upper(y_u - b*x_u) for every pair.
    dx = hi_x[None,:] - lo_x[:,None]
    dy = hi_y[None,:] - lo_y[:,None]
    if not np.any(dx<0) or not np.any(dx>0) or np.any((dx==0) & (dy<0)):
        raise ValueError("clock offsets lack usable independent temporal span")
    bmin = float(np.max(dy[dx<0]/dx[dx<0]))
    bmax = float(np.min(dy[dx>0]/dx[dx>0]))
    if bmin <= -1 or bmin>bmax:
        raise ValueError("no usable positive affine clock consistent with exchanges")
    amin = min(lo_y[0] - b*lo_x[0] for b in (bmin,bmax)) - 1
    amax = max(hi_y[0] - b*hi_x[0] for b in (bmin,bmax)) + 1
    poly = [np.array(p) for p in ((amin,bmin),(amin,bmax),(amax,bmax),(amax,bmin))]
    for xl, yl, xu, yu in zip(lo_x, lo_y, hi_x, hi_y):
        poly = clip_halfplane(poly, -1,-xl,-yl)
        if poly:
            poly = clip_halfplane(poly,1,xu,yu)
        if not poly:
            raise ValueError("clock exchange timing has no feasible affine map")
    vertices = np.array(poly)
    # Score a single feasible central line on withheld timestamp exchanges.
    ac,bc = vertices.mean(axis=0)
    H = lambda t: h0+(t-d0)*(1+bc)+ac
    misses = [max(0., h1-H(d2), H(d3)-h4) for h1,d2,d3,h4 in test]
    metrics = dict(fit_exchanges=len(train), heldout_exchanges=len(test),
                   heldout_centerline_max_violation_ms=1000*max(misses),
                   slope_ppm=[1e6*bmin, 1e6*bmax],
                   fit_device_support_s=[float(min(train[:,1])), float(max(train[:,2]))])
    return Clock(d0,h0,vertices,metrics["fit_device_support_s"],metrics)
