"""Short direct requests, ordered native batches and separate host/phone clocks."""
from collections import defaultdict
import numpy as np

from trueskate_ai.model1.trick.contract import Gesture
from trueskate_ai.model1.trick.sampling import POP, FLICK, PUSH, CATCH
from trueskate_ai.data.control_hitboxes import segment_is_safe
from .native_analysis import measure, summary


def patterns():
    values = []
    def add(name, points, durations, family):
        times = [0, *np.cumsum(durations).tolist()]
        quantized = [(int(x*414), int(y*896)) for x, y in points]
        normalized = [[x/414, y/896] for x, y in quantized]
        if any(not segment_is_safe(a, b) for a, b in zip(normalized, normalized[1:])):
            raise ValueError("diagnostic intersects protected control")
        try:
            Gesture(tuple(points), tuple(times), family)
            training = True
        except ValueError:
            training = False
        payload = {"gestures": [{"waypoints": [dict(x=quantized[0][0], y=quantized[0][1])]+[
            dict(x=q[0], y=q[1], duration_ms=d) for q, d in zip(quantized[1:], durations)]}]}
        values.append(dict(id=name, gesture=dict(command_points=normalized, times_ms=times),
                           payload=payload, training_contract=training, diagnostic_only=True))
    for ms in (25, 33, 40, 50, 75, 100):
        add(f"pop-{ms}", POP, [ms], "pop")
    for a, b in ((20, 20), (33, 33), (40, 40), (60, 40), (80, 60), (120, 100)):
        add(f"flick-{a}-{b}", FLICK, [a, b], "flick")
    for hold in (40, 100):
        add(f"hold-{hold}-flick", (FLICK[0], *FLICK), [hold, 60, 40], "flick")
    for ms in (150, 520):
        add(f"catch-{ms}", (CATCH, CATCH), [ms], "catch")
    add("push-130", PUSH, [130], "push")
    add("pop-200", POP, [200], "pop")
    add("flick-400", FLICK, [240, 160], "flick")
    add("flick-800", FLICK, [480, 320], "flick")
    return values


def requests():
    """Ten blocks, each bracketed by instrumented reference requests."""
    result = []
    for block in range(10):
        for phase in ("before", "patterns", "after"):
            paths = patterns() if phase == "patterns" else [next(p for p in patterns() if p["id"] == "pop-200")]
            for path in paths:
                result.append(dict(request_id=f"b{block:02}-{phase}-{path['id']}", block=block,
                                   reference=phase != "patterns", **path))
    return result


def bind(receipts, header, batches, *, tolerance_s=.05):
    """Ordered matching is admitted only with bracketing phone-clock reference events.

    Direct submission time stays None. Host receipts are not phone timestamps.
    Reference WDA request windows bound host monotonic receipt windows; native reference
    begins must also fall inside their instrumented submission/completion windows.
    Extra/missing batches invalidate binding; never silently shift subsequent requests.
    """
    order = sorted(batches)
    if len(order) != len(receipts):
        raise ValueError("missing/extra native batches: reconcile before analysis")
    begins, offsets = [], []
    for receipt, number in zip(receipts, order):
        events = batches[number]["events"]
        begin = [e for e in events if e.get("kind") == "T" and e.get("phase") == "B"]
        if len(begin) != 1:
            raise ValueError("batch must have one begin")
        begins.append(begin[0]["ts"])
        if receipt["reference"]:
            submitted = receipt["wda"]["submitted_to_ios"]["monotonic_s"]
            completed = receipt["wda"]["ios_completion_callback"]["monotonic_s"]
            if not submitted-tolerance_s <= begins[-1] <= completed+tolerance_s:
                raise ValueError("native reference outside instrumented monotonic submission window")
            # Bound clock offset using the whole host RPC, without treating its
            # Appium/network latency as phone clock skew.
            offsets.append((receipt["block"],
                receipt["wda"]["request_finished"]["monotonic_s"]-receipt["host_return_monotonic_s"],
                receipt["wda"]["request_entered"]["monotonic_s"]-receipt["host_start_monotonic_s"]))
    bound = []
    for receipt, number, began in zip(receipts, order, begins):
        refs = [o for o in offsets if o[0] == receipt["block"]]
        if len(refs) != 2:
            raise ValueError("two reference clocks per block required")
        offset_lower, offset_upper = max(o[1] for o in refs), min(o[2] for o in refs)
        if offset_lower > offset_upper+tolerance_s:
            raise ValueError("reference clock offset bounds disagree")
        lower = receipt["host_start_monotonic_s"]+offset_lower-tolerance_s
        upper = receipt["host_return_monotonic_s"]+offset_upper+tolerance_s
        if not lower <= began <= upper:
            raise ValueError("ordered batch outside calibrated receipt window")
        bound.append(dict(receipt, log_batch=number, native_begin_timestamp_s=began, native_begin_epoch_s=None,
                          host_to_wda_monotonic_offset_bounds_s=[offset_lower,offset_upper],
                          direct_submission_epoch_s=None if not receipt["reference"] else
                          receipt["wda"]["submitted_to_ios"]["epoch_s"]))
    return bound


def analyze(receipts, header, batches):
    bound = bind(receipts, header, batches)
    rows, groups = [], defaultdict(list)
    for receipt in bound:
        batch = batches[receipt["log_batch"]]
        row = dict(request_id=receipt["request_id"], pattern=receipt["id"], reference=receipt["reference"])
        try:
            if batch["marker"].get("overflow") or batch["marker"].get("reason") != "release":
                raise ValueError("overflow/cancelled/incomplete batch")
            value = measure(batch["events"], receipt)
            points = np.asarray(value["positions_pt"])/[414, 896]
            targets = np.asarray(receipt["gesture"]["command_points"])
            distances = np.linalg.norm(points[:, None]-targets[None], axis=-1).min(0)
            row.update(accepted=True, **value, corner_endpoint_error=distances.tolist(),
                       sparse_hold=bool(len(points) <= 2 and np.all(targets == targets[0])))
        except ValueError as exc:
            row.update(accepted=False, error=str(exc))
        rows.append(row)
        if not receipt["reference"]:
            groups[receipt["id"]].append(row)
    result = {}
    for name, items in groups.items():
        valid = [r for r in items if r["accepted"]]
        conflict_free = [r for r in valid if not r["same_timestamp_extra_positions"]]
        repeat = None
        if len(conflict_free) > 1:
            end = min(r["delivered_duration_ms"] for r in conflict_free)
            grid = np.arange(0, end+1e-7)
            profiles = np.asarray([np.stack([np.interp(grid, r["touch_times_from_B_ms"],
                        np.asarray(r["positions_pt"])[:, k]) for k in (0, 1)], -1)/[414, 896]
                        for r in conflict_free])
            repeat = float(np.linalg.norm(profiles-np.median(profiles, axis=0), axis=-1).max())
        result[name] = dict(attempts=len(items), complete=len(valid),
            missing_or_invalid=len(items)-len(valid), repeat_worst_normalized=repeat,
            duration_distortion_ms=summary([r["release_error_ms"] for r in valid]),
            worst_corner_endpoint_error=max((max(r["corner_endpoint_error"]) for r in valid), default=None),
            sparse_holds=sum(r["sparse_hold"] for r in valid))
    failures = []
    for name in ("pop-75", "flick-60-40"):
        group = result.get(name, {})
        if (group.get("complete") != 10 or group.get("repeat_worst_normalized") is None
                or group["repeat_worst_normalized"] > .02
                or group.get("worst_corner_endpoint_error", 1.) > .02):
            failures.append(name)
    bases=[r["wda"]["request_entered"]["epoch_s"]-r["wda"]["request_entered"]["monotonic_s"]
           for r in receipts if r["reference"]]
    return dict(rows=rows, groups=result, bindings=[{k:r[k] for k in (
                    "request_id", "log_batch", "native_begin_timestamp_s", "native_begin_epoch_s",
                    "host_to_wda_monotonic_offset_bounds_s", "direct_submission_epoch_s")} for r in bound],
                diagnose_before_bulk=failures,
                reference_epoch_base_span_s=max(bases)-min(bases),
                binding_clock="monotonic reference windows; wall-clock adjustments excluded",
                limitations=["helper delivery is not True Skate ground truth",
                              "repeat profiles interpolate sparse native samples",
                              "stationary holds can have only begin/end samples",
                              "direct submission timestamp unavailable"])
