"""Break down validation errors on executed contacts and geometrically identifiable overlaps."""
from collections import Counter, defaultdict

import numpy as np
from trueskate_ai.collection.skateboards import condition

from .timed_contacts import STEP_US, sample_states


def speed_band(contact):
    """4 normalized units/s covers the 2% spatial budget in the 5 ms time budget."""
    if contact["track"] == 2:
        return "spin"
    samples = np.asarray([*contact["samples"], [contact["up_us"], *contact["lift_xy"]]])
    distance = np.linalg.norm(np.diff(samples[:, 1:], axis=0), axis=1)
    speeds = distance * 1e6 / np.diff(samples[:, 0])
    peak = speeds.max()
    if peak == 0:
        return "stationary"
    return "peak_at_most_4_units_per_s" if peak <= 4 else "peak_over_4_units_per_s"


def layouts(contact, others, names=("index", "middle", "spin")):
    """Each distinct simultaneous contact combination traversed by this stroke."""
    down, up = contact["down_us"], contact["up_us"]
    overlapping = [c for c in others if c["down_us"] < up and c["up_us"] > down]
    starts = {max(down, c["down_us"]) for c in overlapping}
    starts.update(c["up_us"] for c in overlapping if down <= c["up_us"] < up)
    return {"+".join(names[k] for k in sorted(c["track"] for c in overlapping
                                             if c["down_us"] <= time < c["up_us"]))
            for time in starts}


def overlap_identity(labels, predictions, ticks):
    """Count identifiable correct/reversed assignments on the original 2 ms grid."""
    counts = Counter()
    if not (all(labels["roles_known"]) or labels.get("fingers") == "unnamed"):
        return counts
    # A new reference or predicted contact starts a new identity comparison,
    # even when both fingers lift and re-press between adjacent samples.
    owners = np.full((len(ticks), 4), -1, dtype=np.int64)
    for source, contacts in enumerate((labels["contacts"], predictions)):
        for ident, contact in enumerate(contacts):
            k = contact["track"]
            if k == 2:
                continue
            down, up = contact["down_us"], contact["up_us"]
            if source == 0:
                down = contact.get("down_interval_us", (down, down))[1]
                up = contact.get("up_interval_us", (up, up))[0]
            a, b = np.searchsorted(ticks, [down, up])
            owners[a:b, source * 2 + k] = ident
    reference_pair = (owners[:, :2] >= 0).all(axis=1)
    counts["reference_overlap_bins"] += int(reference_pair.sum())
    both = reference_pair & (owners[:, 2:] >= 0).all(axis=1)
    idx = np.flatnonzero(both)
    if not len(idx):
        return counts
    counts["both_predicted_active_bins"] += len(idx)
    def coordinates(contacts):
        state = sample_states({"contacts": contacts}, ticks[idx])
        return state[:, [1, 2, 4, 5]].reshape(-1, 2, 2)
    reference = coordinates(labels["contacts"])
    predicted = coordinates(predictions)
    direct = (np.linalg.norm(reference - predicted, axis=2) <= .02).all(axis=1)
    reverse = (np.linalg.norm(reference - predicted[:, ::-1], axis=2) <= .02).all(axis=1)
    known = direct ^ reverse
    counts["identifiable_bins"] += int(known.sum())
    counts["reversed_bins"] += int((known & reverse).sum())
    # Ignore unresolved points at a path crossing, but never infer an identity
    # change across a lift. Complete contact IDs identify each continuous pair.
    previous = {}
    for i in np.flatnonzero(known):
        pair = tuple(owners[idx[i]])
        if pair in previous and previous[pair] != reverse[i]:
            counts["assignment_changes_within_overlap"] += 1
        previous[pair] = reverse[i]
    return counts


class ContactBreakdown:
    def __init__(self):
        self.groups = defaultdict(list)
        self.identity = Counter()

    def add(self, row, labels, predictions, ticks, matched, frame_times):
        first, last = int(ticks[0]), int(ticks[-1]) + STEP_US
        self.identity.update(overlap_identity(labels, predictions, ticks))
        for contact in labels["contacts"]:
            k = contact["track"]
            if not labels["tracks_known"][k] or not first <= contact["down_us"] < contact["up_us"] <= last:
                continue
            result = matched.get((k, contact["down_us"]))
            ambiguous = []
            for edge in ("down", "up"):
                stamp = contact[edge+"_us"]
                lo, hi = contact.get(edge+"_interval_us", (stamp, stamp))
                frame = np.searchsorted(frame_times, lo, side="left")
                ambiguous.append(lo < hi and frame < len(frame_times) and frame_times[frame] <= hi)
            identity = condition(row)
            dimension, value = next(iter(identity.items()))
            strata = [("park", row["park"]), (dimension, str(value)), ("speed", speed_band(contact))]
            if all(labels["tracks_known"]) and labels.get("fingers") == "unnamed":
                strata.extend(("layout", name) for name in
                              layouts(contact, labels["contacts"], ("first", "second", "spin")))
            elif all(labels["tracks_known"]) and all(labels["roles_known"]):
                strata.extend(("layout", name) for name in layouts(contact, labels["contacts"]))
            for key in strata:
                self.groups[key].append((result, ambiguous))

    def report(self):
        strata = defaultdict(dict)
        for (dimension, name), entries in sorted(self.groups.items()):
            results, ambiguity = zip(*entries)
            matches = [r for r in results if r is not None]
            errors = [r[1] for r in matches]
            strata[dimension][name] = dict(reference=len(results), matched=len(matches),
                missed=len(results)-len(matches), strict_pass=sum(int(r[0]) for r in matches),
                frame_order_ambiguous_down_lift=np.sum(ambiguity,axis=0).astype(int).tolist(),
                p90_down_us_lift_us_xy=np.quantile(errors,.9,axis=0).tolist() if errors else None)
        keys = ("reference_overlap_bins", "both_predicted_active_bins", "identifiable_bins",
                "reversed_bins", "assignment_changes_within_overlap")
        return dict(reference_contact_breakdown=dict(strata),
                    two_finger_identity={key: int(self.identity[key]) for key in keys})


def finger_report(rows):
    """Was the right finger chosen? Only the operator's own labels are scored."""
    report = {}
    for k, finger in enumerate(("index", "middle")):
        mine = [r for r in rows if r["finger"] == finger]
        found = [r for r in mine if r["chosen"] is not None]
        right = sum(r["chosen"] == k for r in found)
        report[finger] = dict(labelled=len(mine), found=len(found), right=right, wrong=len(found)-right,
                              accuracy=right/len(found) if found else None,
                              distinct_touches=len({r["touch"] for r in mine}))
    scores = [report[f]["accuracy"] for f in report]
    report["balanced_accuracy"] = sum(scores)/2 if None not in scores else None
    # Nothing teaches a finger here; a lopsided split shows the model drifting to one.
    for name, wanted in (("random", True), ("other_undefined", False)):
        free = [r for r in rows if r["finger"] == "undefined" and (r["reason"] == "random") == wanted]
        report[name+"_chosen"] = dict(index=sum(r["chosen"] == 0 for r in free),
                                      middle=sum(r["chosen"] == 1 for r in free),
                                      missed=sum(r["chosen"] is None for r in free))
    report["reported_on_both"] = sum(r["both"] for r in rows)
    return report
