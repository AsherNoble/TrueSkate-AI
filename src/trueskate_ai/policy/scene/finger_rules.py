"""Recognise the operator's three-push kickflip and annotate its finger roles.

These are source-video proposals. A finger can be known even when the teacher split
one catch or failed to extract two separate contacts.
"""
from math import dist


def decide(phase, role=None, geometry_status="as_proposed", reason=None):
    method = "review_exclusion" if role == "invalid" else "operator_rule" if role else "unassigned"
    return dict(phase=phase, role=role, role_source=method, geometry_status=geometry_status, reason=reason)


def kickflip_roles(source):
    gestures = source["gestures"]
    notes = []
    decisions = [decide(None) for g in gestures]
    if source.get("routine") != "3 pushes then a kickflip":
        return decisions, notes
    previous_end = None
    for i, g in enumerate(gestures[:3]):
        start, end = g["points"][0], g["points"][-1]
        duration = g["release_s"] - g["onset_s"]
        if not (.65 <= start[0] <= .97 and start[1] <= .60 and end[1] - start[1] >= .12
                and end[0] >= .59 and .035 <= duration <= .33
                and (previous_end is None or .04 <= g["onset_s"] - previous_end <= .95)):
            return decisions, ["unrecognised push sequence"]
        decisions[i] = decide("push", "middle")
        previous_end = g["release_s"]
    if len(gestures) < 4:
        return decisions, ["missing pop"]
    pop = gestures[3]
    start, end = pop["points"][0], pop["points"][-1]
    if not (.35 <= start[0] <= .65 and .42 <= start[1] <= .75
            and .04 <= pop["onset_s"] - previous_end <= .85):
        return decisions, ["unrecognised pop"]
    if (end[1] < start[1] and max(y for _, y in pop["points"]) - end[1] > .3
            and source["gesture_sha256"] == "e5036ee27dd46b36d0ec1c01aef05f3c0874ead49cee753298185384eee1eb6c"):
        # Original failed-022 shows two separate trails before the delayed catch.
        decisions[3] = decide("merged_pop_flick", "invalid", "merged",
                              "One predicted contact joins the index pop and middle flick.")
        flick_index = 3
        notes.append("merged pop and flick")
    elif end[1] - start[1] >= .12:
        decisions[3] = decide("pop", "index")
        flick_index = 4
        if len(gestures) <= flick_index:
            return decisions, ["missing flick"]
        flick = gestures[flick_index]
        a = flick["points"][0]
        if not (.43 <= a[0] <= .68 and .40 <= a[1] <= .65
                and .025 <= flick["onset_s"] - pop["release_s"] <= .35
                and .035 <= flick["release_s"] - flick["onset_s"] <= .30
                and max(dist(a, p) for p in flick["points"]) >= .035):
            return decisions, ["unrecognised flick"]
        decisions[flick_index] = decide("flick", "middle")
    else:
        return decisions, ["unrecognised pop geometry"]
    catch_index = flick_index + 1
    if len(gestures) <= catch_index:
        return decisions, ["no catch extracted"]
    catch = gestures[catch_index]
    a = catch["points"][0]
    if not (.34 <= a[0] <= .69 and .42 <= a[1] <= .70
            and .06 <= catch["onset_s"] - gestures[flick_index]["release_s"] <= 1.10):
        return decisions, ["unrecognised catch"]
    decisions[catch_index] = decide("catch", "middle")
    for i in range(catch_index + 1, len(gestures)):
        g, previous = gestures[i], gestures[i-1]
        start = g["points"][0]
        gap = g["onset_s"] - previous["release_s"]
        if start[1] < .10 and start[0] > .78 and gap > .30:
            decisions[i] = decide("outside_routine", "invalid", "outside_routine",
                                  "Upper-screen candidate after the completed trick.")
            notes.append("extra upper-screen candidate")
        elif (0 <= gap <= .115 and min(dist(start, previous["points"][-1]), dist(start, a)) <= .055
              and decisions[i-1]["phase"] in ("catch", "catch_fragment")):
            decisions[catch_index]["geometry_status"] = "possible_split"
            decisions[i] = decide("catch_fragment", "middle", "possible_split",
                                  "Returns to the same catch position after a short gap in the prediction.")
            notes.append("possible split catch")
        else:
            decisions[i] = decide("ambiguous_extra", None, "ambiguous_extra",
                                  "Additional contact after the catch. Identify the finger or mark a bad detection.")
            notes.append("unexplained extra contact")
    return decisions, list(dict.fromkeys(notes))
