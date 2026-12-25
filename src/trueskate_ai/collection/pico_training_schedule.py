"""Plan an XR2 timely labelled capture without touching the phone or opening a serial port."""
from collections import Counter
import math
import random

from trueskate_ai.collection.pico_gestures import FAMILIES, sample_gesture
from trueskate_ai.control import pico_timed_path as timed
from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.data.control_hitboxes import (SPIN_TAP_JITTER_VERSION, SPIN_TAP_REGION_HID,
                                                 CONTROL_SAFETY_MARGIN_POINTS, segment_is_safe, spin_tap_point)

SCHEMA = 'pico-training-schedule-v2'
BOARD_PHASE_US = 942
DURATION_MS = 52_000
TRAINING_INTERVALS = ((6_700, 22_650), (29_050, 45_000))
COMPACT_PROFILE = 'compact-42s'
COMPACT_DURATION_MS = 42_000
COMPACT_INTERVALS = ((6_700, 17_650), (24_050, 35_000))
ASYMMETRIC_PROFILE = 'compact-42s-asymmetric-smoke'
ASYMMETRIC_INTERVALS = ((6_700, 20_700), (27_100, 35_000))
CONTINUOUS_PROFILE = 'compact-42s-continuous-stock-v1'
CONTINUOUS_INTERVALS = ((700,41_300),)
COMPACT_PROFILES = {COMPACT_PROFILE: COMPACT_INTERVALS, ASYMMETRIC_PROFILE: ASYMMETRIC_INTERVALS,
                    CONTINUOUS_PROFILE: CONTINUOUS_INTERVALS}
# Longer continuous stock plans for 2- and 3-minute native recordings (explore
# smoke 2026-12-08). profile -> (duration_ms, intervals, recording_s, sequences).
# Same sequence density as the 42 s plan (10 sequences per 40.6 s), 50:50 mix.
# The 95 s profile is the two-minute default: in the campaign the in-recording
# setup took 13.4-14.1 s, which leaves 100 s plans under 1 s of the 4 s reserve.
# The 155 s profile is the three-minute one (operator, 2026-12-09) with the same
# 19.5 s setup allowance: 180 - 1.5 stop - 4 reserve - 155 = 19.5 s. The 160 s
# smoke profile leaves only 14.5 s and stays experimental.
LONG_CONTINUOUS_PROFILES = {
    'continuous-95s-stock-v1': (95_000, ((700, 94_300),), 120, 22),
    'continuous-100s-stock-v1': (100_000, ((700, 99_300),), 120, 24),
    'continuous-155s-stock-v1': (155_000, ((700, 154_300),), 180, 38),
    'continuous-160s-stock-v1': (160_000, ((700, 159_300),), 180, 40),
}
CONTINUOUS_PROFILES = {CONTINUOUS_PROFILE, *LONG_CONTINUOUS_PROFILES}
RECORDING_SECONDS = 60
# A board finger lifted for less than this before touching down again is not
# seen by the game: it draws one continuous path, so labels (two contacts)
# disagree with the screen. Round-3 audit clip 35: 10 ms merged; 30-35 ms
# gaps were seen (GESTURES.md, IDM-CLIP-AUDIT-R3-20261210). Builders reject it.
MIN_SAME_FINGER_GAP_MS = 25


def profile_duration_ms(profile):
    if profile in LONG_CONTINUOUS_PROFILES:
        return LONG_CONTINUOUS_PROFILES[profile][0]
    return COMPACT_DURATION_MS if profile in COMPACT_PROFILES else DURATION_MS


def recording_seconds(profile):
    """Native recorder length the plan was sized for (one minute unless a long profile)."""
    return LONG_CONTINUOUS_PROFILES[profile][2] if profile in LONG_CONTINUOUS_PROFILES else RECORDING_SECONDS

# All start differences across concurrently active contacts exceed the XR 120 ms stagger.
CONTACT_MIX = {'single': 0.40, 'dual': 0.30, 'finger-spin': 0.15, 'dual-spin': 0.15}
CONTACT_PROFILES = {
    'all': CONTACT_MIX,
    'two-active': {'single': 8/17, 'dual': 6/17, 'finger-spin': 3/17},
    'solo-board': {'single': 1.},
    'board-pair': {'single': 4/7, 'dual': 3/7},
}
REVIEWED_ROLE_SOURCES = ('manual', 'manual_pattern', 'operator_rule')
VARIANT_MIX = {'exact': .20, 'mild': .60, 'broad': .20}


def choose(rng, weights):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def end_ms(gesture):
    return gesture['onset_ms'] + gesture['times_ms'][-1]


def shifted(gestures, ms):
    return [dict(g, onset_ms=round(g['onset_ms'] + ms, 3)) for g in gestures]


def check_same_finger_gaps(gestures, *, report_step_us=None, board_phase_us=BOARD_PHASE_US,
                           min_gap_ms=MIN_SAME_FINGER_GAP_MS):
    """Reject a board finger (0/1) lifting for under ``min_gap_ms`` before its next contact.

    With ``report_step_us`` the physical down/lift report slots are checked
    (the 5 ms retime can shorten an authored gap by up to one report).
    """
    origin = 1_000_000 + board_phase_us
    def edge(ms):
        us = origin + round(ms * 1000)
        return us if report_step_us is None else timed._nearest_slot(us, report_step_us)
    last = {}
    for g in sorted(gestures, key=lambda g: g['onset_ms']):
        finger = g['finger']
        if finger not in (0, 1):
            continue
        down, up = edge(g['onset_ms']), edge(end_ms(g))
        if finger in last and down - last[finger] < min_gap_ms * 1000:
            raise ValueError(f'same finger lifts for under {min_gap_ms} ms between contacts')
        last[finger] = max(up, last.get(finger, up))


def check_geometry(gestures):
    """Validate full authored and HID-rounded paths including menu-control margins."""
    source = timed.prepare_gestures(gestures)
    for g, exact in zip(gestures, source):
        if g['finger'] == 2:
            continue
        points = list(zip(g['xs'], g['ys']))
        quantized = [(x/10000, y/10000) for x, y in exact.xy]
        if any(not segment_is_safe(a, b) for path in (points, quantized)
               for a, b in zip(path, path[1:])):
            raise ValueError('protected control margin')
    for i, g in enumerate(gestures):
        for other in gestures[i+1:]:
            if (other['finger'] != g['finger'] and
                    min(end_ms(g), end_ms(other)) > max(g['onset_ms'], other['onset_ms']) and
                    abs(g['onset_ms']-other['onset_ms']) < 122):
                raise ValueError('overlapping downs need a 120 ms stagger after grid rounding')
    return source


def preflight(gestures, duration_ms, *, report_step_us=timed.STEP_US):
    origin = 1_000_000 + BOARD_PHASE_US
    plan = timed.bind_gestures(check_geometry(gestures), origin, report_step_us=report_step_us)
    plan.preflight(origin, math.ceil(duration_ms * .06) + 7)
    if report_step_us != timed.STEP_US:
        # Check the actual physical edges, not just the authored stagger.
        edges = [(g.finger, timed._nearest_slot(origin + g.times[0], report_step_us),
                  timed._nearest_slot(origin + g.times[-1], report_step_us)) for g in plan.gestures]
        for i, (finger, start, stop) in enumerate(edges):
            for other, a, b in edges[i+1:]:
                if other != finger and min(stop, b) > max(start, a) and abs(start-a) < 120_000:
                    raise ValueError('physical overlapping downs need a 120 ms stagger')


MOVED = .03  # a board contact whose path is at least this long (normalised) moves
MIN_MOVING_SHARE = .4  # about two thirds of V3's board contacts move
MIN_CONTACTS = 20  # too few to judge below this


def path_length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def replay_movement(plans):
    """(moving, all) board contacts among the IDM-derived replays of these plans."""
    moving = total = 0
    for plan in plans:
        ids = {s.get('sequence_id') for s in plan['sequences'] if s.get('label_origin') == 'model1-prediction'}
        for g in plan.get('gestures', ()):
            if g['sequence_id'] in ids and g['finger'] < 2:
                total += 1
                moving += path_length(list(zip(g['xs'], g['ys']))) >= MOVED
    return moving, total


def check_replay_movement(moving, total, *, source_share=None):
    """Refuse a pool that replays the operator's moving gestures as near-still taps.

    Path-less V2 labels and a V3 filter that rejected moving paths both did this
    without any error (IDM-REPLAY-TAPS-20261225).
    """
    if total < MIN_CONTACTS:
        return
    floor = max(MIN_MOVING_SHARE, .75*(source_share or 0))
    if moving/total < floor:
        raise ValueError(f'only {moving} of {total} replayed board contacts move; expected at least {floor:.0%}')


def replay_shift_5ms(gestures, desired_shift_ms):
    """Place a complete 2 ms replay on the 5 ms grid by moving only its start."""
    # Three 60 Hz receiver ticks and ten 5 ms reports repeat every 50 ms.
    # Even shifts preserve every vertex's original phase on the 2 ms grid.
    first = min(g['onset_ms'] for g in gestures) + desired_shift_ms
    skip = 50 * (math.floor(first / 50) - 2)
    offsets = [0] + [sign * ms for ms in range(2, 26, 2) for sign in (-1, 1)]
    last_error = None
    for offset in offsets:
        local = shifted(gestures, desired_shift_ms + offset - skip)
        try:
            check_same_finger_gaps(local, report_step_us=5000)
            preflight(local, max(map(end_ms, local)), report_step_us=5000)
        except ValueError as exc:
            last_error = exc
        else:
            return desired_shift_ms + offset
    raise ValueError(f'complete replay cannot run on the 5 ms grid: {last_error}')


def check_contact_profile(gestures, profile):
    """Apply the physical contact constraints to both sampled and human paths."""
    if profile not in CONTACT_PROFILES:
        raise ValueError('unknown contact profile')
    if profile == 'all':
        return
    if profile == 'two-active':
        # A release at the next onset frees its slot on that same report.
        edges = [(g['onset_ms'], 1) for g in gestures] + [(end_ms(g), -1) for g in gestures]
        active = 0
        for _, delta in sorted(edges):
            active += delta
            if active > 2:
                raise ValueError('two-active schedule includes a third simultaneous contact')
        return
    if any(g['finger'] not in (0, 1) for g in gestures):
        raise ValueError('board-finger schedule includes a spin contact')
    if profile == 'solo-board':
        ordered = sorted(gestures, key=lambda g: g['onset_ms'])
        if any(end_ms(a) > b['onset_ms'] for a, b in zip(ordered, ordered[1:])):
            raise ValueError('solo-board schedule includes overlapping contacts')


def reviewed_role(role, provenance, geometry):
    return (role in ('index', 'middle') and provenance in REVIEWED_ROLE_SOURCES
            and geometry in ('original', 'as_proposed'))


def reviewed_parents(parents):
    """Select complete reviewed routines and original, contiguous reviewed excerpts."""
    selected = []
    for parent in parents:
        if parent.get('seed_geometry_status') == 'needs_geometry_review':
            continue
        unplayable = set(parent.get('unplayable_indices', []))
        eligible = {i for i, (role, detail) in enumerate(zip(parent['roles'], parent['role_details'], strict=True))
                    if i not in unplayable and reviewed_role(role, detail.get('role_source'),
                                                             detail.get('geometry_status'))}
        if parent['source_class'] != 'varied_play':
            if eligible and len(eligible) == len(parent['gestures']):
                selected.append(parent)
            continue
        groups = []
        for group in parent['source_groups']:
            if group['verdict'] not in ('usable', 'unchecked'):
                continue
            indices = []
            for i in group['indices']:
                if i not in eligible:
                    indices = []
                    continue
                if not indices or indices[-1] != i - 1:
                    indices = []
                    groups.append(dict(group, indices=indices))
                indices.append(i)
        if groups:
            selected.append(dict(parent, source_groups=groups))
    return selected


def _random_sequence(rng, layout):
    # Solo draws may use either programmable digit. Complex layouts retain independently
    # drawn geometry on both channels, with enough shared time for a real overlap.
    count = 2 if layout in ('dual', 'dual-spin') else 1
    fingers = rng.sample([0, 1], count)
    has_spin = layout.endswith('spin')
    gestures = []
    for i, finger in enumerate(fingers):
        family = choose(rng, FAMILIES)
        g = sample_gesture(rng, finger, family, dense=family == 'waypoints')
        g.update(onset_ms=i*140, role=('index', 'middle')[finger], role_source='programmed')
        if (count == 2 or has_spin) and g['times_ms'][-1] < 365 - g['onset_ms']:
            # Fast taps/short flicks stay in the solo stratum with the original speed.
            raise ValueError('requested contact layout needs longer overlap')
        gestures.append(g)
    if has_spin:
        onset = 140 * count
        duration = max(400., max(map(end_ms, gestures)) - onset + rng.randint(300, 600))
        gestures.append(dict(finger=2, family='spin', role='spin', role_source='programmed',
                             onset_ms=onset, times_ms=[0., duration], xs=[SPIN_POINT[0]]*2,
                             ys=[SPIN_POINT[1]]*2))
    return gestures, dict(origin='procedural', layout=layout)


def human_perturbation(rng, variation):
    """Draw one shared spatial and timing transform for a human-derived sequence."""
    severity = {'exact': 0., 'mild': 1., 'broad': 2.5}[variation]
    shift_x, shift_y = (rng.uniform(-.012, .012)*severity for _ in range(2))
    angle = rng.uniform(-.045, .045)*severity
    scale_x, scale_y, time_scale = (1 + rng.uniform(-.07, .07)*severity for _ in range(3))
    return dict(shift_x=shift_x, shift_y=shift_y, angle_rad=angle,
                scale_x=scale_x, scale_y=scale_y, time_scale=time_scale)


def transform_points(points, perturbation):
    x0, y0 = points[0]
    ca, sa = math.cos(perturbation['angle_rad']), math.sin(perturbation['angle_rad'])
    dx = [(x-x0)*perturbation['scale_x'] for x, y in points]
    dy = [(y-y0)*perturbation['scale_y'] for x, y in points]
    return ([x0+perturbation['shift_x']+x*ca-y*sa for x,y in zip(dx,dy)],
            [y0+perturbation['shift_y']+x*sa+y*ca for x,y in zip(dx,dy)])


def _human_sequence(rng, parent, variation, *, budget_ms=5000):
    complete = parent['gestures']
    if parent.get('seed_geometry_status') == 'needs_geometry_review':
        raise ValueError('operator flagged source geometry for review')
    if not complete:
        raise ValueError('empty or operator-invalid source')
    perturbation = human_perturbation(rng, variation)
    time_scale = perturbation['time_scale']
    # Draw whole strokes from one original episode. A bad or missing stroke
    # breaks the excerpt, as does a discontinuity in the operator's grouping.
    original_indices = list(range(len(complete)))
    group = None
    invalid = set(parent.get('unplayable_indices',[]))
    invalid.update(i for i,role in enumerate(parent['roles']) if role == 'invalid')
    if parent.get('source_class') == 'varied_play':
        groups = [g for g in parent['source_groups'] if g['indices'] and g['verdict'] in ('usable','unchecked')]
        if not groups:
            raise ValueError('no eligible human-reviewed or unchecked source episode')
        group = rng.choice(groups)
        source_indices = group['indices']
        start = rng.randrange(len(source_indices))
        original_indices = []
        max_contacts = rng.randint(2,8)
        for index in source_indices[start:start+max_contacts]:
            if index in invalid or (original_indices and index!=original_indices[-1]+1):
                break
            start_s = complete[source_indices[start]]['onset_s']
            last_ms = 1000*(complete[index]['onset_s']-start_s) + complete[index]['times_ms'][-1]
            if last_ms*time_scale > budget_ms:
                break
            original_indices.append(index)
    elif invalid:
        raise ValueError('empty or operator-invalid source')
    if not original_indices:
        raise ValueError('no complete original strokes in selected source interval')
    first_onset = complete[original_indices[0]]['onset_s']
    gestures = []
    for i in original_indices:
        original,role=complete[i],parent['roles'][i]
        detail = parent['role_details'][i] if 'role_details' in parent else {}
        finger = 1 if role == 'middle' else 0
        xs, ys = transform_points(original['points'], perturbation)
        gestures.append(dict(finger=finger, family='teacher-waypoints',
            role=role or 'unknown', role_source=detail.get('role_source','operator' if role in ('middle','index') else 'unassigned'),
            source_phase=detail.get('phase'), source_geometry_status=detail.get('geometry_status'),
            source_gesture_index=i, onset_ms=round((original['onset_s']-first_onset)*1000*time_scale, 3),
            source_onset_s=original['onset_s'],source_release_s=original['release_s'],
            times_ms=[round(t*time_scale, 3) for t in original['times_ms']],
            xs=xs, ys=ys))
    metadata = {k:v for k,v in parent.items() if k not in (
        'roles','role_details','gestures','source_groups','video_path','gesture_path','origin','unplayable_indices')}
    if group:
        metadata.update(source_episode_id=group['id'], source_group_verdict=group['verdict'],
                        source_group_boundaries_checked=group['boundaries_checked'],source_group_reviewer=group['reviewer'])
    metadata.update(source_gesture_indices=original_indices,source_start_s=first_onset,
                    source_end_s=complete[original_indices[-1]]['release_s'])
    return gestures, dict(metadata, origin='human-derived', variation=variation, perturbation=perturbation)


def training_intervals(duration_ms, timing_profile=None):
    if timing_profile in LONG_CONTINUOUS_PROFILES:
        expected, intervals, _, _ = LONG_CONTINUOUS_PROFILES[timing_profile]
        if duration_ms != expected:
            raise ValueError('unsupported training schedule duration')
        return intervals
    if duration_ms == DURATION_MS and timing_profile is None:
        return TRAINING_INTERVALS
    if duration_ms == COMPACT_DURATION_MS and (timing_profile is None or timing_profile in COMPACT_PROFILES):
        return COMPACT_PROFILES[timing_profile or COMPACT_PROFILE]
    raise ValueError('unsupported training schedule duration')


def calibration(duration_ms=DURATION_MS, timing_profile=None):
    # The independent stock proof uses same-run outside-game helper taps,
    # board/phone exchanges and actual native/display evidence, not these old
    # in-game straight sweeps. Only the explicit continuous profile omits them.
    intervals=training_intervals(duration_ms,timing_profile)
    if timing_profile in CONTINUOUS_PROFILES:
        return []
    # Keep the original 350 and 450 ms clearances after the two training blocks.
    first, second = intervals
    gestures = []
    for band, start in enumerate((550, first[1]+350, second[1]+450)):
        for i in range(6):
            a, b = (.29, .79) if i % 2 == 0 else (.79, .29)
            y = (.48, .62, .74)[i//2]
            gestures.append(dict(gesture_id=f'cal-{band}-{i}', sequence_id=f'cal-{band}-{i}',
                purpose='clock_check' if i in (1,4) else 'clock_fit', family='straight',
                finger=0, role='index', role_source='programmed', onset_ms=start+i*930,
                xs=[a,b], ys=[y,y], times_ms=[0., 400.]))
    return gestures


def forecast_windows(gestures, duration_ms=DURATION_MS, timing_profile=None):
    """Find disjoint nominal frame windows, with complete contacts and neutral edges.

    This only establishes space on the authored timeline. Actual admission requires
    the decoded PTS, independent alignment and every successful USB receipt.
    """
    intervals = training_intervals(duration_ms,timing_profile)
    selected = []
    for length in (600, 300, 120):
        for start in range(math.ceil(duration_ms * .06) - length + 1):
            stop = start + length
            left, right = start / .06, stop / .06
            if not any(lo <= left and right <= hi for lo, hi in intervals):
                continue
            if any(start < row['end_frame'] and stop > row['start_frame'] for row in selected):
                continue
            touched = [g for g in gestures if g['onset_ms'] < right and end_ms(g) > left]
            if not touched or any(g['purpose'] != 'training' or g['onset_ms'] < left + 5/.06
                                  or end_ms(g) > right - 5/.06 for g in touched):
                continue
            if length == 120 and len(touched) > 4:
                continue
            selected.append(dict(start_frame=start, end_frame=stop, frame_count=length))
            break
        else:
            raise ValueError(f'no disjoint {length}-frame nominal training window')
    return selected


def _sequence(rng, kind, config, parents, limit_ms, start_ms, rejections, contact_profile):
    variant = choose(rng, VARIANT_MIX) if kind == 'human-derived' else None
    if kind == 'human-derived':
        candidates = [p for p in parents if ('varied' if p.get('source_class')=='varied_play'
                                             else p['source_outcome']) == config]
        if not candidates:
            raise ValueError(f'no {config} human parents in this split')
    # Each retry keeps the requested provenance/layout. Rejected proposals are enumerated.
    for _ in range(200):
        parent = rng.choice(candidates) if kind == 'human-derived' else None
        try:
            if parent is None:
                contacts, metadata = _random_sequence(rng, config)
            else:
                contacts, metadata = _human_sequence(rng, parent, variant, budget_ms=limit_ms)
            if max(map(end_ms, contacts)) > limit_ms:
                raise ValueError('does not fit bounded sequence interval')
            check_contact_profile(contacts, contact_profile)
            check_same_finger_gaps(contacts)
            placed = shifted(contacts, start_ms)
            preflight(placed, max(map(end_ms, placed)))
        except ValueError as exc:
            reason = str(exc)
            source_id = parent['source_id'] if parent else config
            rejections[(kind, source_id, reason)] += 1
            continue
        return placed, metadata
    raise ValueError(f'unable to construct {kind}/{config} after preflight: {dict(rejections)}')


def jitter_spin_taps(gestures, rng):
    """Move every spin press to its own uniform point inside the inset spin hitbox.

    Returns new gesture dicts; the press stays stationary for its whole hold.
    """
    result = []
    for g in gestures:
        if g['finger'] == 2:
            x, y = spin_tap_point(rng)
            g = dict(g, xs=[x]*len(g['xs']), ys=[y]*len(g['ys']))
        result.append(g)
    return result


def spin_tap_metadata(seed_key):
    return dict(version=SPIN_TAP_JITTER_VERSION, rng_key=seed_key, region_hid=list(SPIN_TAP_REGION_HID),
                inset_points=CONTROL_SAFETY_MARGIN_POINTS)


def make_schedule(seed, split, parents, *, human_percent=20, reviewed_only=False, contact_profile='all',
                  allow_reviewed_routine_fallback=False, spin_jitter=False):
    if split not in ('train','validation','test') or any(p['split'] != split for p in parents):
        raise ValueError('parent split mismatch')
    if human_percent not in (0, 20, 50):
        raise ValueError('human-derived share must be 0, 20 or 50 percent')
    if contact_profile not in CONTACT_PROFILES:
        raise ValueError('unknown contact profile')
    if reviewed_only:
        parents = reviewed_parents(parents)
    fallback = (allow_reviewed_routine_fallback and reviewed_only and human_percent == 50
                and not any(p.get('source_class') == 'varied_play' for p in parents))
    if allow_reviewed_routine_fallback and not (reviewed_only and human_percent == 50):
        raise ValueError('routine fallback requires the reviewed-only 50:50 schedule')
    weights = CONTACT_PROFILES[contact_profile]
    rng = random.Random(f'pico-training-v2/{split}/{seed}')
    traces = calibration()
    sequences = []
    rejections = Counter()
    human_count = human_percent // 10
    layouts = list(weights)
    layouts.extend(choose(rng, weights) for _ in range(10-human_count-len(layouts)))
    rng.shuffle(layouts)
    if human_percent == 0:
        outcomes = []
        banks = [[("procedural", layout, 2000) for layout in layouts[i:i+5]] for i in (0,5)]
    elif human_percent == 20:
        # Retain the earlier pilot's RNG order, source identities and complete paths.
        secondary = ('varied','failed','nominal-success','failed','nominal-success')[seed % 5]
        outcomes = ['varied',secondary]
        rng.shuffle(outcomes)
        banks = [[('procedural', layout, 2000) for layout in layouts[i*4:i*4+4]]
                 + [('human-derived', outcomes[i], 5000)] for i in range(2)]
    else:
        # Each band keeps room for a whole routine. Shorter slots take consecutive
        # complete gestures from one varied recording, retaining their original gaps.
        routines = ['failed','nominal-success']
        rng.shuffle(routines)
        banks = [[('procedural', layout, 2000) for layout in layouts[:2]]
                 + [('human-derived', routines[0], 5000), ('human-derived', 'varied', 2500),
                    ('human-derived', 'varied', 2500)],
                 [('procedural', layout, 2000) for layout in layouts[2:]]
                 + [('human-derived', routines[1], 5000), ('human-derived', 'varied', 3000)]]
        if fallback:
            # Do not assign unreviewed roles or borrow from another split when a
            # held-out split has no reviewed varied-play parent. Fill its short
            # slots with complete, reviewed successful routines instead.
            banks = [[(kind, 'nominal-success' if kind == 'human-derived' and config == 'varied'
                       else config, width) for kind, config, width in bank] for bank in banks]
        rng.shuffle(banks)
        outcomes = [config for bank in banks for kind, config, _ in bank if kind == 'human-derived']
    for recipes, (left, right) in zip(banks, TRAINING_INTERVALS):
        rng.shuffle(recipes)
        margin = (right-left-sum(width for _,_,width in recipes))/6
        onset = left+margin
        for kind, config, width in recipes:
            contacts, metadata = _sequence(rng, kind, config, parents, width, onset, rejections, contact_profile)
            sid = f'seq-{len(sequences):02d}'
            ids = []
            for i, g in enumerate(contacts):
                gid = f'{sid}-{i:02d}'
                ids.append(gid)
                traces.append(dict(g, gesture_id=gid, sequence_id=sid, purpose='training'))
            sequences.append(dict(metadata, sequence_id=sid, gesture_ids=ids))
            onset += width+margin
    traces.sort(key=lambda g:(g['onset_ms'],g['finger']))
    spin_key = None
    if spin_jitter:
        # A separate stream: the board geometry matches the fixed-spin plan of the same seed.
        spin_key = f'pico-spin-tap-v1/{split}/{seed}'
        traces = jitter_spin_taps(traces, random.Random(spin_key))
    preflight(traces, DURATION_MS)
    check_contact_profile(traces, contact_profile)
    check_same_finger_gaps(traces)
    return dict(schema=SCHEMA, trajectory_version=timed.VERSION, seed=seed, split=split,
        board_phase_us=BOARD_PHASE_US, duration_ms=DURATION_MS, gestures=traces, sequences=sequences,
        scheduled_training_intervals_ms=TRAINING_INTERVALS, requested_mix={'procedural':(100-human_percent)/100,'human-derived':human_percent/100},
        random_family_weights=FAMILIES, random_layout_weights=weights, human_variant_weights=VARIANT_MIX,
        **({'reviewed_only': True} if reviewed_only else {}),
        **({'contact_profile': contact_profile} if contact_profile != 'all' else {}),
        **({'spin_tap': spin_tap_metadata(spin_key)} if spin_jitter else {}),
        requested_human_slots=outcomes,
        five_seed_human_mix=({'varied':0.,'failed':.20,'nominal-success':.80} if fallback
                             else {'varied':.60,'failed':.20,'nominal-success':.20}),
        **({'human_mix_fallback': 'no-reviewed-varied-parent-in-split'} if fallback else {}),
        realized_human_sources=[dict(source=s['source_id'],source_class=s['source_class'],outcome=s['source_outcome'],
            source_group=s.get('source_episode_id'),original_indices=s['source_gesture_indices'])
            for s in sequences if s['origin']=='human-derived'],
        preflight=dict(passed=True, receipt_step_us=timed.STEP_US, calibration_fit_gestures=12,
                       calibration_check_gestures=6, nominal_60hz_windows=forecast_windows(traces)),
        rejections=[dict(origin=kind,source=source,reason=reason,count=count)
                    for (kind,source,reason),count in sorted(rejections.items())])
