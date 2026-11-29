"""Replay stock video clock support from the original ReplayKit packets and native pixels."""
import math
import uuid

import numpy as np

from ..acquisition_clock import digest, load
from ..game_witness import fit_bookends
from .analyze import fit_source, match_game, native_grids, read_samples, source_clock_failure
from .game_scope import game_frame_bounds

SOURCE = 'replaykit-source-pts'
MANIFEST = 'replaykit-witness.json'
SCHEMA = 'xr2-stock-replaykit-v1'


def regions_from_matches(rows, samples, pts, bookends, marker_groups, source, native, max_time_us):
    """Bound spans between two independent game transitions, with intact intervening refreshes."""
    sequence_gaps = np.diff([sample['seq'] for sample in samples])
    source_pts = np.asarray([sample['pts_s'] for sample in samples])
    packets = {sample['seq']: i for i, sample in enumerate(samples)}
    source_to_native = source['rate'] / native['phone_seconds_per_video_second']
    source_gap = np.diff(source_pts) * source_to_native
    native_gap = np.diff(pts)
    period = np.median(native_gap)
    max_source_gap = min(1.5*period, 1.5*np.median(source_gap))
    if not np.isfinite(source_to_native) or source_to_native <= 0 or np.any(native_gap <= 0):
        raise ValueError('invalid source-to-native clock rate or native timeline')
    opening_end, closing_start = bookends
    transitions = []
    previous = None
    for row in rows:
        j, i = row['native_frame'], packets[row['packet']]
        if (not opening_end < j-1 < j < closing_start or
                any(lo <= j and hi >= j-1 for lo, hi in marker_groups)):
            continue
        if previous and (j <= previous[0] or i <= previous[1]):
            raise ValueError('independent source pixels contradict native presentation order')
        previous = j, i
        # Both images in a transition have independent source PTS. Check the first
        # too, even if it never qualified as the end of another identifiable pair.
        source_first = source['phone_origin_s'] + (source_pts[i-1]-source['pts_origin_s']) * source['rate']
        native_first = native['phone_origin_s'] + (pts[j-1]-native['native_origin_s']) * native['phone_seconds_per_video_second']
        bound_ms = max(row['clock_difference_ms'], 1000*abs(native_first-source_first))
        bound_ms += source['heldout_max_ms'] + native['heldout_max_absolute_ms']
        if not math.isfinite(bound_ms) or bound_ms*1000 > max_time_us:
            raise ValueError('independently matched moving game pixels contradict the presentation clock budget')
        transitions.append(dict(row, pair_bound_ms=float(bound_ms)))

    regions = []
    for left, right in zip(transitions, transitions[1:]):
        a, b = left['native_frame'], right['native_frame']
        start, stop = packets[left['packet']], packets[right['packet']]
        if (pts[b]-pts[a] > 5 or (source_pts[stop]-source_pts[start])*source_to_native > 5
                or any(lo <= b and hi >= a for lo, hi in marker_groups)
                or np.any(sequence_gaps[start-1:stop] != 1)
                or np.max(native_gap[a-1:b]) > 1.5*period
                or np.max(source_gap[start-1:stop]) > max_source_gap):
            continue
        regions.append(dict(native_start_s=float(pts[a]), native_end_s=float(pts[b]),
                            presentation_bound_s=max(left['pair_bound_ms'], right['pair_bound_ms']) / 1000))
    if len(transitions) < 3 or not regions:
        raise ValueError('no supported in-game span between independent source/native transitions')
    return transitions, regions


def _native_cross_bookend_error_ms(blocks):
    offsets, withheld = [], []
    for block in blocks:
        # A code may remain visible for several refreshes. Compare its first observed frame.
        first = {}
        for _,pts,code,shown,_ in block:
            first.setdefault(code, shown-pts)
        values = list(first.values())
        middle, last = len(values)//3, 2*len(values)//3
        offsets.append(float(np.median(values[:middle]+values[last:])))
        withheld.extend(values[middle:last])
    return 1000*max(abs(v-offset) for v in withheld for offset in offsets)


def measured_game(folder, max_time_us, *, use_delayed=False):
    original = load(folder/'export.json')
    movie = folder/'native.mp4'
    if (uuid.UUID(original['uuid']) != uuid.UUID(load(folder/'recording.json')['uuid'])
            or original['bytes'] != movie.stat().st_size or original['sha256'] != digest(movie)):
        raise ValueError('original native recording export, UUID or content differs')
    native, (saved_pts, groups, opening, closing, _) = fit_bookends(folder, max_time_us)
    raw = folder/'broadcast'/'samples.jsonl'
    if use_delayed:
        from .compare_reads import stable_delayed_samples
        samples, stream = stable_delayed_samples(folder/'broadcast')
    else:
        samples, stream = read_samples(raw)
    source, windows = fit_source(samples, folder/'phone.jsonl')
    model = native['marker_fit']
    if source['helper_run'] != native['run'] or source['helper_sha256'] != native['marker_sha256']:
        raise ValueError('same-recording helper identity failed')
    if use_delayed:
        # A smooth affine fit through a one-refresh phase change can pass both
        # short holdouts while misdating the game. Cross-predict the reserved
        # markers with each independently measured bookend offset as well.
        model['unit_rate_cross_bookend_max_ms'] = _native_cross_bookend_error_ms((opening,closing))
        source['heldout_max_ms'] = max(source['heldout_max_ms'],source['unit_rate_cross_bookend_max_ms'])
        model['heldout_max_absolute_ms'] = max(model['heldout_max_absolute_ms'],model['unit_rate_cross_bookend_max_ms'])
        if model['heldout_max_absolute_ms']*1000>max_time_us:
            raise ValueError('native time offset did not transfer between the two marker periods')
    reason = source_clock_failure(source, max_time_us)
    if reason:
        raise ValueError(reason)
    pts, grids = native_grids(folder/'native.mp4')
    if len(pts) != len(saved_pts) or not np.allclose(pts, saved_pts, rtol=0, atol=.51e-6):
        raise ValueError('source image comparison decoded a different native timeline')
    rows = match_game(samples, source, windows, pts, grids, model)
    first, last = game_frame_bounds(folder,native['run'],native['recording_uuid'],pts,grids,model)
    first, last = max(first,opening[-1][0]+1),min(last,closing[0][0]-1)
    edges, regions = regions_from_matches(rows, samples, pts, (first-1, last+1),
                                          [(g[0][0], g[-1][0]) for g in groups], source, model, max_time_us)
    game_native = pts[first:last+1]
    ends = model['phone_origin_s']+(game_native[[0,-1]]-model['native_origin_s'])*model['phone_seconds_per_video_second']
    game_source = np.asarray([sample['pts_s'] for sample in samples if ends[0] <=
        source['phone_origin_s']+(sample['pts_s']-source['pts_origin_s'])*source['rate'] <= ends[1]])
    def observed_fps(times, rate):
        return float((len(times)-1)/((times[-1]-times[0])*rate))
    return dict(native, stream=stream, source_marker_clock=source, game_transitions=edges,game_frames=[first,last],
                native_export_sha256=digest(folder/'export.json'),
                source_observed_fps=observed_fps(game_source,source['rate']),
                native_observed_fps=observed_fps(game_native,model['phone_seconds_per_video_second']),
                covered_seconds=sum(r['native_end_s']-r['native_start_s'] for r in regions),
                source_to_native_rate=source['rate']/model['phone_seconds_per_video_second'],
                regions=regions, method='ReplayKit source PTS and unique adjacent native game frames')


def qualify_diagnostic(folder, *, use_delayed=False):
    """Positive control for starting a campaign, independent of later training admission."""
    uid = uuid.UUID(load(folder/'recording.json')['uuid'])
    intent, response = load(folder/'push-intent.json'), load(folder/'push-response.json')
    if (uuid.UUID(intent['recording_uuid']) != uid or uuid.UUID(response['recording_uuid']) != uid
            or response.get('acknowledged') is not True or intent['gesture'].get('name') != 'push'
            or intent['gesture'].get('transport') != 'wda_perform_trick_gestures'
            or intent['scene']['park'].get('park') != 'Workshop'):
        raise ValueError('separate moving diagnostic lacks an acknowledged same-recording Workshop push')
    result = measured_game(folder, 5000, use_delayed=use_delayed)
    return dict(recording_uuid=str(uid), stream=result['stream']['stream'],
                moving_transitions=len(result['game_transitions']), supported_spans=len(result['regions']))


def verify_stock(folder, max_time_us):
    capture, witness = load(folder/'capture.json'), load(folder/MANIFEST)
    if (capture.get('status') != 'captured' or capture.get('frame_witness_source') != SOURCE
            or capture.get('touch_anchors') is not True or witness.get('schema') != SCHEMA):
        raise ValueError('expected completed stock ReplayKit capture with physical touch anchors')
    prior = witness.get('moving_diagnostic', {})
    if (uuid.UUID(prior['recording_uuid']) == uuid.UUID(witness['recording_uuid'])
            or uuid.UUID(prior['stream']) == uuid.UUID(witness['stream'])
            or prior['moving_transitions'] < 3 or prior['supported_spans'] < 1):
        raise ValueError('missing distinct prior moving diagnostic')
    result = measured_game(folder, max_time_us)
    if (uuid.UUID(witness['recording_uuid']) != uuid.UUID(result['recording_uuid'])
            or witness['run'] != result['run'] or witness['stream'] != result['stream']['stream']):
        raise ValueError('ReplayKit stream, helper or stock recording identity mismatch')
    return dict(result, witness_sha256=digest(folder/MANIFEST))
