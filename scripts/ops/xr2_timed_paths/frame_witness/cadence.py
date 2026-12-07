"""Rebuild a bounded stock-game clock from moving pixels and physical display repeats."""
from pathlib import Path
from uuid import UUID
import hashlib
import json
import os
import stat
import sys
import tempfile

import cv2
import numpy as np

from ..acquisition_clock import digest,load,phone_log
from ..game_witness import fit_bookends
from ..replaykit.game_scope import CandidateScopeCache,game_frame_bounds
from .cadence_pixels import (absolute_phase_match,associate,extend_anchored_match,extend_anchored_match_bidirectional,
                             layout_matches,scenery_differences)
from .display_events import decode

SOURCE='game-display-cadence'
MANIFEST='display-cadence-witness.json'
SCHEMA='xr2-stock-display-cadence-v1'
BIDIRECTIONAL_PROFILE='stock-anchored-bidirectional-v1'
ABSOLUTE_PROFILE='stock-absolute-held-swap-phase-v1'
ABSOLUTE_EQUAL_PAIR_PROFILE='stock-absolute-held-swap-phase-v2'
ABSOLUTE_BOOKENDS_PROFILE='stock-absolute-held-swap-phase-v3'
DIAGNOSTIC_ABSOLUTE_PROFILE='diagnostic-absolute-held-swap-phase-v1'
DIAGNOSTIC_EQUAL_PAIR_PROFILE='diagnostic-absolute-held-swap-phase-v2'
DIAGNOSTIC_PROFILE_FILE='diagnostic-alignment-profile.json'
# Exclude panel holds the recorder demonstrably saw as fresh frames (HELD-FRAMES-20261207).
# Off until the shadow comparison on round-2 recordings is reviewed.
COMPOSITOR_HOLD_FILTER=os.environ.get('TRUESKATE_COMPOSITOR_HOLD_FILTER')=='1'


def physical_recording(folder,uid,windows,budget,*,include_bounds=False,include_composites=False):
    d=folder/'switch-instruments'
    status=load(d/'status.json')
    raw=d/'display.ktrace'
    if (UUID(status['recording_uuid'])!=uid or status['kernel_loss_notices']!=0 or raw.stat().st_size!=status['bytes']):
        raise ValueError('display trace is incomplete or from another native recording')
    names={int(k):v for k,v in load(d/'graphics-codes.json').items()}
    trace=decode(raw.read_bytes(),names,load(d/'timebase.json'),load(d/'timebase-after.json'))
    if trace['event_counts'].get('TRACE_LOST_EVENTS',0):
        raise ValueError('the original display trace reported lost events')
    if trace['payload_minus_game_clock_s'] is None or trace['heldout_max_residual_ms'] is None:
        raise ValueError('no independently checked display swap clock')
    first,last=windows[0]['end_uptime_s'],windows[1]['start_uptime_s']
    game=sorted((r for r in trace['game_presented'] if first<r['at_time_s']<last),key=lambda r:r['at_time_s'])
    pairs={r['drawable_id']:r for r in trace['pairs'] if first<r['at_time_s']<last}
    if (len(game)<10 or len(pairs)!=len(game) or len({r['drawable_id'] for r in game})!=len(game)
            or any(r['drawable_id'] not in pairs or pairs[r['drawable_id']]['at_time_s']!=r['at_time_s'] for r in game)):
        raise ValueError('incomplete same-run game drawable to display-swap correspondence')
    phys=np.array([r['at_time_s'] for r in game])
    ordered=[pairs[r['drawable_id']] for r in game]
    if any(r['repeat'] for r in ordered) or len({r['swap_id'] for r in ordered})!=len(ordered):
        raise ValueError('a new game drawable was assigned to a repeated physical display swap')
    tb=trace['timebase_before']
    scale=tb['numer']/tb['denom']/1e9
    def on_screen(row):
        return row['payload_ticks']*scale-trace['payload_minus_game_clock_s']
    glass=sorted(trace['on_glass'],key=on_screen)
    stamps=np.array([on_screen(r) for r in glass])
    if np.any(np.diff(stamps)<=0):
        raise ValueError('nonmonotonic physical display swap clock')
    game_error=max(abs(on_screen(r)-r['at_time_s']) for r in ordered)
    trace_error=max(game_error,trace['heldout_max_residual_ms']/1000)
    if trace_error>budget:
        raise ValueError('physical swap clock exceeded budget')
    # An ordinary new composite during a held game drawable (e.g. an OS
    # animation) cannot identify a static on-screen image. Require repeated
    # actual panel swap IDs between the same two rendered game drawables.
    holds=[]
    hold_bounds={}
    period=float(np.median(np.diff(phys)))
    for i,dt in enumerate(np.diff(phys)):
        steps=round(dt/period)
        if not 2<=steps<=12 or abs(steps*period-dt)>.002:
            continue
        a,b=np.searchsorted(stamps,[phys[i]-.5*period,phys[i+1]+.5*period])
        block=glass[a:b]
        one,two=ordered[i:i+2]
        if (len(block)==steps+1 and block[0]['swap_id']==one['swap_id'] and not block[0]['repeat']
                and block[-1]['swap_id']==two['swap_id'] and not block[-1]['repeat']
                and all(r['repeat'] and r['swap_id']==one['swap_id'] for r in block[1:-1])):
            holds.append(i)
            if a>0:
                hold_bounds[i]=(float(stamps[a-1]),float(stamps[b-1]))
    _,log=phone_log(folder)
    checks=[]
    for win in windows:
        seen=[r['presented_uptime_s'] for r in log if r['kind']=='presented'
              and win['start_uptime_s']<=r['presented_uptime_s']<=win['end_uptime_s']
              and stamps[0]<=r['presented_uptime_s']<=stamps[-1]]
        if len(seen)<8:
            raise ValueError('physical trace missed a helper marker period')
        differences=[float(min(abs(stamps-t))) for t in seen]
        if max(differences)>budget:
            raise ValueError('observed helper presentations disagree with physical display clock')
        checks.append(dict(count=len(seen),max_ms=1000*max(differences)))
    hashes={name:digest(d/name) for name in ('display.ktrace','timebase.json','timebase-after.json','graphics-codes.json','status.json')}
    result=phys,holds,trace_error,checks,hashes
    if include_bounds:
        result=(*result,hold_bounds)
    if include_composites:
        # Same-trace game layer composites, on the display clock. The native
        # recorder captures composites, not panel swaps.
        offset=float(np.median([on_screen(r)-r['trace_ticks']*scale for r in glass]))
        result=(*result,np.sort([r['trace_ticks']*scale+offset for r in trace['composited'] if r['owner']=='game']))
    return result


def compositor_double_holds(phys,holds,composites):
    """Panel holds during which the compositor still produced a superseded game frame.

    Each game composite leads its panel swap by a measured, nearly constant
    lead. A normal hold has exactly one composite (the next drawable's) inside
    the hold window shifted by that lead; two or more mean the recorder saw a
    fresh frame the panel never showed. Returns {hold: composite count}.
    """
    phys=np.asarray(phys,float);comp=np.asarray(composites,float)
    if len(comp)<10:
        return {}
    period=float(np.median(np.diff(phys)))
    i=np.searchsorted(comp,phys-.002)-1
    ok=i>=0
    lead=float(np.median(phys[ok]-comp[i[ok]]))
    if not 0<lead<2*period:
        raise ValueError('game composite lead is not measurable')
    doubles={}
    for j in holds:
        lo,hi=phys[j]-lead+.5*period,phys[j+1]-lead+.5*period
        n=int(((comp>lo)&(comp<hi)).sum())
        if n>=2:
            doubles[int(j)]=n
    return doubles


def corroborated_invisible_holds(doubles,hold_bounds,phys,pts,delta,marker_fit,max_time_us):
    """Keep only compositor-double holds that the movie itself shows as fresh.

    Uses the independent helper-marker clock (not the phase proof): under it,
    a native frame must lie strictly inside the held panel interval by more
    than the marker clock error (the recorder emits one frame per composite,
    so a frame there is a composite the panel never showed), and no native
    gap may end inside it. Anything less leaves the hold in the proof.
    """
    pts=np.asarray(pts,float)
    motion=(np.asarray(delta,float)>=.65).sum(axis=1)>=3
    o,b,r=marker_fit['native_origin_s'],marker_fit['phone_origin_s'],marker_fit['phone_seconds_per_video_second']
    err=marker_fit['heldout_max_absolute_ms']/1000+.002
    if err*1e6>max_time_us+2000:
        return {}
    t=b+(pts-o)*r
    period=float(np.median(np.diff(phys)))
    steps=np.rint(np.diff(pts)/period).astype(int)
    out={}
    for j in doubles:
        if j not in hold_bounds:
            continue
        lo,hi=phys[j]+err,phys[j+1]-err
        inside=np.flatnonzero((t>lo)&(t<hi))
        gap_end=np.flatnonzero((t[1:]>phys[j]-err)&(t[1:]<phys[j+1]+err)&(steps>=2))
        if len(inside) and not len(gap_end):
            out[int(j)]=dict(native_frames=[int(k) for k in inside],composites=doubles[j],
                             moving=[int(k) for k in inside if 0<k<=len(motion) and motion[k-1]])
    return out


def check_bookend_agreement(blocks,offset,max_time_us,trace_error):
    """Both helper-marker bookends must independently agree with the proof offset."""
    if len(blocks)!=2:
        raise ValueError('bookend agreement requires both marker blocks')
    rows=[]
    for label,block in zip(('opening','closing'),blocks):
        first={}
        for _,pts,code,shown,_ in block:
            first.setdefault(code,shown-pts)
        vals=np.asarray(list(first.values()),float)
        if len(vals)<8 or not np.isfinite(vals).all():
            raise ValueError('bookend agreement requires eight marker codes per block')
        diff=1000*(float(np.median(vals))-offset)
        rows.append(dict(phase=label,codes=len(vals),median_minus_proof_ms=diff))
    if any((abs(r['median_minus_proof_ms'])+trace_error*1000)*1000>max_time_us for r in rows):
        raise ValueError('marker bookends disagree with the display phase offset')
    return rows


def read_cadence_movie(folder,max_time_us,*,include_bookends=False):
    """Extract layout images and screenshot grids from the verified marker decode."""
    from trueskate_ai.collection.native_video import make_swscale_reformatter
    small,grids=[],[]
    layout,full_gray=make_swscale_reformatter(),make_swscale_reformatter()
    lazy=os.environ.get('TRUESKATE_LAZY_SCOPE_GRIDS')=='1'
    xy=None;source_shape=None
    def observe(frame):
        nonlocal xy,source_shape
        small.append(layout(frame,width=207,height=448,format='gray',interpolation='AREA').to_ndarray())
        if lazy:
            # Screenshot grids are only needed for the exact authenticated
            # screenshot-request windows of actual possible phases. The
            # primary decoder still checks every frame/PTS and marker/layout.
            shape=(frame.height,frame.width)
            if source_shape is None:source_shape=shape
            elif source_shape!=shape:raise ValueError('native frame size changed during phase verification')
            return
        gray=full_gray(frame,format='gray').to_ndarray()
        if xy is None:
            h,w=gray.shape
            xy=np.ix_((h*(.18+.70*(np.arange(128)+.5)/128)).astype(int),
                      (w*(.08+.84*(np.arange(80)+.5)/80)).astype(int))
        sums=gray[xy].reshape(32,4,20,4).sum(axis=(1,3))
        grids.append(((sums+8)//16).astype(np.uint8).ravel())
    native,(pts,_,opening,closing,_)=fit_bookends(folder,max_time_us,observe_frame=observe)
    result=native,pts,np.stack(small),DeferredScopeGrids(folder,pts,source_shape) if lazy else np.stack(grids)
    return (*result,(opening,closing)) if include_bookends else result


class DeferredScopeGrids:
    """Exact selected grayscale grids from a sequential decode, not keyframe seeking.

    The primary native decode already verified every frame timestamp/count.
    Re-decode only the prefix through the union of potential screenshot
    windows, applying the original full-gray transform to the selected frames.
    A newly requested index is decoded from the beginning if absent. No weaker
    pixel conversion, interpolation, guessed PTS or distributed-frame choice.
    """
    def __init__(self,folder,pts,source_shape):
        self.folder=Path(folder)
        self.pts=np.asarray(pts,float).copy()
        self.cache={}
        self.source_shape=source_shape
        self.video_hash=load(self.folder/'export.json')['sha256']
        self.pts_hash=digest(self.folder/'native_pts.json')

    def prefetch(self,indices):
        from contextlib import closing
        from trueskate_ai.collection.native_video import native_frames,make_swscale_reformatter
        missing=set(map(int,indices))-self.cache.keys()
        if not missing:return
        if min(missing)<0 or max(missing)>=len(self.pts):
            raise ValueError('screenshot grid index exceeds verified native frame clock')
        gray=make_swscale_reformatter()
        xy=None;last=max(missing)
        with closing(native_frames(self.folder/'native.mp4')) as frames:
            for i,(t,frame) in enumerate(frames):
                if i>=len(self.pts) or abs(t-self.pts[i])>.51e-6:
                    raise ValueError('original decoded PTS differs from saved clock')
                if (frame.height,frame.width)!=self.source_shape:
                    raise ValueError('native frame size changed during phase verification')
                if i in missing:
                    image=gray(frame,format='gray').to_ndarray()
                    if xy is None:
                        h,w=image.shape
                        xy=np.ix_((h*(.18+.70*(np.arange(128)+.5)/128)).astype(int),
                                  (w*(.08+.84*(np.arange(80)+.5)/80)).astype(int))
                    sums=image[xy].reshape(32,4,20,4).sum(axis=(1,3))
                    self.cache[i]=((sums+8)//16).astype(np.uint8).ravel()
                if i==last:break
        if not missing<=self.cache.keys():
            raise ValueError('native decode ended before authenticated screenshot window')

    def __getitem__(self,mask):
        mask=np.asarray(mask)
        if mask.shape!=self.pts.shape or mask.dtype!=bool:
            raise ValueError('expected native-frame screenshot selection mask')
        indices=np.flatnonzero(mask)
        self.prefetch(indices)
        return np.stack([self.cache[int(i)] for i in indices]) if len(indices) else np.empty((0,640),np.uint8)

    def verify_unchanged(self):
        if (digest(self.folder/'native.mp4')!=self.video_hash or
                digest(self.folder/'native_pts.json')!=self.pts_hash or
                load(self.folder/'native_pts.json')!=self.pts.tolist()):
            raise ValueError('native screenshot grid source changed during phase verification')


def associate_layout(folder,uid,shot,pts,phys,holds,small,*,stock=False):
    """Prefer the historical settled reference, with one authenticated fallback.

    A foreground re-entry toast may temporarily cover the settled toolbar.
    When it yields zero candidate alignments, use the same recording's
    pre-dispatch screenshot from the acknowledged reference-guarded push.
    If neither layout matches a moving diagnostic, its unique raw match
    remains provisional until the independent native screenshot and clock
    evidence prove both endpoints of every anchor were in the game coast.
    Multiple choices still reject. For stock capture, the raw fallback is
    provisional until game_frame_bounds verifies all anchors between the
    acknowledged same-recording game re-entry and board disarm.
    """
    differences=scenery_differences(small)
    def against(path):
        reference=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if reference is None:
            raise ValueError('missing authenticated game layout reference')
        reference=cv2.resize(reference,(207,448),interpolation=cv2.INTER_AREA)
        return associate(pts,phys,holds,differences,lambda i:layout_matches(small[i],reference))
    try:
        return against(shot)
    except ValueError as exc:
        if str(exc)!='expected one distinctive moving-game display alignment, observed 0':
            raise
        if stock:
            if (shot!=folder/'cadence-prelude'/'before-dispatch.png' or (folder/'game-coast.json').exists()):
                raise
            raw=associate(pts,phys,holds,differences,lambda _:True)
            return dict(raw,layout_evidence='authenticated-stock-reentry-anchor-bracket')
        if shot.name!='game-coast-opening.png':
            raise
        pre_dispatch=check_prelude(folder,uid)
        try:
            return against(pre_dispatch)
        except ValueError as alternate:
            if (str(alternate)!='expected one distinctive moving-game display alignment, observed 0'
                    or not (folder/'game-coast.json').is_file()):
                raise
            # A distinctive fingerprint is necessary but not sufficient:
            # measure() must validate every anchor with game_frame_bounds.
            raw=associate(pts,phys,holds,differences,lambda _:True)
            return dict(raw,layout_evidence='authenticated-coast-anchor-bracket')



def absolute_stock_match(folder,uid,native,pts,phys,hold_bounds,trace_error,small,grids,max_time_us,*,stock=True,allow_equal_pair=False,allow_single_hold=False):
    """Scope every feasible clock phase against independent foreground evidence."""
    from ..clock_envelope import fit,phone_exchanges,read_lines
    clock=fit(phone_exchanges(folder/'phone-clock.jsonl'))
    if stock:
        events=read_lines(folder/'events.jsonl')
        def event(kind):
            rows=[r for r in events if r['event']==kind]
            if len(rows)!=1:
                raise ValueError('missing unique same-recording foreground event')
            return rows[0]
        foreground=event('game-reentry-foreground')
        if UUID(foreground['recording_uuid'])!=uid:
            raise ValueError('absolute phase foreground belongs to another recording')
        start,end=foreground['host_s'],event('board-disarmed')['host_s']
    else:
        coast=load(folder/'game-coast.json')
        if UUID(coast['recording_uuid'])!=uid or coast['run']!=native['run']:
            raise ValueError('absolute diagnostic belongs to another recording')
        start,end=coast['opening']['host_begin_s'],coast['closing']['host_begin_s']
    budget=max_time_us/1e6
    eligible=set()
    for j in hold_bounds:
        a,b=phys[j]-budget,phys[j+1]+budget
        if (clock.covers(a) and clock.covers(b) and
                clock.bounds(a)[0]>=start and clock.bounds(b)[1]<=end):
            eligible.add(j)
    cache=CandidateScopeCache(folder,native['run'],str(uid),grids)
    def scope(lo,hi):
        # The whole component plus the allowed presentation residual must be
        # considered when excluding an offset using the authenticated screenshot.
        centre=(lo+hi)/2
        pad=(hi-lo)/2+budget
        model=dict(native_origin_s=0.,phone_origin_s=centre,
                   phone_seconds_per_video_second=1.,heldout_max_absolute_ms=pad*1000)
        try:
            return game_frame_bounds(folder,native['run'],str(uid),pts,grids,model,candidate_cache=cache)
        except ValueError as exc:
            if str(exc)=='authenticated game screenshot was not seen in the same native recording':
                return None
            if str(exc)=='no verified foreground game frames inside measured phone clock support':
                # No edge safe for contradiction; retain the possible phase.
                return 0,-1
            raise
    prepare=None
    if isinstance(grids,DeferredScopeGrids):
        def prepare(components):
            # First enumerate all possible authenticated screenshot masks.
            # Do not use any provisional outcome to accept/exclude a phase;
            # the exact same scope is independently evaluated below using
            # original native pixels for the union of those masks.
            cache.collect_only=True
            try:
                for lo,hi in components:scope(lo,hi)
            finally:
                cache.collect_only=False
            grids.prefetch(cache.pending_indices)
    result=absolute_phase_match(pts,phys,hold_bounds,scenery_differences(small),scope,
                               budget-trace_error,trace_error,eligible_holds=eligible,allow_equal_pair=allow_equal_pair,
                               allow_single_hold=allow_single_hold,prepare_scope=prepare)
    cache.verify_unchanged()
    return dict(result,layout_evidence='authenticated-stock-reentry-anchor-bracket' if stock else
                'authenticated-coast-anchor-bracket')


def check_single_hold_bookends(blocks,offset,physical_checks,native_marker_error_ms,max_time_us,trace_error):
    """Withhold both helper phases from game fitting; independently check unit-rate transfer."""
    if len(blocks)!=2 or len(physical_checks)!=2:
        raise ValueError('single hold requires both independent physical marker blocks')
    rows=[]
    for label,block,physical in zip(('opening','closing'),blocks,physical_checks,strict=True):
        first={}
        visible_error=0.
        # A marker may legitimately remain visible two refreshes: check
        # EVERY decoded observation against its actual presentation span,
        # not only the first decoded appearance or the nominal frame index.
        for i,pts,code,shown,following in block:
            if not np.isfinite([pts,shown,following]).all() or shown>=following:
                raise ValueError('invalid observed marker visible interval')
            predicted=pts+offset
            visible_error=max(visible_error,1000*max(0.,shown-predicted,predicted-following))
            first.setdefault(code,shown-pts)
        vals=np.asarray(list(first.values()),float)
        m,n=len(vals)//3,2*len(vals)//3
        held=vals[m:n]
        fitted=np.r_[vals[:m],vals[n:]]
        if len(fitted)<8 or len(held)<4 or physical['count']<8:
            raise ValueError('single hold requires separate marker fit and withheld codes in each bookend')
        anchor=float(np.median(fitted))
        rows.append(dict(phase=label,fit_codes=len(fitted),heldout_codes=len(held),
                         all_observed_frames=len(block),unit_rate_offset_s=anchor,
                         median_minus_game_ms=1000*(anchor-offset),
                         heldout_game_max_ms=1000*float(max(abs(held-offset))),
                         heldout_same_bookend_max_ms=1000*float(max(abs(held-anchor))),
                         visible_interval_max_violation_ms=visible_error,
                         physical_marker_max_ms=physical['max_ms'],_held=held))
    for i,row in enumerate(rows):
        row['opposite_bookend_max_ms']=1000*float(max(abs(row['_held']-rows[1-i]['unit_rate_offset_s'])))
    for row in rows:
        del row['_held']
    measured=max(max(abs(row['median_minus_game_ms']),row['heldout_game_max_ms'],
                     row['heldout_same_bookend_max_ms'],row['visible_interval_max_violation_ms'],
                     row['opposite_bookend_max_ms'])+row['physical_marker_max_ms'] for row in rows)
    # Conservatively add the independently measured marker-model error and
    # game display trace uncertainty rather than spending the same budget twice.
    bound=measured+native_marker_error_ms
    if (not np.isfinite(bound) or native_marker_error_ms<0 or
            (bound+trace_error*1000)*1000>max_time_us):
        raise ValueError('single hold marker bookends disagree with the game clock budget')
    return dict(bookends=rows,measured_max_ms=measured,native_marker_model_error_ms=native_marker_error_ms,
                bound_before_game_trace_ms=bound)


def measure(folder,max_time_us=5000,*,stock=False,alignment_profile=None):
    folder=Path(folder)
    profiles=(BIDIRECTIONAL_PROFILE,ABSOLUTE_PROFILE,ABSOLUTE_EQUAL_PAIR_PROFILE,ABSOLUTE_BOOKENDS_PROFILE) if stock else (DIAGNOSTIC_ABSOLUTE_PROFILE,DIAGNOSTIC_EQUAL_PAIR_PROFILE)
    if alignment_profile is not None and alignment_profile not in profiles:
        raise ValueError('unsupported stock display alignment profile')
    uid=UUID(load(folder/'recording.json')['uuid'])
    exp=load(folder/'export.json')
    movie=folder/'native.mp4'
    if UUID(exp['uuid'])!=uid or movie.stat().st_size!=exp['bytes'] or digest(movie)!=exp['sha256']:
        raise ValueError('display-clock native movie identity or bytes changed')
    if stock:
        if (folder/'game-coast.json').exists():
            raise ValueError('stock recording has conflicting diagnostic foreground evidence')
        # The rolling warm-up and later training dispatch can show different HUD states.
        # game_frame_bounds separately verifies the later screenshot at its request time.
        scene=load(folder/'scene.json')['park']
        shot=check_prelude(folder/'cadence-prelude',uid,park=scene['park'],
                           reference_sha256=scene['reference_sha256'])
    else:
        shot=folder/('game-coast-opening.png' if (folder/'game-coast.json').exists() else 'before-dispatch.png')
    absolute=alignment_profile in (ABSOLUTE_PROFILE,ABSOLUTE_EQUAL_PAIR_PROFILE,ABSOLUTE_BOOKENDS_PROFILE,DIAGNOSTIC_ABSOLUTE_PROFILE,DIAGNOSTIC_EQUAL_PAIR_PROFILE)
    if absolute:
        native,pts,small,grids,marker_blocks=read_cadence_movie(folder,max_time_us,include_bookends=True)
    else:
        native,pts,small,grids=read_cadence_movie(folder,max_time_us)
    windows=load(folder/'marker-bookends.json')['windows']
    invisible={}
    if absolute:
        phys,holds,trace_error,checks,hashes,bounds,composites=physical_recording(
            folder,uid,windows,max_time_us/1e6,include_bounds=True,include_composites=True)
        if COMPOSITOR_HOLD_FILTER:
            invisible=corroborated_invisible_holds(compositor_double_holds(phys,holds,composites),bounds,phys,pts,
                                                   scenery_differences(small),native['marker_fit'],max_time_us)
            holds=[j for j in holds if j not in invisible]
            bounds={j:v for j,v in bounds.items() if j not in invisible}
        match=absolute_stock_match(folder,uid,native,pts,phys,bounds,trace_error,small,grids,max_time_us,stock=stock,
                                  allow_equal_pair=(alignment_profile in (ABSOLUTE_EQUAL_PAIR_PROFILE,ABSOLUTE_BOOKENDS_PROFILE,
                                                    DIAGNOSTIC_EQUAL_PAIR_PROFILE) and len(holds)==2),
                                  allow_single_hold=alignment_profile==ABSOLUTE_BOOKENDS_PROFILE and len(holds)==1)
        if 'single_hold_phase' in match:
            independent=check_single_hold_bookends(marker_blocks,match['offset_s'],checks,
                        native['marker_fit']['heldout_max_absolute_ms'],max_time_us,trace_error)
            match=dict(match,single_hold_bookend_check=independent,
                       opposite_anchor_ms=independent['bound_before_game_trace_ms'])
        # Every absolute path, not only the single-hold one, must agree with
        # both independent marker bookends at the full clock budget.
        match=dict(match,bookend_agreement=check_bookend_agreement(marker_blocks,match['offset_s'],max_time_us,trace_error))
        if invisible:
            match=dict(match,recorder_invisible_holds=invisible)
    else:
        phys,holds,trace_error,checks,hashes=physical_recording(folder,uid,windows,max_time_us/1e6)
        match=associate_layout(folder,uid,shot,pts,phys,holds,small,stock=stock)
    raw_stock=match.get('layout_evidence')=='authenticated-stock-reentry-anchor-bracket'
    if not absolute and (raw_stock or alignment_profile==BIDIRECTIONAL_PROFILE):
        # Historical receipts have no profile and retain forward-only raw
        # extension (or original layout-only matching). Newly captured
        # explicitly profiled stock records prove both prefix and suffix.
        remaining=max_time_us/1e6-trace_error
        if remaining>0 and max(match['max_difference_ms'],match['opposite_anchor_ms'])/1000<=remaining:
            extend=(extend_anchored_match_bidirectional if alignment_profile==BIDIRECTIONAL_PROFILE
                    else extend_anchored_match)
            match=extend(pts,phys,match,remaining)
    if alignment_profile is not None:
        match=dict(match,alignment_profile=alignment_profile)
    error=max(match['max_difference_ms'],match['opposite_anchor_ms'])+trace_error*1000
    if error*1000>max_time_us:
        raise ValueError('independent stock game presentation timing exceeded budget')
    a,b=match['first'],match['last']
    model=dict(native_origin_s=float(pts[a]),phone_origin_s=float(pts[a]+match['offset_s']),
               phone_seconds_per_video_second=1.,heldout_max_absolute_ms=error,all_unique_max_absolute_ms=error)
    coast_anchors=(match['anchors'] if match.get('layout_evidence')=='authenticated-coast-anchor-bracket' else None)
    if coast_anchors is not None:
        options={'coast_anchors':coast_anchors}
        if absolute:
            options['anchor_profile']=('equal-elapsed-pair' if 'equal_duration_elapsed_pair' in match
                                       else 'irregular-spacing')
        lo,hi=game_frame_bounds(folder,native['run'],str(uid),pts,grids,model,**options)
    elif raw_stock or alignment_profile==BIDIRECTIONAL_PROFILE:
        options={'stock_anchors':match['anchors']}
        if alignment_profile in (ABSOLUTE_PROFILE,ABSOLUTE_EQUAL_PAIR_PROFILE,ABSOLUTE_BOOKENDS_PROFILE):
            options['anchor_profile']=('single-hold-bookends' if 'single_hold_bookend_check' in match
                                       else 'equal-elapsed-pair' if 'equal_duration_elapsed_pair' in match
                                       else 'irregular-spacing')
        lo,hi=game_frame_bounds(folder,native['run'],str(uid),pts,grids,model,**options)
    else:
        lo,hi=game_frame_bounds(folder,native['run'],str(uid),pts,grids,model)
    lo,hi=max(lo,a),min(hi,b)
    if lo>=hi:
        raise ValueError('display trace and visually verified foreground game do not overlap')
    # A physically repeated display is represented by a wider movie interval.
    # Keep the existing native-frame continuity rule for downstream IDM windows.
    indices=np.arange(lo,hi+1)
    excluded=match.get('excluded_native_frames',[])
    if excluded:
        indices=indices[~np.isin(indices,excluded)]
    breaks=np.flatnonzero((np.diff(indices)!=1)|(np.diff(pts[indices])>1.5*match['period_s'])|
                         np.isin(indices[1:],match.get('split_before_native_frames',[])))+1
    regions=[]
    for group in np.split(indices,breaks):
        if len(group)>=2:
            first,last=int(group[0]),int(group[-1])
            regions.append(dict(native_start_s=float(pts[first]),native_end_s=float(pts[last]),
                presentation_bound_s=error/1000,first_frame=first,last_frame=last))
    if not regions:
        raise ValueError('no supported continuous native gameplay interval')
    if isinstance(grids,DeferredScopeGrids):grids.verify_unchanged()
    longest=max(r['last_frame']-r['first_frame']+1 for r in regions)
    return dict(native,helper_marker_fit=native['marker_fit'],marker_fit=model,method=SOURCE,
                match=match,matched_frames=b-a+1-len(excluded),game_frames=[lo,hi],regions=regions,
                maximum_continuous_frames=longest,available_window_lengths=[n for n in (120,300,600) if n<=longest],
                native_export_sha256=digest(folder/'export.json'),display_evidence_sha256=hashes,
                physical_helper_checks=checks,display_max_residual_ms=trace_error*1000)


def canonical_park(park):
    # Historical receipts use Workshop; retain compatibility with the canonical alias.
    return 'Workshop' if park in ('Workshop', 'The Workshop') else park


def check_prelude(folder,uid,*,park=None,reference_sha256=None):
    from trueskate_ai.collection.skateboards import PARKS
    intent,response=load(folder/'push-intent.json'),load(folder/'push-response.json')
    shot=folder/'before-dispatch.png'
    scene=intent['scene']['park']
    observed=canonical_park(scene.get('park'))
    if (UUID(intent['recording_uuid'])!=uid or UUID(response['recording_uuid'])!=uid
            or response.get('acknowledged') is not True or intent['gesture'].get('name')!='push'
            or intent['gesture'].get('transport')!='wda_perform_trick_gestures'
            or observed not in ('Workshop', *PARKS)
            or (park is not None and observed!=canonical_park(park))
            or (reference_sha256 is not None and scene.get('reference_sha256')!=reference_sha256)
            or scene.get('screenshot_sha256')!=digest(shot)):
        raise ValueError('missing same-recording guarded park warm-up')
    if scene.get('idle_navigation_allowed'):
        from probe_xr2_frame_witness import workshop_push
        if observed not in PARKS or intent['gesture']!=workshop_push():
            raise ValueError('idle navigation requires the known protected diagnostic path')
    return shot


def _diagnostic_scene(folder,park,reference):
    uid=UUID(load(folder/'recording.json')['uuid'])
    check_prelude(folder,uid,park=park,reference_sha256=digest(reference) if reference is not None else None)
    scene=load(folder/'push-intent.json')['scene']['park']
    if reference is not None:
        from collect_pico_gestures import verify_workshop
        idle={'allow_idle_navigation':True} if scene.get('idle_navigation_allowed') else {}
        verify_workshop(folder/'before-dispatch.png',reference,closed_door=canonical_park(scene['park'])=='Workshop',**idle)
    return uid,scene


def diagnostic_profile(folder,uid):
    """Explicit new profile; historical positive diagnostics retain old semantics."""
    path=folder/DIAGNOSTIC_PROFILE_FILE
    if not path.exists():
        return None
    row=load(path)
    if (row.get('schema')!='xr2-diagnostic-alignment-profile-v1' or
            UUID(row['recording_uuid'])!=uid or row.get('alignment_profile') not in
            (DIAGNOSTIC_ABSOLUTE_PROFILE,DIAGNOSTIC_EQUAL_PAIR_PROFILE)):
        raise ValueError('invalid or mismatched diagnostic alignment profile')
    return row['alignment_profile']


def opt_in_diagnostic_profile(folder):
    if (folder/'qualification.json').exists():
        raise ValueError('already-qualified diagnostic retains its original profile')
    uid=UUID(load(folder/'recording.json')['uuid'])
    path=folder/DIAGNOSTIC_PROFILE_FILE
    with path.open('x') as f:
        json.dump(dict(schema='xr2-diagnostic-alignment-profile-v1',recording_uuid=str(uid),
                       alignment_profile=DIAGNOSTIC_EQUAL_PAIR_PROFILE),f)
        f.write('\n')


def _diagnostic_result(folder,uid,scene):
    profile=diagnostic_profile(folder,uid)
    result=measure(folder,alignment_profile=profile) if profile else measure(folder)
    if UUID(result['recording_uuid'])!=uid:
        raise ValueError('moving diagnostic recording identity changed')
    proof=dict(recording_uuid=result['recording_uuid'],hitches=len(result['match']['anchors']),
                matched_frames=result['matched_frames'],display_sha256=result['display_evidence_sha256']['display.ktrace'],
                park=canonical_park(scene['park']),reference_sha256=scene.get('reference_sha256'))
    return dict(proof,alignment_profile=profile) if profile else proof


def _cache_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _diagnostic_code_identity():
    # Hash the actual staged code, not a repository SHA that may not exist on
    # the rig. Include all local decoder/clock/scene functions used by measure.
    import av
    import PIL
    import collect_pico_gestures
    import record_pico_kickflips
    from . import cadence_pixels,display_events
    from .. import acquisition_clock,clock_envelope,game_witness,workshop_bookends
    from ..replaykit import game_scope,game_coast
    from trueskate_ai.collection import native_video,gameplay_filter,skateboards
    modules=(sys.modules[__name__],cadence_pixels,display_events,acquisition_clock,clock_envelope,
             game_witness,workshop_bookends,game_scope,game_coast,collect_pico_gestures,record_pico_kickflips,
             native_video,gameplay_filter,skateboards)
    return dict(sources={m.__name__:digest(Path(m.__file__)) for m in modules},
                python=sys.version,opencv=cv2.__version__,numpy=np.__version__,pillow=PIL.__version__,
                pyav=av.__version__,av_libraries={name:list(version) for name,version in av.library_versions.items()})


def _diagnostic_material(folder,reference,scene):
    # All files consumed by the diagnostic's measure() and acknowledged push.
    # The phone log is named by the verified bookend manifest.
    marker=load(folder/'marker-bookends.json')
    log_name=marker.get('phone_log','phone.jsonl')
    if not log_name or Path(log_name).name!=log_name:
        raise ValueError('invalid diagnostic phone-log path')
    names={'recording.json','export.json','native.mp4','native_pts.json','marker-bookends.json',
           'push-intent.json','push-response.json','before-dispatch.png','phone-clock.jsonl',log_name}
    names.update('switch-instruments/'+name for name in
                 ('display.ktrace','status.json','graphics-codes.json','timebase.json','timebase-after.json'))
    profile=diagnostic_profile(folder,UUID(load(folder/'recording.json')['uuid']))
    if profile:
        names.add(DIAGNOSTIC_PROFILE_FILE)
    if (folder/'game-coast.json').is_file():
        names.update(('game-coast.json','game-coast-opening.png','game-coast-closing.png'))
        pushes=load(folder/'game-coast.json').get('diagnostic_pushes',[])
        if pushes:
            names.update(f'coast-push-{i:02d}/{name}' for i in (1,2)
                         for name in ('push-intent.json','push-response.json','before-push.png'))
            names.update(f'coast-push-{i:02d}/post-guard.json' for i,row in enumerate(pushes,1)
                         if 'guard_checks_host_s' in row)
    else:
        names.update(('events.jsonl','scene.json'))
    raw={}
    for name in sorted(names):
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file():
            raise ValueError('missing or external diagnostic input: '+name)
        raw[name]=digest(path)
    return dict(folder=str(folder.resolve()),park=canonical_park(scene['park']),
                reference_path=str(reference.resolve()),reference_sha256=digest(reference),
                raw_sha256=raw,code=_diagnostic_code_identity(),alignment_profile=profile)


def _cached_result_valid(row,material,uid):
    result=row.get('result')
    if (row.get('schema')!='xr2-prior-cadence-cache-v1' or row.get('material')!=material
            or not isinstance(result,dict) or row.get('result_sha256')!=_cache_digest(result)):
        return False
    try:
        return (UUID(result['recording_uuid'])==uid and result['park']==material['park']
                and result.get('alignment_profile')==material.get('alignment_profile')
                and result['reference_sha256']==material['reference_sha256']
                and result['display_sha256']==material['raw_sha256']['switch-instruments/display.ktrace']
                and type(result['hitches']) is int and result['hitches']>=2
                and type(result['matched_frames']) is int and result['matched_frames']>=4)
    except (KeyError,ValueError,TypeError,AttributeError):
        return False


def qualify_diagnostic(folder,*,park=None,reference=None,cache_dir=None):
    """Recheck a prior moving diagnostic, optionally reuse only its unchanged positive proof.

    The explicitly chosen cache directory is trusted local operator state, not
    a portable training-admission receipt. It never caches current stock data.
    """
    folder=Path(folder).resolve()
    uid,scene=_diagnostic_scene(folder,park,reference)
    if cache_dir is None:
        return _diagnostic_result(folder,uid,scene)
    if reference is None or park is None:
        raise ValueError('diagnostic cache requires explicit park and reference')
    reference=Path(reference).resolve()
    cache_dir=Path(cache_dir)
    cache_dir.mkdir(mode=0o700,parents=True,exist_ok=True)
    directory=cache_dir.lstat()
    if (not stat.S_ISDIR(directory.st_mode) or directory.st_uid!=os.geteuid()
            or directory.st_mode&0o022):
        raise ValueError('prior diagnostic cache requires a trusted local owner-only-write directory')
    material=_diagnostic_material(folder,reference,scene)
    key=_cache_digest([material['folder'],material['park'],material['reference_path']])
    path=cache_dir/(key+'.json')
    if path.exists() or path.is_symlink():
        state=path.lstat()
        if (not stat.S_ISREG(state.st_mode) or state.st_uid!=os.geteuid() or state.st_mode&0o022):
            raise ValueError('untrusted prior diagnostic cache file')
        try:
            saved=load(path)
            if _cached_result_valid(saved,material,uid):
                return saved['result']
        except (ValueError,TypeError,AttributeError):
            pass  # Corrupt/incompatible cache is never a positive receipt.
    result=_diagnostic_result(folder,uid,scene)
    # A changing input may not become a cached positive qualification.
    if _diagnostic_material(folder,reference,scene)!=material:
        raise ValueError('diagnostic evidence changed during raw qualification')
    record=dict(schema='xr2-prior-cadence-cache-v1',material=material,result=result,
                result_sha256=_cache_digest(result))
    if not _cached_result_valid(record,material,uid):
        raise ValueError('moving diagnostic did not yield a reusable positive result')
    with tempfile.NamedTemporaryFile(mode='w',dir=cache_dir,delete=False) as stream:
        staging=Path(stream.name)
        try:
            json.dump(record,stream,allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
    return result


def verify_stock(folder,max_time_us):
    manifest=load(folder/MANIFEST)
    cap=load(folder/'capture.json')
    if (cap.get('status')!='captured' or cap.get('touch_anchors') is not True
            or cap.get('frame_witness_source')!=SOURCE or manifest.get('schema')!=SCHEMA):
        raise ValueError('expected completed stock display-clock capture with physical touch anchors')
    uid=UUID(load(folder/'recording.json')['uuid'])
    prior=manifest['moving_diagnostic']
    if (UUID(manifest['recording_uuid'])!=uid or UUID(prior['recording_uuid'])==uid or prior['hitches']<2
            or prior['matched_frames']<4 or len(prior['display_sha256'])!=64):
        raise ValueError('expected a separate positive display-clock diagnostic')
    scene=load(folder/'scene.json')['park']
    if 'park' in prior:
        if (canonical_park(prior['park'])!=canonical_park(scene['park'])
                or prior.get('reference_sha256')!=scene['reference_sha256']):
            raise ValueError('stock display diagnostic park or reference differs')
    elif canonical_park(scene['park'])!='Workshop':
        raise ValueError('legacy display diagnostic only qualifies Workshop')
    result=measure(folder,max_time_us,stock=True,alignment_profile=manifest.get('alignment_profile'))
    if result['run']!=manifest['run'] or result['display_evidence_sha256']['display.ktrace']==prior['display_sha256']:
        raise ValueError('stock display witness identity mismatch')
    return dict(result,witness_sha256=digest(folder/MANIFEST))
