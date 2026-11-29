"""Rebuild a bounded stock-game clock from moving pixels and physical display repeats."""
from pathlib import Path
from uuid import UUID

import cv2
import numpy as np

from ..acquisition_clock import digest,load,phone_log
from ..game_witness import fit_bookends
from ..replaykit.game_scope import game_frame_bounds
from .cadence_pixels import associate,layout_matches,scenery_differences
from .display_events import decode

SOURCE='game-display-cadence'
MANIFEST='display-cadence-witness.json'
SCHEMA='xr2-stock-display-cadence-v1'


def physical_recording(folder,uid,windows,budget):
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
    return phys,holds,trace_error,checks,hashes


def read_cadence_movie(folder,max_time_us):
    """Extract layout images and screenshot grids from the verified marker decode."""
    from av.video.reformatter import VideoReformatter
    small,grids=[],[]
    layout,full_gray=VideoReformatter(),VideoReformatter()
    xy=None
    def observe(frame):
        nonlocal xy
        small.append(layout.reformat(frame,width=207,height=448,format='gray',interpolation='AREA').to_ndarray())
        gray=full_gray.reformat(frame,format='gray').to_ndarray()
        if xy is None:
            h,w=gray.shape
            xy=np.ix_((h*(.18+.70*(np.arange(128)+.5)/128)).astype(int),
                      (w*(.08+.84*(np.arange(80)+.5)/80)).astype(int))
        sums=gray[xy].reshape(32,4,20,4).sum(axis=(1,3))
        grids.append(((sums+8)//16).astype(np.uint8).ravel())
    native,(pts,_,_,_,_)=fit_bookends(folder,max_time_us,observe_frame=observe)
    return native,pts,np.stack(small),np.stack(grids)


def associate_layout(folder,uid,shot,pts,phys,holds,small,*,stock=False):
    """Prefer the historical settled reference, with one authenticated fallback.

    A foreground re-entry toast may temporarily cover the settled toolbar.
    When it yields zero candidate alignments, use the same recording's
    pre-dispatch screenshot from the acknowledged reference-guarded push.
    If neither layout matches a moving diagnostic, its unique raw match
    remains provisional until the independent native screenshot and clock
    evidence prove both endpoints of every anchor were in the game coast.
    Multiple choices still reject. Stock captures never use this fallback.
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
        if (stock or shot.name!='game-coast-opening.png'
                or str(exc)!='expected one distinctive moving-game display alignment, observed 0'):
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



def measure(folder,max_time_us=5000,*,stock=False):
    folder=Path(folder)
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
    native,pts,small,grids=read_cadence_movie(folder,max_time_us)
    windows=load(folder/'marker-bookends.json')['windows']
    phys,holds,trace_error,checks,hashes=physical_recording(folder,uid,windows,max_time_us/1e6)
    match=associate_layout(folder,uid,shot,pts,phys,holds,small,stock=stock)
    error=max(match['max_difference_ms'],match['opposite_anchor_ms'])+trace_error*1000
    if error*1000>max_time_us:
        raise ValueError('independent stock game presentation timing exceeded budget')
    a,b=match['first'],match['last']
    model=dict(native_origin_s=float(pts[a]),phone_origin_s=float(pts[a]+match['offset_s']),
               phone_seconds_per_video_second=1.,heldout_max_absolute_ms=error,all_unique_max_absolute_ms=error)
    coast_anchors=(match['anchors'] if match.get('layout_evidence')=='authenticated-coast-anchor-bracket' else None)
    if coast_anchors is not None:
        lo,hi=game_frame_bounds(folder,native['run'],str(uid),pts,grids,model,coast_anchors=coast_anchors)
    else:
        lo,hi=game_frame_bounds(folder,native['run'],str(uid),pts,grids,model)
    lo,hi=max(lo,a),min(hi,b)
    if lo>=hi:
        raise ValueError('display trace and visually verified foreground game do not overlap')
    # A physically repeated display is represented by a wider movie interval.
    # Keep the existing native-frame continuity rule for downstream Model 1 windows.
    breaks=np.flatnonzero(np.diff(pts[lo:hi+1])>1.5*match['period_s'])+lo+1
    regions=[]
    for first,stop in zip([lo,*breaks],[*breaks,hi+1]):
        if stop-first>=2:
            regions.append(dict(native_start_s=float(pts[first]),native_end_s=float(pts[stop-1]),
                presentation_bound_s=error/1000,first_frame=int(first),last_frame=int(stop-1)))
    if not regions:
        raise ValueError('no supported continuous native gameplay interval')
    longest=max(r['last_frame']-r['first_frame']+1 for r in regions)
    return dict(native,helper_marker_fit=native['marker_fit'],marker_fit=model,method=SOURCE,
                match=match,matched_frames=b-a+1,game_frames=[lo,hi],regions=regions,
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
    return shot


def qualify_diagnostic(folder,*,park=None,reference=None):
    folder=Path(folder)
    # Check raw scene evidence first, before the more expensive cadence decode.
    uid=UUID(load(folder/'recording.json')['uuid'])
    check_prelude(folder,uid,park=park,reference_sha256=digest(reference) if reference is not None else None)
    scene=load(folder/'push-intent.json')['scene']['park']
    if reference is not None:
        from collect_pico_gestures import verify_workshop
        verify_workshop(folder/'before-dispatch.png',reference,closed_door=canonical_park(scene['park'])=='Workshop')
    result=measure(folder)
    if UUID(result['recording_uuid'])!=uid:
        raise ValueError('moving diagnostic recording identity changed')
    return dict(recording_uuid=result['recording_uuid'],hitches=len(result['match']['anchors']),
                matched_frames=result['matched_frames'],display_sha256=result['display_evidence_sha256']['display.ktrace'],
                park=canonical_park(scene['park']),reference_sha256=scene.get('reference_sha256'))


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
    result=measure(folder,max_time_us,stock=True)
    if result['run']!=manifest['run'] or result['display_evidence_sha256']['display.ktrace']==prior['display_sha256']:
        raise ValueError('stock display witness identity mismatch')
    return dict(result,witness_sha256=digest(folder/MANIFEST))
