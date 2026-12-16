#!/usr/bin/env python3
"""One isolated native XR2 recording for a preflighted timed training schedule."""
import argparse
import base64
from collections import Counter
from contextlib import contextmanager, ExitStack, nullcontext
import fcntl
from fractions import Fraction
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import uuid

from bench_pico_disarmed_link import run as check_board
from collect_pico_gestures import start_recording, verify_gameplay, verify_workshop
from play_pico_kickflip import run as play
from record_pico_kickflips import GAME, RUNNER, http, is_reply_timeout, wda_read
from wda_foreground import PLAYBACK_POLL_S, NoReplyTimeout, PlaybackDeadline, PollTiming, V4PollTiming
from xr2_timed_paths.run_comparison import connection
from xr2_timed_paths.replaykit.receive import operator_wait_seconds
from xr2_timed_paths.workshop_bookends import Bookends
from xr2_touch_timeline.capture_utils import ForegroundPort, event_logger, wda_session_id
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.collection.skateboards import validate_slot, SLOTS, PARKS
from trueskate_ai.collection.reset_menu import RESET_GLYPHS,RESET_ENABLED_GLYPH,verify_reset_menu,is_reset_menu

OPS = Path(__file__).resolve().parent


def save(path, data):
    staged = path.with_suffix(path.suffix + '.partial')
    with staged.open('w') as f:
        json.dump(data, f, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    staged.replace(path)


def load(path):
    return json.loads(path.read_text())


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def capture_plan(path, *, cadence=False):
    plan=load(path)
    verify_plan(plan)
    if plan.get('timing_profile') in sched.CONTINUOUS_PROFILES and not cadence:
        raise ValueError('continuous stock plan requires independent display cadence and same-run touch anchors')
    if cadence and plan['duration_ms']==sched.DURATION_MS:
        from compact_timed_pico_plan import compact_plan
        plan=compact_plan(plan)
        plan['timing_parent_sha256']=file_hash(path)
        plan['scheduled_training_intervals_ms']=[list(span) for span in plan['scheduled_training_intervals_ms']]
    return plan


def cadence_options(args):
    prior=getattr(args,'display_cadence_qualification',None)
    if prior and (getattr(args,'recover',False) or getattr(args,'replaykit_config',None)
                  or getattr(args,'frame_witnesses',False) or not args.touch_anchors or not args.marker_helper):
        raise ValueError('stock display cadence requires its own raw qualification, touch anchors and marker helper')
    return prior


def verify_plan(plan):
    step = sched.timed.physical_step(plan, require_version=True)
    sched.timed.verify_retimed_source(plan)
    profile = plan.get('timing_profile')
    duration_ms = sched.profile_duration_ms(profile)
    long_profile = sched.LONG_CONTINUOUS_PROFILES.get(profile)
    if (profile not in (None, *sched.COMPACT_PROFILES, *sched.LONG_CONTINUOUS_PROFILES) or plan.get('schema') != sched.SCHEMA
            or plan.get('board_phase_us') != sched.BOARD_PHASE_US
            or plan.get('duration_ms') != duration_ms or plan['split'] not in ('train','validation','test')):
        raise ValueError('unsupported timed native capture manifest')
    paths = plan['gestures']
    if not paths or len({g['gesture_id'] for g in paths}) != len(paths):
        raise ValueError('missing or duplicate gesture identities')
    mix = plan.get('requested_mix')
    allowed = ({'procedural':.8,'human-derived':.2}, {'procedural':.5,'human-derived':.5})
    pure = profile == 'continuous-155s-stock-v1' and mix == {'procedural':1.,'human-derived':0.}
    if not pure and (mix not in allowed or ((profile in sched.COMPACT_PROFILES or long_profile) and mix != allowed[1])):
        raise ValueError('unsupported requested sequence mix')
    sequence_count = long_profile[3] if long_profile else 10
    expected_counts = {origin:round(weight*sequence_count) for origin,weight in mix.items() if weight}
    if (min(g['onset_ms'] for g in paths) < 0 or max(map(sched.end_ms, paths)) > plan['duration_ms']
            or Counter(s['origin'] for s in plan['sequences']) != expected_counts):
        raise ValueError('plan duration or sequence mix invalid')
    clock = sorted((g for g in paths if g['purpose'] != 'training'), key=lambda g:g['onset_ms'])
    if clock != sched.calibration(duration_ms,profile):
        raise ValueError('wrong sweep identities or holdouts')
    if profile in sched.CONTINUOUS_PROFILES and any(plan.get('preflight',{}).get(k)!=0 for k in ('calibration_fit_gestures','calibration_check_gestures')):
        raise ValueError('continuous stock profile must explicitly declare no in-game calibration sweeps')
    training = {g['gesture_id']:g for g in paths if g['purpose'] == 'training'}
    intervals = tuple(tuple(span) for span in plan.get('scheduled_training_intervals_ms',[]))
    if intervals != sched.training_intervals(duration_ms,profile) or any(
            not any(lo <= g['onset_ms'] and sched.end_ms(g) <= hi for lo,hi in intervals)
            for g in training.values()):
        raise ValueError('training contacts or declared frame windows cross calibration boundaries')
    used = []
    for sequence in plan['sequences']:
        if sequence['origin'] == 'human-derived' and sequence['split'] != plan['split']:
            raise ValueError('human source split leakage')
        for gid in sequence['gesture_ids']:
            gesture = training[gid]
            if sequence['origin'] == 'human-derived' and plan.get('reviewed_only'):
                verified_finger = (sched.reviewed_role(gesture['role'], gesture['role_source'],
                    gesture['source_geometry_status']) and gesture['finger'] == ('index','middle').index(gesture['role']))
                verified_spin = (sequence.get('label_origin') == 'model1-prediction'
                    and gesture.get('source_track') == gesture['finger'] == 2 and gesture['role'] == 'spin'
                    and gesture['role_source'] == 'fixed_spin' and gesture['source_geometry_status'] == 'as_proposed')
                if not (verified_finger or verified_spin):
                    raise ValueError('reviewed-only schedule includes an unverified finger or path')
            if training[gid]['sequence_id'] != sequence['sequence_id']:
                raise ValueError('inconsistent gesture-to-sequence assignment')
            used.append(gid)
    if Counter(used) != Counter(training.keys()):
        raise ValueError('unaccounted for training contacts')
    sched.check_contact_profile(paths, plan.get('contact_profile', 'all'))
    if plan.get('preflight', {}).get('receipt_step_us', step) != step:
        raise ValueError('plan preflight cadence disagrees with physical profile')
    sched.preflight(paths, plan['duration_ms'], report_step_us=step)
    return sched.forecast_windows(paths, duration_ms,profile)


def native_timeline(movie, ffprobe, *, include_codec=False):
    """Decode every video frame; retain its integer native presentation timestamp."""
    entries='frame=pts,best_effort_timestamp,width,height:stream=time_base,nb_frames,width,height'
    if include_codec:entries+=',codec_name'
    threads=os.environ.get('TRUESKATE_NATIVE_DECODE_THREADS','4')
    if threads not in ('1','2','3','4'):
        raise ValueError('native decode threads must be in 1..4')
    result = subprocess.run([ffprobe, '-v','error','-err_detect','explode','-threads',threads,'-select_streams','v:0',
        '-show_frames','-show_streams','-show_entries',entries,
        # Default four threads, but a concurrent worker may use fewer. This is
        # still a full strict decode, not a packet/metadata frame count.
        '-of','json',str(movie)], check=True, capture_output=True, text=True, timeout=600)
    if result.stderr.strip():
        raise ValueError('native decoder reported a damaged frame')
    meta = json.loads(result.stdout)
    stream, = meta['streams']
    frames = meta['frames']
    if not frames or len(frames) < 2 or (
            stream.get('nb_frames') not in (None,'N/A','0') and len(frames) != int(stream['nb_frames'])):
        raise ValueError('native decoded frame count differs from header')
    ticks = [int(row['pts']) for row in frames]
    if any(a >= b for a,b in zip(ticks,ticks[1:])) or any(
            frame['width'] != stream['width'] or frame['height'] != stream['height'] for frame in frames):
        raise ValueError('native PTS or dimensions changed')
    scale = Fraction(stream['time_base'])
    pts = [float(t*scale) for t in ticks]
    if scale <= 0:
        raise ValueError('invalid movie clock time base')
    return dict(width=stream['width'],height=stream['height'],time_base=str(scale),pts=ticks,
                **({'codec_name':stream.get('codec_name')} if include_codec else {})), pts


def validate_duration(pts, min_seconds):
    duration = pts[-1]-pts[0]
    # Upper bound: the longest native recording profile (one minute unless a long profile).
    longest=max(sched.recording_seconds(p) for p in (None,*sched.LONG_CONTINUOUS_PROFILES))
    if not min_seconds <= duration <= longest or len(pts) < .95*60*duration:
        raise ValueError(f'native clip duration or frame count failed: {duration:.3f}s/{len(pts)}')
    return dict(frames=len(pts), duration_s=duration, max_frame_gap_s=max(b-a for a,b in zip(pts,pts[1:])))


# Different boards matched at most 19 geometrically consistent grip features
# across 1,579 saved cross-board pairs; the same board typically matches ~90.
GRIP_FEATURE_MATCHES = 25


def grip_feature_matches(image,reference):
    """Count grip features that one perspective map carries from reference to live.

    Tolerates the board turning, shifting and wearing between the start of a
    take and the motion check; the colour comparison alone does not.
    """
    import cv2
    import numpy as np
    sift=cv2.SIFT_create()
    def features(path):
        frame=cv2.resize(cv2.imread(str(path)),(414,896))
        return sift.detectAndCompute(cv2.cvtColor(frame[340:670,140:280],cv2.COLOR_BGR2GRAY),None)
    (ka,da),(kb,db)=features(reference),features(image)
    if da is None or db is None or len(ka)<4 or len(kb)<4:
        return 0
    good=[m for m,n in (x for x in cv2.BFMatcher().knnMatch(da,db,k=2) if len(x)==2) if m.distance<.75*n.distance]
    if len(good)<4:
        return len(good)
    src=np.float32([ka[m.queryIdx].pt for m in good]);dst=np.float32([kb[m.trainIdx].pt for m in good])
    _,mask=cv2.findHomography(src,dst,cv2.RANSAC,5.0)
    return int(mask.sum()) if mask is not None else 0


def grip_orientation_error(image,reference):
    """Compare both directions of the calibrated 180-degree board-plane flip.

    The upright XR settled board is foreshortened by perspective, so merely
    rotating the narrow RGB crop does not compare the same physical grip.
    This fixed projective involution was measured on the same equipped board
    before/after a session-marker reset at one independently matched park.
    Compare the original 20 × 107 interior patch in both directions, without
    fitting a transform or relaxing the existing 12-intensity threshold.
    """
    import cv2
    import numpy as np
    live=cv2.imread(str(image))
    known=cv2.imread(str(reference))
    if live is None or known is None:
        raise ValueError('unreadable grip evidence')
    live,known=(cv2.resize(frame,(414,896)).astype(np.float32) for frame in (live,known))
    def patch(frame):
        return frame[443:550,197:217]
    direct=float(np.abs(patch(live)-patch(known)).mean())
    if direct<=12:
        return direct,dict(grip_orientation='direct')
    # y'=(b-y)/(1+c*y), x'-cx=sqrt(1+b*c)*(x-cx)/(1+c*y).
    # The denominator is negative on this interior patch. Applying the
    # reflection twice gives identity; sampled coordinates remain on the grip.
    b,c,cx=301.32,-.0028933,206.43
    x,y=np.meshgrid(np.arange(197,217,dtype=np.float32),np.arange(443,550,dtype=np.float32))
    denominator=1+c*y
    tx=(cx+np.sqrt(1+b*c)*(x-cx)/denominator).astype(np.float32)
    ty=((b-y)/denominator).astype(np.float32)
    def flipped(frame):
        return cv2.remap(frame,tx,ty,cv2.INTER_LINEAR)
    forward=float(np.abs(patch(live)-flipped(known)).mean())
    reverse=float(np.abs(patch(known)-flipped(live)).mean())
    # Reciprocal comparison prevents a one-sided small match on a distorted
    # or largely blank grip from claiming the reversed orientation.
    return max(forward,reverse),dict(grip_orientation='reversed',grip_direct_error=direct,
                                      grip_reversed_errors=[forward,reverse])



def idle_navigation_options(args):
    """Opt in only for the named recursive parks and explicitly protected paths."""
    return {'allow_idle_navigation':True} if (getattr(args,'allow_idle_navigation',False)
                                               and args.park in PARKS) else {}


def menu_check_options(args):
    """Advisory screenshot menu checks: opt-in, recursive named parks only (DEPLOYMENT.md)."""
    return {'menu_check':False} if (getattr(args,'advisory_menu_check',False) and args.park in PARKS) else {}


def deck_approval(approvals, park, skateboard, score=None):
    """Agent-approved deck appearance for this park and board (operator instruction 2026-12-08).

    An agent writes an entry only after looking at a rejected screenshot and its
    reference and seeing the same deck (e.g. respawned rotated 180 degrees).
    """
    if approvals is None or skateboard is None or not Path(approvals).is_file():
        return None
    source=load(approvals)
    if source.get('schema')!='deck-check-agent-approval-v1':
        raise ValueError('unknown deck approval schema')
    return next((dict(e,approvals_sha256=file_hash(approvals)) for e in source.get('approvals',[])
                 if e.get('park')==park and e.get('skateboard')==skateboard
                 and (score is None or 'max_grip_error' not in e or score<=e['max_grip_error'])),None)


def validate_scene(image, park_reference, park, deck_reference, deck, *, skateboard=None, skateboard_reference=None,
                   allow_idle_navigation=False, menu_check=True, deck_approvals=None):
    # Workshop has distinct closed-door landmarks; other settled park views
    # use four independently matched regions above the equipped skateboard.
    if allow_idle_navigation and park not in PARKS:
        raise ValueError('idle navigation allowance is limited to named recursive parks')
    idle={'allow_idle_navigation':True} if allow_idle_navigation else {}
    park_proof = dict(verify_workshop(image, park_reference, closed_door=park in ('Workshop', 'The Workshop'), menu_check=menu_check, **idle), park=park)
    if not menu_check:
        if park not in PARKS:
            raise ValueError('advisory menu check is limited to named recursive parks')
        from collect_pico_gestures import menu_flags
        park_proof['menu_check']=dict(mode='advisory',flags=menu_flags(image,**idle))
    if skateboard is not None:
        validate_slot(skateboard)
        if not skateboard_reference or deck is not None or deck_reference is not None:
            raise ValueError('skateboard requires its own reference')
    reference = skateboard_reference if skateboard is not None else deck_reference
    deck_proof = dict(id=skateboard if skateboard is not None else deck or 'unidentified', screenshot_sha256=file_hash(image))
    if reference:
        import cv2
        import numpy as np
        if skateboard is not None:
            score,orientation=grip_orientation_error(image,reference)
        else:
            def patch(path):
                frame = cv2.resize(cv2.imread(str(path)), (414,896))
                # Legacy deck references retain their original comparison.
                return frame[443:550,197:217].astype('float32')
            a,b = patch(image),patch(reference)
            score = float(np.abs(a-b).mean())
            orientation={}
        matches=grip_feature_matches(image,reference) if skateboard is not None and score > 12 else None
        if matches is not None:
            deck_proof['grip_feature_matches']=matches
            if matches>=GRIP_FEATURE_MATCHES:
                deck_proof['deck_check']='feature-matched'
        matched=deck_proof.get('deck_check')=='feature-matched'
        approval=deck_approval(deck_approvals,park,skateboard,score) if score > 12 and not matched else None
        if score > 12 and not matched and approval is None:
            raise ValueError('visible deck differs from the supplied deck reference')
        if approval is not None:
            deck_proof.update(deck_check='agent-approved',deck_approval=approval)
        deck_proof.update(reference_sha256=file_hash(reference), grip_mean_abs_colour_error=score,
                          evidence='operator-identified reference and visible grip comparison',**orientation)
    else:
        deck_proof['evidence']='screenshot only; deck identity unassigned'
    return {"park": park_proof, "skateboard" if skateboard is not None else "deck": deck_proof}


def reusable_selection(args, selector, qualification_sha256):
    """Read a previous completed capture's verified selection, never infer identity
    from an unverified new screenshot. Selector state is exclusive and qualified.
    """
    from trueskate_ai.collection.skateboards import verify_selection
    previous = getattr(args,'previous_selection',None)
    if previous is None:
        return None
    previous=Path(previous).resolve()
    capture=(load(previous/'capture.json') if (previous/'capture.json').is_file() else
             validate_raw_acquisition(previous)['capture'])
    if capture.get('status')!='captured':
        raise ValueError('previous selection must come from a completed capture')
    scene=load(previous/'scene.json')
    park,slot=scene['park']['park'],scene['skateboard']['id']
    proof=verify_selection(previous,scene,park,slot)
    if (proof['profile_sha256']!=selector.identity or proof['qualification_sha256']!=qualification_sha256):
        return None
    current=selector.current()
    if (current['park'],current['skateboard'])!=(park,slot):
        return None
    if (scene['park']['screenshot_sha256']!=file_hash(previous/'before.png')
            or scene['park']['reference_sha256']!=file_hash(previous/'park-reference.png')):
        raise ValueError('previous independently checked park evidence differs')
    return previous,scene,proof


def reuse_receipt(selector, previous, proof, kind):
    """Retain the exact originally selected and gameplay screenshots locally."""
    prior=proof[kind]
    def copy_evidence(receipt, label):
        source=(previous/receipt['path']).resolve()
        dest=selector.out/f'reused-{kind}-{label}.png'
        shutil.copyfile(source,dest)
        copied=dict(path=str(dest.relative_to(selector.out.parent)),sha256=file_hash(dest))
        if copied['sha256']!=receipt['sha256']:
            raise ValueError('previous selection screenshot changed during copy')
        if 'location' in receipt:
            copied['location']=copy_evidence(receipt['location'],label+'-location')
        return copied
    return dict(kind=kind,target=prior['target'],selected=copy_evidence(prior['selected'],'selected'),
                gameplay=copy_evidence(prior['gameplay'],'gameplay'),
                evidence='unchanged qualified selection; copied original receipt and current scene check',
                previous_selection_sha256=file_hash(previous/'scene-selection.json'))


def settled_gameplay_receipt(selector, label, receipt, *, allow_hub_dismissal, verify=None, allow_transient=False):
    """Dismiss a positively identified idle hub once, outside any recorder.

    The fixed selector checks foreground, idle recorder and reservation before
    its tap. A fresh strict gameplay frame is mandatory afterward; hub frames
    themselves remain excluded, and other overlays never trigger a tap.
    """
    from trueskate_ai.collection import gameplay_filter as menu
    verify=verify or verify_gameplay
    shot=selector.out.parent/receipt['path']
    try:
        verify(shot)
        return receipt,False
    except ValueError:
        if shot.is_file() and is_reset_menu(shot):
            raise ValueError('RESET menu visible; no utility reset or automatic hub dismissal')
        if not allow_hub_dismissal or not shot.is_file():
            if allow_transient:
                return None,False
            raise
        red,teal=menu.menu_bar_score(shot)
        if (menu.hub_nav_score(shot)[0]<4 or
                (red>menu.RED_THRESH and teal>menu.TEAL_THRESH) or
                menu.is_editor_frame(shot) or menu.is_bolt_modal_frame(shot)):
            if allow_transient:
                return None,False
            raise
    # Fixed XR point outside the bottom navigation and protected controls.
    selector.execute([['tap',350,750]])
    for _ in range(6):
        selector.sleep(.5)
        receipt=selector.shot(label+'-after-hub-dismissal')
        try:
            verify(selector.out.parent/receipt['path'])
        except ValueError:
            continue
        return receipt,True
    raise ValueError('hub dismissal did not produce strict gameplay after one tap')



def short_reset_press(selector):
    """50 ms utility reset without changing the qualified menu-selector code."""
    selector.check_idle()
    selector.request(selector.base+'/wda/touchAndHold',dict(x=207,y=50,duration=.05),timeout=8)
    selector.sleep(selector.profile['tap_wait'])


def set_session_marker(args,selector,before):
    """One bounded marker set, on an independently checked current park and board.

    Never open this menu in a recording. Fixed coordinates are enabled by the
    selector's owned viewport, lease and idle-foreground guards, and each action
    is conditioned on the original scene or the positive Reset menu receipt.
    """
    root=selector.out.parent
    reference=root/before['path']
    def scene(receipt):
        return validate_scene(root/receipt['path'],args.park_reference,args.park,None,None,
                              skateboard=args.skateboard,skateboard_reference=reference,
                              **idle_navigation_options(args))
    expected=selector.current()
    if expected['park']!=args.park or expected['skateboard']!=args.skateboard:
        raise ValueError('marker selection does not match requested stock scene')
    scene(before)
    selector.check_idle()
    selector.request(selector.base+'/wda/touchAndHold',dict(x=207,y=50,duration=1.2),timeout=8)
    selector.sleep(.5)
    menu=selector.shot('session-marker-menu')
    try:
        menu_scores=verify_reset_menu(root/menu['path'])
    except ValueError:
        menu_scores=verify_reset_menu(root/menu['path'],already_set=True)
        already_set=True
        after_set=menu
    else:
        already_set=False
        selector.execute([['tap',150,168]])
        after_set=selector.shot('session-marker-after-set')
    # Some versions keep the menu open; never blindly tap close if it already
    # returned to gameplay. An unknown post-action overlay fails closed.
    try:
        after_header=verify_reset_menu(root/after_set['path'],header_only=True)
    except ValueError:
        scene(after_set)
        after_header=None
        closed=False
    else:
        selector.execute([['tap',26,40]])
        closed=True
    after=selector.shot('session-marker-gameplay')
    proof=scene(after)
    if selector.current()!=expected:
        raise ValueError('selection changed while setting session marker')
    return dict(before=before,menu=menu,after_set=after_set,after=after,
                menu_match=menu_scores,after_set_header_match=after_header,already_set=already_set,scene=proof,
                hold=[207,50,1.2],set=None if already_set else [150,168],close=[26,40] if closed else None)


def prepare_scene_selection(args, selector, qualification_sha256):
    """Reuse only the independently checked park/board within exclusive state.

    Selecting a park that is already loaded does not necessarily restore its
    saved start. Permit one guarded reset and a bounded alternate reload with
    at most four further short resets outside the recorder, then require
    the original independent scenery reference before taking a new grip image.
    A failed reset never changes the reference or its matching thresholds.
    """
    reset_count=0
    hub_dismissed=False
    idle=idle_navigation_options(args)
    def guard_scene(shot):
        return verify_gameplay(shot,**idle)
    def checked_park(label,receipt=None,*,reset_limit=1):
        nonlocal reset_count,hub_dismissed
        if selector.current()['park']!=args.park:
            raise ValueError('qualified park state differs before reset')
        if receipt is None:
            receipt=selector.shot(label)
        receipt,dismissed=settled_gameplay_receipt(selector,label,receipt,
            allow_hub_dismissal=not hub_dismissed and not idle,verify=guard_scene)
        hub_dismissed=hub_dismissed or dismissed
        def check(candidate,*,guard=False):
            shot=selector.out.parent/candidate['path']
            # Never tap reset from an unknown overlay. The only eligible
            # post-reset action is the same one-use, positive hub dismissal.
            if guard:
                guard_scene(shot)
            try:
                verify_workshop(shot,args.park_reference,closed_door=args.park in ('Workshop','The Workshop'),**idle)
            except ValueError:
                return False
            return True
        if check(receipt,guard=True):
            return receipt
        while reset_count<reset_limit:
            # The previous fresh screenshot passed the strict gameplay guard.
            # No repeated short resets are sent in a native recorder.
            guard_scene(selector.out.parent/receipt['path'])
            reset_count+=1
            short_reset_press(selector)
            for _ in range(6):
                receipt=selector.shot(label+'-after-reset')
                settled,dismissed=settled_gameplay_receipt(selector,label+'-after-reset',receipt,
                    allow_hub_dismissal=not hub_dismissed and not idle,allow_transient=reset_count==1,verify=guard_scene)
                hub_dismissed=hub_dismissed or dismissed
                if settled is not None:
                    receipt=settled
                    if check(receipt):
                        return receipt
                selector.sleep(.5)
            # Only a fresh positively guarded scene can justify another press.
            guard_scene(selector.out.parent/receipt['path'])
        return None

    detour=None
    def reselect_via_alternate():
        nonlocal detour
        if not idle or detour is not None:
            raise ValueError('settled park reference failed; alternate reselect unavailable or already used')
        # Re-selecting the same park can leave its previous game position.
        # Exactly one deterministic alternate route actually reloads the park.
        guard_scene(selector.out.parent/selector.shot('before-park-detour')['path'])
        alternate=PARKS[0] if args.park==PARKS[1] else PARKS[1]
        detour=selector.select('park',alternate)
        guard_scene(selector.out.parent/detour['gameplay']['path'])
        return selector.select('park',args.park)

    reuse=reusable_selection(args,selector,qualification_sha256)
    park_receipt=board_receipt=None
    fresh=False
    reuse_needs_reload=False
    if reuse:
        previous,scene,proof=reuse
        same_reference=scene['park']['reference_sha256']==file_hash(args.park_reference)
        if scene['park']['park']==args.park and same_reference:
            # After a short reset the deck or marker check can fail on
            # these routes. For a moved view only, use the existing guarded
            # detour before any reset. Settled views still reuse directly.
            direct_reload=(bool(idle) and scene['skateboard']['id']==args.skateboard
                           and (args.park,args.skateboard) in (('SLS 2015: New Jersey',2),
                                                               ('Skatepark: Double Infinity',0),
                                                               ('Skatepark: Double Infinity',1)))
            if checked_park('reuse-park-start',reset_limit=0 if direct_reload else 1) is not None:
                park_receipt=reuse_receipt(selector,previous,proof,'park')
            else:
                reuse_needs_reload=True
    if park_receipt is None and reuse_needs_reload and idle:
        # Re-selecting the current park can keep its game position. Allow
        # one alternate-park reload and require the same scenery reference.
        fresh=True
        park_receipt=reselect_via_alternate()
        if checked_park('detoured-park-start',reset_limit=5) is None:
            raise ValueError('settled park reference failed after one alternate park detour')
    if park_receipt is None:
        fresh=True
        park_receipt=selector.select('park',args.park)
        if checked_park('fixed-park-start') is None:
            if idle:
                park_receipt=reselect_via_alternate()
                if checked_park('detoured-park-start',reset_limit=5) is None:
                    raise ValueError('settled park reference failed after one alternate park detour')
            else:
                raise ValueError('settled park reference failed after fixed selection and guarded reset')
    if reuse and scene['skateboard']['id']==args.skateboard:
        shot=selector.out.parent/selector.shot('reuse-board-check')['path']
        try:
            validate_scene(shot,args.park_reference,args.park,None,None,
                           skateboard=args.skateboard,skateboard_reference=previous/'skateboard-reference.png',**idle)
        except ValueError:
            guard_scene(shot)  # never navigate a menu from an overlay
        else:
            board_receipt=reuse_receipt(selector,previous,proof,'skateboard')
    if board_receipt is None:
        fresh=True
        board_receipt=selector.select('skateboard',args.skateboard)
    selection=dict(profile_sha256=selector.identity,qualification_sha256=qualification_sha256,
                   park=park_receipt,skateboard=board_receipt)
    retained=selector.verify_game('park',args.park)
    selection['park_retained']=checked_park('retained-park',retained)
    if selection['park_retained'] is None and idle:
        # A park/board menu can discard the existing marker. Re-enter the same
        # fixed park from a verified idle scene, then use its original reference.
        fresh=True
        selection['park']=reselect_via_alternate()
        selection['park_retained']=checked_park('reselected-park-start',reset_limit=5)
    if selection['park_retained'] is None:
        raise ValueError('settled park reference failed after skateboard selection')
    # The fresh grip reference must follow an independently matched park view.
    selection['skateboard_retained']=selector.verify_game('skateboard',args.skateboard)
    if detour is not None:
        selection['park_detour']=detour
    if idle and fresh:
        marker=set_session_marker(args,selector,selection['skateboard_retained'])
        selection['session_marker']=marker
        selection['skateboard_retained']=marker['after']
        selection['park_retained']=marker['after']
    return selection




def skateboard_options(args):
    if getattr(args, "skateboard", None) is None:
        return {}
    return {"skateboard": args.skateboard, "skateboard_reference": args.skateboard_reference}


def cadence_dispatch_guard(args,phone,recording,deadline,expired,*,minimum=0.,assert_selection=None):
    """Bound every pre-dispatch request by the owned recorder and time budget."""
    def budget():
        remaining=deadline-time.monotonic()
        if expired.is_set() or args.pause_file.exists() or remaining<=minimum:
            raise RuntimeError('cadence reset lost native time budget or operator pause')
        return remaining
    if assert_selection is not None:
        assert_selection()
    # Status reads tolerate one late WDA reply inside the same budget; the checks are unchanged.
    active=wda_read(phone+'/wda/video',budget,request=http)['value']
    if (not active or uuid.UUID(active['uuid'])!=uuid.UUID(recording['uuid'])
            or recording.get('recovered_start')):
        raise RuntimeError('cadence reset lost its owned active recorder')
    if wda_read(phone+'/wda/activeAppInfo',budget,request=http)['value']['bundleId']!=GAME:
        raise RuntimeError('cadence reset lost True Skate foreground')
    return budget()


def _rolling_scene_shot(args,phone,recording,deadline,expired,assert_selection):
    """One read-only sample during the unlabelled coast. Never substitutes for the reset check."""
    started=time.monotonic()
    limit=min(started+3.,deadline-2.)  # Preserve the ordinary pre-reset shot's minimum.
    def guard():
        return cadence_dispatch_guard(args,phone,recording,limit,expired,assert_selection=assert_selection)
    folder=args.out/'cadence-prelude'
    shot=folder/'rolling-shot.png'
    proof=folder/'rolling-shot.json'
    if not folder.is_dir() or folder.is_symlink() or proof.exists() or proof.is_symlink():
        raise RuntimeError('rolling shot requires the original prelude and fresh evidence')
    guard()
    # Claim this recording's one request before sending it. A lost reply leaves
    # the claim in place and cannot trigger a second attempt.
    with shot.open('xb') as image:
        sent=time.monotonic()
        timeout=min(2.,limit-sent)
        if timeout<=0 or expired.is_set() or args.pause_file.exists():
            raise RuntimeError('rolling shot lost time budget or operator pause')
        encoded=http(phone+'/screenshot',timeout=timeout)['value']
        received=time.monotonic()
        if received-sent>timeout:
            raise TimeoutError('rolling screenshot exceeded its reply budget')
        image.write(base64.b64decode(encoded,validate=True))
    digest=verify_gameplay(shot,**idle_navigation_options(args))
    guard()
    checked=time.monotonic()
    with proof.open('x') as stream:
        json.dump(dict(recording_uuid=recording['uuid'],screenshot=shot.name,screenshot_sha256=digest,
                       guard_start_host_s=started,request_start_host_s=sent,reply_end_host_s=received,
                       guard_end_host_s=checked),stream,allow_nan=False)
    if time.monotonic()>=limit:
        raise RuntimeError('rolling shot exceeded its prelude budget')


def restore_cadence_dispatch_start(args,phone,base,recording,deadline,expired,event,*,assert_selection=None):
    """At most one unlabelled reset, after opening bookends and before dispatch.

    The rolling diagnostic push can move a board off the saved start on a
    non-Workshop park. Never change the independently identified reference.
    The ordinary verify_dispatched_scene() still has to pass before any labels.
    """
    def guard(minimum=0.):
        return cadence_dispatch_guard(args,phone,recording,deadline,expired,
                                      minimum=minimum,assert_selection=assert_selection)
    if os.getenv('TRUESKATE_V4_GAME_RETURN')=='1' and os.getenv('TRUESKATE_V4_ROLLING_SHOT')=='1':
        _rolling_scene_shot(args,phone,recording,deadline,expired,assert_selection)
    remaining=guard(2.)
    shot=args.out/'cadence-reset-before.png'
    shot.write_bytes(base64.b64decode(http(phone+'/screenshot',timeout=min(2.,remaining))['value'],validate=True))
    idle=idle_navigation_options(args)
    verify_gameplay(shot,**idle)
    try:
        # The diagnostic push normally changes the view. Avoid expensive
        # geometry recovery before the known safe one-time reset; the full
        # independent scene matcher still runs after it and before motion.
        verify_workshop(shot,args.park_reference,closed_door=False,allow_geometry_fallback=False,**idle)
    except ValueError:
        pass
    else:
        guard()
        event('cadence-reset-not-needed',recording_uuid=recording['uuid'],screenshot_sha256=file_hash(shot))
        return
    rect=http(base+'/window/rect',timeout=min(1.,guard(1.)))['value']
    if (rect['width'],rect['height'])!=(414,896):
        raise RuntimeError('cadence reset requires independently qualified XR portrait viewport')
    # Check again immediately before the only possible tap. A lost response
    # or failed settled reference cannot trigger a second reset.
    remaining=guard(1.)
    intent=dict(recording_uuid=recording['uuid'],park=args.park,
                reference_sha256=file_hash(args.park_reference),screenshot_sha256=file_hash(shot),
                coordinate=[207,50],duration_s=.05,unlabelled=True)
    if (args.out/'cadence-reset-intent.json').exists():
        raise RuntimeError('cadence reset already attempted')
    save(args.out/'cadence-reset-intent.json',intent)
    event('cadence-reset-intent',**intent)
    remaining=deadline-time.monotonic()
    if expired.is_set() or args.pause_file.exists() or remaining<=1.:
        raise RuntimeError('cadence reset lost native time budget or operator pause')
    try:
        http(base+'/wda/touchAndHold',dict(x=207,y=50,duration=.05),timeout=min(4.,remaining-.5))
    except Exception as exc:
        if not is_reply_timeout(exc):
            raise
        # The reply was lost; the tap may or may not have run. Never tap again.
        # Record what the screen shows; the independent scene matcher
        # (verify_dispatched_scene) still decides before any motion.
        after=args.out/'cadence-reset-after.png'
        lost=dict(recording_uuid=recording['uuid'])
        try:
            after.write_bytes(base64.b64decode(wda_read(phone+'/screenshot',lambda:guard(.5),cap=2.,request=http)['value'],validate=True))
            lost['screenshot_sha256']=file_hash(after)
        except Exception as shot_exc:
            if not is_reply_timeout(shot_exc):
                raise
        guard()
        event('cadence-reset-reply-lost',**lost)
        return
    guard()
    event('cadence-reset-acknowledged',recording_uuid=recording['uuid'])



def queue_deck_review(args, rejected):
    """Leave a failed deck check for an agent's visual review (approve-deck.py)."""
    try:
        queue=args.out.parent/'deck-review-queue'/args.out.name;queue.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(rejected,queue/rejected.name)
        if getattr(args,'skateboard_reference',None):
            shutil.copyfile(args.skateboard_reference,queue/'skateboard-reference.png')
        (queue/'pending.json').write_text(json.dumps(dict(park=args.park,skateboard=getattr(args,'skateboard',None),take=args.out.name)))
    except OSError:
        pass


def verify_dispatched_scene(args, phone, deadline, event):
    """Allow the iOS app switch animation to settle within the existing dispatch budget."""
    image = args.out/'before-dispatch.png'
    approvals = args.out.parent/'deck-check-approvals.json'
    attempt = 0
    while (remaining := deadline - time.monotonic()) > 0:
        attempt += 1
        started = time.monotonic()
        encoded = http(phone+'/screenshot',timeout=min(2.,remaining))['value']
        received = time.monotonic()
        image.write_bytes(base64.b64decode(encoded,validate=True))
        timing = dict(attempt=attempt,request_start_host_s=started,reply_end_host_s=received)
        try:
            proof = validate_scene(image,args.park_reference,args.park,args.deck_reference,args.deck, **skateboard_options(args),**idle_navigation_options(args),**menu_check_options(args),
                                   **({'deck_approvals':approvals} if approvals.is_file() else {}))
        except ValueError as exc:
            rejected = args.out/f'before-dispatch-rejected-{attempt}.png'
            image.rename(rejected)
            event('dispatch-scene',**timing,screenshot=rejected.name,verified=False,error=str(exc))
            if 'visible deck differs' in str(exc):
                queue_deck_review(args,rejected)
            time.sleep(max(0.,min(.10,deadline-time.monotonic())))
        else:
            board=proof.get('skateboard',{})
            event('dispatch-scene',**timing,screenshot=image.name,verified=True,
                  **({'deck_check':'agent-approved','deck_approval_sha256':board['deck_approval']['approved_screenshot_sha256'],
                      'grip_mean_abs_colour_error':board['grip_mean_abs_colour_error']} if board.get('deck_check') else {}))
            return proof
    raise ValueError('settled stock scene did not match before the motion dispatch deadline')


@contextmanager
def cleanup_step(stage, event):
    """Report cleanup failures while preserving an earlier capture or cleanup exception."""
    primary = sys.exc_info()[1]
    try:
        yield
    except Exception as exc:
        if primary is None:
            raise
        primary.add_note(f'{stage} also failed: {exc}')
        event('cleanup-failed',stage=stage,error=str(exc))


def recorder_timing(out, **fields):
    """Append-only recorder stop/pull timings (diagnostic; never read by admission)."""
    with (out/'recorder-timing.jsonl').open('a') as f:
        f.write(json.dumps(dict(host_s=time.monotonic(),**fields))+'\n')


def stop_owned_recording(out, phone):
    record = load(out/'recording.json')
    uid = str(uuid.UUID(record['uuid'])).upper()
    active = http(phone+'/wda/video')['value']
    if active is not None:
        if str(uuid.UUID(active['uuid'])).upper() != uid:
            raise ValueError('a different recording is active; check saved UUID before recovery')
        try:
            asked = time.monotonic()
            stopped = http(phone+'/wda/video/stop',{},timeout=75)['value']
            recorder_timing(out,step='stop',reply_s=time.monotonic()-asked,
                            reply_bytes=len(json.dumps(stopped)))
        except Exception:
            if http(phone+'/wda/video')['value'] is not None:
                raise
            stopped = None
        if stopped and stopped.get('uuid') and str(uuid.UUID(stopped['uuid'])).upper() != uid:
            raise ValueError('stop returned another UUID')
        save(out/'stop.json',dict(uuid=uid,confirmed=bool(stopped and stopped.get('uuid'))))


@contextmanager
def recorder_deadline(out, phone, deadline, event):
    """Submit an exact-UUID stop before one minute even if a foreground call stalls."""
    expired = threading.Event()
    def expire():
        expired.set()
        event('recording-deadline')
        try:
            stop_owned_recording(out,phone)
        except Exception as exc:
            event('deadline-stop-failed',error=str(exc))
    guard = threading.Timer(max(0,deadline-time.monotonic()),expire)
    guard.daemon = True
    guard.start()
    try:
        yield expired
    finally:
        guard.cancel()
        guard.join()
        with cleanup_step('deadline stop',event):
            stop_owned_recording(out,phone)


def finish_recording(out, phone, service, ffprobe, minimum_seconds, event, attachment_directory=None):
    """Reconcile the exact recording and keep a verified export before deletion."""
    stop_owned_recording(out,phone)
    return export_stopped_recording(out,service,ffprobe,minimum_seconds,event,attachment_directory)


NATIVE_DECODE_RECEIPT='native-decode.json'


def native_decode_material(out,uid):
    """Reproduce strict decode identity from the exact saved native export."""
    exp=load(out/'export.json')
    timeline=load(out/'native-clock.json');pts=load(out/'native_pts.json')
    ticks=timeline['pts'];scale=Fraction(timeline['time_base'])
    movie=out/'native.mp4'
    if (exp['uuid']!=uid or movie.stat().st_size!=exp['bytes'] or file_hash(movie)!=exp['sha256']
            or len(ticks)<2 or scale<=0
            or any(type(t) is not int for t in ticks) or any(a>=b for a,b in zip(ticks,ticks[1:]))
            or pts!=[float(t*scale) for t in ticks]
            or any(type(timeline[k]) is not int or timeline[k]<=0 for k in ('width','height'))):
        raise ValueError('strict native decode checkpoint has inconsistent clock or dimensions')
    return dict(schema='strict-native-full-decode-v1',recording_uuid=uid,
                movie_sha256=exp['sha256'],movie_bytes=exp['bytes'],
                evidence={name:file_hash(out/name) for name in
                          ('recording.json','export.json','native-clock.json','native_pts.json')},
                frames=len(pts))


def decoded_native(out,uid,ffprobe,expected_codec,*,checkpoint=False):
    """Resume a completed full decode only if its durable exact export binding matches."""
    proof=out/NATIVE_DECODE_RECEIPT
    if proof.is_file():
        if load(proof)!=native_decode_material(out,uid):
            raise ValueError('strict native decode checkpoint differs from saved evidence')
        return load(out/'native-clock.json'),load(out/'native_pts.json')
    timeline,pts=native_timeline(out/'native.mp4',ffprobe,include_codec=True) if expected_codec else native_timeline(out/'native.mp4',ffprobe)
    save(out/'native-clock.json',timeline)
    save(out/'native_pts.json',pts)
    if checkpoint:
        save(proof,native_decode_material(out,uid))
    return timeline,pts


def export_stopped_recording(out,service,ffprobe,minimum_seconds,event,attachment_directory=None,*,cleanup_guard=None):
    """Fully decode a saved stopped UUID before exact deletion; never call WDA stop."""
    record = load(out/'recording.json')
    uid = str(uuid.UUID(record['uuid'])).upper()
    movie, proof = out/'native.mp4', out/'export.json'
    if proof.exists():
        saved = load(proof)
        if (saved['uuid'] != uid or movie.stat().st_size != saved['bytes']
                or file_hash(movie) != saved['sha256']):
            raise ValueError('stored native file differs from its verified export')
    else:
        temp = out/'native.mp4.partial'
        folder = attachment_directory or 'Attachments'
        asked = time.monotonic()
        exported = service('pull_phone_file.py','--path',folder+'/'+record['uuid'],'--output',str(temp))
        recorder_timing(out,step='pull',seconds=time.monotonic()-asked,bytes=exported.get('bytes'))
        if not temp.is_file() or not temp.stat().st_size == exported['bytes'] > 0:
            raise ValueError('partial phone export retained; attachment preserved')
        temp.replace(movie)
        save(proof,dict(uuid=uid,bytes=exported['bytes'],sha256=file_hash(movie)))
    expected_codec=record.get('requested_native_codec')
    timeline,pts=decoded_native(out,uid,ffprobe,expected_codec,checkpoint=cleanup_guard is not None)
    # A complete decoded backup is retained even if the shorter or sparse recording
    # later fails scientific admission. Never remove another recording.
    with cleanup_guard() if cleanup_guard else nullcontext():
        if attachment_directory:
            before = service('delete_phone_recordings.py')
            listed = {str(uuid.UUID(x)).upper() for x in before['remaining_uuids']}
            intent = dict(uuid=uid,directory=attachment_directory,sha256=load(proof)['sha256'])
            if uid in listed:
                save(out/'cleanup-intent.json',intent)
                cleanup = service('delete_phone_recordings.py','--uuid',uid,'--saved-file')
                if cleanup['asked'] != 1:
                    raise ValueError('first removal did not identify the saved target UUID')
            elif (out/'cleanup-intent.json').is_file() and load(out/'cleanup-intent.json')==intent:
                cleanup = dict(before,already_absent_after_exact_request=True)
            else:
                raise ValueError('saved target was never seen in the selected attachment directory')
        else:
            cleanup = service('delete_phone_recordings.py','--uuid',uid,'--saved-file')
        if uid in {str(uuid.UUID(x)).upper() for x in cleanup['remaining_uuids']}:
            raise ValueError('owned recording still present after exact-file removal')
        save(out/'cleanup.json',cleanup)
    event('verified-export', uuid=uid, frames=len(pts))
    if expected_codec and timeline.get('codec_name')!=expected_codec:
        # Keep complete decoded backup and exact cleanup even if it is the
        # wrong codec; it cannot become a successful capture or admission.
        raise ValueError('recorded native codec differs from requested codec')
    return validate_duration(pts,minimum_seconds)


RAW_ACQUISITION_SCHEMA='pico-timed-raw-acquisition-v1'


@contextmanager
def attachment_transition_lock(folder):
    """Serialize only recorder start and exact stopped-file deletion across workers."""
    with (Path(folder).resolve().parent/'attachment-transition.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield


def raw_acquisition_members(folder):
    names={'plan.json','scene.json','scene-selection.json','before.png','before-dispatch.png','after.png',
           'park-reference.png','skateboard-reference.png','recording.json','start-intent.json','stop.json',
           'attachments-before.json','attachments-at-start.json','attachments-after-stop.json',
           'player.json','receipts.json','clock-preflight.json','clock-preflight.bin',
           'clock-postflight.json','clock-postflight.bin','phone-clock.jsonl','phone.jsonl',
           'marker-bookends.json','marker-intent.json','touch-anchors.json','events.jsonl',
           'display-cadence-witness.json','anchors-before-plan.json','anchors-after-plan.json'}
    for optional in ('source-plan.json','cadence-reset-intent.json','cadence-reset-before.png','cadence-reset-after.png',
                     'clock-menu-preflight.json','clock-menu-preflight.bin'):
        if (folder/optional).is_file():names.add(optional)
    for part in ('anchors-before','anchors-after','switch-instruments','cadence-prelude','scene-selection','capture-control'):
        directory=folder/part
        if not directory.is_dir():raise ValueError('missing deferred raw evidence directory: '+part)
        names.update(str(p.relative_to(folder)) for p in directory.rglob('*') if p.is_file())
    for name in names:
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file():
            raise ValueError('missing or escaped deferred raw evidence: '+name)
    return sorted(names)


def _raw_acquisition_valid(folder,receipt):
    folder=Path(folder).resolve()
    if receipt.get('schema')!=RAW_ACQUISITION_SCHEMA or receipt.get('status')!='raw-acquired':
        raise ValueError('not an exact deferred raw acquisition')
    record=load(folder/'recording.json');uid=str(uuid.UUID(record['uuid'])).upper()
    stop=load(folder/'stop.json');intent=load(folder/'start-intent.json');plan=load(folder/'plan.json')
    cap=receipt['capture'];player=load(folder/'player.json');touch=load(folder/'touch-anchors.json')
    witness=load(folder/'display-cadence-witness.json');listing=load(folder/'attachments-after-stop.json')
    if (receipt['recording_uuid']!=uid or stop.get('uuid')!=uid or stop.get('confirmed') is not True
            or receipt['attachment_directory']!=intent.get('attachment_directory')
            or receipt['attachment_directory'] not in ('Attachments','tmp/Attachments') or not receipt.get('rig_owner')
            or uid not in receipt['stopped_attachments'] or len(receipt['stopped_attachments'])>2
            or set(receipt['stopped_attachments'])!={str(uuid.UUID(x)).upper() for x in listing['remaining_uuids']}
            or cap.get('status')!='captured' or 'video' in cap or cap.get('frame_witness_source')!='game-display-cadence'
            or cap.get('touch_anchors') is not True or cap.get('frame_witnesses') is not False
            or cap.get('training_admission')!='pending-independent-clock' or cap.get('split')!=plan['split']
            or cap.get('trajectory_version')!=plan['trajectory_version'] or receipt['minimum_seconds']!=plan['duration_ms']/1000
            or cap.get('native_codec')!=record.get('requested_native_codec')
            or player.get('status')!='passed' or player.get('timed_receipt_check',{}).get('matched') is not True
            or str(uuid.UUID(touch['recording_uuid'])).upper()!=uid or str(uuid.UUID(witness['recording_uuid'])).upper()!=uid):
        raise ValueError('deferred raw acquisition identity or evidence differs')
    if record.get('recovered_start') or record.get('native_codec_mismatch'):
        raise ValueError('ambiguous or mismatched native start cannot be deferred')
    previous=receipt.get('previous_raw')
    other=set(receipt['stopped_attachments'])-{uid}
    prior_ids=set()
    if previous is not None:
        if (not isinstance(previous,dict) or Path(previous['folder']).name!=previous['folder']
                or previous['folder']==folder.name or len(previous['sha256'])!=64):
            raise ValueError('invalid predecessor binding')
        prior_uid=str(uuid.UUID(previous['recording_uuid'])).upper()
        previous_path=folder.parent/previous['folder']/'raw-acquisition.json'
        if (prior_uid==uid or previous['recording_uuid']!=prior_uid
                or not previous_path.is_file() or file_hash(previous_path)!=previous['sha256']):
            raise ValueError('predecessor receipt differs')
        predecessor=load(previous_path)
        if (predecessor.get('recording_uuid')!=prior_uid
                or predecessor.get('rig_owner')!=receipt['rig_owner']
                or predecessor.get('attachment_directory')!=receipt['attachment_directory']):
            raise ValueError('predecessor identity differs')
        prior_ids.add(prior_uid)
    if other-prior_ids or any(
            {str(uuid.UUID(x)).upper() for x in load(folder/name)['remaining_uuids']}-prior_ids
            for name in ('attachments-before.json','attachments-at-start.json')):
        raise ValueError('raw acquisition contains unknown attachment')
    verify_plan(plan)
    raw=receipt['raw_sha256']
    if set(raw)!=set(raw_acquisition_members(folder)) or any(file_hash(folder/name)!=digest for name,digest in raw.items()):
        raise ValueError('deferred raw acquisition source bytes changed')
    return receipt


def validate_raw_acquisition(folder):
    folder=Path(folder).resolve()
    return _raw_acquisition_valid(folder,load(folder/'raw-acquisition.json'))


def previous_cleanup_verified(folder,uid,directory):
    """Positive local proof of exact prior full-backup cleanup, not mere absence."""
    try:
        proof=load(folder/'export.json');cleanup=load(folder/'cleanup.json');intent=load(folder/'cleanup-intent.json')
        movie=folder/'native.mp4'
        raw=validate_raw_acquisition(folder)
        timeline=load(folder/'native-clock.json');pts=load(folder/'native_pts.json')
        scale=Fraction(timeline['time_base']);ticks=timeline['pts']
        validate_duration(pts,raw['minimum_seconds'])
        return (raw['recording_uuid']==uid and proof['uuid']==uid and movie.stat().st_size==proof['bytes']>0
                and file_hash(movie)==proof['sha256']
                and intent==dict(uuid=uid,directory=directory,sha256=proof['sha256'])
                and uid not in {str(uuid.UUID(x)).upper() for x in cleanup['remaining_uuids']}
                and cleanup.get('locations')==[directory]
                and (cleanup.get('asked')==1 or cleanup.get('already_absent_after_exact_request') is True)
                and scale>0 and all(type(t) is int for t in ticks)
                and pts==[float(t*scale) for t in ticks]
                and all(type(timeline[k]) is int and timeline[k]>0 for k in ('width','height'))
                and (not raw['capture'].get('native_codec') or timeline.get('codec_name')==raw['capture']['native_codec']))
    except (OSError,KeyError,ValueError,TypeError,ZeroDivisionError):
        return False


def checked_attachments(args,service,*,current_uuid=None):
    """Allow only the one authenticated predecessor, plus current stopped UUID if specified."""
    previous=getattr(args,'previous_raw_acquisition',None)
    allowed=set();prior=None
    if previous is not None:
        previous=Path(previous).resolve()
        if previous.parent!=args.out.resolve().parent or previous==args.out.resolve():
            raise ValueError('prior deferred acquisition must be a distinct sibling capture')
        prior=validate_raw_acquisition(previous)
        if prior['rig_owner']!=args.rig_owner or prior['attachment_directory']!=args.attachment_directory:
            raise ValueError('prior stopped attachment belongs to another reservation or directory')
        allowed.add(prior['recording_uuid'])
    if current_uuid is not None:allowed.add(current_uuid)
    listing=service('delete_phone_recordings.py')
    actual={str(uuid.UUID(x)).upper() for x in listing['remaining_uuids']}
    if actual-allowed or (current_uuid is not None and current_uuid not in actual):
        raise RuntimeError('unknown, missing, or excess recorder attachment; reconcile exact UUIDs')
    if prior and prior['recording_uuid'] not in actual:
        # Worker may be between exact deletion and writing its proof; the
        # transition lock prevents this at recorder start, but an early check
        # can simply wait briefly for the durable completion receipt.
        for _ in range(5):
            if previous_cleanup_verified(previous,prior['recording_uuid'],args.attachment_directory):break
            time.sleep(.2)
        else:raise RuntimeError('prior stopped attachment absent without verified exact cleanup')
    return listing


def raw_acquisition_receipt(args,phone,service,metadata,plan):
    out=args.out
    record=load(out/'recording.json');uid=str(uuid.UUID(record['uuid'])).upper()
    if http(phone+'/wda/video',timeout=3)['value'] is not None:
        raise RuntimeError('cannot defer an active native recorder')
    listing=checked_attachments(args,service,current_uuid=uid)
    save(out/'attachments-after-stop.json',listing)
    receipt=dict(schema=RAW_ACQUISITION_SCHEMA,status='raw-acquired',recording_uuid=uid,
                 attachment_directory=args.attachment_directory,rig_owner=args.rig_owner,
                 capture=metadata,minimum_seconds=plan['duration_ms']/1000,
                 stopped_attachments=sorted({str(uuid.UUID(x)).upper() for x in listing['remaining_uuids']}),
                 raw_sha256={name:file_hash(out/name) for name in raw_acquisition_members(out)})
    if getattr(args,'previous_raw_acquisition',None):
        previous=Path(args.previous_raw_acquisition).resolve()
        prior=validate_raw_acquisition(previous)
        receipt['previous_raw']=dict(folder=previous.name,recording_uuid=prior['recording_uuid'],
                                     sha256=file_hash(previous/'raw-acquisition.json'))
    return _raw_acquisition_valid(out,receipt)


def service_for(args, rsd):
    def service(script,*values):
        python = args.cleanup_python if script == 'delete_phone_recordings.py' and args.cleanup_python else args.tunnel_python
        directory = (['--directory',args.attachment_directory]
                     if script == 'delete_phone_recordings.py' and args.attachment_directory else [])
        done = subprocess.run([python,str(OPS/script),'--rsd',*map(str,rsd),*directory,*map(str,values)],
            capture_output=True,text=True,timeout=320)
        with (args.out/(script+'.log')).open('a') as f:
            f.write(done.stdout+'\n'+done.stderr+'\n')
        done.check_returncode()
        return json.loads(done.stdout.strip().splitlines()[-1])
    return service


def board_port(args):
    import serial
    return serial.Serial(args.port, baudrate=1000000,timeout=0,write_timeout=0,exclusive=True,
                         rtscts=False,dsrdtr=False)


def board_probe(args, stage):
    with board_port(args) as port:
        time.sleep(.25)
        port.reset_input_buffer()
        result = check_board(port,mode='paced',count=8,output=args.out/f'clock-{stage}.json',
                             require_clock_progress=True)
        if result['status'] != 'passed':
            raise RuntimeError(f'{stage} disarmed board clock check failed')


def motion_guard_failure(pause, phone, witness_worker, broadcast_receiver, *, reader=None, timing: PollTiming | None = None):
    """One foreground poll. Keep failure categories, never raw app names or endpoint details."""
    try:
        if broadcast_receiver is not None and broadcast_receiver.poll() is not None:
            return 'frame-witness-stopped'
        if witness_worker and witness_worker[0].exitcode not in (None, 0):
            return 'screenshot-worker-failed'
        if pause.exists():
            return 'operator-pause'
        url = phone+'/wda/activeAppInfo'
        if reader is not None:
            reply = reader.read(url, timeout=PLAYBACK_POLL_S)
            return None if reply['value']['bundleId'] == GAME else 'other-foreground'
        # urllib's timeout applies to each socket operation. A reply can arrive
        # late even if no individual read times out. Never retry during motion.
        start = time.monotonic()
        if timing is not None:
            timing.begin(start)
        request = getattr(timing, 'request', http)
        reply = request(url, timeout=PLAYBACK_POLL_S)
        end = time.monotonic()
        if timing is not None:
            timing.received(end)
        # Only a valid game reply can become a recoverable late response.
        if reply['value']['bundleId'] != GAME:
            return 'other-foreground'
        if end - start > PLAYBACK_POLL_S:
            return 'guard-read-timeout'
        if timing is not None:
            timing.complete(end - start)
    except Exception as exc:
        if isinstance(timing, V4PollTiming):
            # urllib wraps connection failures. A timeout after any response byte
            # cannot prove which app was foreground and must not permit recovery.
            silent = isinstance(getattr(exc, 'reason', exc), NoReplyTimeout)
            return 'guard-read-timeout' if silent else 'guard-read-failed'
        return 'guard-read-timeout' if is_reply_timeout(exc) else 'guard-read-failed'
    return None


def run_player(args, plan, phone, unsafe, *, expected_boot=None, witness_worker=None, after_disarm=None, broadcast_receiver=None, session=None):
    done = threading.Event()
    failures = []
    reader = None
    # Only the named capture may use a persistent connection for its read-only polls.
    pilot = os.environ.get('TRUESKATE_WDA_FOREGROUND_TAKE')
    if pilot and pilot == args.out.name:
        from wda_foreground import ForegroundReader
        timed_take = os.environ.get('TRUESKATE_WDA_FOREGROUND_TIMING_TAKE')
        if (timed_take == pilot and len(pilot) <= 80
                and all(c.isascii() and (c.isalnum() or c in '-_') for c in pilot)):
            reader = ForegroundReader(phone, retain_times=True)
        else:
            reader = ForegroundReader(phone)
    timing = deadline = None
    if reader is None and os.getenv('TRUESKATE_V4_GAME_RETURN') == '1':
        deadline = PlaybackDeadline(done, unsafe, time.monotonic)
        if os.getenv('TRUESKATE_V4_IDENTITY_CHECK') == '1':
            # V4 bookings set this; the promoted XR2 runner serves the route.
            from v4_identity_reader import IdentityTiming
            timing = IdentityTiming(deadline, session)
        else:
            timing = V4PollTiming(deadline)
    stop = deadline.stop if deadline else done.set
    def confirmed_disarm():
        stop()
        after_disarm()
    def guard():
        try:
            while not done.wait(.5):
                reason = motion_guard_failure(args.pause_file, phone, witness_worker, broadcast_receiver,
                                              reader=reader, timing=timing)
                if deadline:
                    if deadline.finish(reason):
                        return
                    continue
                if reason is None:
                    continue
                # A request issued while armed can return during the closing helper switch.
                if not done.is_set():
                    unsafe.set()
                    failures.append(reason)
                return
        finally:
            if reader is not None:
                reader.close()
    guard_thread = threading.Thread(target=guard,daemon=True)
    with board_port(args) as port:
        time.sleep(.25)
        port.reset_input_buffer()
        if deadline:
            deadline.start()
        try:
            guard_thread.start()
        except BaseException:
            stop()
            raise
        was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            result = play(ForegroundPort(port,unsafe),trajectory='timed',timed_gestures=plan['gestures'],
                timed_duration_ms=plan['duration_ms'],board_phase_us=plan['board_phase_us'],expected_boot=expected_boot,
                report_step_us=sched.timed.physical_step(plan, require_version=True),
                on_timed_origin=witness_worker[1] if witness_worker else None,
                after_disarm=confirmed_disarm if after_disarm else None,
                evidence_path=args.out/'receipts.json')
        finally:
            if was_enabled:
                gc.enable()
            stop()
            guard_thread.join(3)
            reader_joined = not guard_thread.is_alive()
            if deadline:
                reason = deadline.result(reader_joined)
                if reason:
                    failures.append(reason)
            # Only report after playback exits. A logging error must never mask cancellation.
            if failures:
                try:
                    event_logger(args.out/'events.jsonl')('motion-guard-stopped',reason=failures[0])
                except OSError:
                    pass
            measured = reader if reader is not None else timing
            if measured is not None and reader_joined:
                try:
                    event_logger(args.out/'events.jsonl')('foreground-read-counts',**measured.stats())
                except OSError:
                    pass
                except Exception:
                    # Optional V4 instrumentation cannot replace a playback failure.
                    if timing is None:
                        raise
    save(args.out/'player.json',result)
    if result['status'] != 'passed' or unsafe.is_set() or not result['timed_receipt_check']['matched']:
        raise RuntimeError('player, receipts or foreground guard failed')


def run_capture(args, rsd, event):
    with ExitStack() as resources:
        return _run_capture(args, rsd, event, resources)


def _run_capture(args, rsd, event, resources):
    out = args.out
    phone = 'http://'+args.phone_ip+':8100'
    service = service_for(args,rsd)
    if args.recover:
        intent = load(out/'start-intent.json') if (out/'start-intent.json').is_file() else {}
        if 'attachment_directory' in intent and intent['attachment_directory'] != args.attachment_directory:
            raise ValueError('recovery attachment directory differs from saved recording start')
        if not (out/'recording.json').exists():
            # A stale intent alone cannot identify someone else's newer recording.
            if not (out/'start-intent.json').exists() or load(out/'attachments-before.json')['remaining_uuids']:
                raise ValueError('no owned recorder start to recover')
            if not args.recover_uuid:
                raise ValueError('no saved start UUID; recover with the independently verified recording UUID')
            expected = str(uuid.UUID(args.recover_uuid))
            candidates = set(service('delete_phone_recordings.py')['remaining_uuids'])
            active = http(phone+'/wda/video')['value']
            if active:
                candidates.add(active['uuid'])
            unique = {str(uuid.UUID(x)) for x in candidates}
            if unique != {expected}:
                raise ValueError('cannot identify a unique attachment from the interrupted start')
            save(out/'recording.json',dict(uuid=expected,reconciled=True,
                **({'requested_native_codec':intent['requested_native_codec']} if intent.get('requested_native_codec') else {})))
        return finish_recording(out,phone,service,args.ffprobe,0,event,args.attachment_directory)
    prior_cadence=cadence_options(args)
    defer=bool(getattr(args,'defer_native_export',False))
    if defer and (not prior_cadence or not args.touch_anchors or not args.attachment_directory or
                  getattr(args,'skateboard',None) is None or not args.rig_owner):
        raise ValueError('deferred export requires exclusive stock display capture and exact attachment directory')
    if getattr(args,'previous_raw_acquisition',None) and not defer:
        raise ValueError('a prior stopped attachment requires explicit deferred export')
    plan=capture_plan(args.plan,cadence=bool(prior_cadence))
    # capture_plan has checked authored and HID-rounded protected control paths;
    # fixed selector identity and independent park/grip evidence remain required.
    args.allow_idle_navigation=bool(prior_cadence and args.park in PARKS and
                                    getattr(args,'skateboard',None) is not None)
    if prior_cadence:
        from xr2_timed_paths.frame_witness import cadence, stock_capture
        if not args.park_reference.is_file():
            raise ValueError('stock display cadence needs its verified park prelude reference')
        qualification=cadence.qualify_diagnostic(prior_cadence,park=args.park,reference=args.park_reference,
                                                   cache_dir=getattr(args,'display_cadence_cache',None))
        display_profile=cadence.stock_profile(qualification)
        if plan.get('timing_parent_sha256')==file_hash(args.plan):
            shutil.copyfile(args.plan,out/'source-plan.json')
    if args.pause_file.exists():
        raise RuntimeError('pause file is set')
    want_witnesses = getattr(args, 'frame_witnesses', False)
    replaykit = getattr(args, 'replaykit_config', None)
    if replaykit:
        from xr2_timed_paths.replaykit.live import source_deadline, stock_broadcast
        from xr2_timed_paths.replaykit.marker_liveness import wait_for_live_markers
        from xr2_timed_paths.replaykit.stock import MANIFEST, SCHEMA, SOURCE, qualify_diagnostic
        if (want_witnesses or not args.marker_helper or not args.touch_anchors
                or not getattr(args, 'replaykit_qualification', None)):
            raise ValueError('ReplayKit stock capture requires touch anchors, marker helper and moving diagnostic')
        qualification = qualify_diagnostic(args.replaykit_qualification)
    if want_witnesses:
        from xr2_timed_paths.frame_witness.capture import Witnesses, check_route
        from xr2_timed_paths.frame_witness.distributed import during_playback
        if not args.marker_helper:
            raise ValueError('frame witnesses require a signed marker helper')
        check_route(phone)
    if http(phone+'/wda/locked')['value']:
        raise ValueError('phone is locked')
    session = wda_session_id(phone,http)
    base = phone+'/session/'+session
    if http(phone+'/wda/activeAppInfo')['value']['bundleId'] != GAME:
        http(base+'/wda/apps/activate',{'bundleId':GAME})
    selection = None
    if getattr(args, 'skateboard', None) is not None:
        from fixed_scene_selector import Selector, LEASE, qualified_profile
        qualified_profile(args.selector_profile, args.selector_qualification)
        def selection_guard():
            if LEASE.read_text().strip() != args.rig_owner or args.pause_file.exists():
                raise RuntimeError('collection reservation lost or paused')
        selection_guard()
        board_probe(args, 'menu-preflight')
        selector = Selector(phone, args.selector_profile, out/'scene-selection', selection_guard, session=session, state=args.selector_state)
        selection = prepare_scene_selection(args,selector,file_hash(args.selector_qualification))
        # A fresh grip reference follows natural wear; the qualified fixed route supplies identity.
        args.skateboard_reference = out / selection['skateboard_retained']['path']
        save(out/'scene-selection.json', selection)
    verified = None
    for _ in range(8):
        if http(phone+'/wda/activeAppInfo')['value']['bundleId'] != GAME:
            raise ValueError('game is not foreground')
        image = out/'before.png'
        image.write_bytes(base64.b64decode(http(phone+'/screenshot')['value'],validate=True))
        try:
            verified = validate_scene(image,args.park_reference,args.park,args.deck_reference,args.deck, **skateboard_options(args),**idle_navigation_options(args))
            break
        except ValueError:
            time.sleep(1)
    if not verified:
        raise ValueError('settled park/deck reference could not be verified')
    shutil.copyfile(args.park_reference,out/'park-reference.png')
    if args.deck_reference:
        shutil.copyfile(args.deck_reference,out/'deck-reference.png')
    if getattr(args, 'skateboard_reference', None):
        shutil.copyfile(args.skateboard_reference, out/'skateboard-reference.png')
    if selection:
        verified['selection_sha256'] = file_hash(out/'scene-selection.json')
    save(out/'scene.json',verified)
    save(out/'plan.json',plan)
    baseline=checked_attachments(args,service) if defer else service('delete_phone_recordings.py')
    save(out/'attachments-before.json',baseline)
    if not defer and baseline['remaining_uuids']:
        raise RuntimeError('existing capture attachments require reconciliation before starting')
    if http(phone+'/wda/video')['value'] is not None:
        raise RuntimeError('another recorder is active')
    boot = None
    if args.touch_anchors:
        from xr2_timed_paths import touch_anchors
        from xr2_timed_paths.clock_envelope import usb_exchanges
        boot = touch_anchors.capture(args,rsd,'before',session_id=session, report_step_us=sched.timed.physical_step(plan))
    board_probe(args,'preflight')
    if boot is not None:
        usb_exchanges([out/'clock-preflight.json'],expected_boot=boot)
    marks = Bookends(args.phone_ip,base,args.marker_helper,out,service) if args.marker_helper else None
    broadcast_receiver = None
    if replaykit:
        if marks.foreground() != GAME:
            marks.activate(GAME)
        broadcast_receiver, broadcast_start = resources.enter_context(stock_broadcast(args,phone,marks,event,session))
    display_process=None
    if prior_cadence:
        if marks.foreground()!=GAME:
            marks.activate(GAME)
        display_stack=resources.enter_context(ExitStack())
        display_process=display_stack.enter_context(stock_capture.observer(
            args,rsd,event,seconds=sched.recording_seconds(plan.get('timing_profile'))-1))
        marks.preterminate()
        event('cadence-helper-preterminated')
    recording = None
    deferred=False
    try:
        if marks:
            save(out/'marker-intent.json',dict(run=marks.run,helper=marks.helper))
        if replaykit:
            marks.prepare_broadcast()
            source_limit = source_deadline(broadcast_start,out/'phone-clock.jsonl',marks.run)
            latest_start = source_limit-plan['duration_ms']/1000-4.0
            now = time.monotonic()
            if now > latest_start:
                raise RuntimeError('insufficient time left in the one-minute ReplayKit stream before marker check')
            proof = wait_for_live_markers(out,marks.run,broadcast_receiver,args.pause_file,min(now+3,source_limit))
            save(out/'live-source-markers.json',proof)
        elif marks and not prior_cadence:
            marks.prepare()
        with attachment_transition_lock(out) if defer else nullcontext():
            if defer:
                save(out/'attachments-at-start.json',checked_attachments(args,service))
                if http(phone+'/wda/video',timeout=3)['value'] is not None:
                    raise RuntimeError('another recorder is active at deferred start')
            start = time.monotonic()
            if replaykit and start > latest_start:
                raise RuntimeError('insufficient time left in the one-minute ReplayKit stream before native start')
            codec=getattr(args,'native_codec',None)
            save(out/'start-intent.json',dict(monotonic_s=start,attachment_directory=args.attachment_directory,
                 **({'requested_native_codec':codec} if codec else {})))
            recording = start_recording(phone,60,event,'timed-native',**({'native_codec':codec} if codec else {}))
            save(out/'recording.json',recording)
        # The native recorder is stopped 1.5 s before the plan's recording length
        # (58.5 s for the one-minute default; long continuous profiles: 118.5/178.5 s).
        native_stop_s = sched.recording_seconds(plan.get('timing_profile'))-1.5
        stop_deadline = min(start+native_stop_s, source_limit) if replaykit else start+native_stop_s
        # At the first stock run the scene passed 3 s after recorder start and the
        # cutoff interrupted the closing marker. Reserve startup and closing time before arming.
        reserved_seconds = 4.0 if marks else 2.5
        latest_dispatch = stop_deadline-plan['duration_ms']/1000-reserved_seconds
        with ExitStack() as recorder:
            expired = recorder.enter_context(recorder_deadline(out,phone,stop_deadline,event))
            if recording.get('native_codec_mismatch'):
                raise RuntimeError('WDA recorder did not confirm the requested native codec; no dispatch')
            if recording.get('recovered_start') or args.pause_file.exists():
                raise RuntimeError('reconciled start or operator pause; no dispatch')
            if prior_cadence:
                if uuid.UUID(qualification['recording_uuid'])==uuid.UUID(recording['uuid']):
                    raise ValueError('stock cadence qualification reused its recording identity')
                stock_capture.prepare_reentry(args,phone,marks,recording,display_process,
                                              latest_dispatch,stop_deadline,expired,event)
            if replaykit:
                proof = wait_for_live_markers(out,marks.run,broadcast_receiver,args.pause_file,
                                              min(latest_dispatch,time.monotonic()+3))
                save(out/'live-source-markers-native.json',dict(recording_uuid=recording['uuid'],**proof))
            shots = Witnesses(out,recording['uuid'],marks.run) if want_witnesses else None
            if marks:
                event('opening-marker-started')
                if prior_cadence:
                    event('game-reentry-begin',recording_uuid=recording['uuid'])
                if shots:
                    def opening_shots():
                        remaining = latest_dispatch - time.monotonic()
                        if remaining <= 0:
                            raise RuntimeError('opening screenshots missed dispatch deadline')
                        shots.collect(phone,'opening',marks.helper,count=2,timeout=min(remaining,2))
                    marks.opening(opening_shots)
                else:
                    marks.opening()
                event('game-activation-settled')
                if prior_cadence:
                    event('game-reentry-foreground',recording_uuid=recording['uuid'])
                    if args.park not in ('Workshop','The Workshop'):
                        assert_selection=None
                        if selection:
                            def assert_selection():
                                selection_guard()
                                state=selector.current()
                                if (state['park'],state['skateboard'])!=(args.park,args.skateboard):
                                    raise RuntimeError('qualified scene selection changed before dispatch')
                        restore_cadence_dispatch_start(args,phone,base,recording,latest_dispatch,expired,event,
                                                       assert_selection=assert_selection)
                verified['before_dispatch'] = verify_dispatched_scene(args,phone,latest_dispatch,event)
                if prior_cadence and args.park not in ('Workshop','The Workshop'):
                    cadence_dispatch_guard(args,phone,recording,latest_dispatch,expired,assert_selection=assert_selection)
                save(out/'scene.json',verified)
            if http(phone+'/wda/activeAppInfo',timeout=2)['value']['bundleId'] != GAME:
                raise RuntimeError('game lost foreground before motion')
            # Include room for the board handshake, closing marker and native stop.
            if expired.is_set() or time.monotonic() > latest_dispatch:
                raise RuntimeError('insufficient native-recording budget for this complete plan')
            if args.pause_file.exists() or (replaykit and broadcast_receiver.poll() is not None):
                raise RuntimeError('operator pause or broadcast ended before dispatch')
            if display_process is not None and display_process.poll() is not None:
                raise RuntimeError('display observer retired before Pico dispatch')
            event('player-started',remaining_s=stop_deadline-time.monotonic(),reserved_s=reserved_seconds)
            if shots or replaykit or prior_cadence:
                with ExitStack() as gameplay:
                    worker = (gameplay.enter_context(during_playback(
                        shots,phone,plan['scheduled_training_intervals_ms'],args.pause_file)) if shots else None)
                    def close_after_disarm():
                        # The board acknowledged cancellation and drained its last reports.
                        # Stop the movie before building and serializing the large USB ledger.
                        event('board-disarmed',remaining_s=stop_deadline-time.monotonic())
                        gameplay.close()
                        if expired.is_set() or args.pause_file.exists():
                            raise RuntimeError('recording stopped or paused before closing witness')
                        if display_process is not None and display_process.poll() is not None:
                            raise RuntimeError('display observer retired before board disarm')
                        marks.closing()
                        remaining = stop_deadline - time.monotonic()
                        if remaining <= 0 or expired.is_set() or args.pause_file.exists():
                            raise RuntimeError('closing witness missed recording deadline or operator pause')
                        if shots:
                            shots.collect(phone,'closing',marks.helper,count=2,timeout=min(remaining,2))
                        if (expired.is_set() or time.monotonic() >= stop_deadline or
                                (replaykit and broadcast_receiver.poll() is not None)):
                            raise RuntimeError('closing witness missed recording or broadcast deadline')
                        event('closing-witness-finished',remaining_s=stop_deadline-time.monotonic())
                        recorder.close()
                        if shots:
                            save(out/'screenshot-call-widths.json',shots.timing(5000))
                    run_player(args,plan,phone,expired,expected_boot=boot,
                               witness_worker=worker,after_disarm=close_after_disarm,
                               broadcast_receiver=broadcast_receiver or display_process,session=session)
            else:
                run_player(args,plan,phone,expired,expected_boot=boot,session=session)
                if marks:
                    marks.closing()
                    event('closing-marker-finished',remaining_s=stop_deadline-time.monotonic())
            event('player-finished',remaining_s=stop_deadline-time.monotonic())
            if expired.is_set():
                raise RuntimeError('recording budget reached before completion')
        if display_process is not None:
            display_stack.close()
    finally:
        try:
            if recording:
                with cleanup_step('postflight board clock',event):
                    board_probe(args,'postflight')
        finally:
            try:
                with cleanup_step('marker bookends',event):
                    if marks and marks.launched:
                        if recording:
                            save(out/'marker-bookends.json',marks.export(recording))
                        elif marks.foreground() == marks.helper:
                            marks.activate(GAME)
                if recording and boot is not None and sys.exc_info()[1] is None:
                    # Status read: one late WDA reply is tolerated inside 10 s; the check is unchanged.
                    post_stop=time.monotonic()+10
                    if wda_read(phone+'/wda/video',lambda:max(.1,post_stop-time.monotonic()),request=http)['value'] is not None:
                        raise RuntimeError('stock recorder still active before closing touch anchors')
                    touch_anchors.capture(args,rsd,'after',expected_boot=boot,session_id=session, report_step_us=sched.timed.physical_step(plan))
                    clocks = [folder/f'clock-{stage}.json' for folder in (out/'anchors-before',out,out/'anchors-after')
                              for stage in ('preflight','postflight')]
                    usb_exchanges(clocks,expected_boot=boot)
                    save(out/'touch-anchors.json',dict(schema='xr2-same-boot-touch-anchors-v1',
                        board_boot_challenge=boot,recording_uuid=recording['uuid'],before='anchors-before',
                        after='anchors-after',status='acquired; independent scoring required'))
            finally:
                if recording:
                    with cleanup_step('native export and validation',event):
                        if defer and sys.exc_info()[1] is None and (out/'stop.json').is_file() and load(out/'stop.json').get('confirmed') is True:
                            deferred=True
                        else:
                            with attachment_transition_lock(out) if defer else nullcontext():
                                video = finish_recording(out,phone,service,args.ffprobe,0,event,args.attachment_directory)
    try:
        if not deferred:validate_duration(load(out/'native_pts.json'),plan['duration_ms']/1000)
        shot = out/'after.png'
        shot.write_bytes(base64.b64decode(http(phone+'/screenshot')['value'],validate=True))
        metadata = {}
        if menu_check_options(args):
            # Record, never discard: a complete take is not thrown away for an
            # in-game bar or badge. A RESET menu still refuses the take.
            from collect_pico_gestures import menu_flags
            verify_gameplay(shot,**idle_navigation_options(args),menu_check=False)
            metadata['after_menu_check']=dict(mode='advisory',flags=menu_flags(shot,**idle_navigation_options(args)))
        else:
            verify_gameplay(shot,**idle_navigation_options(args))
        if recording.get('requested_native_codec'):
            metadata['native_codec']=recording['requested_native_codec']
        if prior_cadence:
            save(out/cadence.MANIFEST,dict(schema='xr2-stock-display-cadence-v1',run=marks.run,
                 recording_uuid=recording['uuid'],moving_diagnostic=qualification,prelude='cadence-prelude',
                 alignment_profile=display_profile))
            metadata['frame_witness_source']=cadence.SOURCE
        if replaykit:
            # The operator can safely open Control Center only after the touch-anchor runs.
            event('bookends-complete-stop-broadcast')
            # Receiver completion is checked by the outer resource scope before capture.json is written.
            if (uuid.UUID(qualification['recording_uuid']) == uuid.UUID(recording['uuid'])
                    or qualification['stream'] == broadcast_start['stream']):
                raise ValueError('separate moving diagnostic and stock run share an identity')
            save(out/MANIFEST,dict(schema=SCHEMA,run=marks.run,recording_uuid=recording['uuid'],
                                   stream=broadcast_start['stream'],moving_diagnostic=qualification))
            metadata['frame_witness_source'] = SOURCE
        step=sched.timed.physical_step(plan,require_version=True)
        if step!=sched.timed.STEP_US:metadata['report_step_us']=step
        result=dict(status='captured',split=plan['split'],**metadata,
                    touch_anchors=args.touch_anchors,frame_witnesses=want_witnesses,
                    trajectory_version=plan['trajectory_version'],training_admission='pending-independent-clock')
        if deferred:
            with attachment_transition_lock(out):
                return raw_acquisition_receipt(args,phone,service,result,plan)
        return dict(result,video=video)
    except BaseException:
        if deferred:
            with cleanup_step('native export after failed deferred scene/receipt',event):
                with attachment_transition_lock(out):
                    finish_recording(out,phone,service,args.ffprobe,0,event,args.attachment_directory)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--recover',action='store_true',help='only stop/export/check existing recording; never send motion')
    parser.add_argument('--recover-uuid',help='independently verified UUID if the original reply was lost')
    parser.add_argument('--phone-ip',required=True)
    parser.add_argument('--port')
    parser.add_argument('--rsd',nargs=2)
    parser.add_argument('--tunnel-python',required=True)
    parser.add_argument('--cleanup-python')
    parser.add_argument('--attachment-directory',choices=('Attachments','tmp/Attachments'))
    parser.add_argument('--runner',default=RUNNER)
    parser.add_argument('--touch-anchors',action='store_true',help='capture signed-helper tap edges before/after the stock movie')
    parser.add_argument('--advisory-menu-check',action='store_true',
                        help='recursive parks only: record (not refuse) screenshot menu/editor detectors at the pre-motion scene and after-take checks; RESET menu still refuses')
    parser.add_argument('--frame-witnesses',action='store_true',
                        help='capture signed on-device screenshots before, during and after the Pico motion')
    parser.add_argument('--replaykit-config',type=Path,help='use the authenticated ReplayKit receiver instead of screenshots')
    parser.add_argument('--in-app-picker',action='store_true',help='open the system broadcast picker in the signed helper')
    parser.add_argument('--start-broadcast',type=Path,metavar='VERIFIED_SHEET_PNG',
                        help='tap Start Broadcast once on the verified selected XR2 Frame Witness sheet')
    parser.add_argument('--operator-wait',type=operator_wait_seconds,default=90,help='seconds to wait for broadcast consent (1–1800)')
    parser.add_argument('--replaykit-qualification',type=Path,help='raw completed separate same-device moving ReplayKit diagnostic')
    parser.add_argument('--display-cadence-cache',type=Path,
                        help='trusted local positive prior diagnostic cache; never caches current recording admission')
    parser.add_argument('--display-cadence-qualification',type=Path,
                        help='independently verified rolling-reentry recording for stock native display timing')
    parser.add_argument('--marker-helper',help='signed Metal timeline helper for same-recording bookends')
    parser.add_argument('--device-id-file',default='/usr/local/libexec/trueskate/xr2.udid')
    parser.add_argument('--park',default='Workshop')
    parser.add_argument('--park-reference',type=Path)
    parser.add_argument('--selector-profile', type=Path)
    parser.add_argument('--selector-qualification', type=Path)
    parser.add_argument('--selector-state', type=Path, help='operator-seeded exclusive fixed-selector state')
    parser.add_argument('--previous-selection',type=Path,help='completed prior capture, reused only after independent state and scene checks')
    parser.add_argument('--rig-owner')
    parser.add_argument('--skateboard', type=int, choices=SLOTS)
    parser.add_argument('--deck')
    parser.add_argument('--deck-reference',type=Path)
    parser.add_argument('--pause-file',type=Path)
    parser.add_argument('--ffprobe',default=shutil.which('ffprobe') or '/usr/local/bin/ffprobe')
    parser.add_argument('--native-codec',choices=('hevc',),help='explicit 60 Hz HEVC recorder request; verify actual native codec before admission')
    parser.add_argument('--defer-native-export',action='store_true',help='retain exact stopped raw acquisition for separate strict native export')
    parser.add_argument('--previous-raw-acquisition',type=Path,help='allow one authenticated preceding stopped UUID')
    args = parser.parse_args()
    try:
        cadence_options(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.defer_native_export and (args.recover or not args.display_cadence_qualification
            or not args.touch_anchors or not args.attachment_directory or not args.rig_owner
            or args.skateboard is None):
        parser.error('deferred native export requires fixed scene, stock display cadence, touch anchors and explicit attachment directory')
    if args.previous_raw_acquisition and not args.defer_native_export:
        parser.error('previous raw acquisition requires deferred native export')
    os.umask(0o077)
    if args.recover and not args.out.is_dir():
        parser.error('--recover needs an existing run')
    if not args.recover and (not args.plan or not args.port or not args.park_reference
                             or bool(args.deck_reference)!=bool(args.deck)
                             or (args.skateboard is not None and args.deck is not None)):
        parser.error('capture requires plan, port, park reference and paired optional deck name/reference')
    if (args.touch_anchors or args.frame_witnesses) and (args.recover or not args.marker_helper):
        parser.error('touch anchors and frame witnesses require a physical stock capture and --marker-helper')
    if not args.recover and args.skateboard is not None and not all((args.selector_profile, args.selector_qualification, args.selector_state, args.rig_owner)):
        parser.error('skateboard capture requires a qualified fixed selector, seeded state and exclusive rig owner')
    if args.in_app_picker and not args.replaykit_config:
        parser.error('the in-app picker needs ReplayKit')
    if args.start_broadcast and not args.in_app_picker:
        parser.error('--start-broadcast requires --in-app-picker')
    if bool(args.replaykit_config) != bool(args.replaykit_qualification) or (args.replaykit_config and
            (args.recover or args.frame_witnesses or not args.touch_anchors or not args.marker_helper)):
        parser.error('ReplayKit requires its config, prior moving diagnostic, --touch-anchors and --marker-helper')
    args.out = args.out.resolve()
    args.pause_file = args.pause_file or args.out.parent/'PAUSE'
    if not args.recover:
        verify_plan(load(args.plan))
    daemon = subprocess.run(['launchctl','print','system/com.trueskate.remotexpc-tunnel'],
                            check=True,text=True,capture_output=True)
    if 'state = running' not in daemon.stdout:
        raise RuntimeError('root recording tunnel daemon is not running')
    with (Path.home()/'.trueskate-pico-collection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        args.out.mkdir(parents=True,exist_ok=args.recover)
        event = event_logger(args.out/'events.jsonl')
        session = args.out/f'connection-{time.time_ns()}'
        session.mkdir()
        with connection(args,session) as rsd:
            try:
                result = run_capture(args,rsd,event)
            except BaseException as exc:
                if args.skateboard is not None and args.selector_state:
                    from fixed_scene_selector import LEASE
                    if LEASE.is_file() and LEASE.read_text().strip()==args.rig_owner:
                        try:
                            selection=load(args.selector_state)
                            save(args.selector_state,dict(selection,ready=False))
                        except BaseException as state_error:
                            event('selector-state-invalidation-failed',error=str(state_error))
                event('stopped',error=str(exc))
                raise
        save(args.out/('recovery.json' if args.recover else ('raw-acquisition.json' if result.get('status')=='raw-acquired' else 'capture.json')),result)
        print(json.dumps(result))


if __name__=='__main__':
    main()
