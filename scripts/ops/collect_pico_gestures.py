#!/usr/bin/env python3
"""Pico-played random gestures on a phone with no USB link, one recording a minute.

Each segment: start the phone's native recording over Wi-Fi, tap reset once, play a
random gesture schedule through the Pico, stop, pull the file through the tunnel,
delete it from the phone. Stops after three failed segments in a row or three
recording-start failures. On the rig, launch through gui_run.
"""
import argparse
import base64
import hashlib
import os
import uuid
import gc
import json
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_pico_disarmed_link import run as check_disarmed_link
from play_pico_kickflip import run  # noqa: E402
from record_pico_kickflips import GAME, http, phone_session  # noqa: E402

from trueskate_ai.collection import pico_gestures  # noqa: E402
from trueskate_ai.collection.pico_trajectory import VERSION
from trueskate_ai.policy.execution_trace import Submission  # noqa: E402

HERE = Path(__file__).parent


def transitions(receipts):
    """[board_us, down0, x0, y0, down1, x1, y1] at each change of the first two contacts."""
    rows, last = [], None
    for receipt in receipts:
        if isinstance(receipt, Submission):
            state = [v for contact in receipt.state[:2] for v in (int(contact[0]), contact[1], contact[2])]
            if state != last:
                rows.append([receipt.board_us, *state])
                last = state
    return rows


def menu_flags(image, *, allow_idle_navigation=False):
    """Names of the screenshot menu/editor/modal detectors that fire (empty when clear)."""
    from trueskate_ai.collection.gameplay_filter import is_menu_frame, is_editor_frame, is_bolt_modal_frame
    from PIL import Image
    with Image.open(image) as shot:
        return [name for name, hit in (('menu', is_menu_frame(shot, allow_idle_navigation=allow_idle_navigation)),
                                       ('editor', is_editor_frame(shot)), ('bolt-modal', is_bolt_modal_frame(shot))) if hit]


def verify_gameplay(image, *, allow_idle_navigation=False, menu_check=True):
    """Strict by default. menu_check=False keeps the RESET-menu refusal but leaves the
    menu/editor/modal detectors to the caller to record (DEPLOYMENT.md: optional where
    every gesture path avoids the protected controls)."""
    from trueskate_ai.collection.reset_menu import is_reset_menu
    if is_reset_menu(image):
        raise ValueError("RESET menu visible")
    if menu_check and menu_flags(image, allow_idle_navigation=allow_idle_navigation):
        raise ValueError("menu or editor visible")
    return hashlib.sha256(image.read_bytes()).hexdigest()


def verify_workshop(image, reference, *, closed_door=False, allow_idle_navigation=False, allow_geometry_fallback=True,
                    menu_check=True):
    """Match four distributed scenery regions in an independently identified reference view."""
    import cv2
    options = {k: v for k, v in (('allow_idle_navigation', allow_idle_navigation), ('menu_check', menu_check)) if v is not (k == 'menu_check')}
    screenshot_hash = verify_gameplay(image, **options)

    def scenery(path):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("unreadable park evidence")
        return cv2.resize(gray, (414, 896))

    if closed_door:
        # Two outer walls and two central door/floor landmarks at the saved
        # Workshop start. All four are disjoint and lie above the deck.
        regions = ((58, 113, 144, 257), (270, 113, 380, 257),
                   (144, 189, 207, 355), (207, 189, 270, 355))
    else:
        # Four disjoint scenery patches above the board (its nearest tip at
        # the settled XR view is below y=390). Exclude grip/ground changes.
        regions = ((70,125,190,235), (225,125,380,235),
                   (70,235,190,365), (225,235,380,365))
    a, b = scenery(image), scenery(reference)

    def scores(dx, dy):
        values = []
        for left, top, right, bottom in regions:
            live = a[top+dy:bottom+dy, left+dx:right+dx]
            known = b[top:bottom, left:right]
            if min(live.std(), known.std()) < 8:
                return []
            values.append(float(cv2.matchTemplate(live, known, cv2.TM_CCOEFF_NORMED)[0, 0]))
        return values

    direct = scores(0, 0)
    translated = None
    if not direct or min(direct) < .80:
        # The qualified GB start can render a few logical pixels to the left
        # after menu changes. Require ONE common translation across all four
        # landmarks, with stronger correlations than the ordinary direct
        # check; this verifies park identity, not an exact camera position.
        if allow_idle_navigation and not closed_door and allow_geometry_fallback:
            import numpy as np
            # The collection waypoint can drift by several logical pixels.
            # Evaluate all offsets at once, retaining the same common-offset
            # requirement rather than independently matching each landmark.
            radius = 24
            maps = []
            for left, top, right, bottom in regions:
                known = b[top:bottom, left:right]
                if known.std() < 8:
                    break
                search = a[top-radius:bottom+radius, left-radius:right+radius]
                maps.append(cv2.matchTemplate(search, known, cv2.TM_CCOEFF_NORMED))
            if len(maps) == len(regions):
                agreement = np.min(np.stack(maps), axis=0)
                iy, ix = np.unravel_index(int(np.argmax(agreement)), agreement.shape)
                dx, dy = int(ix)-radius, int(iy)-radius
                values = scores(dx, dy)
                if values and min(values) >= .90:
                    translated = dict(offset_xy=[dx, dy], correlations=values)
                else:
                    # A small perspective change can move different-depth
                    # landmarks by one pixel around a shared translation.
                    # All four still need >=.90 and their offsets must lie
                    # inside the same 3x3 cell (not an independent search).
                    neighborhood = np.ones((3, 3), dtype=np.uint8)
                    tolerant = np.min(np.stack([cv2.dilate(m, neighborhood) for m in maps]), axis=0)
                    cy, cx = np.unravel_index(int(np.argmax(tolerant)), tolerant.shape)
                    offsets, correlations = [], []
                    for m in maps:
                        y0,y1=max(0,cy-1),min(m.shape[0],cy+2)
                        x0,x1=max(0,cx-1),min(m.shape[1],cx+2)
                        local=m[y0:y1,x0:x1]
                        py,px=np.unravel_index(int(np.argmax(local)),local.shape)
                        ox,oy=int(x0+px)-radius,int(y0+py)-radius
                        offsets.append([ox,oy]);correlations.append(float(local[py,px]))
                    if min(correlations)>=.90:
                        translated=dict(offset_xy=[int(cx)-radius,int(cy)-radius],
                                        correlations=correlations,landmark_offsets_xy=offsets,
                                        max_local_drift_pixels=1)
                    else:
                        # A fractional camera shift can make every integer
                        # position fall short despite a genuine match. Refine
                        # the four independent integer peaks locally, then
                        # require one shared translation with <=1 px residual
                        # per landmark and the unchanged .90 threshold.
                        offsets, correlations = [], []
                        for (left,top,right,bottom),m in zip(regions,maps):
                            _,_,_,(ix,iy)=cv2.minMaxLoc(m)
                            best=(-1.0,None)
                            for qx in range(-3,4):
                                for qy in range(-3,4):
                                    dx,dy=ix-radius+qx/4,iy-radius+qy/4
                                    if max(abs(dx),abs(dy))>radius:continue
                                    live=cv2.getRectSubPix(a,(right-left,bottom-top),((left+right-1)/2+dx,(top+bottom-1)/2+dy))
                                    value=float(cv2.matchTemplate(live,b[top:bottom,left:right],cv2.TM_CCOEFF_NORMED)[0,0])
                                    if value>best[0]:best=(value,[dx,dy])
                            correlations.append(best[0]);offsets.append(best[1])
                        spread=np.ptp(np.array(offsets),axis=0)
                        if min(correlations)>=.90 and max(spread)<=2:
                            center=(np.min(offsets,axis=0)+np.max(offsets,axis=0))/2
                            translated=dict(offset_xy=center.tolist(),correlations=correlations,
                                            landmark_offsets_xy=offsets,max_local_drift_pixels=1,subpixel_step=.25)
                if translated is None:
                    # Camera yaw changes perspective, not just translation.
                    # Fit one deterministic projective map over the four
                    # distributed, non-UI landmarks. Disallow large warps,
                    # foldovers and stretching; each original landmark still
                    # has to independently match at the stricter .90 gate.
                    mask=np.zeros(a.shape,dtype=np.uint8)
                    points=[]
                    for l,t,r,bottom in regions:
                        mask[t:bottom,l:r]=255
                        points.extend(((l,t),(r,t),(r,bottom),(l,bottom)))
                    matrix=np.eye(3,dtype=np.float32);matrix[0,2]=dx;matrix[1,2]=dy
                    try:
                        quality,matrix=cv2.findTransformECC(b,a,matrix,cv2.MOTION_HOMOGRAPHY,
                            (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,80,1e-5),mask,5)
                        pts=np.array(points,dtype=np.float32).reshape(-1,1,2)
                        warped=cv2.perspectiveTransform(pts,matrix).reshape(-1,2)
                        original=pts.reshape(-1,2)
                        bounded=np.isfinite(warped).all() and np.max(np.abs(warped-original))<=radius
                        for j in range(0,len(points),4):
                            v=warped[j:j+4];o=original[j:j+4]
                            edges=np.roll(v,-1,axis=0)-v;oe=np.roll(o,-1,axis=0)-o
                            ratios=np.linalg.norm(edges,axis=1)/np.linalg.norm(oe,axis=1)
                            turns=edges[:,0]*np.roll(edges,-1,axis=0)[:,1]-edges[:,1]*np.roll(edges,-1,axis=0)[:,0]
                            bounded=bounded and bool(np.all(turns>0) and np.all((ratios>=.88)&(ratios<=1.12)))
                        if bounded and quality>=.90:
                            aligned=cv2.warpPerspective(a,matrix,(414,896),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                            values=[float(cv2.matchTemplate(aligned[t:bottom,l:r],b[t:bottom,l:r],cv2.TM_CCOEFF_NORMED)[0,0]) for l,t,r,bottom in regions]
                            if min(values)>=.90:
                                translated=dict(homography=matrix.tolist(),correlations=values,
                                    ecc=float(quality),maximum_landmark_displacement=float(np.max(np.abs(warped-original))))
                    except cv2.error:
                        pass
        if translated is None:
            raise ValueError("Workshop scenery unverified")
    return dict(park="Workshop", screenshot=image.name,
                screenshot_sha256=screenshot_hash,
                reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                **({"idle_navigation_allowed":True} if allow_idle_navigation else {}),
                **({"scenery_translation":translated} if translated is not None else {}))


def start_recording(phone, fps, event, name, *, native_codec=None):
    url = phone + '/wda/video'
    if native_codec not in (None,'hevc'):
        raise ValueError('unsupported native recorder codec')
    payload={'fps':fps}
    if native_codec=='hevc':
        payload['codec']=1  # existing WDA API: 0 H.264, 1 HEVC
    if http(url)['value'] is not None:
        raise RuntimeError("recorder already active")
    event('start-intent', name=name)
    try:
        recording = http(url + '/start', payload)['value']
        uuid.UUID(recording['uuid'])
    except Exception:
        event('start-failure', name=name)
        recording = http(url)['value']
        if recording is None:
            raise
        uuid.UUID(recording['uuid'])
        recording = dict(recording, recovered_start=True)
    if native_codec is not None:
        # Return the exact owned UUID even if WDA reports the wrong codec;
        # the caller must persist it and stop/clean rather than lose ownership.
        recording=dict(recording,requested_native_codec=native_codec)
        if type(recording.get('codec')) is not int or recording['codec']!=payload['codec']:
            recording['native_codec_mismatch']=True
    event('start-confirmed', name=name, uuid=recording['uuid'])
    return recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--port', required=True)
    parser.add_argument('--baud', type=int, default=1000000)
    parser.add_argument('--tunnel-python', required=True)
    parser.add_argument('--phone-ip')
    parser.add_argument('--workshop-reference', type=Path, help='verified Workshop screenshot in the current camera view')
    parser.add_argument('--minutes', type=float, default=2.)
    parser.add_argument('--play-seconds', type=float, default=50.)
    parser.add_argument('--fps', type=int, default=60)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-attempts', type=int, default=440)
    parser.add_argument('--start-failure-budget', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--max-sessions', type=int, default=6, help='sessions that may end in failure')
    parser.add_argument('--session-seconds', type=float, default=840.)
    parser.add_argument('--isolated-cleanup', action='store_true')
    parser.add_argument('--dense-waypoints', action='store_true')
    parser.add_argument('--single-finger', action='store_true')
    parser.add_argument('--pause-file', type=Path, help='default: PAUSE in --out')
    args = parser.parse_args()
    if args.isolated_cleanup and not args.workshop_reference:
        parser.error("isolated campaign requires --workshop-reference")
    import serial
    if not Path(args.port).is_char_device():
        parser.error("Pico serial device is unavailable")
    args.out.mkdir(parents=True, exist_ok=True)
    pause = args.pause_file or args.out / 'PAUSE'
    held = Path(str(pause) + '.held')     # tells the control dashboard nothing is being played
    held.unlink(missing_ok=True)
    log = (args.out / 'events.jsonl').open('a')

    def event(kind, **fields):
        row = {'event': kind, 'unix_s': round(time.time(), 3), **fields}
        log.write(json.dumps(row) + '\n')
        log.flush()
        os.fsync(log.fileno())
        print(json.dumps(row), flush=True)

    def helper(script, *command, timeout=320):
        done = subprocess.run([args.tunnel_python, str(HERE / script), '--rsd', ready['address'],
                               str(ready['rsd_port']), *command], capture_output=True, text=True, timeout=timeout)
        if done.returncode:
            raise RuntimeError(f'{script}: {done.stderr.strip()[-300:] or done.stdout.strip()[-300:]}')
        return json.loads(done.stdout.strip().splitlines()[-1])

    def screenshot(name):
        path = args.out / name
        path.write_bytes(base64.b64decode(http(phone + "/screenshot")["value"], validate=True))
        return path

    end = time.monotonic() + args.minutes * 60
    index = passed = failed_in_a_row = start_failures = 0
    sessions = failed_sessions = 0
    waiting = None
    while time.monotonic() < end and failed_sessions < args.max_sessions and start_failures < args.start_failure_budget and index < args.max_attempts:
      # The root tunnel helper stops itself after 900 s, so each session is replaced before
      # then; a session that ends on three failed segments in a row counts against the cap.
      sessions += 1
      failed_in_a_row = 0
      session_end = time.monotonic() + args.session_seconds - args.play_seconds - 30
      try:
        with phone_session(args.out, args.tunnel_python, args.phone_ip, event) as (ready, phone, base):
            park = None
            if args.workshop_reference:
                park = verify_workshop(screenshot(f'session-{sessions:03d}.png'), args.workshop_reference)
                event('session-park', **park)
            if not args.isolated_cleanup:
                left = helper('delete_phone_recordings.py', '--all', timeout=150)
                if left['before']:
                    event('cleared-leftovers', **left)
            while time.monotonic() < min(end, session_end) and failed_in_a_row < 3 and start_failures < args.start_failure_budget and index < args.max_attempts:
                  # Nothing is played while the operator holds the phone (the pause file) or
                  # while another app is in front; neither counts as a failure.
                  reason = 'pause-file' if pause.exists() else \
                      'not-foreground' if http(phone + '/wda/activeAppInfo')['value']['bundleId'] != GAME else None
                  if reason != waiting:
                      event('waiting' if reason else 'resumed', reason=reason)
                      waiting = reason
                      if reason == 'pause-file':
                          held.touch()
                      else:
                          held.unlink(missing_ok=True)
                  if reason:
                      park = None
                      time.sleep(5)
                      continue
                  index += 1
                  name = f'segment-{index:04d}'
                  recording = None
                  row = {'name': name}
                  try:
                      provenance = None
                      if args.workshop_reference:
                          shot = screenshot(name + "-before.png")
                          if park is None:
                              park = verify_workshop(shot, args.workshop_reference)
                          try:
                              fingerprint = verify_gameplay(shot)
                          except ValueError:
                              park = None
                              raise
                          provenance = dict(park="Workshop", session=park, screenshot=shot.name,
                                            screenshot_sha256=fingerprint)
                      gestures = pico_gestures.schedule(random.Random(args.seed + index - 1), args.play_seconds, dense=args.dense_waypoints,
                                                        single_finger=args.single_finger)
                      knots, first = pico_gestures.knots(gestures, args.play_seconds)
                      if args.isolated_cleanup:
                          with serial.Serial(args.port, baudrate=args.baud, timeout=0, write_timeout=.5,
                                             rtscts=False, dsrdtr=False, exclusive=True) as probe_port:
                              probe_port.reset_input_buffer()
                              check_disarmed_link(probe_port, mode="paced", count=8,
                                                  require_clock_progress=True,
                                                  output=args.out / (name + "-link.json"))

                      try:
                          recording = start_recording(phone, args.fps, event, name)
                          row['recording'] = recording
                      except Exception:
                          # Unresolved recorder state must stop this process before another start.
                          event('start-unresolved', name=name)
                          end = time.monotonic()
                          raise
                      start_failures = sum(json.loads(line)['event'] == 'start-failure'
                                           for line in (args.out / 'events.jsonl').read_text().splitlines())
                      if recording.get("recovered_start"):
                          raise RuntimeError("reconciled lost start acknowledgment; ending capture before dispatch")
                      time.sleep(.5)
                      changes = []
                      with serial.Serial(args.port, baudrate=args.baud, timeout=0, write_timeout=0,
                                         rtscts=False, dsrdtr=False) as port:
                          time.sleep(.25)
                          port.reset_input_buffer()
                          gc.collect()
                          gc.disable()
                          try:
                              played = run(port, knots=knots,
                                           receipt_sink=lambda receipts: changes.extend(transitions(receipts)))
                          finally:
                              gc.enable()
                      time.sleep(.5)
                      stop_unix = time.time()
                      http(phone + '/wda/video/stop', {})
                      row.update(player=played, recording=recording, stop_unix_s=round(stop_unix, 3))
                      (args.out / f'{name}.json').write_text(json.dumps({
                          'name': name, 'park_evidence': provenance, 'recording': recording, 'player': played, 'first_gesture_tick': first,
                          'knot_count': len(knots), 'trajectory_version': VERSION,
                          'scheduled_knots': [[k.mask, *k.coords] for k in knots], 'gestures': gestures, 'transitions': changes}) + '\n')
                      if played['status'] != 'passed':
                          raise RuntimeError(f'player: {played}')
                      movie = args.out / f'{name}.mp4'
                      row['pull'] = helper('pull_phone_file.py', '--path', f"Attachments/{recording['uuid']}",
                                           '--output', str(movie))
                      probe = subprocess.run(
                          ['/usr/local/bin/ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                           'stream=nb_frames,duration', '-of', 'json', str(movie)],
                          capture_output=True, text=True, timeout=60)
                      stream = json.loads(probe.stdout)['streams'][0]
                      row.update(frames=int(stream['nb_frames']), video_s=float(stream['duration']),
                                 gestures=len(gestures))
                      if row['frames'] < .95 * args.fps * row['video_s'] or row['video_s'] < args.play_seconds:
                          raise RuntimeError(f"short video: {row['frames']} frames in {row['video_s']} s")
                      passed += 1
                      failed_in_a_row = 0
                      event('segment', ok=True, **row)
                  except Exception as exc:
                      failed_in_a_row += 1
                      event('segment', ok=False, error=f'{type(exc).__name__}: {exc}'[:500], **row)
                  finally:
                      if recording is not None:
                          try:
                              http(phone + '/wda/video/stop', {})   # a no-op when already stopped
                              cleanup = ['--uuid', recording['uuid']]
                              movie = args.out / f'{name}.mp4'
                              if args.isolated_cleanup and not row.get('pull'):
                                  row['pull'] = helper('pull_phone_file.py', '--path', f"Attachments/{recording['uuid']}",
                                                       '--output', str(movie))
                                  event('recovered-export', name=name, uuid=recording['uuid'], **row['pull'])
                              if row.get('pull') and movie.is_file() and movie.stat().st_size == row['pull']['bytes'] > 0:
                                  cleanup.append('--saved-file')
                              elif args.isolated_cleanup:
                                  raise ValueError('unverified export; retained phone attachment')
                              row['delete'] = helper('delete_phone_recordings.py', *cleanup, timeout=150)
                              if row['delete']['after']:
                                  end = time.monotonic()
                                  event('leftover', name=name, on_phone=row['delete']['after'])
                          except Exception as exc:
                              event('delete-failed', name=name, error=f'{type(exc).__name__}: {exc}'[:300])
                              if args.isolated_cleanup:
                                  end = time.monotonic()
                  if failed_in_a_row:
                      time.sleep(3)
        failed_sessions += failed_in_a_row >= 3
      except Exception as exc:
        failed_sessions += 1
        event('session-stopped', error=f'{type(exc).__name__}: {exc}'[:300])
        time.sleep(20)
    held.unlink(missing_ok=True)
    start_failures = sum(json.loads(line)['event'] == 'start-failure' for line in (args.out / 'events.jsonl').read_text().splitlines())
    event('finished', segments=index, passed=passed, sessions=sessions, failed_sessions=failed_sessions,
          start_failures=start_failures)
    return 0 if passed == index else 1


if __name__ == '__main__':
    raise SystemExit(main())
