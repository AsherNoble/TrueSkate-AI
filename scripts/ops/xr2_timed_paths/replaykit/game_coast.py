"""Record a bounded interval during which the stock game stays in the foreground."""
import base64
import hashlib
import math
import time
import uuid

from collect_timed_pico_capture import save
from record_pico_kickflips import GAME, http


def guard_game(args, phone, receiver, deadline):
    if (args.pause_file.exists() or (receiver is not None and receiver.poll() is not None) or time.monotonic() >= deadline
            or http(phone+'/wda/activeAppInfo',timeout=2)['value']['bundleId'] != GAME):
        raise RuntimeError('game lost foreground, operator paused or diagnostic ended')


def record_coast(args, phone, marks, recording, receiver, deadline, *, coast_push=None):
    seconds = getattr(args, 'game_coast_seconds', 4)
    if not 4 <= seconds <= 20:
        raise ValueError('game coast must last between 4 and 20 seconds')
    if coast_push is not None and (recording is None or seconds!=12):
        raise ValueError('additional coast pushes require one recorded 12-second diagnostic')
    # Reserve time for the closing helper, even when a WDA request takes its full timeout.
    end_by = deadline - 4
    if recording is None:
        start = time.monotonic()
        while time.monotonic()-start < seconds:
            guard_game(args, phone, receiver, end_by)
            time.sleep(.5)
        return
    uid = str(uuid.UUID(recording['uuid']))
    output = dict(run=marks.run, recording_uuid=uid, game=GAME, coast_seconds=seconds, checks=[])
    def scene(phase):
        guard_game(args, phone, receiver, end_by)
        begin = time.monotonic()
        data = base64.b64decode(http(phone+'/screenshot',timeout=3)['value'],validate=True)
        end = time.monotonic()
        guard_game(args, phone, receiver, end_by)
        path = args.out/f'game-coast-{phase}.png'
        path.write_bytes(data)
        return dict(host_begin_s=begin,host_end_s=end,image=path.name,sha256=hashlib.sha256(data).hexdigest())

    output['opening'] = scene('opening')
    started=output['opening']['host_end_s']
    until = time.monotonic()+seconds
    schedule=[3.,7.] if coast_push is not None else []
    if schedule:
        output['diagnostic_pushes']=[]
    def checked_at(stamp):
        prior=output['checks'][-1] if output['checks'] else started
        if coast_push is not None and not 0<stamp-prior<=2.6:
            raise RuntimeError('diagnostic foreground cadence interrupted')
        output['checks'].append(stamp)
    if until >= end_by:
        raise RuntimeError('insufficient remaining game coast before closing markers')
    while time.monotonic() < until:
        guard_game(args, phone, receiver, end_by)
        checked=time.monotonic()
        checked_at(checked)
        if schedule and checked>=started+schedule[0]:
            target=schedule.pop(0)
            if checked>started+target+1.0:
                raise RuntimeError('missed bounded diagnostic coast push slot')
            row=coast_push(len(output['diagnostic_pushes'])+1,min(end_by,until,checked+4.5),checked_at)
            finished=time.monotonic()
            if finished-checked>4.5:
                raise RuntimeError('diagnostic push exceeded bounded action window')
            guard_game(args,phone,receiver,end_by)
            checked_at(time.monotonic())
            output['diagnostic_pushes'].append(dict(row,target_offset_s=target,
                callback_start_host_s=checked,callback_end_host_s=finished))
            if schedule and time.monotonic()>=started+schedule[0]:
                continue
        time.sleep(max(0,min(.5,until-time.monotonic())))
    if schedule:
        raise RuntimeError('diagnostic coast did not execute its complete push schedule')
    output['closing'] = scene('closing')
    if coast_push is not None and output['closing']['host_begin_s']-output['checks'][-1]>2.6:
        raise RuntimeError('closing diagnostic foreground cadence interrupted')
    active = http(phone+'/wda/video',timeout=2)['value']
    if not active or str(uuid.UUID(active['uuid'])) != uid:
        raise RuntimeError('game coast ended outside the original recording')
    save(args.out/'game-coast.json',output)

def coast_idle_navigation_proof(folder,uid,park,reference_sha256=None):
    """Permit only the qualified recursive park's known idle navigation overlay."""
    import json
    from trueskate_ai.collection.skateboards import PARKS
    from collect_pico_gestures import verify_gameplay
    from ..frame_witness.cadence import check_prelude
    from probe_xr2_frame_witness import workshop_push
    if park not in PARKS:
        raise ValueError('idle coast navigation requires a known recursive park')
    intent_path=folder/'push-intent.json'
    reply_path=folder/'push-response.json'
    intent=json.loads(intent_path.read_text())
    scene=intent['scene']['park']
    ref=scene.get('reference_sha256')
    if (scene.get('idle_navigation_allowed') is not True or intent.get('gesture')!=workshop_push()
            or not isinstance(ref,str) or len(ref)!=64
            or (reference_sha256 is not None and ref!=reference_sha256)):
        raise ValueError('idle coast navigation lacks the verified protected prelude')
    shot=check_prelude(folder,uuid.UUID(str(uid)),park=park,reference_sha256=ref)
    screenshot_hash=verify_gameplay(shot,allow_idle_navigation=True)
    if screenshot_hash!=scene['screenshot_sha256']:
        raise ValueError('idle coast prelude screenshot changed')
    return dict(park=park,reference_sha256=ref,prelude_screenshot_sha256=screenshot_hash,
                prelude_intent_sha256=hashlib.sha256(intent_path.read_bytes()).hexdigest(),
                prelude_response_sha256=hashlib.sha256(reply_path.read_bytes()).hexdigest())


def verify_diagnostic_pushes(folder,evidence):
    """Recheck exact optional coast excursions from raw intent, screenshot and response."""
    if 'diagnostic_pushes' not in evidence:
        return
    import json
    from collect_pico_gestures import verify_gameplay
    from probe_xr2_frame_witness import workshop_push
    from trueskate_ai.data.control_hitboxes import segment_is_safe
    from PIL import Image
    rows=evidence['diagnostic_pushes']
    if evidence['coast_seconds']!=12 or len(rows)!=2:
        raise ValueError('invalid diagnostic-only coast push schedule')
    first=evidence['opening']['host_end_s']
    last=evidence['closing']['host_begin_s']
    for i,(row,offset) in enumerate(zip(rows,(3.,7.),strict=True),1):
        name=f'coast-push-{i:02d}'
        if row['ordinal']!=i or row['folder']!=name or row['target_offset_s']!=offset:
            raise ValueError('unexpected diagnostic push identity')
        path=folder/name
        intent=json.loads((path/'push-intent.json').read_text())
        response=json.loads((path/'push-response.json').read_text())
        shot=path/'before-push.png'
        gesture=intent['gesture']
        idle=intent.get('idle_navigation_provenance')
        if idle is not None:
            actual=coast_idle_navigation_proof(folder,evidence['recording_uuid'],idle['park'],idle['reference_sha256'])
            if idle!=actual:
                raise ValueError('idle diagnostic coast prelude provenance differs')
        navigation={'allow_idle_navigation':True} if idle is not None else {}
        stamp=[row['callback_start_host_s'],intent['screenshot_begin_host_s'],
              intent['screenshot_end_host_s'],intent['dispatch_host_s'],response['host_s'],
              row['callback_end_host_s']]
        limit=2.5
        if 'guard_checks_host_s' in row or 'guard_checks_host_s' in intent or (path/'post-guard.json').exists():
            guard_checks=row['guard_checks_host_s']
            post=json.loads((path/'post-guard.json').read_text())
            if (len(guard_checks)!=3 or intent['guard_checks_host_s']!=guard_checks[:2]
                    or post['host_s']!=guard_checks[2] or post['game']!=GAME or post['ordinal']!=i
                    or uuid.UUID(post['recording_uuid'])!=uuid.UUID(evidence['recording_uuid'])
                    or not all(t in evidence['checks'] for t in guard_checks)
                    or not stamp[0]<guard_checks[0]<=stamp[1]
                    or not stamp[2]<=guard_checks[1]<=stamp[3]
                    or not stamp[4]<=guard_checks[2]<=stamp[5]):
                raise ValueError('missing exact foreground and recording guards around diagnostic push')
            verified=[stamp[0],*guard_checks]
            if any(not 0<b-a<=2.6 for a,b in zip(verified,verified[1:])):
                raise ValueError('diagnostic foreground guard gap exceeded 2.6 seconds')
            limit=4.5
        if (not first+offset<=stamp[0]<=first+offset+1.0 or stamp[-1]-stamp[0]>limit
                or stamp[-1]>=last or not all(a<=b for a,b in zip(stamp,stamp[1:]))
                or any(not isinstance(t,(int,float)) or not math.isfinite(t) for t in stamp)
                or any(uuid.UUID(v['recording_uuid'])!=uuid.UUID(evidence['recording_uuid']) or v['ordinal']!=i
                       for v in (intent,response)) or response.get('acknowledged') is not True
                or gesture!=workshop_push() or not all(segment_is_safe(a,b) for a,b in zip(gesture['points'],gesture['points'][1:]))
                or verify_gameplay(shot,**navigation)!=intent['screenshot_sha256']):
            raise ValueError('unverified diagnostic-only coast push')
        with Image.open(shot) as image:
            if abs(image.width/image.height-414/896)>.02:
                raise ValueError('invalid diagnostic coast viewport')
