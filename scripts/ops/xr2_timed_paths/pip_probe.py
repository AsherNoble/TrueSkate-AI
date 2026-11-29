"""Bounded native-only observation of a Metal marker in an iOS Picture in Picture window."""
import base64
import hashlib
import json
import math
import time
import uuid

from collect_timed_pico_capture import save
from record_pico_kickflips import GAME, http
from xr2_touch_timeline.capture_utils import is_timeline_helper


def opening_replies(folder, run):
    rows=[json.loads(line) for line in (folder/'phone-clock.jsonl').read_text().splitlines()]
    replies=[r for r in rows if r.get('run')==run and r.get('stage')=='opening'
             and type(r.get('seq')) is int and not r.get('timeout',False)
             and all(type(r.get(k)) in (int,float) and math.isfinite(r[k])
                     for k in ('phone_receive_s','phone_send_s','host_send_s','host_receive_s'))
             and 0<r['phone_receive_s']<=r['phone_send_s'] and 0<r['host_send_s']<=r['host_receive_s']]
    if len({r['seq'] for r in replies})<8:
        raise ValueError('PiP button lacks opening clock evidence for this helper run')
    return replies


def start_from_button(args, phone, marks, recording, expires, expired, event):
    """Submit one visible, enabled helper control after eight authenticated opening clock replies."""
    limit=min(expires-12.,time.monotonic()+7.)
    uid=uuid.UUID(recording['uuid'])
    def check():
        if expired.is_set() or args.pause_file.exists() or recording.get('recovered_start'):
            raise RuntimeError('paused, expired or ambiguous PiP button diagnostic')
        if not is_timeline_helper(marks.helper) or marks.foreground()!=marks.helper:
            raise RuntimeError('PiP button requires the foreground signed helper')
    check()
    replies=opening_replies(args.out,marks.run)
    intent=args.out/'pip-button-intent.json'
    if intent.exists():
        raise RuntimeError('this run already attempted the PiP button')
    selector=("type == 'XCUIElementTypeButton' AND name == 'xr2.pip.start' AND "
              "label == 'Start timing picture in picture' AND enabled == 1 AND visible == 1")
    def outcome(status):
        save(args.out/'pip-button-result.json',dict(status=status,run=marks.run,recording_uuid=str(uid)))
        event('pip-start-button',status=status)
        return status=='clicked'
    while time.monotonic()<limit:
        check()
        try:
            matches=http(marks.base+'/elements',{'using':'predicate string','value':selector},
                         timeout=max(.1,min(2.,limit-time.monotonic())))['value']
        except OSError:
            return outcome('button lookup unavailable')
        if not isinstance(matches,list):
            raise ValueError('unexpected PiP button lookup response')
        if not matches:
            time.sleep(.12)
            continue
        if len(matches)!=1:
            raise ValueError('ambiguous PiP start button')
        match=matches[0]
        element=match.get('element-6066-11e4-a52e-4f735466cecf') or match.get('ELEMENT')
        if not isinstance(element,str) or not element.replace('-','').isalnum():
            raise ValueError('invalid PiP start button element')
        locator=marks.base+'/element/'+element
        if any(http(locator+'/'+state,timeout=2)['value'] is not True for state in ('displayed','enabled')):
            raise ValueError('PiP start button lost visibility or became disabled')
        active=http(phone+'/wda/video',timeout=2)['value']
        check()
        if not active or uuid.UUID(active['uuid'])!=uid or time.monotonic()>=limit:
            raise RuntimeError('PiP button lost its recording or deadline')
        with intent.open('x') as f:
            json.dump(dict(run=marks.run,recording_uuid=str(uid),button='xr2.pip.start',element=element,
                           opening_clock_seq=max(r['seq'] for r in replies),host_s=time.monotonic()),f)
        try:
            reply=http(locator+'/click',{},timeout=2)
        except OSError:
            return outcome('tap response unavailable')
        return outcome('clicked' if reply.get('value','missing') is None else 'unexpected tap response')
    return outcome('visible enabled button unavailable')


def capture_phases(args, phone, marks, recording, expires, expired, event, push):
    scenes = []
    media=getattr(args,'method','pip-metal')=='pip-media'
    if media and args.one_workshop_push:
        raise ValueError('bounded media PiP feasibility requires zero game gestures')
    seconds=getattr(args,'pip_game_seconds',12)
    if type(seconds) is not int or not 4<=seconds<=20:
        raise ValueError('PiP game observation must be 4 to 20 seconds')

    def guard():
        if (expired.is_set() or args.pause_file.exists() or time.monotonic() >= expires
                or recording.get('recovered_start')):
            raise RuntimeError('PiP diagnostic lost its recording or time budget')

    def scene(phase, bundle):
        guard()
        if marks.foreground() != bundle:
            raise RuntimeError('PiP diagnostic scene lost foreground before screenshot')
        begin = time.monotonic()
        pixels = base64.b64decode(http(phone+'/screenshot', timeout=4)['value'], validate=True)
        end = time.monotonic()
        if marks.foreground() != bundle:
            raise RuntimeError('PiP diagnostic scene lost foreground during screenshot')
        path = args.out/f'pip-{phase}.png'
        path.write_bytes(pixels)
        scenes.append(dict(phase=phase, bundle=bundle, recording_uuid=recording['uuid'], run=marks.run,
                           screenshot=path.name, sha256=hashlib.sha256(pixels).hexdigest(),
                           host_begin_s=begin, host_end_s=end))
        save(args.out/'pip-scenes.json', scenes)

    clicked=start_from_button(args,phone,marks,recording,expires,expired,event)
    if not clicked and args.one_workshop_push:
        raise RuntimeError('PiP button was not acknowledged before the gesture experiment')
    if clicked:
        # Give the foreground animation time to yield an opening screenshot.
        time.sleep(.8)
    scene('opening', marks.helper)
    marks.opening()
    scene('game', GAME)
    if args.one_workshop_push:
        guard()
        push(args,phone,recording,expires,expired,event)
    start=time.monotonic()
    if start+seconds+6>=expires:
        raise RuntimeError('insufficient time for both game anchors and closing')
    polls=[]
    for index in range(2*seconds+1):
        time.sleep(max(0,start+index*.5-time.monotonic()))
        guard()
        begin=time.monotonic()
        bundle=marks.foreground()
        polls.append(dict(begin_s=begin,end_s=time.monotonic(),bundle=bundle))
        if bundle != GAME:
            raise RuntimeError('PiP diagnostic lost foreground gameplay')
    save(args.out/'pip-game-foreground.json',dict(run=marks.run,recording_uuid=recording['uuid'],
        expected_seconds=seconds,samples=polls))
    scene('game-end',GAME)
    marks.closing()
    scene('closing', marks.helper)
    if media and clicked:
        guard()
        predicate=("type == 'XCUIElementTypeButton' AND name == 'xr2.pip.stop' AND "
                   "label == 'Stop timing picture in picture' AND enabled == 1 AND visible == 1")
        matches=http(marks.base+'/elements',{'using':'predicate string','value':predicate},timeout=2)['value']
        if len(matches)==1 and marks.foreground()==marks.helper:
            element=matches[0].get('element-6066-11e4-a52e-4f735466cecf') or matches[0].get('ELEMENT')
            if not isinstance(element,str) or not element.replace('-','').isalnum():
                raise ValueError('invalid media PiP stop control')
            guard()
            with (args.out/'pip-stop-control.json').open('x') as f:
                json.dump(dict(run=marks.run,recording_uuid=recording['uuid'],host_s=time.monotonic()),f)
            http(marks.base+'/element/'+element+'/click',{},timeout=2)
            time.sleep(.8)


def verify_push_clear(path, gesture):
    import cv2
    from .pip_clock import decode_marker

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('missing recent Workshop scene image')
    h, w = image.shape[:2]
    scaled = cv2.resize(image, (414, round(414*h/w)), interpolation=cv2.INTER_AREA)
    found = decode_marker(scaled)
    if not found:
        raise ValueError('PiP marker not visible in verified pre-dispatch scene')
    h, w = scaled.shape[:2]
    x0, y0, x1, y1 = found['window_box']
    # Keep the entire fixed push bounding box away from the actual PiP window and its controls.
    xs, ys = zip(*gesture['points'])
    if (max(xs)*w >= x0-.035*w and min(xs)*w <= x1+.035*w
            and max(ys)*h >= y0-.035*h and min(ys)*h <= y1+.035*h):
        raise ValueError('verified Workshop push overlaps the visible PiP window')
    return found
