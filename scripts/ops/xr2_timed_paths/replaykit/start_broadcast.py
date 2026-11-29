"""Tap the verified XR2 system sheet once using the existing capture-owned WDA session."""
import base64
import hashlib
import json
import os
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from xr2_touch_timeline.capture_utils import is_timeline_helper


# Retained operator-verified iOS sheet: heading, provider, selected checkmark and button.
REFERENCE_SHA256='592e64b16827413c6ca0224dd465f323a72a7835577061b64885e72be3559444'
REGIONS={'heading':(.285,.438,.717,.469),'provider':(.224,.507,.694,.537),
         'checkmark':(.81,.505,.885,.537),'start_button':(.312,.577,.692,.611)}
ELEMENT='element-6066-11e4-a52e-4f735466cecf'


def image(data):
    gray=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape!=(1792,828):
        raise ValueError('expected the XR2 portrait screenshot')
    return cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))


def match_sheet(reference,screen):
    scores={}
    for name,(left,top,right,bottom) in REGIONS.items():
        x,y,x1,y1=(round(v*n) for v,n in zip((left,top,right,bottom),(828,1792,828,1792)))
        patch=reference[y:y1,x:x1]
        if patch.std()<4:
            return None
        search=screen[y-5:y1+5,x-5:x1+5]
        _,score,_,(dx,dy)=cv2.minMaxLoc(cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED))
        actual=search[dy:dy+patch.shape[0],dx:dx+patch.shape[1]]
        strength=float(actual.std()/patch.std())
        if score<=.90 or not .8<=strength<=1.25:
            return None
        scores[name]=round(score,6)
        if name=='start_button':
            # The saved sheet is at 2x logical scale, verified below against WDA.
            point=dict(x=round(((x+x1)/2+dx-5)/2),y=round(((y+y1)/2+dy-5)/2))
    return dict(scores=scores,point=point)


def received_start(folder):
    samples=folder/'broadcast'/'samples.jsonl'
    if not samples.is_file():
        return False
    with samples.open() as stream:
        line=stream.readline()
    if not line.endswith('\n'):
        return False
    row=json.loads(line)
    # Only the authenticated single-peer receiver writes this file.
    return row.get('kind')=='start' and row.get('sequence')==0 and row.get('schema')=='xr2-replaykit-pts-v1'


def start_on_verified_sheet(args,session,request,event,deadline):
    """Run only when explicitly enabled. The regular receiver still determines success."""
    reference_path=getattr(args,'start_broadcast',None)
    if not reference_path:
        return
    folder=args.out
    intent=folder/'broadcast-start-intent.json'
    phone='http://'+args.phone_ip+':8100'
    base=phone+'/session/'+session
    limit=min(deadline,time.monotonic()+30)
    def remaining():
        if args.pause_file.exists():
            raise RuntimeError('operator paused during broadcast setup')
        left=limit-time.monotonic()
        if left<=0:
            raise TimeoutError('the selected Start Broadcast sheet was not verified in time')
        return min(left,4)
    def call(url,body=None):
        value=request(url,body,timeout=remaining())['value']
        if isinstance(value,dict) and value.get('error'):
            raise RuntimeError('WDA returned '+str(value['error']))
        return value
    def screenshot():
        return image(base64.b64decode(call(phone+'/screenshot'),validate=True))
    def verify_owner():
        owner=json.loads((folder/'picker-session.json').read_text())
        if (owner.get('schema')!='xr2-broadcast-picker-session-v1' or owner.get('session_id')!=session
                or owner.get('helper')!=args.marker_helper or not is_timeline_helper(args.marker_helper)):
            raise ValueError('the sheet belongs to a different capture session')
        if (call(phone+'/wda/locked') or call(phone+'/wda/activeAppInfo')['bundleId']
                not in (args.marker_helper,'com.apple.springboard')):
            raise ValueError('the unlocked helper/system sheet is no longer foreground')
    try:
        if received_start(folder):
            return
        if intent.exists():
            raise ValueError('this run already attempted Start Broadcast')
        raw=reference_path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=REFERENCE_SHA256:
            raise ValueError('unknown reference for the selected XR2 Frame Witness system sheet')
        reference=image(raw)
        verify_owner()
        # The private supervisor or the operator opens the circular system launcher.
        # A fresh screen matching all four controls also works without a picker-shown receipt.
        while not received_start(folder):
            remaining()
            if match_sheet(reference,screenshot()) is None:
                time.sleep(min(.3,remaining()))
                continue
            verify_owner()
            rect=call(base+'/window/rect')
            if tuple(rect.get(k) for k in ('x','y','width','height'))!=(0,0,414,896):
                raise ValueError('WDA viewport differs from verified XR2 sheet geometry')
            tree=ET.fromstring(call(base+'/source'))
            buttons=[v for v in tree.iter() if v.tag=='XCUIElementTypeButton' and
                     'Start Broadcast' in (v.get('label'),v.get('name'))]
            if any(v.get('label')=='Stop Broadcast' or v.get('name')=='Stop Broadcast' for v in tree.iter()):
                raise ValueError('sheet already presents Stop Broadcast')
            if buttons and (len(buttons)!=1 or buttons[0].get('visible')!='true' or buttons[0].get('enabled')!='true'):
                raise ValueError('Start Broadcast is ambiguous, hidden or unavailable')
            action_url=base+'/wda/tap'
            element=None
            if buttons:
                matches=call(base+'/elements',dict(using='predicate string',
                    value="type == 'XCUIElementTypeButton' AND (name == 'Start Broadcast' OR label == 'Start Broadcast') AND visible == 1 AND enabled == 1"))
                if len(matches)!=1:
                    raise ValueError('WDA could not identify one visible Start Broadcast button')
                item=matches[0]
                element=item.get(ELEMENT) or item.get('ELEMENT')
                if not element or '/' in element:
                    raise ValueError('invalid WDA Start Broadcast element')
                action_url=base+'/element/'+element+'/click'
            # The secured sheet can be absent from the helper accessibility tree.
            # Resolve the button centre again from the last screenshot immediately before posting.
            matched=match_sheet(reference,screenshot())
            if not matched:
                raise ValueError('the selected provider or Start Broadcast button changed')
            if received_start(folder):
                return
            remaining()
            mode='button-element' if element else 'verified-screen-point'
            with intent.open('x') as f:
                json.dump(dict(schema='xr2-start-broadcast-intent-v1',session_id=session,
                    provider='XR2 Frame Witness',reference_sha256=REFERENCE_SHA256,mode=mode,
                    point=matched['point'],scores=matched['scores']),f)
                f.flush()
                os.fsync(f.fileno())
            call(action_url,{} if element else matched['point'])
            event('broadcast-start-tap-submitted',mode=mode)
            confirm_by=min(deadline,time.monotonic()+8)
            while time.monotonic()<confirm_by:
                if args.pause_file.exists():
                    raise RuntimeError('operator paused during broadcast setup')
                if received_start(folder):
                    event('broadcast-start-tap-authenticated')
                    return
                time.sleep(min(.1,max(0,confirm_by-time.monotonic())))
            event('broadcast-start-manual-fallback',reason='no authenticated start yet; check whether Start Broadcast is still visible',
                  already_attempted=True)
            return
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,ET.ParseError,cv2.error) as exc:
        if args.pause_file.exists():
            raise RuntimeError('operator paused during broadcast setup') from exc
        event('broadcast-start-manual-fallback',reason=str(exc),already_attempted=intent.exists())
