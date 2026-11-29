#!/usr/bin/env python3
"""Home and select True Skate's numbered boards and named installed parks on XR2."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import time

import cv2
from PIL import Image
from trueskate_ai.collection.gameplay_filter import is_menu_frame, is_editor_frame, is_bolt_modal_frame

from collect_timed_pico_capture import save, board_port
from bench_pico_disarmed_link import run as check_board
from record_pico_kickflips import GAME, http
from xr2_touch_timeline.capture_utils import wda_session_id
from trueskate_ai.collection.skateboards import PARKS, SLOTS, ALL_SLOTS, validate_slot

LEASE = Path('/Users/training-server/trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording')
INTEGRATION_CASES = ((('park','skateboard'), PARKS[1], 2), (('skateboard','park'), PARKS[2], 4),
                     (('park','skateboard'), PARKS[3], 6), (('skateboard','park'), PARKS[0], 0))
WIDTH, HEIGHT = 414, 896


def selector_gameplay(path, rows, nav_reference):
    """Menu-only verification permits the idle five-tab strip, never an editor or menu."""
    with Image.open(path) as frame:
        if (is_menu_frame(frame, allow_idle_navigation=True) or is_editor_frame(frame)
                or is_bolt_modal_frame(frame)):
            raise ValueError('menu or editor visible')
    if any(labels(rows, title, y0=70, y1=135) for title in ('ME', 'SKATEPARKS', 'SHOP', 'SETTINGS', 'COMMUNITY')):
        raise ValueError('menu header remains visible')
    a,b=(cv2.resize(cv2.imread(str(p),cv2.IMREAD_GRAYSCALE),(WIDTH,HEIGHT)) for p in (path,nav_reference))
    for x in (41,124,290,373):
        live,known=a[825:875,x-30:x+30],b[825:875,x-30:x+30]
        if cv2.matchTemplate(live,known,cv2.TM_CCOEFF_NORMED)[0,0]<.8:
            raise ValueError('idle gameplay navigation not visible')


def park_scenery(image, reference):
    a,b=(cv2.resize(cv2.imread(str(p),cv2.IMREAD_GRAYSCALE),(WIDTH,HEIGHT)) for p in (image,reference))
    # Use scenery above the board and below the toolbar, including both sides.
    regions = [(x,y,b[y:y+72,x:x+90]) for y in (90,162,234) for x in (55,145,235)]
    strongest = sorted(regions, key=lambda patch: patch[2].std(), reverse=True)[:4]
    offsets = []
    for x,y,known in strongest:
        search=a[y-24:y+96,x-24:x+114]
        _,score,_,(dx,dy)=cv2.minMaxLoc(cv2.matchTemplate(search,known,cv2.TM_CCOEFF_NORMED))
        if known.std()<8 or score<.85:
            raise ValueError('park scenery mismatch')
        offsets.append((dx,dy))
    if any(max(values)-min(values)>6 for values in zip(*offsets)):
        raise ValueError('park landmarks disagree on camera displacement')


def matrix(parks=PARKS):
    for kind, items in (('skateboard', SLOTS), ('park', parks)):
        # An Euler circuit visits each directed pair once, including self loops.
        # The verified destination becomes the next source without extra switches.
        edges = {item: list(reversed(items)) for item in items}
        stack, circuit = [items[0]], []
        while stack:
            if edges[stack[-1]]:
                stack.append(edges[stack[-1]].pop())
            else:
                circuit.append(stack.pop())
        path = list(reversed(circuit))
        for repeat in range(3):
            for source, target in zip(path, path[1:]):
                yield kind, source, target, repeat


def read_profile(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if data.get('schema') != 'xr2-selector-v1' or set(data['parks']) != set(PARKS):
        raise ValueError('expected all five measured XR2 park references')
    for value in [*data['parks'].values(), *(data[key] for key in ('nav_reference','play_reference','me_reference','customize_reference','current_location_reference')),
                  *data.get('filter_refs', {}).values(),
                  *(card['image'] for card in data.get('park_cards', {}).values())]:
        ref = (path.parent / value).resolve()
        if not ref.is_relative_to(path.parent) or not ref.is_file():
            raise ValueError('missing park reference')
    return data


def profile_digest(path):
    path = Path(path).resolve()
    data = read_profile(path)
    digest = hashlib.sha256(path.read_bytes())
    for name in PARKS:
        digest.update((path.parent/data['parks'][name]).read_bytes())
    for key in ('nav_reference','play_reference','me_reference','customize_reference','current_location_reference'):
        digest.update((path.parent/data[key]).read_bytes())
    for key,value in sorted(data.get('filter_refs', {}).items()):
        digest.update((path.parent/value).read_bytes())
    for name,card in sorted(data.get('park_cards', {}).items()):
        digest.update((path.parent/card['image']).read_bytes())
    digest.update(Path(data['ocr_binary']).read_bytes())
    for name in ('timed_scene_selector.py', 'selector_ocr.swift'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def qualified_profile(path, report):
    data = json.loads(Path(report).read_text())
    expected = set(matrix())
    if (data.get('profile_sha256') != profile_digest(path)
            or {tuple(row['case']) for row in data['transitions'] if row['passed']} != expected
            or len(data['transitions']) != len(expected)
            or {(tuple(r['order']),r['park'],r['skateboard']) for r in data['integration'] if r['passed']} != set(INTEGRATION_CASES)
            or len(data['integration']) != len(INTEGRATION_CASES)):
        raise ValueError('selector profile lacks complete successful transition qualification')


def bounds(row):
    x0,y0,x1,y1 = row['rect']
    return x0*WIDTH, y0*HEIGHT, x1*WIDTH, y1*HEIGHT


def centre(row):
    x0,y0,x1,y1 = bounds(row)
    return round((x0+x1)/2), round((y0+y1)/2)


def labels(rows, text, *, y0=0, y1=HEIGHT):
    return [r for r in rows if r['text'] == text and y0 <= centre(r)[1] < y1]


def one(rows, text, **limits):
    found = labels(rows,text,**limits)
    if len(found) != 1:
        raise ValueError(f'expected one visible {text!r} label')
    return found[0]


def slot_card(rows, slot):
    """Return the numbered card only when label, action and geometry agree."""
    found = labels(rows,f'{validate_slot(slot):02d}',y0=164,y1=730)
    if len(found) != 1:
        return None
    x0,y0,_,y1 = bounds(found[0])
    left = x0-6
    # The selected banner sits at the far right. Never equip a clipped card.
    if left < -8 or left+224 > WIDTH-2:
        return None
    # The visible card is 224 points wide. Require a distinct action on its
    # bottom edge or its green selected header, never the EDIT button.
    selected = [r for r in labels(rows,'SELECTED') if left+115 < centre(r)[0] < left+224
                and abs(centre(r)[1]-y0) < 24]
    buttons = [r for r in labels(rows,'SELECT') if left+70 < centre(r)[0] < left+155
               and 360 < centre(r)[1]-y1 < 410 and centre(r)[1] < 795]
    if len(selected)==1 and not buttons:
        return dict(selected=True, point=None)
    if len(buttons)==1 and not selected:
        return dict(selected=False, point=centre(buttons[0]))
    return None


def park_button(rows, park):
    # Park card title begins near the left edge; its play control is at the
    # bottom right. Exclude historic-event tiles and clipped controls.
    found = [r for r in labels(rows, park, y0=190,y1=795) if bounds(r)[0] < 42]
    if len(found)!=1:
        return None
    y = centre(found[0])[1]+115
    return (357,y) if 250 < y < 755 else None


class Selector:
    def __init__(self, phone, profile, out, guard, *, session=None, request=http, ocr=None):
        self.phone, self.request, self.guard = phone, request, guard
        self.path = Path(profile).resolve()
        self.profile = read_profile(self.path)
        self.ocr = Path(ocr or self.profile['ocr_binary']).resolve()
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.counter = 0
        self.guard()
        self.session = wda_session_id(phone, request, session)
        self.base = phone + '/session/' + self.session
        rect = self.request(self.base + '/window/rect', timeout=5)['value']
        if (rect['width'], rect['height']) != (WIDTH, HEIGHT):
            raise ValueError('selector requires verified XR portrait viewport')

    def check_idle(self):
        self.guard()
        if self.request(self.phone+'/wda/locked', timeout=3)['value']:
            raise RuntimeError('XR2 is locked')
        if self.request(self.phone+'/wda/video', timeout=3)['value'] is not None:
            raise RuntimeError('recorder is active')
        if self.request(self.phone+'/wda/activeAppInfo', timeout=3)['value']['bundleId'] != GAME:
            raise RuntimeError('True Skate lost foreground')

    def shot(self, label):
        self.check_idle()
        self.counter += 1
        path = self.out / f'{self.counter:05d}-{label}.png'
        path.write_bytes(base64.b64decode(self.request(self.phone+'/screenshot', timeout=6)['value'], validate=True))
        return path

    def screen(self, label, *, fast=False):
        path = self.shot(label)
        rows = self.read_text(path, fast=fast)
        return path, rows

    def read_text(self, path, *, fast=False):
        command = [str(self.ocr), str(path)] + (['--fast'] if fast else [])
        rows = json.loads(subprocess.check_output(command,timeout=20))
        return rows

    def wait(self, predicate, label, timeout=12):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            path, rows = self.screen(label)
            if (value := predicate(rows)) is not None:
                return path, value
            time.sleep(.25)
        raise RuntimeError(f'could not verify {label}')

    def tap(self, point):
        self.check_idle()
        x,y=point
        self.request(self.base+'/wda/tap',dict(x=x,y=y),timeout=8)
        time.sleep(.35)

    def drag(self, a, b, duration=.45):
        self.check_idle()
        self.request(self.base+'/wda/dragfromtoforduration',dict(fromX=a[0],fromY=a[1],toX=b[0],toY=b[1],duration=duration),timeout=8)
        time.sleep(.55)

    def open_menu(self, kind):
        # Open only from an identified gameplay screen; bottom tab is checked.
        path, rows = self.screen('game-before-menu',fast=True)
        selector_gameplay(path, rows, self.path.parent/self.profile['nav_reference'])
        label = 'ME' if kind=='skateboard' else 'SKATEPARKS'
        self.tap((41,849) if kind=='skateboard' else (124,849))
        reference = 'me_reference' if kind=='skateboard' else 'play_reference'
        for _ in range(6):
            path=self.shot('menu-header')
            if self.patch_match(path,reference,(10,86,220,125)):
                return
            time.sleep(.4)
        raise RuntimeError(f'could not verify {label} menu header')

    def patch_match(self, path, reference_key, rect):
        a,b=(cv2.resize(cv2.imread(str(p),cv2.IMREAD_GRAYSCALE),(WIDTH,HEIGHT))
             for p in (path,self.path.parent/(self.profile.get(reference_key) or self.profile['filter_refs'][reference_key])))
        x0,y0,x1,y1=rect
        return cv2.matchTemplate(a[y0:y1,x0:x1],b[y0:y1,x0:x1],cv2.TM_CCOEFF_NORMED)[0,0]>.87

    def board_scroll_home(self, perturb):
        # First expose the Customize row vertically. Drive to the top then
        # use the same upward drag demonstrated on XR2.
        for _ in range(4):
            path=self.shot('me-vertical')
            if self.patch_match(path,'me_reference',(55,224,240,265)):
                break
            self.drag((205,260),(205,620))
        else:
            raise RuntimeError('ME page did not reach vertical home')
        self.drag((205,600),(205,210),.5)
        path=self.shot('customize')
        frame=cv2.resize(cv2.imread(str(path),cv2.IMREAD_GRAYSCALE),(WIDTH,HEIGHT))
        known=cv2.resize(cv2.imread(str(self.path.parent/self.profile['customize_reference']),cv2.IMREAD_GRAYSCALE),(WIDTH,HEIGHT))
        template=known[197:233,60:190]
        _,score,_,(_,dy)=cv2.minMaxLoc(cv2.matchTemplate(frame[135:350,50:205],template,cv2.TM_CCOEFF_NORMED))
        if score<.86:
            raise RuntimeError('Customize row could not be identified')
        y=135+dy+18+160
        if not 350<=y<=600:
            raise RuntimeError('Customize carousel is not fully exposed')
        if perturb == 1:
            self.drag((360,y),(60,y))
        elif perturb == 2:
            self.drag((60,y),(365,y))
            self.drag((60,y),(365,y))
        for _ in range(12):
            self.drag((60,y),(365,y))
            _,rows=self.screen('board-home')
            zero=labels(rows,'00',y0=160,y1=500)
            if len(zero)==1 and bounds(zero[0])[0] < 14:
                # Verify the leftmost label again once scrolling settles.
                _,rows=self.screen('board-home-confirm')
                zero=labels(rows,'00',y0=160,y1=500)
                if len(zero)==1 and bounds(zero[0])[0] < 14:
                    return y
        raise RuntimeError('numbered carousel failed to home to slot 00')

    def find_card(self, slot, y):
        for _ in range(18):
            path,rows=self.screen('board-target')
            card=slot_card(rows,slot)
            if card is not None:
                return path,card
            # Use a larger fixed drag only when the target remains more than
            # one card beyond every visible slot. Close in with short steps.
            visible = [int(r['text']) for r in rows if r['text'] in {f'{n:02d}' for n in ALL_SLOTS}
                       and 160 <= centre(r)[1] <= 500]
            if visible and slot > max(visible)+1:
                self.drag((360,y),(60,y),.55)
            else:
                self.drag((300,y),(180,y),.55)
        raise RuntimeError(f'skateboard {slot:02d} action could not be verified')

    def evidence(self, path):
        return dict(path=str(Path(path).relative_to(self.out.parent)),
                    sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())

    def board(self, slot, perturb, *, equip=True):
        self.open_menu('skateboard')
        y=self.board_scroll_home(perturb)
        path, card=self.find_card(slot,y)
        if not card['selected']:
            if not equip:
                raise RuntimeError('expected skateboard is not selected')
            self.tap(card['point'])
            path,_=self.wait(lambda r: True if (c:=slot_card(r,slot)) and c['selected'] else None,'board-selected')
        self.tap((26,40))
        game=self.wait_game()
        return dict(kind='skateboard',target=slot,selected=self.evidence(path),gameplay=self.evidence(game))

    def park_home(self, perturb):
        self.open_menu('park')
        self.tap((52,154))
        filter_rect=(266,94,400,121)
        for _ in range(4):
            path=self.shot('park-filter')
            if self.patch_match(path,'play_reference',filter_rect):
                break
            if not any(self.patch_match(path,key,filter_rect) for key in self.profile.get('filter_refs', {})):
                raise RuntimeError('unrecognized skatepark filter')
            self.tap((334,105))
        else:
            raise RuntimeError('could not restore SHOW: ALL')
        if not self.patch_match(path,'play_reference',(0,132,103,175)):
            raise RuntimeError('All park tab not selected')
        if perturb==1:
            self.drag((205,730),(205,350))
        elif perturb==2:
            self.drag((205,220),(205,760),.35)
            self.drag((205,220),(205,760),.35)
        for _ in range(24):
            self.drag((205,220),(205,760),.35)
            path=self.shot('park-home')
            if self.patch_match(path,'play_reference',(18,332,190,365)):
                if self.patch_match(self.shot('park-home-confirm'),'play_reference',(18,332,190,365)):
                    return
        raise RuntimeError('installed park list did not reach its measured first card')

    def find_park_card(self, name, *, current=False):
        for _ in range(36):
            path=self.shot('park-current' if current else 'park-target')
            if name in self.profile.get('park_cards', {}):
                point=self.park_title_point(path,name)
            else:
                rows=self.read_text(path,fast=True)
                point=park_button(self.read_text(path),name) if any(name.lower() in r['text'].lower() for r in rows) else None
            if point is not None:
                if current and self.current_location(path,point):
                    return path,None
                if not current and (play:=self.red_play(path,point)) is not None:
                    return path,play
            self.drag((205,715),(205,420),.55)
        raise RuntimeError(f'park card could not be verified: {name}')

    def park(self, name, perturb):
        self.park_home(perturb)
        path,point=self.find_park_card(name)
        self.tap(point)
        game=self.verify_park(name)
        return dict(kind='park',target=name,selected=self.evidence(path),gameplay=game)

    def current_location(self, path, point):
        frame,known=(cv2.resize(cv2.imread(str(p),cv2.IMREAD_GRAYSCALE),(WIDTH,HEIGHT))
                     for p in (path,self.path.parent/self.profile['current_location_reference']))
        template=known[545:568,19:125]
        y=point[1]
        search=frame[max(180,y-110):y-52,10:150]
        if search.shape[0]<template.shape[0]:
            return False
        return cv2.minMaxLoc(cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED))[1]>.85

    def verify_park(self, name):
        game=self.wait_game()
        try:
            park_scenery(game,self.path.parent/self.profile['parks'][name])
            return self.evidence(game)|dict(verification='scenery')
        except ValueError:
            # The game's explicit Current Location indicator resolves genuine
            # camera movement without accepting a different park on pixels alone.
            self.park_home(0)
            location,_=self.find_park_card(name,current=True)
            self.tap((26,40))
            return self.evidence(self.wait_game())|dict(verification='current location',location=self.evidence(location))

    def park_title_point(self, path, name):
        card=self.profile['park_cards'][name]
        a,b=(cv2.resize(cv2.imread(str(p),cv2.IMREAD_GRAYSCALE),(WIDTH,HEIGHT))
             for p in (path,self.path.parent/card['image']))
        x0,y0,x1,y1=card['rect']
        template=b[y0:y1,x0:x1]
        top,bottom,left,right=190,795,max(0,x0-4),min(WIDTH,x1+4)
        scores=cv2.matchTemplate(a[top:bottom,left:right],template,cv2.TM_CCOEFF_NORMED)
        _,score,_,(_,dy)=cv2.minMaxLoc(scores)
        if score<.88:
            return None
        y=top+dy+(y1-y0)//2+115
        return (357,y) if 250<y<755 else None

    def red_play(self, path, point):
        frame=cv2.resize(cv2.imread(str(path)),(WIDTH,HEIGHT))
        known=cv2.resize(cv2.imread(str(self.path.parent/self.profile['play_reference'])),(WIDTH,HEIGHT))
        # The independently observed GB card contains a red PLAY triangle at
        # (357,635), unlike locked cards and the restore-purchases control.
        template=known[622:647,345:370]
        x,y=point
        top=max(200,y-35); bottom=min(760,y+30)
        search=frame[top:bottom,335:380]
        if search.shape[0]<template.shape[0]:
            return None
        _,score,_,(dx,dy)=cv2.minMaxLoc(cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED))
        if score<.78:
            return None
        return (335+dx+12, top+dy+12)

    def wait_game(self, park=None):
        deadline=time.monotonic()+25
        last_error='no gameplay image'
        while time.monotonic()<deadline:
            image,rows=self.screen('loaded-game',fast=True)
            try:
                selector_gameplay(image,rows,self.path.parent/self.profile['nav_reference'])
                if park:
                    park_scenery(image,self.path.parent/self.profile['parks'][park])
            except ValueError as exc:
                last_error=str(exc)
                time.sleep(.5)
                continue
            return image
        raise RuntimeError('selected gameplay scene did not verify: '+last_error)

    def select(self, kind, item, *, perturb=0):
        if kind=='skateboard':
            return self.board(validate_slot(item),perturb)
        if kind=='park' and item in PARKS:
            return self.park(item,perturb)
        raise ValueError('unsupported selector target')

    def verify_game(self, kind, target):
        if kind=='skateboard':
            return self.board(validate_slot(target),0,equip=False)['gameplay']
        return self.verify_park(target)


def qualify(selector, report_path, *, parks=PARKS, max_cases=None, deadline=None):
    identity=profile_digest(selector.path)
    report = json.loads(report_path.read_text()) if report_path.exists() else dict(profile_sha256=identity,transitions=[],integration=[])
    if report['profile_sha256']!=identity or any(not row['passed'] for row in report['transitions']+report['integration']):
        raise ValueError('qualification changed or failed; start a new run')
    save(report_path,report)
    complete={tuple(row['case']) for row in report['transitions']}
    completed_this_session=0
    previous_kind=None
    previous_destination=None
    for case in matrix(parks):
        if case in complete:
            continue
        if (max_cases is not None and completed_this_session>=max_cases
                or deadline is not None and time.monotonic()>=deadline):
            return report
        kind,source,target,repeat=case
        other,fixed=('park',PARKS[1]) if kind=='skateboard' else ('skateboard',0)
        if kind!=previous_kind:
            try:
                selector.verify_game(other,fixed)
            except (ValueError,RuntimeError):
                selector.select(other,fixed)
            previous_kind=kind
            previous_destination=None
        if previous_destination is None or previous_destination['target']!=source:
            previous_destination=selector.select(kind,source)
        start=time.monotonic()
        row=dict(case=list(case),passed=False)
        try:
            if previous_destination['target'] != source:
                raise RuntimeError('transition source differs from verified previous destination')
            row['source']=previous_destination
            row['destination']=selector.select(kind,target,perturb=repeat)
            previous_destination=row['destination']
            row['retained']=selector.verify_game(other,fixed)
            row['passed']=True
        except Exception as exc:
            row['error']=str(exc)
            raise
        finally:
            row['seconds']=time.monotonic()-start
            report['transitions'].append(row)
            save(report_path,report)
        completed_this_session+=1
    for order,park,board in INTEGRATION_CASES:
        if park not in parks or any(tuple(r['order'])==order and r['park']==park and r['skateboard']==board for r in report['integration']):
            continue
        if (max_cases is not None and completed_this_session>=max_cases
                or deadline is not None and time.monotonic()>=deadline):
            return report
        row=dict(order=order,park=park,skateboard=board,passed=False)
        try:
            desired=dict(park=park,skateboard=board)
            row['steps']=[selector.select(kind,desired[kind]) for kind in order]
            row['retained']=[selector.verify_game(kind,desired[kind]) for kind in order]
            row['passed']=True
        except Exception as exc:
            row['error']=str(exc)
            raise
        finally:
            report['integration'].append(row)
            save(report_path,report)
        completed_this_session+=1
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phone',required=True)
    p.add_argument('--profile',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--owner',required=True)
    p.add_argument('--port',required=True)
    p.add_argument('--report',type=Path,help='resume verified cases in a report beside the new screenshot folder')
    p.add_argument('--parks',nargs='+',choices=PARKS,default=PARKS)
    p.add_argument('--max-cases',type=int,default=5)
    args=p.parse_args()
    if not 1<=args.max_cases<=6:
        p.error('each developer connection may test at most six cases')
    def guard():
        if LEASE.read_text().strip()!=args.owner:
            raise RuntimeError('selector rig reservation lost')
    guard()
    selector=Selector(args.phone,args.profile,args.out,guard)
    with board_port(args) as port:
        proof=check_board(port,mode='paced',count=8,output=args.out/'disarmed.json')
    if proof['status']!='passed':
        raise RuntimeError('Pico is not confirmed disarmed')
    qualify(selector,args.report or args.out/'qualification.json',parks=tuple(args.parks),
            max_cases=args.max_cases,deadline=time.monotonic()+600)


if __name__=='__main__':
    main()
