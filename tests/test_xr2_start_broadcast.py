import base64
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from xr2_timed_paths.replaykit import start_broadcast as picker


@pytest.fixture
def sheet(tmp_path,monkeypatch):
    # Synthetic high-contrast glyphs in each measured region. No private screenshots in Git.
    page=np.full((1792,828),100,np.uint8)
    for i,box in enumerate(picker.REGIONS.values()):
        x,y,x1,y1=(round(v*n) for v,n in zip(box,(828,1792,828,1792)))
        cv2.putText(page,str(i+1),(x+5,y1-7),cv2.FONT_HERSHEY_SIMPLEX,1.1,250,3)
    raw=cv2.imencode('.png',page)[1].tobytes()
    reference=tmp_path/'verified.png'
    reference.write_bytes(raw)
    monkeypatch.setattr(picker,'REFERENCE_SHA256',hashlib.sha256(raw).hexdigest())
    uid='owned-wda-session'
    helper='com.trueskate.research.touchtimeline'
    args=SimpleNamespace(out=tmp_path,phone_ip='fixture',marker_helper=helper,
                         start_broadcast=reference,pause_file=tmp_path/'PAUSE')
    (tmp_path/'picker-session.json').write_text(json.dumps(dict(schema='xr2-broadcast-picker-session-v1',
        session_id=uid,helper=helper)))
    (tmp_path/'broadcast').mkdir()
    rig=SimpleNamespace(now=100.,tap=[],events=[],xml='<App><Button label="ModuleIcon"/></App>',
        viewport=dict(x=0,y=0,width=414,height=896),screen=page,foreground=helper,fail=False,confirm=True)
    def sleep(t): rig.now+=t
    monkeypatch.setattr(picker,'time',SimpleNamespace(monotonic=lambda:rig.now,sleep=sleep))
    def start():
        (tmp_path/'broadcast/samples.jsonl').write_text(json.dumps(dict(kind='start',sequence=0,
            schema='xr2-replaykit-pts-v1',stream='test-authenticated-receiver'))+'\n')
    def request(url,body=None,timeout=0):
        assert timeout>0
        if url.endswith('/wda/locked'): return dict(value=False)
        if url.endswith('/wda/activeAppInfo'): return dict(value=dict(bundleId=rig.foreground))
        if url.endswith('/screenshot'):
            return dict(value=base64.b64encode(cv2.imencode('.png',rig.screen)[1]).decode())
        assert '/session/'+uid+'/' in url
        if url.endswith('/window/rect'): return dict(value=rig.viewport)
        if url.endswith('/source'): return dict(value=rig.xml)
        if url.endswith('/elements'):
            assert body['using']=='predicate string' and 'Start Broadcast' in body['value']
            return dict(value=[{picker.ELEMENT:'start-id'}])
        assert url.endswith(('/wda/tap','/element/start-id/click'))
        assert (tmp_path/'broadcast-start-intent.json').is_file()
        rig.tap.append((url.split('/session/'+uid)[1],body))
        if rig.fail: raise TimeoutError('tap response lost')
        if rig.confirm: start()
        return dict(value=None)
    def run():
        picker.start_on_verified_sheet(args,uid,request,lambda name,**data:rig.events.append((name,data)),rig.now+1)
    return args,rig,start,run


def test_secure_sheet_point_authenticates_one_start_on_existing_session(sheet):
    args,rig,start,run=sheet
    run();run()
    assert rig.tap==[('/wda/tap',dict(x=208,y=532))]
    assert [name for name,_ in rig.events]==['broadcast-start-tap-submitted','broadcast-start-tap-authenticated']


def test_accessible_start_uses_unique_element(sheet):
    args,rig,start,run=sheet
    rig.xml='<App><XCUIElementTypeButton label="Start Broadcast" visible="true" enabled="true"/></App>'
    run()
    assert rig.tap==[('/element/start-id/click',{})]


@pytest.mark.parametrize('changed',['provider','checkmark','start_button','unknown-reference','foreign-foreground',
                                    'foreign-owner','viewport','stop','disabled'])
def test_unverified_selection_leaves_manual_start_available(sheet,changed):
    args,rig,start,run=sheet
    if changed in picker.REGIONS:
        x,y,x1,y1=(round(v*n) for v,n in zip(picker.REGIONS[changed],(828,1792,828,1792)))
        rig.screen[y:y1,x:x1]=100
    elif changed=='unknown-reference': args.start_broadcast.write_bytes(b'other picture')
    elif changed=='foreign-foreground': rig.foreground='unrelated-game'
    elif changed=='foreign-owner': (args.out/'picker-session.json').write_text('{}')
    elif changed=='viewport': rig.viewport.update(width=375)
    elif changed=='stop': rig.xml='<App><XCUIElementTypeButton label="Stop Broadcast"/></App>'
    elif changed=='disabled': rig.xml='<App><XCUIElementTypeButton label="Start Broadcast" visible="true" enabled="false"/></App>'
    run()
    assert not rig.tap and not (args.out/'broadcast-start-intent.json').exists()
    assert rig.events[-1][0]=='broadcast-start-manual-fallback'


@pytest.mark.parametrize('ambiguous',[False,True])
def test_no_second_tap_after_missing_ack_or_stream(sheet,ambiguous):
    args,rig,start,run=sheet
    rig.fail=ambiguous
    rig.confirm=False
    run();run()
    assert len(rig.tap)==1 and (args.out/'broadcast-start-intent.json').exists()
    assert rig.events[-1][0]=='broadcast-start-manual-fallback'
    assert all(name!='broadcast-start-tap-authenticated' for name,_ in rig.events)


def test_manual_mode_and_already_authenticated_source_skip_automation(sheet):
    args,rig,start,run=sheet
    start();run()
    args.start_broadcast=None
    (args.out/'broadcast/samples.jsonl').unlink()
    run()
    assert not rig.tap and not rig.events
