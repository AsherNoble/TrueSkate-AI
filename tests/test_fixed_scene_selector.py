import base64
import json

import pytest

from scripts.ops import fixed_scene_selector as fixed
from trueskate_ai.collection.skateboards import SLOTS, PARKS


@pytest.fixture
def profile(tmp_path):
    p = tmp_path/'profile.json'
    p.write_text(json.dumps(dict(schema='xr2-fixed-selector-v1', viewport=[414,896], park_filter='All',
        board_open=[['tap',41,849]], board_home=[['drag',60,435,365,435,.35]]*6,
        board_close=[['tap',26,40]], park_open=[['tap',124,849]], park_home=[['drag',205,220,205,760,.35]]*5,
        skateboards=[dict(skateboard=s,moves=[['drag',350,435,120,435,.8]]*max(0,s-1),select=[112 if s==0 else 345,665]) for s in SLOTS],
        parks={park:dict(moves=[],select=[357,636]) for park in PARKS},
        tap_wait=.35,drag_wait=.55,board_settle=.7,park_settle=5)))
    return p


def test_fixed_actions_do_not_depend_on_pixels(profile,tmp_path):
    state=tmp_path/'state.json'
    fixed.seed_state(profile,state,PARKS[1],0)
    calls=[]
    def req(url,payload=None,timeout=None):
        calls.append((url,payload))
        if url.endswith('/window/rect'):return {'value':{'width':414,'height':896}}
        if url.endswith('/wda/locked'):return {'value':False}
        if url.endswith('/wda/activeAppInfo'):return {'value':{'bundleId':fixed.GAME}}
        if url.endswith('/screenshot'):return {'value':base64.b64encode(b'not an image').decode()}
        return {'value':None}
    sel=fixed.Selector('http://example.test',profile,tmp_path/'shots',lambda:None,
                       state=state,session='mock',request=req,sleep=lambda _:None)
    sel.select_skateboard(3)
    actions=[p for _,p in calls if p is not None]
    assert actions[0]=={'x':41,'y':849}
    assert actions[-2:]==[{'x':345,'y':665},{'x':26,'y':40}]
    assert sum('fromX' in a for a in actions)==8
    assert sel.current()['skateboard']==3
    calls.clear()
    sel.select_skateboard(3)
    assert {'x':345,'y':665} not in [p for _,p in calls]
    assert sel.current()['skateboard']==3
    calls.clear()
    sel.select_park(PARKS[2])
    assert sel.current()['park']==PARKS[2]
    assert sel.current()['skateboard']==3


def test_state_fails_closed_on_input_interruption(profile,tmp_path):
    state=tmp_path/'state.json'
    fixed.seed_state(profile,state,PARKS[1],0)
    def req(url,payload=None,timeout=None):
        if url.endswith('/window/rect'):return {'value':{'width':414,'height':896}}
        if url.endswith('/wda/activeAppInfo'):return {'value':{'bundleId':fixed.GAME}}
        if payload is not None:raise OSError('input interrupted')
        return {'value':None}
    sel=fixed.Selector('http://example.test',profile,tmp_path/'shots',lambda:None,
                       state=state,session='mock',request=req,sleep=lambda _:None)
    with pytest.raises(OSError):sel.select_skateboard(1)
    with pytest.raises(ValueError,match='state unknown'):sel.current()
    with pytest.raises(ValueError):sel.select_skateboard(5)


def test_reduced_matrix_and_strict_new_qualification(profile,tmp_path):
    cases=fixed.required_cases()
    assert len(cases)==91
    assert len({c[:3] for c in cases})==61
    report=tmp_path/'report.json'
    report.write_text(json.dumps(dict(profile_sha256=fixed.profile_digest(profile),
        transitions=[dict(case=c,passed=True) for c in cases],
        integration=[dict(order=o,park=p,skateboard=s,passed=True) for o,p,s in fixed.INTEGRATION_CASES])))
    fixed.qualified_profile(profile,report)
    data=json.loads(report.read_text());data['transitions'][0]['passed']=None
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError):fixed.qualified_profile(profile,report)


def test_inbound_replaces_workshop_in_collection_lineup():
    from trueskate_ai.collection.skateboards import pilot_quotas
    assert PARKS == ('Skatepark: Inbound', 'Skateboard GB 2024', 'SLS 2016 Super Crown',
                     'SLS 2016 Newark', 'SLS 2013: Super Crown')
    assert {row['park'] for row in pilot_quotas()} == {'Skatepark: Inbound'}
    assert sum(row['clips'] for row in pilot_quotas()) == 50


def test_explicit_short_reset_uses_owned_selector_idle_guard():
    from types import SimpleNamespace
    from fixed_scene_selector import Selector
    actions=[]
    subject=SimpleNamespace(base='phone/session/owned',profile={'tap_wait':.5},
        check_idle=lambda:actions.append('idle'),
        request=lambda url,payload,timeout:actions.append((url,payload,timeout)),
        sleep=lambda duration:actions.append(duration))
    Selector.execute(subject,[['press',207,50,.05]])
    assert actions==['idle',('phone/session/owned/wda/touchAndHold',{'x':207,'y':50,'duration':.05},8),.5]
