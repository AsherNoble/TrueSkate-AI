"""Offline source-grid and qualification-boundary tests (no physical receiver)."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))

from trueskate_ai.control import pico_timed_path as timed
from xr2_timed_paths import receiver_speed_tiers as speed
from xr2_timed_paths.analyze import expected
from xr2_timed_paths.export_game_labels import connected,path_speed


def fixture(tier):
    plan=speed.physical_plan(speed.phase_for(tier))
    actual=expected(plan,dict(plan,path_mode='timed',gesture_origin_board_us=100942))
    for a,g in zip(actual,sorted(plan['gestures'],key=lambda g:(g['onset_ms'],g['finger'])),strict=True):
        assert a['finger']==g['finger']
        a['gesture']=g
    checked=dict.fromkeys(('usb_matches_schedule','raw_lifts_match','phone_matched_all_edges',
                           'phone_endpoints_within_tolerance','all_usb_positions_resolved'),True)
    clock=dict(worst_absolute_ms=.2,worst_edge_ms=.15,anchor_residuals_ms=[.1,-.1,.1,-.1],
               anchors=[1,len(actual)],gestures=[dict(gesture=a['gesture']['gesture_id'],samples=len(a['path'])+1,
                                  worst_absolute_ms=.2) for a in actual[1:-1]])
    profiles={}
    for group in connected([(a['finger'],a['path'][0][1],a['lift'][1]) for a in actual]):
        layout=tuple(sorted({actual[i]['finger'] for i in group}))
        row=profiles.setdefault(layout,dict(ok=True,position_error=.00055,direct_motion={},max_speed={}))
        for i in group:
            a=actual[i];f=str(a['finger']);v=path_speed(a['path'])
            row['max_speed'][f]=max(v,row['max_speed'].get(f,0))
            row['direct_motion'][f]=dict(max_speed=row['max_speed'][f],worst_residual_us=200)
    return plan,checked,actual,clock,profiles


@pytest.mark.parametrize('tier,nominal_step',[(3.5,.018),(4,.0215),(6,.0315),(8,.042)])
def test_exact_5ms_tiers_cover_all_layouts_with_separate_moving_steps(tier,nominal_step):
    plan,checked,actual,clock,profiles=fixture(tier)
    assert timed.physical_step(plan,require_version=True)==5000
    timed.verify_retimed_source(plan)
    assert plan['seconds']<30
    result=speed.check_metrics(plan,checked,actual,clock,profiles)
    assert len(result['contacts'])==15
    assert result['tier']==tier and len(result['layouts'])==6
    moving=[r for r in result['contacts'] if r['track']<2]
    assert len(moving)==10
    assert all(r['speed']>=tier and r['max_changed_step']==pytest.approx(nominal_step) for r in moving)
    assert {tuple(r['layout']) for r in result['contacts']}==speed.LAYOUTS
    assert all(r['speed']==0 for r in result['contacts'] if r['track']==2)


@pytest.mark.parametrize('failure',('edges','path','clock','position','layout','holdout','samples','speed','anchors'))
def test_does_not_qualify_incomplete_or_insufficient_measurement(failure):
    plan,checked,actual,clock,profiles=fixture(3.5)
    if failure=='edges':checked['phone_matched_all_edges']=False
    if failure=='path':checked['all_usb_positions_resolved']=False
    if failure=='clock':clock['worst_absolute_ms']=5.001
    if failure=='position':profiles[(0,)]['position_error']=.02001
    if failure=='layout':del profiles[(0,2)]
    if failure=='holdout':clock['gestures'].pop()
    if failure=='samples':clock['gestures'][0]['samples']-=1
    if failure=='speed':profiles[(0,)]['direct_motion']['0']['max_speed']=3.49
    if failure=='anchors':clock['anchors'][0]=2
    with pytest.raises(ValueError):
        speed.check_metrics(plan,checked,actual,clock,profiles)


def test_raw_qualification_rejects_changed_plan_before_scoring(tmp_path):
    import json
    plan=deepcopy(speed.physical_plan(speed.phase_for(3.5)))
    plan['gestures'][0]['onset_ms']+=1
    (tmp_path/'plan.json').write_text(json.dumps(plan))
    with pytest.raises(ValueError,match='exact reconstructed'):
        speed.check(tmp_path)
