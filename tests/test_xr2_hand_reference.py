from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from xr2_timed_paths.hand_reference import compare, phone_traces, samples


def rows(contact,start,x):
    result=[]
    for n,phase in enumerate(('began','moved','ended')):
        at=start+.01*n
        result.append(dict(kind='touch',run='fixture',contact_id=contact,phase=phase,
            touch_type=0,sample_uptime_s=at,callback_uptime_s=at+.016,callback_id=n,
            x=x+n*.02,y=.5,point_role='main'))
    return result


def test_relative_comparison_preserves_delay_tracks_and_position():
    geometry=dict(kind='geometry',width=414,height=896)
    source=[geometry,*rows(1,5,.3),*rows(2,5.2,.7)]
    actual=[geometry,*rows(23,99,.3),*rows(12,99.215,.71)]
    ids=dict(index=23,middle=12)
    reference=dict(schema='xr2-hand-touch-reference-v1',contacts=[])
    for role,contact in zip(ids,phone_traces(source).values()):
        reference['contacts'].append(dict(role=role,measured=dict(samples=samples(contact),
            press_from_first_us=(contact[0]['sample_uptime_s']-5)*1e6,
            lift_from_first_us=(contact[-1]['sample_uptime_s']-5)*1e6)))
    index,middle=compare(reference,actual,ids)['contacts']
    assert index['duration_error_us']==pytest.approx(0,abs=1e-6)
    assert index['max_press_aligned_interpolated_error_xy']==pytest.approx(0,abs=1e-10)
    assert middle['registered_down_error_us']==pytest.approx(15000)
    assert middle['registered_lift_error_us']==pytest.approx(15000)
    assert middle['max_press_aligned_interpolated_error_xy']==pytest.approx(.01)
    assert middle['observed_samples']==3 and middle['hand_max_gap_us']==pytest.approx(10000)
    with pytest.raises(ValueError,match='no extras'):
        compare(reference,[*actual,*rows(99,99.5,.5)],ids)
    with pytest.raises(ValueError,match='cancelled'):
        compare(reference,[*actual[:-1],dict(actual[-1],phase='cancelled')],ids)


def test_clock_alignment_does_not_stretch_a_shortened_motion():
    geom=dict(kind='geometry',width=414,height=896)
    source=rows(1,5,.3)
    ref=dict(schema='xr2-hand-touch-reference-v1',contacts=[
        dict(role='index',measured=dict(samples=samples(source),press_from_first_us=0,lift_from_first_us=20000)),
        dict(role='middle',measured=dict(samples=samples(rows(2,5.2,.7)),press_from_first_us=200000,lift_from_first_us=220000))])
    fast=[dict(r,sample_uptime_s=5+.5*(r['sample_uptime_s']-5)) for r in source]
    result=compare(ref,[geom,*fast,*rows(2,5.2,.7)],dict(index=1,middle=2))['contacts'][0]
    assert result['duration_error_us']==pytest.approx(-10000)
    assert result['common_duration_us']==pytest.approx(10000)
    assert result['max_press_aligned_interpolated_error_xy']==pytest.approx(.02)
