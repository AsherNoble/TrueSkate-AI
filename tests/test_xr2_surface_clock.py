from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from xr2_timed_paths.replaykit.surface_clock import calibrate, deduplicate


@pytest.mark.parametrize('closing_shift', [0., 1/60])
def test_surface_state_recovers_stale_frame_and_exposes_a_shared_phase_change(closing_shift):
    # The timestamp advances uniformly while the producer can serve a generation two ticks old.
    sample, present = [], {}
    periods = [(100.,101.1),(120.,121.1)]
    for phase,(start,end) in enumerate(periods):
        for k in range(65):
            present[phase*100+k] = start+k/60
        for k in range(2,63):
            t=present[phase*100+k]
            old=k%4<2
            delta=(2/60 if old else 0)+phase*closing_shift
            sample.append(dict(code=phase*100+k,state=(1 if k%2 else 2, int(old)),
                               pts_s=t+delta,callback=t+.01))
    model, report=calibrate(sample,present,periods)
    assert len(report)==4
    assert all(v['spans_both_bookends'] for v in report.values())
    assert all(len(v['phase_offset_ms'])==2 for v in report.values())
    errors=[v['max_heldout_ms'] for v in report.values()]
    if closing_shift:
        assert min(errors)>5
    else:
        assert max(errors)<1e-8
        assert max(abs(s['pts_s']+model[s['state']][0]-present[s['code']]) for s in sample)<1e-8


def test_repeated_observation_is_one_generation_and_envelope_keeps_uncertainty():
    model={(7,1):(0.,.001),(7,-1):(-2/60,.002)}
    original=dict(key=(7,123),seq=9,state=(7,1),pts_s=10.,grid=[40])
    echo=dict(original,seq=11,state=(7,-1),pts_s=10.+2/60)
    assert len(result:=deduplicate([original,echo],model))==1
    assert result[0]['time']==pytest.approx(10.)
    assert result[0]['bound']==pytest.approx(.002)
