"""Offline preparation only: no phone, serial or cloud connection."""
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/ops'))
from prepare_pico_5ms_qualification import prepare,check_receiver
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control import pico_timed_path as timed
from xr2_timed_paths import overlap_motion,touch_anchors
from test_pico_training_schedule import parents
from compact_timed_pico_plan import compact_plan


def test_5ms_preparation_preserves_source_and_rejects_uncompacted(tmp_path):
    rows=parents()
    for row in rows:
        row['roles']=['index','middle']
        row['role_details']=[dict(role_source='manual',geometry_status='as_proposed') for _ in range(2)]
    original=sched.make_schedule(7,'train',rows,human_percent=50,reviewed_only=True,contact_profile='solo-board')
    source=tmp_path/'recursive-0001.json'; long=tmp_path/'recursive-0002.json'
    plan=compact_plan(original)
    source.write_text(json.dumps(plan));long.write_text(json.dumps(original))
    before=source.read_bytes()
    result=prepare([source,long],tmp_path/'ready')
    assert source.read_bytes()==before
    assert result['status']=='offline-ready-not-qualified' and result['model_query_step_us']==2000
    assert len(result['stock'])==1 and len(result['rejected'])==1
    assert 'compact' in result['rejected'][0]['reason']
    retimed=json.loads((tmp_path/'ready/stock'/source.name).read_text())
    assert retimed==timed.retime_plan(json.loads(before),5000)
    assert json.loads((tmp_path/'ready/receiver-moving-pairs-5ms.json').read_text())==timed.retime_plan(overlap_motion.build(overlap_motion.PAIRS),5000)
    assert json.loads((tmp_path/'ready/touch-anchors-5ms.json').read_text())==touch_anchors.build(report_step_us=5000)
    with pytest.raises(FileExistsError):
        prepare([source],tmp_path/'ready')


def test_receiver_checks_fresh_5ms_profile_and_all_layouts(tmp_path,monkeypatch):
    import xr2_timed_paths.analyze as analyze
    import xr2_timed_paths.export_game_labels as export
    p=tmp_path/'plan.json'
    p.write_text(json.dumps(overlap_motion.build(overlap_motion.PAIRS)))
    with pytest.raises(ValueError,match='5 ms'):
        check_receiver(tmp_path)
    p.write_text(json.dumps(timed.retime_plan(overlap_motion.build(overlap_motion.PAIRS),5000)))
    monkeypatch.setattr(analyze,'analyze_trace',lambda _:dict.fromkeys(('usb_matches_schedule','raw_lifts_match',
        'phone_matched_all_edges','phone_endpoints_within_tolerance','all_usb_positions_resolved'),True))
    layouts={(0,),(1,),(2,),(0,1),(0,2),(1,2)}
    def profiles(folder,*,direct,expected_report_step_us):
        assert direct and expected_report_step_us==5000
        return {layout:dict(ok=True,direct_motion={str(f):dict(max_speed=20 if f<2 else 0,worst_residual_us=200)
                      for f in layout}) for layout in layouts}
    monkeypatch.setattr(export,'receiver_capabilities',profiles)
    assert check_receiver(tmp_path)['status']=='receiver-qualified-not-gameplay-admitted'
    layouts.remove((0,1))
    with pytest.raises(ValueError,match='missing independently'):
        check_receiver(tmp_path)
