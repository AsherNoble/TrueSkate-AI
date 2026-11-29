import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))

from xr2_timed_paths.replaykit import game_coast as coast


def capture(tmp_path, monkeypatch, *, end_game=True, seconds=4, deadline=40):
    uid=str(uuid.uuid4())
    now=[10.0]
    def wda(url, timeout):
        now[0]+=.01
        if url.endswith('/screenshot'):
            return {'value':'YWJj'}
        if url.endswith('/wda/video'):
            return {'value':{'uuid':uid}}
        return {'value':{'bundleId':coast.GAME if end_game or now[0]<12 else 'other'}}
    monkeypatch.setattr(coast,'time',SimpleNamespace(monotonic=lambda:now[0], sleep=lambda dt:now.__setitem__(0,now[0]+dt)))
    monkeypatch.setattr(coast,'http',wda)
    args=SimpleNamespace(game_coast_seconds=seconds,out=tmp_path,pause_file=tmp_path/'PAUSE')
    coast.record_coast(args,'phone',SimpleNamespace(run='test'),{'uuid':uid},SimpleNamespace(poll=lambda:None),deadline)
    return json.loads((tmp_path/'game-coast.json').read_text())


def test_verified_interval_preserves_both_screen_samples(tmp_path,monkeypatch):
    result=capture(tmp_path,monkeypatch)
    for phase in ('opening','closing'):
        row=result[phase]
        assert hashlib.sha256((tmp_path/row['image']).read_bytes()).hexdigest()==row['sha256']
    assert result['opening']['host_end_s'] < result['checks'][0] < result['checks'][-1] < result['closing']['host_begin_s']
    assert result['closing']['host_begin_s']-result['opening']['host_end_s']>=4


@pytest.mark.parametrize('options,error',[({'end_game':False},RuntimeError),({'deadline':16},RuntimeError),({'seconds':50},ValueError)])
def test_lost_foreground_or_deadline_has_no_complete_evidence(tmp_path,monkeypatch,options,error):
    with pytest.raises(error):
        capture(tmp_path,monkeypatch,**options)
    assert not (tmp_path/'game-coast.json').exists()
