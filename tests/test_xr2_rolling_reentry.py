import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))
from xr2_timed_paths.frame_witness import rolling


@pytest.mark.parametrize('valid',[True,False])
def test_observer_uuid_must_precede_single_pre_switch_push(tmp_path,monkeypatch,valid):
    uid=str(uuid4())
    args=SimpleNamespace(out=tmp_path,one_workshop_push=tmp_path/'reference.png',pause_file=tmp_path/'PAUSE')
    records=[]
    clock=SimpleNamespace(monotonic=lambda:100.,sleep=lambda _:None)
    monkeypatch.setattr(rolling,'time',clock)
    dispatch=Mock(side_effect=lambda *args:records.append('push'))
    marks=SimpleNamespace(foreground=lambda:rolling.GAME,prepare=lambda:records.append('helper'),
       opening=lambda:records.append('game'),closing=lambda:records.append('closing'))
    monkeypatch.setattr(rolling,'record_coast',lambda *a:records.append('coast'))
    control=tmp_path/'capture-control'
    control.mkdir()
    (control/'observer-ready.json').write_text(json.dumps(dict(recording_uuid=uid if valid else str(uuid4()),trace_started_host_s=99.5)))
    def run():
        rolling.capture(args,'phone',marks_rsd,marks,{'uuid':uid},145,SimpleNamespace(is_set=lambda:False),lambda *a:None,dispatch)
    marks_rsd=('example',1234)
    if valid:
        run()
        assert records==['push','helper','game','coast','closing']
    else:
        with pytest.raises(RuntimeError,match='observer'):
            run()
        dispatch.assert_not_called()
    assert not (control/'observer-rsd.json').exists()
