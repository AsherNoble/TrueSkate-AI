import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from xr2_timed_paths import pip_probe


@pytest.mark.parametrize('lose_game', [False, True])
def test_pip_probe_records_only_foreground_bracketed_scenes(tmp_path, monkeypatch, lose_game):
    args = SimpleNamespace(out=tmp_path, pause_file=tmp_path/'pause', one_workshop_push=True)
    screen = b'screenshot bytes'
    foreground = ['helper']
    calls = []
    def capture(url, timeout):
        assert url.endswith('/screenshot')
        if lose_game and foreground[0] == pip_probe.GAME:
            foreground[0] = 'other'
        return dict(value=base64.b64encode(screen).decode())
    marks = SimpleNamespace(helper='helper',run='r',foreground=lambda:foreground[0],
                            opening=lambda:foreground.__setitem__(0,pip_probe.GAME),
                            closing=lambda:foreground.__setitem__(0,'helper'))
    monkeypatch.setattr(pip_probe, 'http', capture)
    monkeypatch.setattr(pip_probe.time,'sleep',lambda duration:None)
    def record():
        pip_probe.capture_phases(args, 'http://test', marks, {'uuid':'recording'},
                                 pip_probe.time.monotonic()+45, SimpleNamespace(is_set=lambda:False),
                                 None, lambda *a:calls.append(foreground[0]))
    if lose_game:
        with pytest.raises(RuntimeError, match='foreground during screenshot'):
            record()
    else:
        record()
    scenes = json.loads((tmp_path/'pip-scenes.json').read_text())
    assert [row['phase'] for row in scenes] == (['opening'] if lose_game else ['opening','game','closing'])
    assert calls == ([] if lose_game else [pip_probe.GAME])
    for row in scenes:
        assert row['recording_uuid']=='recording' and row['run']=='r'
        assert row['host_begin_s']<=row['host_end_s']
        assert row['sha256']==hashlib.sha256((tmp_path/row['screenshot']).read_bytes()).hexdigest()
