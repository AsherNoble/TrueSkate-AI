import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import uuid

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
    monkeypatch.setattr(pip_probe, 'start_from_button', lambda *a:True)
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
    assert [row['phase'] for row in scenes] == (['opening'] if lose_game else ['opening','game','game-end','closing'])
    assert calls == ([] if lose_game else [pip_probe.GAME])
    if not lose_game:
        telemetry=json.loads((tmp_path/'pip-game-foreground.json').read_text())
        assert len(telemetry['samples'])==25 and all(r['bundle']==pip_probe.GAME for r in telemetry['samples'])
    for row in scenes:
        assert row['recording_uuid']=='recording' and row['run']=='r'
        assert row['host_begin_s']<=row['host_end_s']
        assert row['sha256']==hashlib.sha256((tmp_path/row['screenshot']).read_bytes()).hexdigest()


@pytest.mark.parametrize('case',['clicked','clock','foreign','hidden','ambiguous','wrong_recorder','ambiguous_tap','pause'])
def test_pip_click_resolves_the_actual_enabled_button_in_its_active_helper_only(tmp_path,monkeypatch,case):
    helper='com.trueskate.research.touchtimeline'
    uid=str(uuid.uuid4())
    rows=[dict(seq=i,run='marker',stage='opening',phone_receive_s=80+i,phone_send_s=80.01+i,
               host_send_s=40+i,host_receive_s=40.1+i) for i in range(8)]
    if case=='clock': rows.pop()
    (tmp_path/'phone-clock.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    args=SimpleNamespace(out=tmp_path,pause_file=tmp_path/'pause')
    if case=='pause': args.pause_file.touch()
    base='http://phone/session/owned'
    marks=SimpleNamespace(run='marker',helper=helper,base=base,
                          foreground=lambda: 'foreign' if case=='foreign' else helper)
    clicked=[]
    def request(url,payload=None,timeout=None):
        path=url.removeprefix(base)
        if path=='/elements':
            assert payload['using']=='predicate string'
            for test in ('xr2.pip.start','Start timing picture in picture','enabled == 1','visible == 1'):
                assert test in payload['value']
            return dict(value=[{'ELEMENT':'chosen'}]*(2 if case=='ambiguous' else 1))
        if path in ('/element/chosen/enabled','/element/chosen/displayed'):
            return dict(value=case!='hidden')
        if url=='http://phone/wda/video':
            return dict(value=dict(uuid=str(uuid.uuid4()) if case=='wrong_recorder' else uid))
        assert path=='/element/chosen/click' and payload=={}
        assert (tmp_path/'pip-button-intent.json').exists()
        clicked.append(path)
        if case=='ambiguous_tap': raise TimeoutError('WDA response lost')
        return dict(value=None)
    monkeypatch.setattr(pip_probe,'http',request)
    def tap():
        return pip_probe.start_from_button(args,'http://phone',marks,dict(uuid=uid),pip_probe.time.monotonic()+45,
                                           SimpleNamespace(is_set=lambda:False),lambda *a,**k:None)
    if case in ('clicked','ambiguous_tap'):
        assert tap()==(case=='clicked')
        assert len(clicked)==1
        assert json.loads((tmp_path/'pip-button-intent.json').read_text())['opening_clock_seq']==7
        with pytest.raises(RuntimeError,match='already attempted'): tap()
        assert len(clicked)==1
    else:
        with pytest.raises((ValueError,RuntimeError)): tap()
        assert not clicked and not (tmp_path/'pip-button-intent.json').exists()
