"""Offline checks for bounded park cadence diagnostics; no device calls."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from xr2_timed_paths.frame_witness import qualify_parks as q


def test_park_references_require_distinct_known_park_and_existing_file(tmp_path):
    park=q.PARKS_TO_QUALIFY[0]
    reference=tmp_path/'scene.png'
    config=tmp_path/'references.json'
    config.write_text(json.dumps({park:{'park_reference':reference.name}}))
    with pytest.raises(ValueError,match='missing independently'):
        q.read_references(config,[park])
    reference.touch()
    assert q.read_references(config,[park])=={park:reference}
    with pytest.raises(ValueError,match='distinct parks'):
        q.read_references(config,[park,park])
    with pytest.raises(ValueError,match='distinct parks'):
        q.read_references(config,['invented park'])


def mock_selector(tmp_path,park):
    actions=[]
    selector=SimpleNamespace(out=tmp_path/'selector',current=lambda:dict(park=park),
        verify_game=lambda *a:dict(verified=True),select=lambda *a:pytest.fail('unexpected selection'),
        shot=lambda label:dict(path='selector/'+label+'.png'),execute=actions.append,sleep=lambda _:None)
    return selector,actions


def test_single_reset_allows_transient_post_reset_frames(tmp_path,monkeypatch):
    park=q.PARKS_TO_QUALIFY[0]
    selector,actions=mock_selector(tmp_path,park)
    attempts=[]
    monkeypatch.setattr(q,'verify_gameplay',lambda _:None)
    def scene(path,reference,*,closed_door):
        attempts.append(path.name)
        if len(attempts)<3:
            raise ValueError('wrong scenery or transient')
        return {'reference_sha256':'fixture'}
    monkeypatch.setattr(q,'verify_workshop',scene)
    assert q.select_start(selector,park,Path('ref'))['scene']['park']==park
    assert actions==[[['tap',207,50]]] and len(attempts)==3


def test_never_reset_visible_overlay(tmp_path,monkeypatch):
    park=q.PARKS_TO_QUALIFY[0]
    selector,actions=mock_selector(tmp_path,park)
    def invalid(_):
        raise ValueError('menu')
    monkeypatch.setattr(q,'verify_gameplay',invalid)
    with pytest.raises(ValueError,match='menu'):
        q.select_start(selector,park,Path('ref'))
    assert not actions


def test_observer_failure_does_not_retry_recorder(tmp_path,monkeypatch):
    attempts=[]
    child=SimpleNamespace(wait=lambda timeout:3,poll=lambda:3)
    monkeypatch.setattr(q.subprocess,'Popen',lambda *a,**k:child)
    monkeypatch.setattr(q.motion_probe,'probe',lambda *a:attempts.append(a))
    args=SimpleNamespace(tunnel_python='python',out=tmp_path,device_id_file='test')
    with pytest.raises(RuntimeError,match='observer failed'):
        q.observe_and_probe(args,None,None)
    assert len(attempts)==1
