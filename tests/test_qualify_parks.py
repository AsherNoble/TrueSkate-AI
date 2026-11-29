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


def test_known_idle_hub_dismissed_once_before_scene_check(tmp_path,monkeypatch):
    from PIL import Image
    from trueskate_ai.collection.gameplay_filter import hub_nav_score
    park=q.PARKS_TO_QUALIFY[0]
    selector,actions=mock_selector(tmp_path,park)
    selector.out.mkdir()
    hub=Image.new('RGB',(414,896),(100,100,100))
    hub.paste((15,15,15),(0,806,414,896))
    for x in range(0,400,83):
        hub.paste((180,180,180),(x+20,830,x+60,860))
    hub.save(selector.out/'diagnostic-start.png')
    assert hub_nav_score(selector.out/'diagnostic-start.png')[0]==5
    Image.new('RGB',(414,896),(100,100,100)).save(selector.out/'diagnostic-start-after-hub-dismissal.png')
    scenes=[]
    def scene(path,reference,*,closed_door):
        q.verify_gameplay(path)
        scenes.append(path.name)
        return {}
    monkeypatch.setattr(q,'verify_workshop',scene)
    q.select_start(selector,park,Path('ref'))
    assert actions==[[['tap',350,750]]]
    assert scenes==['diagnostic-start-after-hub-dismissal.png']


@pytest.mark.parametrize('hazard',['replay','editor','bolt','persistent'])
def test_only_hub_and_only_one_dismissal(tmp_path,monkeypatch,hazard):
    from collect_timed_pico_capture import settled_gameplay_receipt
    from trueskate_ai.collection import gameplay_filter as gf
    park=q.PARKS_TO_QUALIFY[0]
    selector,actions=mock_selector(tmp_path,park)
    selector.out.mkdir()
    (selector.out/'overlay.png').touch()
    monkeypatch.setattr(gf,'hub_nav_score',lambda _: (4,()))
    monkeypatch.setattr(gf,'menu_bar_score',lambda _: (.2,.2) if hazard=='replay' else (0.,0.))
    monkeypatch.setattr(gf,'is_editor_frame',lambda _: hazard=='editor')
    monkeypatch.setattr(gf,'is_bolt_modal_frame',lambda _: hazard=='bolt')
    def reject(_):
        raise ValueError('menu')
    with pytest.raises(ValueError):
        settled_gameplay_receipt(selector,'overlay',dict(path='selector/overlay.png'),
                                 allow_hub_dismissal=True,verify=reject)
    assert actions==([[['tap',350,750]]] if hazard=='persistent' else [])


@pytest.mark.parametrize('initial_hub',[False,True])
def test_reset_hub_uses_same_single_dismissal_budget(tmp_path,monkeypatch,initial_hub):
    from PIL import Image
    park=q.PARKS_TO_QUALIFY[0]
    selector,actions=mock_selector(tmp_path,park)
    selector.out.mkdir()
    game=Image.new('RGB',(414,896),(100,100,100))
    hub=game.copy()
    hub.paste((15,15,15),(0,806,414,896))
    for x in range(0,400,83):
        hub.paste((180,180,180),(x+20,830,x+60,860))
    (hub if initial_hub else game).save(selector.out/'diagnostic-start.png')
    game.save(selector.out/'diagnostic-start-after-hub-dismissal.png')
    hub.save(selector.out/'diagnostic-start-after-reset.png')
    game.save(selector.out/'diagnostic-start-after-reset-after-hub-dismissal.png')
    scenes=[]
    def scene(path,reference,*,closed_door):
        q.verify_gameplay(path)
        scenes.append(path.name)
        if 'after-reset' not in path.name:
            raise ValueError('wrong scenery')
        return {}
    monkeypatch.setattr(q,'verify_workshop',scene)
    if initial_hub:
        with pytest.raises(ValueError,match='failed independent scenery'):
            q.select_start(selector,park,Path('ref'))
        assert actions==[[['tap',350,750]],[['tap',207,50]]]
        assert scenes==['diagnostic-start-after-hub-dismissal.png']
    else:
        q.select_start(selector,park,Path('ref'))
        assert actions==[[['tap',207,50]],[['tap',350,750]]]
        assert scenes==['diagnostic-start.png','diagnostic-start-after-reset-after-hub-dismissal.png']
