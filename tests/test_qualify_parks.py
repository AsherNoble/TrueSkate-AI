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
        shot=lambda label:dict(path='selector/'+label+'.png'),execute=actions.append,sleep=lambda _,**kw:None,
        base='phone/session/owned',profile={'tap_wait':.5},check_idle=lambda:None,
        request=lambda url,payload,timeout:actions.append([['press',payload['x'],payload['y'],payload['duration']]]))
    return selector,actions


def test_single_reset_allows_transient_post_reset_frames(tmp_path,monkeypatch):
    park=q.PARKS_TO_QUALIFY[0]
    selector,actions=mock_selector(tmp_path,park)
    attempts=[]
    monkeypatch.setattr(q,'verify_gameplay',lambda _,**kw:None)
    def scene(path,reference,*,closed_door,allow_idle_navigation):
        attempts.append(path.name)
        if len(attempts)<3:
            raise ValueError('wrong scenery or transient')
        return {'reference_sha256':'fixture'}
    monkeypatch.setattr(q,'verify_workshop',scene)
    assert q.select_start(selector,park,Path('ref'))['scene']['park']==park
    assert actions==[[['press',207,50,.05]]] and len(attempts)==3


def test_never_reset_visible_overlay(tmp_path,monkeypatch):
    park=q.PARKS_TO_QUALIFY[0]
    selector,actions=mock_selector(tmp_path,park)
    def invalid(_,**kw):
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


def test_known_idle_hub_must_match_scene_without_dismissal(tmp_path,monkeypatch):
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
    def scene(path,reference,*,closed_door,allow_idle_navigation):
        q.verify_gameplay(path,allow_idle_navigation=allow_idle_navigation)
        assert allow_idle_navigation is True
        scenes.append(path.name)
        return {}
    monkeypatch.setattr(q,'verify_workshop',scene)
    q.select_start(selector,park,Path('ref'))
    assert not actions
    assert scenes==['diagnostic-start.png']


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
def test_reset_known_idle_hub_does_not_require_dismissal(tmp_path,monkeypatch,initial_hub):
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
    (hub if initial_hub else game).save(selector.out/'diagnostic-start-before-reset.png')
    game.save(selector.out/'diagnostic-start-after-hub-dismissal.png')
    hub.save(selector.out/'diagnostic-start-after-reset.png')
    game.save(selector.out/'diagnostic-start-after-reset-after-hub-dismissal.png')
    scenes=[]
    def scene(path,reference,*,closed_door,allow_idle_navigation):
        q.verify_gameplay(path,allow_idle_navigation=allow_idle_navigation)
        assert allow_idle_navigation is True
        scenes.append(path.name)
        if 'after-reset' not in path.name:
            raise ValueError('wrong scenery')
        return {}
    monkeypatch.setattr(q,'verify_workshop',scene)
    q.select_start(selector,park,Path('ref'))
    assert actions==[[['press',207,50,.05]]]
    assert scenes==['diagnostic-start.png','diagnostic-start-after-reset.png']


def test_idle_allowance_still_requires_independent_scenery_and_blocks_other_overlays(tmp_path):
    from PIL import Image
    import numpy as np
    from collect_pico_gestures import verify_gameplay,verify_workshop
    from collect_timed_pico_capture import validate_scene
    rng=np.random.default_rng(12)
    a=np.full((896,414,3),100,dtype=np.uint8)
    a[110:370]=rng.integers(40,200,size=(260,414,1),dtype=np.uint8)
    ref=tmp_path/'reference.png';Image.fromarray(a).save(ref)
    a[806:]=15
    for x in range(0,400,83):
        a[830:860,x+20:x+60]=180
    hub=tmp_path/'hub.png';Image.fromarray(a).save(hub)
    with pytest.raises(ValueError,match='menu'):
        verify_gameplay(hub)
    with pytest.raises(ValueError,match='menu'):
        verify_workshop(hub,ref)
    assert verify_workshop(hub,ref,allow_idle_navigation=True)['idle_navigation_allowed'] is True
    with pytest.raises(ValueError,match='named recursive'):
        validate_scene(hub,ref,'other park',None,None,allow_idle_navigation=True)
    b=a.copy();b[110:370]=rng.integers(40,200,size=(260,414,1),dtype=np.uint8)
    wrong=tmp_path/'wrong.png';Image.fromarray(b).save(wrong)
    with pytest.raises(ValueError,match='scenery unverified'):
        verify_workshop(wrong,ref,allow_idle_navigation=True)
    for name in ('replay','bolt','editor'):
        b=a.copy()
        if name=='replay':
            b[810:890,:130]=[240,0,0]
            b[810:890,140:280]=[0,200,200]
        elif name=='bolt':
            b[300:660,80:330]=255
        else:
            b[716:780,13:401]=15
            b[736:765,20:130]=[230,0,0]
            b[788:860,20:394]=15
            b[795:815,40:120]=255
        shot=tmp_path/(name+'.png');Image.fromarray(b).save(shot)
        with pytest.raises(ValueError,match='menu or editor'):
            verify_gameplay(shot,allow_idle_navigation=True)


def test_recursive_park_accepts_only_bounded_common_scenery_shift(tmp_path):
    from PIL import Image
    import numpy as np
    from collect_pico_gestures import verify_workshop

    rng = np.random.default_rng(10134)
    raw = np.full((896, 414, 3), 100, dtype=np.uint8)
    raw[110:380] = rng.integers(40, 200, size=(270, 414, 1), dtype=np.uint8)
    ref = tmp_path/'reference.png'
    Image.fromarray(raw).save(ref)
    assert 'scenery_translation' not in verify_workshop(ref, ref, allow_idle_navigation=True)
    shifted = tmp_path/'shifted.png'
    Image.fromarray(np.roll(raw, -1, axis=1)).save(shifted)
    proof = verify_workshop(shifted, ref, allow_idle_navigation=True)
    assert proof['scenery_translation']['offset_xy'] == [-1, 0]
    assert min(proof['scenery_translation']['correlations']) >= .90
    with pytest.raises(ValueError, match='scenery unverified'):
        verify_workshop(shifted, ref)
    farther = tmp_path/'farther.png'
    Image.fromarray(np.roll(raw, -25, axis=1)).save(farther)
    with pytest.raises(ValueError, match='scenery unverified'):
        verify_workshop(farther, ref, allow_idle_navigation=True)


@pytest.mark.parametrize('park',[q.PARKS_TO_QUALIFY[0],q.PARKS_TO_QUALIFY[1]])
@pytest.mark.parametrize('outcome',['success','wrong-scenery','overlay'])
def test_diagnostic_same_park_reset_fallback_has_one_guarded_alternate(tmp_path,monkeypatch,park,outcome):
    alternate=q.PARKS[0] if park==q.PARKS[1] else q.PARKS[1]
    selector,actions=mock_selector(tmp_path,park)
    current=[park]
    selector.current=lambda:dict(park=current[0])
    def select(kind,target):
        actions.append((kind,target));current[0]=target
        return dict(kind=kind,target=target,gameplay=selector.shot('alternate-gameplay'))
    selector.select=select
    def gameplay(path,**kw):
        if outcome=='overlay' and path.name=='diagnostic-before-park-detour.png':
            raise ValueError('replay overlay')
    monkeypatch.setattr(q,'verify_gameplay',gameplay)
    def scene(path,reference,**kw):
        assert reference==Path('independent original reference')
        if outcome!='success' or ('park',alternate) not in actions:
            raise ValueError('wrong scenery')
        return {'reference_sha256':'same exact reference'}
    monkeypatch.setattr(q,'verify_workshop',scene)
    if outcome=='success':
        result=q.select_start(selector,park,Path('independent original reference'))
        assert result['park_detour']['target']==alternate and result['selection']['target']==park
        assert result['scene']['reference_sha256']=='same exact reference'
    else:
        with pytest.raises(ValueError,match='one alternate|replay overlay'):
            q.select_start(selector,park,Path('independent original reference'))
    expected=[[['press',207,50,.05]]]
    if outcome!='overlay':expected.extend([('park',alternate),('park',park)])
    if outcome=='wrong-scenery':expected.extend([[['press',207,50,.05]]]*4)
    assert actions==expected


def test_scenery_coherent_one_pixel_local_drift_only(tmp_path,monkeypatch):
    import numpy as np
    from PIL import Image
    from collect_pico_gestures import verify_workshop
    import collect_pico_gestures as scenery
    monkeypatch.setattr(scenery,'verify_gameplay',lambda path,**kw:'checked')
    rng=np.random.default_rng(765);ref=rng.integers(0,256,(896,414),dtype=np.uint8)
    regions=((70,125,190,235),(225,125,380,235),(70,235,190,365),(225,235,380,365))
    known=tmp_path/'known.png';Image.fromarray(ref).save(known)
    def shifted(path,offsets):
        frame=rng.integers(0,256,ref.shape,dtype=np.uint8)
        for (l,t,r,b),(dx,dy) in zip(regions,offsets):frame[t+dy:b+dy,l+dx:r+dx]=ref[t:b,l:r]
        Image.fromarray(frame).save(path)
    live=tmp_path/'live.png';shifted(live,[(-7,0),(-7,1),(-5,0),(-6,0)])
    proof=verify_workshop(live,known,allow_idle_navigation=True)['scenery_translation']
    assert proof['max_local_drift_pixels']==1 and min(proof['correlations'])>=.90
    shifted(live,[(-7,0),(-7,1),(-3,0),(-6,0)])
    with pytest.raises(ValueError,match='scenery unverified'):verify_workshop(live,known,allow_idle_navigation=True)


def test_scenery_subpixel_refinement_keeps_coherent_geometry(tmp_path,monkeypatch):
    import numpy as np,cv2
    from PIL import Image
    from collect_pico_gestures import verify_workshop
    import collect_pico_gestures as scenery
    monkeypatch.setattr(scenery,'verify_gameplay',lambda path,**kw:'checked')
    rng=np.random.default_rng(2323);ref=rng.integers(0,256,(896,414),dtype=np.uint8)
    # Mildly coherent texture rather than isolated one-pixel white noise.
    ref=cv2.GaussianBlur(ref,(3,3),.7)
    known=tmp_path/'known.png';Image.fromarray(ref).save(known)
    live=tmp_path/'subpixel.png';Image.fromarray(cv2.warpAffine(ref,np.float32([[1,0,-6.5],[0,1,.5]]),(414,896))).save(live)
    proof=verify_workshop(live,known,allow_idle_navigation=True)['scenery_translation']
    assert min(proof['correlations'])>=.90
    assert abs(proof['offset_xy'][0]+6.5)<=1 and abs(proof['offset_xy'][1]-.5)<=1


def test_scenery_projective_registration_is_bounded_and_all_landmarks_match(tmp_path,monkeypatch):
    import numpy as np,cv2
    from PIL import Image
    from collect_pico_gestures import verify_workshop
    import collect_pico_gestures as scenery
    monkeypatch.setattr(scenery,'verify_gameplay',lambda path,**kw:'checked')
    rng=np.random.default_rng(827);ref=rng.integers(0,256,(896,414),dtype=np.uint8);ref=cv2.GaussianBlur(ref,(5,5),1.2)
    known=tmp_path/'known.png';Image.fromarray(ref).save(known)
    matrix=np.float32([[1.03,.025,-18],[.012,1.015,-4],[.00008,.00001,1]])
    live=tmp_path/'warped.png';Image.fromarray(cv2.warpPerspective(ref,matrix,(414,896))).save(live)
    proof=verify_workshop(live,known,allow_idle_navigation=True)['scenery_translation']
    assert min(proof['correlations'])>=.90 and 'homography' in proof
    unrelated=tmp_path/'unrelated.png';Image.fromarray(rng.integers(0,256,ref.shape,dtype=np.uint8)).save(unrelated)
    with pytest.raises(ValueError,match='scenery unverified'):verify_workshop(unrelated,known,allow_idle_navigation=True)
