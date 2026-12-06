import json
from pathlib import Path

import pytest

from trueskate_ai.collection.skateboards import catalogue, condition, pilot_quotas, quotas, validate_slot
from scripts.ops.timed_scene_selector import Selector, matrix, park_button


def label(text, x0, y0, x1, y1):
    return dict(text=text, rect=[x0/414,y0/896,x1/414,y1/896], confidence=1)


def test_catalogue_preserves_int_zero_and_old_school_shape():
    boards = catalogue()
    assert [b['skateboard'] for b in boards] == list(range(7))
    assert [b['skateboard'] for b in boards if b['shape']=='old school'] == [2,4]
    assert condition({'skateboard': 0}) == {'skateboard': 0}
    assert condition({'deck': 'historic'}) == {'deck': 'historic'}
    assert boards[5]['enabled'] is False and 'syncing bug' in boards[5]['_comment']
    for bad in (False, '0', -1, 5, 7, 1.0):
        with pytest.raises(ValueError):
            validate_slot(bad)
    assert sum(quotas(pilot_quotas()).values()) == 50
    assert list(quotas(pilot_quotas()).values()) == [9,9,8,8,8,8]


def test_all_directed_transitions_including_self_repeated_three_times():
    cases = list(matrix())
    assert len(cases) == len(set(cases)) == 183
    assert sum(c[0]=='skateboard' for c in cases) == 108
    assert sum(c[0]=='park' for c in cases) == 75


def test_slot_visual_controls_refuse_clipped_and_ambiguous_cards(monkeypatch):
    s=object.__new__(Selector)
    s.select_template='select';s.edit_template='edit';s.banner_template='banner'
    scores={'select':.4,'edit':.96,'banner':.79}
    monkeypatch.setattr(s,'control_score',lambda frame,template,x,y: scores[template])
    monkeypatch.setattr(s,'green_banner',lambda *args: .63)
    assert s.board_state(None,(60,263)) == {'selected':True,'point':None}
    assert s.board_state(None,(236,263)) is None
    scores.update(select=.95,edit=.5,banner=.2)
    assert s.board_state(None,(60,263)) == {'selected':False,'point':(168,662)}
    scores.update(edit=.92)
    assert s.board_state(None,(60,263)) is None


def test_park_title_selects_the_play_button_not_the_trash_or_historic_event():
    rows = [label('SLS 2025 Paris',66,210,165,230),
            label('SLS 2025 Paris',20,336,181,362),
            label('Skateboard GB 2024',20,509,240,540)]
    assert park_button(rows,'Skateboard GB 2024') == (357,639)
    assert park_button(rows,'The Workshop') is None
    assert park_button([label('The Workshop',20,700,180,725)],'The Workshop') is None


def test_transition_matrix_is_one_continuous_path_for_each_selector():
    cases=list(matrix())
    for i,(kind,source,target,repeat) in enumerate(cases[:-1]):
        if cases[i+1][0]==kind:
            assert cases[i+1][1]==target


def test_selection_receipt_checks_slot_zero_and_original_screenshots(tmp_path):
    import hashlib
    from trueskate_ai.collection.skateboards import verify_selection
    shot=tmp_path/'shot.png'
    shot.write_bytes(b'private screenshot bytes')
    evidence=dict(path=shot.name,sha256=hashlib.sha256(shot.read_bytes()).hexdigest())
    (tmp_path/'skateboard-reference.png').write_bytes(shot.read_bytes())
    selection=dict(park=dict(kind='park',target='The Workshop',selected=evidence,gameplay=evidence),
                   skateboard=dict(kind='skateboard',target=0,selected=evidence,gameplay=evidence),
                   park_retained=evidence,skateboard_retained=evidence)
    receipt=tmp_path/'scene-selection.json'
    receipt.write_text(json.dumps(selection))
    scene=dict(selection_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
               skateboard=dict(reference_sha256=evidence['sha256']))
    assert verify_selection(tmp_path,scene,'The Workshop',0)['skateboard']['target']==0
    with pytest.raises(ValueError,match='target'):
        verify_selection(tmp_path,scene,'The Workshop',1)
    shot.write_bytes(b'changed')
    with pytest.raises(ValueError,match='screenshot'):
        verify_selection(tmp_path,scene,'The Workshop',0)


def test_qualification_resumes_without_repeating_verified_cases(tmp_path, monkeypatch):
    from scripts.ops import timed_scene_selector as selector_module
    from trueskate_ai.collection.skateboards import PARKS
    monkeypatch.setattr(selector_module,'profile_digest',lambda _: 'profile')
    class FakeSelector:
        path=tmp_path/'profile.json'
        profile={}
        def select(self,kind,item,**kwargs):
            return {'kind':kind,'target':item}
        def verify_game(self,kind,item):
            return {'kind':kind,'target':item}
    report=tmp_path/'qualification.json'
    first=selector_module.qualify(FakeSelector(),report,parks=PARKS[1:],max_cases=2)
    second=selector_module.qualify(FakeSelector(),report,parks=PARKS[1:],max_cases=2)
    assert len(first['transitions'])==2 and len(second['transitions'])==4
    assert [tuple(r['case']) for r in second['transitions']]==list(matrix(PARKS[1:]))[:4]
    assert len(list(matrix(PARKS[1:])))==156


def test_reduced_random_policy_covers_every_pair_once_and_half_twice():
    from collections import Counter
    from scripts.ops.timed_scene_selector import required_cases
    profile={'qualification':{'mode':'random-half-two-rest-one','seed':20261129}}
    cases=required_cases(profile)
    counts=Counter(case[:3] for case in cases)
    assert len(cases)==91 and len(counts)==61
    assert Counter(counts.values())=={1:31,2:30}
    assert cases==required_cases(profile)
    assert cases <= required_cases({})


def test_agreeing_ocr_can_locate_a_low_contrast_card(monkeypatch):
    s=object.__new__(Selector)
    monkeypatch.setattr(s,'frame',lambda _: 'frame')
    monkeypatch.setattr(s,'visual_number',lambda *args: (None,.53))
    monkeypatch.setattr(s,'read_text',lambda _,fast=False: [label('03',136 if fast else 134,267,164,289)])
    assert s.number_position('shot',3,373)==((132,265),'frame')
