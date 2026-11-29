import json
from pathlib import Path

import pytest

from trueskate_ai.collection.skateboards import catalogue, condition, pilot_quotas, quotas, validate_slot
from scripts.ops.timed_scene_selector import matrix, park_button, slot_card


def label(text, x0, y0, x1, y1):
    return dict(text=text, rect=[x0/414,y0/896,x1/414,y1/896], confidence=1)


def test_catalogue_preserves_int_zero_and_old_school_shape():
    boards = catalogue()
    assert [b['skateboard'] for b in boards] == list(range(7))
    assert [b['skateboard'] for b in boards if b['shape']=='old school'] == [2,4]
    assert condition({'skateboard': 0}) == {'skateboard': 0}
    assert condition({'deck': 'historic'}) == {'deck': 'historic'}
    for bad in (False, '0', -1, 7, 1.0):
        with pytest.raises(ValueError):
            validate_slot(bad)
    assert sum(quotas(pilot_quotas()).values()) == 50
    assert list(quotas(pilot_quotas()).values()) == [8,7,7,7,7,7,7]


def test_all_directed_transitions_including_self_repeated_three_times():
    cases = list(matrix())
    assert len(cases) == len(set(cases)) == 222
    assert sum(c[0]=='skateboard' for c in cases) == 147
    assert sum(c[0]=='park' for c in cases) == 75


def test_slot_select_never_confuses_the_neighbour_or_edit_button():
    rows = [label('00',5,262,35,289), label('01',238,262,263,289),
            label('SELECTED',145,255,215,272), label('EDIT',92,650,134,673),
            label('SELECT',310,650,378,673)]
    assert slot_card(rows,0) == {'selected':True,'point':None}
    assert slot_card(rows,1) is None  # Selected marker would be clipped.
    shifted = [label('01',110,262,135,289), label('SELECT',182,650,250,673)]
    assert slot_card(shifted,1) == {'selected':False,'point':(216,662)}
    assert slot_card(rows,2) is None
    assert slot_card(rows+[label('00',40,300,70,325)],0) is None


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
