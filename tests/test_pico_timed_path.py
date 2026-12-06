import importlib.util
from pathlib import Path
import subprocess

import pytest

from trueskate_ai.control import pico_protocol as wire
from trueskate_ai.control.pico_timed_path import SPIN_HID, STEP_US, compile_path
from trueskate_ai.model2.execution_trace import receiver_slot_us

ROOT = Path(__file__).resolve().parents[1]


def gesture(times, xs, ys=None, *, onset=0, finger=0):
    return dict(finger=finger, onset_ms=onset, times_ms=times, xs=xs, ys=ys or [.5] * len(xs))


@pytest.fixture(scope='module')
def renderer(tmp_path_factory):
    binary = tmp_path_factory.mktemp('timed-pico') / 'render'
    subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(ROOT),
                    str(ROOT / 'tests/fixtures/pico_timed_render.cpp'), '-o', str(binary)], check=True)
    return binary


def render_window(path, origin, tick):
    step = path.report_step_us
    span, segments = path.packet_window(origin, tick)
    begin = receiver_slot_us(origin, tick, quantum_us=step)
    end = receiver_slot_us(origin, tick + span, quantum_us=step)
    command = wire.Command(wire.Type.TIMED_REPLACE, 1, tick, start_tick=tick,
                           expected_revision=2, span_ticks=span, segments=segments, report_step_us=step)
    payload = wire.encode(command)
    assert wire.decode(payload[:-1]) == command
    row = f'{begin} {end} {payload.hex()}'
    expected = []
    for t in range(begin, end, step):
        k = path.state_at(t)
        for f in range(3):
            expected.extend((k.mask >> f & 1, *k.coords[2*f:2*f+2]))
    return row, expected


def test_real_cpp_matches_each_python_report_across_window_seams(renderer):
    gs = [gesture([0, 29.533, 96.502, 180], [.54, .63, .45, .77], onset=15.207),
          gesture([0, 178], [.73, .36], onset=17, finger=1),
          gesture([0, 60], [SPIN_HID[0]/10000]*2, [SPIN_HID[1]/10000]*2, onset=41.567, finger=2)]
    origin = 1234011
    path = compile_path(gs, origin)
    requests, expected = zip(*(render_window(path, origin, tick) for tick in range(14)))
    actual = subprocess.run([str(renderer)], input='\n'.join(requests)+'\n', text=True,
                            capture_output=True, check=True).stdout.splitlines()
    assert [list(map(int, row.split())) for row in actual] == list(expected)


def test_short_flick_keeps_duration_start_and_final_point():
    path = compile_path([gesture([0, 78], [.5605, .8318], [.4946, .5314], onset=16.117)], 211)
    assert path.lift_slot_us - path.first_slot_us == 78000
    positions = [path.state_at(t).coords[:2] for t in range(path.first_slot_us, path.lift_slot_us, STEP_US)]
    assert len(set(positions)) == 39 and positions[0] == (5605, 4946) and positions[-1] == (8318, 5314)
    assert path.state_at(path.lift_slot_us).mask == 0


def test_collision_taps_holds_and_separate_fingers():
    tap = gesture([0, 2], [.5, .5])
    assert compile_path([tap], 0).state_at(0).mask == 1
    assert compile_path([tap, dict(tap, finger=1)], 0).state_at(0).mask == 3
    for invalid in ([gesture([0, 2], [.5, .6])], [gesture([0, .4], [.5, .5])],
                    [tap, dict(tap, onset_ms=2)], [gesture([0, 2, 3], [.5, .51, .52])]):
        with pytest.raises(ValueError):
            compile_path(invalid, 0)
    assert compile_path([tap, dict(tap, onset_ms=4)], 0).state_at(2000).mask == 0
    assert compile_path([], 211).state_at(0).mask == 0


def test_source_must_avoid_controls_and_emit_solitary_reset():
    reset = gesture([0, 100], [.5, .5], [.0692, .0692])
    with pytest.raises(ValueError, match='region'):
        compile_path([reset], 0)
    assert compile_path([reset], 0, allow_reset=True).state_at(10000).coords[:2] == (5000, 692)
    with pytest.raises(ValueError, match='solitary'):
        compile_path([reset, gesture([0, 100], [.5, .5], finger=1)], 0, allow_reset=True)
    with pytest.raises(ValueError, match='region'):
        compile_path([gesture([0, 50], [.11, .14], [.465, .2])], 0)
    with pytest.raises(ValueError, match='spin'):
        compile_path([gesture([0, 50], [.5, .5], finger=2)], 0)


def test_too_many_source_segments_fails_prior_to_playback():
    times = list(range(0, 68, 4))
    path = compile_path([gesture(times, [.52] * len(times))], 0)
    with pytest.raises(ValueError, match='density'):
        path.preflight(0, 10)


def test_player_knows_phase_reset_and_lifts():
    spec = importlib.util.spec_from_file_location('timed_player', ROOT / 'scripts/ops/play_pico_kickflip.py')
    player = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(player)
    gs = player.routine_gestures(12, True)
    assert gs[0]['times_ms'] == [0, 100] and gs[1]['onset_ms'] == 5612
    path = compile_path(gs, 0, allow_reset=True)
    assert path.state_at(100000).mask == 0 and path.state_at(5612000).mask == 1

    from trueskate_ai.model2.execution_trace import Submission
    tap = compile_path([gesture([0, 6], [.5, .55])], 0)
    def receipt(t, state):
        return Submission(1, t // STEP_US + 1, t + 1, (state, (False, 0, 0), (False, 0, 0)))
    rows = {t: receipt(t, (True, *tap.state_at(t).coords[:2])) for t in (0, 2000, 4000)}
    rows[6000] = receipt(6000, (False, 0, 0))
    lifts = [dict(board_us=6001, report_id=4, finger=0, x=5500, y=5000)]
    assert player._check_timed_receipts(tap, rows, lifts)['matched']
    assert not player._check_timed_receipts(tap, rows, [dict(lifts[0], x=0)])['matched']
    del rows[6000]
    assert not player._check_timed_receipts(tap, rows, lifts)['matched']

def test_5ms_cpp_matches_exact_python_renderer_and_wire_profile(tmp_path, renderer):
    binary = tmp_path/'render5ms'
    subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror','-DPICO_STREAM_REPORT_STEP_US=5000',
                    '-I',str(ROOT),str(ROOT/'tests/fixtures/pico_timed_render.cpp'),'-o',str(binary)],check=True)
    gs = [gesture([0, 29.533, 96.502, 180], [.54, .63, .45, .77], onset=15.207),
          gesture([0, 178], [.73, .36], onset=17, finger=1),
          gesture([0, 60], [SPIN_HID[0]/10000]*2, [SPIN_HID[1]/10000]*2,
                  onset=41.567, finger=2)]
    origin = 1234011
    path = compile_path(gs, origin, report_step_us=5000)
    requests, expected = zip(*(render_window(path, origin, tick) for tick in range(14)))
    actual = subprocess.run([str(binary)],input='\n'.join(requests)+'\n',text=True,
                            capture_output=True,check=True).stdout.splitlines()
    assert [list(map(int,row.split())) for row in actual] == list(expected)
    assert compile_path([gesture([0,78],[.5,.8])],942,report_step_us=5000).lift_slot_us == 80000
    with pytest.raises(ValueError,match='collide'):
        compile_path([gesture([0,2,3],[.5,.51,.52])],942,report_step_us=5000)

def test_retime_preserves_source_geometry_and_model_query_grid():
    import numpy as np
    from trueskate_ai.control import pico_timed_path as timed
    from trueskate_ai.model1.timed_contacts import STEP_US as QUERY_US, SCHEMA, query_targets, validate_labels
    original = dict(board_phase_us=942, seconds=1, gestures=[
        gesture([0, 30, 50], [.5,.6,.7], onset=100)], split='train',
        preflight=dict(receipt_step_us=2000))
    replacement = timed.retime_plan(original,5000)
    assert replacement['gestures']==original['gestures'] and replacement['split']==original['split']
    assert replacement['preflight']['receipt_step_us']==5000
    assert original['preflight']['receipt_step_us']==2000
    assert timed.physical_step(replacement,require_version=True)==5000
    assert replacement['source_trajectory_version']==timed.VERSION
    timed.verify_retimed_source(replacement)
    with pytest.raises(ValueError,match='original source'):
        timed.verify_retimed_source(dict(replacement,split='test'))
    with pytest.raises(ValueError,match='disagree'):
        timed.physical_step(dict(replacement,trajectory_version=timed.VERSION))
    with pytest.raises(ValueError,match='original 2 ms'):
        timed.retime_plan(replacement,5000)
    labels=validate_labels(dict(schema=SCHEMA,timebase='native-video-us',
        source={'kind':'pico-usb-completion','report_step_us':5000},
        tracks_known=[True]*3,roles_known=[True,False],valid_intervals_us=[[0,40000]],
        contacts=[dict(track=0,down_us=12500,up_us=27500,
                      samples=[[12500,.5,.5],[17500,.6,.5],[22500,.7,.5]],
                      lift_xy=[.7,.5])]))
    q=np.arange(0,40000,QUERY_US)
    target=query_targets(labels,q)
    assert QUERY_US==2000 and target['moves'].sum()==2
    assert target['edges'].sum()==2
    assert target['xy'][9,0,0]==pytest.approx(.6)
    assert target['xy'][12,0,0]==pytest.approx(.7)
    assert target['moves'][8,0,0]==1 and target['move_offsets'][8,0,0]==pytest.approx(.75)
    assert target['moves'][11,0,0]==1 and target['move_offsets'][11,0,0]==pytest.approx(.25)
