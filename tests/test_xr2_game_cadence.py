from pathlib import Path
import sys
from uuid import uuid4
import json

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))
from xr2_timed_paths.frame_witness import cadence
from xr2_timed_paths.frame_witness.cadence_pixels import associate


def series():
    dt=np.ones(150)
    dt[34]=3
    dt[52]=6
    game=1100+np.r_[0,np.cumsum(dt)]/60
    first=12
    native=np.r_[np.arange(first)/60,(game-game[0])+first/60]
    motion=np.ones((len(native)-1,4))*3
    return native,game,motion


def test_two_physical_repeat_lengths_identify_clock_without_timestamp_prior():
    native,game,motion=series()
    result=associate(native,game,[34,52],motion,lambda _:True)
    assert result['shift']==12
    assert (result['first'],result['last'])==(12,162)
    assert result['max_difference_ms']<1e-7 and result['opposite_anchor_ms']<1e-7
    assert [r['refreshes'] for r in result['anchors']]==[3,6]
    # A recorder-only dropout splits the supported region even with perfect anchor fits.
    result=associate(np.delete(native,110),game,[34,52],np.delete(motion,110,axis=0),lambda _:True)
    assert result['last']==109


@pytest.mark.parametrize('bad',['stationary','transition','repeated-motif','no-physical-repeat','single-duration'])
def test_absent_or_ambiguous_display_fingerprint_has_no_clock(bad):
    native,game,motion=series()
    holds=[34,52]
    layout=lambda _:True
    if bad=='stationary':motion[:]=.005
    if bad=='transition':layout=lambda _:False
    if bad=='repeated-motif':
        native=np.r_[native,native+native[-1]+1.]
        motion=np.ones((len(native)-1,4))*3
    if bad=='no-physical-repeat':holds=[]
    if bad=='single-duration':holds=[34]
    with pytest.raises(ValueError,match='one distinctive'):
        associate(native,game,holds,motion,layout)


def test_training_export_excludes_wda_only_clock_probe(tmp_path):
    from xr2_timed_paths.export_game_labels import compute
    (tmp_path/'switch-instruments').mkdir()
    proof,labels=compute(tmp_path,tmp_path)
    assert labels is None and proof['status']=='withheld'


def test_qualification_requires_same_original_verified_game_push(tmp_path):
    from hashlib import sha256
    uid=uuid4()
    (tmp_path/'before-dispatch.png').write_bytes(b'original scene')
    intent=dict(gesture={'name':'push','transport':'wda_perform_trick_gestures'},recording_uuid=str(uid),
                scene={'park':{'park':'Workshop','screenshot_sha256':sha256(b'original scene').hexdigest()}})
    (tmp_path/'push-intent.json').write_text(json.dumps(intent))
    (tmp_path/'push-response.json').write_text(json.dumps(dict(recording_uuid=str(uid),acknowledged=True)))
    cadence.check_prelude(tmp_path,uid)
    (tmp_path/'before-dispatch.png').write_bytes(b'wrong')
    with pytest.raises(ValueError,match='warm-up'):
        cadence.check_prelude(tmp_path,uid)



def test_new_park_diagnostic_is_bound_to_its_own_settled_reference(tmp_path,monkeypatch):
    from hashlib import sha256
    uid=uuid4()
    reference=tmp_path/'reference.png'
    reference.write_bytes(b'inbound park reference')
    (tmp_path/'before-dispatch.png').write_bytes(b'original scene')
    (tmp_path/'recording.json').write_text(json.dumps(dict(uuid=str(uid))))
    intent=dict(gesture={'name':'push','transport':'wda_perform_trick_gestures'},recording_uuid=str(uid),
                scene={'park':{'park':'Skatepark: Inbound',
                               'reference_sha256':sha256(reference.read_bytes()).hexdigest(),
                               'screenshot_sha256':sha256(b'original scene').hexdigest()}})
    (tmp_path/'push-intent.json').write_text(json.dumps(intent))
    (tmp_path/'push-response.json').write_text(json.dumps(dict(recording_uuid=str(uid),acknowledged=True)))
    monkeypatch.setattr('collect_pico_gestures.verify_workshop',lambda *a,**k:None)
    monkeypatch.setattr(cadence,'measure',lambda folder:dict(recording_uuid=str(uid),match={'anchors':[1,2]},
          matched_frames=500,display_evidence_sha256={'display.ktrace':'a'*64}))
    result=cadence.qualify_diagnostic(tmp_path,park='Skatepark: Inbound',reference=reference)
    assert result['park']=='Skatepark: Inbound'
    with pytest.raises(ValueError,match='guarded park'):
        cadence.qualify_diagnostic(tmp_path,park='SLS 2016 Newark',reference=reference)
    reference.write_bytes(b'different reference')
    with pytest.raises(ValueError,match='guarded park'):
        cadence.qualify_diagnostic(tmp_path,park='Skatepark: Inbound',reference=reference)
