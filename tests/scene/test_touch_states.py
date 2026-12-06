import numpy as np
import pytest
from trueskate_ai.policy.touch_states import touch_states


def g(onset,points,times):return dict(onset_s=onset,points=points,times_ms=times)


def test_single_gesture_interpolates_and_lifts():
    s=touch_states([g(1.,[(0,0),(1,.5)],[0,100])],[.99,1.,1.05,1.1])
    assert s[:,0,0].tolist()==[0,1,1,0]
    assert s[2,0,1:]==pytest.approx([.5,.25])
    assert not s[:,1].any()


def test_overlap_uses_second_finger_and_three_overlaps_fail():
    a,b=g(0,[(.1,.1),(.2,.2)],[0,200]),g(.1,[(.5,.5),(.6,.6)],[0,200])
    s=touch_states([b,a],[.05,.15,.25])
    assert s[:,0,0].tolist()==[1,1,0] and s[:,1,0].tolist()==[0,1,1]
    with pytest.raises(ValueError,match='simultaneous'):
        touch_states([a,b,g(.15,[(.3,.3),(.4,.4)],[0,50])],[0])


def test_finger_is_reused_after_lift():
    s=touch_states([g(0,[(.1,.1),(.2,.2)],[0,100]),g(.2,[(.3,.3),(.4,.4)],[0,100])],[.05,.25])
    assert s[:,0,0].tolist()==[1,1] and not s[:,1].any()
