import numpy as np
import pytest

from trueskate_ai.collection.trail_glow import first_visible_glow, patch_warmth


def test_forward_confirmation_recovers_one_frame_at_origin_for_a_moving_sweep():
    # Stock sweep: 12 pt origin patch only clears on the first native frame.
    origin=(.29,.48)
    pts=np.r_[np.arange(10)/60, .173]
    def score(frame, xy):
        if np.allclose(xy,origin):
            return {8:10.37,9:5.00}.get(frame,0.)
        assert xy == pytest.approx((.29+.5/.4*(pts[9]-pts[8]),.48))
        return 28.85 if frame==9 else 0.
    found=first_visible_glow(pts,8,11,[0,400],[.29,.79],[.48,.48],score)
    assert (found.frame,found.previous_pts_s,found.first_pts_s,found.confirmation)==(8,pts[7],pts[8],'forward')


def test_fast_curve_can_confirm_at_origin_even_when_forward_patch_is_blank():
    pts=np.arange(12)/60
    def score(frame, xy):
        return 8. if frame in (9,10) and xy==(.3,.5) else 0.
    found=first_visible_glow(pts,8,12,[0,15,103],[.3,.35,.67],[.5,.48,.4],score)
    assert (found.frame,found.confirmation)==(9,'origin')


def test_forward_patch_needs_its_own_baseline_and_an_origin_crossing():
    pts=np.arange(10)/60
    for value_at_origin in (0.,10.):
        def score(frame,xy):
            if xy==(.4,.7):return value_at_origin if frame==8 else 0.
            return 103. if frame==9 else 100.
        assert first_visible_glow(pts,8,10,[0,50],[.4,.5],[.7,.8],score) is None


def test_patch_uses_logical_pixel_ring_and_signed_channel_difference():
    image=np.zeros((100,100,3),np.uint8)
    image[:,:,0]=15
    yy,xx=np.ogrid[:100,:100]
    image[:,:,2][(xx-50)**2+(yy-50)**2<12**2]=40
    assert patch_warmth(image,(.5,.5))==40.
    assert patch_warmth(image,(0.,0.))==0.
