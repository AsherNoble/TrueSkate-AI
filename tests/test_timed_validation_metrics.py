import numpy as np

from trueskate_ai.model1.timed_metrics import ContactBreakdown, layouts, overlap_identity
from trueskate_ai.model1.timed_training import score_episode


def contact(k, positions, up=20_000):
    samples = [[t, x, .5] for t, x in positions]
    return dict(track=k, down_us=samples[0][0], up_us=up, samples=samples, lift_xy=samples[-1][1:])


def references(contacts):
    return dict(roles_known=[True, True], tracks_known=[True]*3, contacts=contacts)


def test_scoring_breakdown_shows_flicks_misses_spin_and_concurrent_layouts():
    left = contact(0, [(0,.2), (4_000,.4)])
    right = contact(1, [(2_000,.8)], up=14_000)
    right["up_interval_us"] = [13_000, 17_000]
    spin = contact(2, [(6_000,.1)], up=10_000)
    truth = references([left,right,spin])
    assert layouts(left,truth["contacts"]) == {"index","index+middle","index+middle+spin"}
    assert layouts(spin,truth["contacts"]) == {"index+middle+spin"}
    matched = {}
    counts, _, _ = score_episode(truth,[left,spin],0,22_000,contact_results=matched)
    assert counts.tolist() == [3,2,2,2,0]
    data = ContactBreakdown()
    data.add(dict(park="Workshop",deck="A"),truth,[left,spin],np.arange(0,22_000,2_000),
             matched,np.array([0,16_667]))
    report=data.report()["reference_contact_breakdown"]
    assert report["speed"]["peak_over_4_units_per_s"]["strict_pass"] == 1
    assert report["speed"]["stationary"]["missed"] == 1
    assert report["speed"]["stationary"]["frame_order_ambiguous_down_lift"] == [0,1]
    assert report["speed"]["spin"]["p90_down_us_lift_us_xy"] == [0.,0.,0.]
    assert report["layout"]["index+middle+spin"]["reference"] == 3
    assert report["park"]["Workshop"]["reference"] == report["deck"]["A"]["reference"] == 3


def test_swap_requires_two_identifiable_paths_and_continuous_contacts():
    a = contact(0,[(0,.2),(6_000,.5),(8_000,.8)])
    b = contact(1,[(0,.8),(6_000,.5),(8_000,.2)])
    truth = references([a,b])
    # Predictions follow anatomical identity, meet, then reverse.
    p = contact(0,[(0,.2),(6_000,.5),(8_000,.2)])
    q = contact(1,[(0,.8),(6_000,.5),(8_000,.8)])
    ticks = np.arange(0,20_000,2_000)
    counts = overlap_identity(truth,[p,q],ticks)
    assert counts["identifiable_bins"] == 9
    assert counts["reversed_bins"] == 6
    assert counts["assignment_changes_within_overlap"] == 1
    # A new down across the crossing is a new prediction, even between two query ticks.
    head = contact(1,[(0,.8),(6_000,.5)],up=7_100)
    tail = contact(1,[(7_300,.8)])
    assert overlap_identity(truth,[p,head,tail],ticks)["assignment_changes_within_overlap"] == 0
    truth["roles_known"]=[False,False]
    assert not overlap_identity(truth,[p,q],ticks)
