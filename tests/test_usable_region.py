import math
import random
from trueskate_ai.data.usable_region import STEP, point_is_usable, segment_is_usable


def pointwise(a, b):
    n = max(1, math.ceil(math.dist(a, b)/STEP))
    return all(point_is_usable((a[0]+(b[0]-a[0])*i/n, a[1]+(b[1]-a[1])*i/n)) for i in range(n+1))


def test_vectorised_segment_check_matches_pointwise_sampling():
    rng = random.Random(0)
    edges = (0., .12, .465, .9, 1.)
    for _ in range(3000):
        a, b = ((rng.choice(edges) if rng.random() < .2 else rng.uniform(-.05, 1.05),
                 rng.choice(edges) if rng.random() < .2 else rng.uniform(-.05, 1.05)) for _ in range(2))
        assert segment_is_usable(a, b) == pointwise(a, b)


def test_segment_cutting_the_inner_corner_is_rejected():
    # Both ends usable, but the segment crosses the spin control above the left edge.
    assert point_is_usable((.05, .5)) and point_is_usable((.5, .13))
    assert not segment_is_usable((.05, .5), (.5, .13))
