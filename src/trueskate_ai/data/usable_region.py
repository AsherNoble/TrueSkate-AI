"""Where executed gestures may touch on the XR 414x896 layout (operator-approved 2026-10-28).

The coarse play rectangle, plus the left edge below the measured spin control and a strip
above the bottom navigation bar. The region knowingly overlaps some measured control
safety margins (control_hitboxes.py); the rectangle ran without control activations.
Normalized screen coordinates; y grows downward.
"""
import math
import numpy as np

RECTANGLE = (.12, .12, 1., .9)    # x0, y0, x1, y1: coarse rectangle extended down to the nav bar
LEFT_EDGE = (0., .465, .12, .9)   # below the spin control's measured lower edge
STEP = 1/896                      # one logical point


def point_is_usable(point) -> bool:
    x, y = point
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in (RECTANGLE, LEFT_EDGE))


def segment_is_usable(a, b) -> bool:
    """Every point along the straight segment, checked at one-point spacing (the region is not convex).

    Vectorised for live act latency; the sample points are the same as point-by-point checking.
    """
    n = max(1, math.ceil(math.dist(a, b)/STEP))
    i = np.arange(n+1)
    x, y = a[0]+(b[0]-a[0])*i/n, a[1]+(b[1]-a[1])*i/n
    inside = np.zeros(n+1, bool)
    for x0, y0, x1, y1 in (RECTANGLE, LEFT_EDGE):
        inside |= (x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)
    return bool(inside.all())


def path_is_usable(points) -> bool:
    points = list(points)
    return all(map(point_is_usable, points)) and all(segment_is_usable(a, b) for a, b in zip(points, points[1:]))
