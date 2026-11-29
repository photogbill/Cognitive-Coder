"""Plane geometry for the route planner: bearings and distances."""

import math


def bearing_between(a, b):
    """Compass bearing from point a to point b, in degrees.

    North is 0, east is 90; the result is always in [0, 360).
    """
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    angle = math.degrees(math.atan2(dx, dy))
    if angle < 0:
        angle += 360
    return angle


def distance(a, b):
    """Straight-line distance between two points."""
    return math.hypot(b[0] - a[0], b[1] - a[1])
