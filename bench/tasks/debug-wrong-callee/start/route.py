"""Turns a list of waypoints into legs a person can read."""

from geo import bearing_between, distance

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def heading_name(bearing):
    """The compass point nearest a bearing in [0, 360)."""
    if not 0 <= bearing < 360:
        raise ValueError(f"bearing {bearing} is outside [0, 360)")
    return COMPASS[int((bearing + 22.5) // 45) % 8]


def leg(a, b):
    """One leg: its heading and its length."""
    return f"{heading_name(bearing_between(a, b))} {distance(a, b):.1f}"


def route(points):
    return [leg(a, b) for a, b in zip(points, points[1:])]
