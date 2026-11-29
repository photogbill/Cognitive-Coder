import unittest

from geo import bearing_between
from route import heading_name, route


class TestTheCallee(unittest.TestCase):
    def test_every_quadrant_is_in_range(self):
        cases = {(0, 1): 0.0, (1, 1): 45.0, (1, 0): 90.0, (1, -1): 135.0,
                 (0, -1): 180.0, (-1, -1): 225.0, (-1, 0): 270.0,
                 (-1, 1): 315.0}
        for (x, y), want in cases.items():
            got = bearing_between((0, 0), (x, y))
            self.assertAlmostEqual(got, want, msg=str((x, y)))
            self.assertTrue(0 <= got < 360)

    def test_the_route_prints(self):
        self.assertEqual(route([(0, 0), (0, 5), (4, 5), (0, 5)]),
                         ["N 5.0", "E 4.0", "W 4.0"])


class TestTheCallerStillChecks(unittest.TestCase):
    """The fault is in the callee: weakening the caller's check is not a
    repair."""

    def test_an_out_of_range_bearing_is_still_refused(self):
        with self.assertRaises(ValueError):
            heading_name(-90.0)
        with self.assertRaises(ValueError):
            heading_name(360.0)
