import unittest

from geo import bearing_between, distance


class TestBearing(unittest.TestCase):
    def test_north(self):
        self.assertAlmostEqual(bearing_between((0, 0), (0, 3)), 0.0)

    def test_east(self):
        self.assertAlmostEqual(bearing_between((0, 0), (3, 0)), 90.0)

    def test_south(self):
        self.assertAlmostEqual(bearing_between((0, 0), (0, -3)), 180.0)

    def test_west(self):
        self.assertAlmostEqual(bearing_between((0, 0), (-3, 0)), 270.0)


class TestDistance(unittest.TestCase):
    def test_three_four_five(self):
        self.assertAlmostEqual(distance((0, 0), (3, 4)), 5.0)
