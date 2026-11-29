import unittest

from route import heading_name, leg


class TestRoute(unittest.TestCase):
    def test_heading_names(self):
        self.assertEqual(heading_name(0), "N")
        self.assertEqual(heading_name(90), "E")
        self.assertEqual(heading_name(350), "N")

    def test_a_leg_north(self):
        self.assertEqual(leg((0, 0), (0, 5)), "N 5.0")
