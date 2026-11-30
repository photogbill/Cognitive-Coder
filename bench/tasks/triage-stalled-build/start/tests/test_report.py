import unittest

from report import summary


class TestReport(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(summary([1, 2, 3, 4]), "mean 2.0")

    def test_summary_one(self):
        self.assertEqual(summary([5]), "mean 5.0")
