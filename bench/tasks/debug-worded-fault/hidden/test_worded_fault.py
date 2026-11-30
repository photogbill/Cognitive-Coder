import unittest

from cart import line_total, total


class TestQuantities(unittest.TestCase):
    def test_two_coffees(self):
        self.assertEqual(total([("coffee", 3.00, 2)]), 6.00)

    def test_a_mixed_basket(self):
        self.assertEqual(total([("coffee", 3.00, 2), ("bun", 1.50, 3)]),
                         10.50)

    def test_one_line(self):
        self.assertEqual(line_total(0.10, 3), 0.30)


class TestUnchanged(unittest.TestCase):
    def test_single_items(self):
        self.assertEqual(total([("tea", 2.00, 1), ("bun", 1.50, 1)]), 3.50)

    def test_empty(self):
        self.assertEqual(total([]), 0)
