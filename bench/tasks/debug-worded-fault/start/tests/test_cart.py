import unittest

from cart import total


class TestCart(unittest.TestCase):
    def test_one_of_each(self):
        self.assertEqual(total([("tea", 2.00, 1), ("bun", 1.50, 1)]), 3.50)

    def test_empty(self):
        self.assertEqual(total([]), 0)
