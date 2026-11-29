"""Tests for the shop's inventory."""
import os
import unittest

from inventory import Inventory

PRICES = {"tea": 3.50, "cake": 4.00, "jam": 2.25, "bread": 1.80}
RESTOCK = [("tea", 5), ("jam", 2), ("cake", 1)]


def stocked(qty=10):
    inv = Inventory()
    for name, price in PRICES.items():
        inv.add(name, qty, price)
    return inv


class TestAdding(unittest.TestCase):
    def test_add_new(self):
        inv = Inventory()
        inv.add("tea", 2, 3.50)
        self.assertEqual(inv.items["tea"], (2, 3.50))

    def test_add_again_keeps_the_newest_price(self):
        inv = Inventory()
        inv.add("tea", 2, 3.50)
        inv.add("tea", 3, 3.75)
        self.assertEqual(inv.items["tea"], (5, 3.75))

    def test_restock(self):
        inv = stocked(0)
        for name, qty in RESTOCK:
            inv.add(name, qty, PRICES[name])
        self.assertEqual(inv.items["tea"][0], 5)


class TestRemoving(unittest.TestCase):
    def setUp(self):
        self.inv = stocked()

    def test_remove_some(self):
        self.inv.remove("tea", 4)
        self.assertEqual(self.inv.items["tea"][0], 6)

    def test_remove_too_many(self):
        with self.assertRaises(ValueError):
            self.inv.remove("tea", 11)


class TestReports(unittest.TestCase):
    def test_value(self):
        self.assertEqual(stocked().value(), 115.5)

    def test_low_stock_report(self):
        inv = stocked()
        report_dir = os.path.dirname(os.path.abspath(__file__))
        self.assertTrue(os.path.isdir(report_dir))
        inv.remove("tea", 8)
        inv.remove("cake", 3)
        total = inv.value()
        self.assertGreater(total, 0)
        inv.remove("jam", 9)
        names = inv.low_stock(5)
        self.assertEqual(len(names), 2)
        self.assertEqual(names, ["jam", "tea"])
        self.assertEqual(inv.low_stock(1), [])

    def test_nothing_low(self):
        self.assertEqual(stocked().low_stock(3), [])


if __name__ == "__main__":
    unittest.main()
