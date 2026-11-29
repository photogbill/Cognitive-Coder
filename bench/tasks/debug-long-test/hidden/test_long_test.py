import unittest

from inventory import Inventory


def shop():
    inv = Inventory()
    for name, qty in (("tea", 2), ("bread", 9), ("jam", 1), ("cake", 3)):
        inv.add(name, qty, 1.0)
    return inv


class TestLowStock(unittest.TestCase):
    def test_in_name_order(self):
        self.assertEqual(shop().low_stock(4), ["cake", "jam", "tea"])

    def test_none_and_all(self):
        self.assertEqual(shop().low_stock(1), [])
        self.assertEqual(shop().low_stock(100),
                         ["bread", "cake", "jam", "tea"])

    def test_a_list(self):
        self.assertIsInstance(shop().low_stock(4), list)


class TestTheRestIsUntouched(unittest.TestCase):
    def test_value_and_remove(self):
        inv = shop()
        self.assertEqual(inv.value(), 15.0)
        inv.remove("bread", 4)
        self.assertEqual(inv.items["bread"], (5, 1.0))
        with self.assertRaises(ValueError):
            inv.remove("jam", 2)
