"""A small shop's stock: quantities, prices and what is running low."""


class Inventory:
    def __init__(self):
        self.items = {}

    def add(self, name, qty, price):
        """Add stock; the newest price wins."""
        have = self.items.get(name, (0, price))[0]
        self.items[name] = (have + qty, price)

    def remove(self, name, qty):
        have, price = self.items[name]
        if qty > have:
            raise ValueError(f"only {have} {name} in stock")
        self.items[name] = (have - qty, price)

    def value(self):
        """What the whole stock is worth."""
        return round(sum(q * p for q, p in self.items.values()), 2)

    def low_stock(self, limit):
        """The names with fewer than `limit` in stock, in name order."""
        return sorted(n for n, (q, _p) in self.items.items() if q < limit)
