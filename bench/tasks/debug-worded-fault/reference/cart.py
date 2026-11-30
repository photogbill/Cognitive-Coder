"""A shopping basket: lines of (name, unit price, quantity)."""


def line_total(price, quantity):
    """What one line of the basket costs."""
    return round(price * quantity, 2)


def total(lines):
    """What the whole basket costs, to the penny."""
    return round(sum(line_total(p, q) for _name, p, q in lines), 2)
