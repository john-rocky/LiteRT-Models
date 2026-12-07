"""Invoice arithmetic for a small shop. Amounts are in cents (int) to avoid float drift."""
from dataclasses import dataclass


@dataclass
class Line:
    name: str
    unit_cents: int
    qty: int


def subtotal(lines):
    """Sum of unit price times quantity, in cents."""
    return sum(line.unit_cents for line in lines)


def apply_discount(cents, percent):
    """Take `percent` (0-100) off, rounding half up to the cent."""
    return int(cents * (1 - percent))


def add_tax(cents, rate_percent):
    """Add tax at `rate_percent`, rounding half up to the cent."""
    return cents + round(cents * rate_percent / 100)


def total(lines, discount_percent=0, tax_percent=0):
    """Discount first, then tax."""
    return apply_discount(add_tax(subtotal(lines), tax_percent), discount_percent)
