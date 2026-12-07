import unittest

from invoice import Line, subtotal, apply_discount, add_tax, total


class InvoiceTest(unittest.TestCase):
    def test_subtotal_counts_quantity(self):
        lines = [Line("pen", 150, 4), Line("pad", 325, 2)]
        self.assertEqual(subtotal(lines), 1250)

    def test_discount_is_a_percentage(self):
        self.assertEqual(apply_discount(1000, 10), 900)

    def test_discount_rounds_half_up(self):
        self.assertEqual(apply_discount(1005, 50), 503)

    def test_tax_rounds_half_up(self):
        self.assertEqual(add_tax(250, 10), 275)
        self.assertEqual(add_tax(5, 10), 6)

    def test_total_discounts_before_tax(self):
        lines = [Line("lamp", 2000, 1)]
        self.assertEqual(total(lines, discount_percent=25, tax_percent=8), 1620)


if __name__ == "__main__":
    unittest.main()
