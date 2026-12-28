import unittest

import numpy
from sparsedat import Sparse_Data_Table


class TestExtrema(unittest.TestCase):
    def test_trailing_empty_row_and_column(self):
        table = Sparse_Data_Table()
        table.from_row_column_values([(0, 0, 7)], num_rows=2, num_columns=2)
        for axis in (0, 1):
            numpy.testing.assert_array_equal(table.min(axis), [7, 0])
            numpy.testing.assert_array_equal(table.max(axis), [7, 0])

    def test_single_entry_in_last_row(self):
        table = Sparse_Data_Table()
        table.from_row_column_values([(0, 0, 3), (1, 0, 8)], num_rows=2, num_columns=1)
        numpy.testing.assert_array_equal(table.min(1), [3, 8])
        numpy.testing.assert_array_equal(table.max(1), [3, 8])
