import numpy as np

from allel.stats.window import per_base


def test_per_base_lists():
    windows = [[1, 2], [3, 6]]
    values, sizes = per_base([3, 8], windows)
    np.testing.assert_allclose(values, [1.5, 2])
    np.testing.assert_array_equal(sizes, [2, 4])
    matrix, _ = per_base([[3, 4], [8, 4]], windows)
    np.testing.assert_allclose(matrix, [[1.5, 2], [2, 1]])
