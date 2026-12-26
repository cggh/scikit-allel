import numpy as np

from allel.stats.ld import windowed_r_squared


def test_single_variant_windows():
    pos = np.array([2, 12, 13])
    gn = np.array([[0, 1, 2], [0, 1, 2], [2, 1, 0]], dtype='i1')
    windows = np.array([[1, 5], [6, 10], [11, 15]])
    for percentile in (50, [25, 75]):
        result, _, counts = windowed_r_squared(
            pos, gn, windows=windows, fill=-9, percentile=percentile)
        np.testing.assert_array_equal(counts, [1, 0, 2])
        np.testing.assert_allclose(result[:2], -9)
        np.testing.assert_allclose(result[2], 1)
