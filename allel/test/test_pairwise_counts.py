import numpy as np

from allel.stats.diversity import (
    mean_pairwise_difference,
    mean_pairwise_difference_between,
)


def test_pairwise_counts_before_reduction():
    for dtype, n in [(np.int16, 200), (np.int32, 50000), (np.uint8, 100)]:
        counts = np.array([[n, 0], [n // 2, n // 2]], dtype=dtype)
        totals = np.array([n, n], dtype=dtype)
        for an in (None, totals):
            within = mean_pairwise_difference(counts, an)
            between = mean_pairwise_difference_between(counts, counts, an, an)
            np.testing.assert_allclose(within, [0, n / (2 * (n - 1))])
            np.testing.assert_allclose(between, [0, 0.5])
