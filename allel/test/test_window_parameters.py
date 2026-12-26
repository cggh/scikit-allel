import numpy as np

from allel.stats.window import index_windows


def test_index_window_parameters():
    values = np.arange(5)
    for size, step in [(0, 1), (-1, 1), (2, -1)]:
        with np.testing.assert_raises(ValueError):
            list(index_windows(values, size, 0, None, step))
    assert list(index_windows(values, 3, 0, None, 2)) == [(0, 3), (2, 5)]
