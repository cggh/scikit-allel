import numpy as np

from allel.stats.window import position_windows, window_locations


def test_inclusive_window_end():
    pos = np.arange(1, 5)
    windows = position_windows(pos, 1, None, None, None)
    np.testing.assert_array_equal(windows, [[1, 1], [2, 2], [3, 3], [4, 4]])
    np.testing.assert_array_equal(np.diff(window_locations(pos, windows), axis=1),
                                  np.ones((4, 1)))
    single = position_windows(pos, 10, 4, 4, None)
    np.testing.assert_array_equal(single, [[4, 4]])
