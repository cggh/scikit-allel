import numpy as np

from allel.stats.misc import jackknife


def test_jackknife_masks():
    x = np.ma.array([1, 100, 3], mask=[False, True, False])
    _, _, estimates = jackknife(x, np.ma.mean)
    np.testing.assert_allclose(estimates, [3, 2, 1])
    _, _, paired = jackknife((x, np.zeros(3)), lambda a, b: np.ma.mean(a + b))
    np.testing.assert_allclose(paired, estimates)
    np.testing.assert_array_equal(x.mask, [False, True, False])
