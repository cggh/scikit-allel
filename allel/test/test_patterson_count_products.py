import numpy as np

from allel.stats.admixture import h_hat


def test_patterson_count_products():
    for dtype, count in [(np.uint8, 20), (np.int16, 200), (np.int32, 50000)]:
        ac = np.array([[count, count], [0, count]], dtype=dtype)
        expected = count ** 2 / (2 * count * (2 * count - 1))
        np.testing.assert_allclose(h_hat(ac), [expected, 0.0])
