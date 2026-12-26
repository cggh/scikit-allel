import numpy as np

from allel.stats.distance import pcoa


def test_pcoa_integer_distances():
    dist = np.array([[0, 20], [20, 0]], dtype=np.uint8)
    coords, ratios = pcoa(dist)
    np.testing.assert_allclose(np.linalg.norm(coords[0] - coords[1]), 20)
    np.testing.assert_allclose(ratios.sum(), 1)
