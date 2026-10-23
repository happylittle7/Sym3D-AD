import numpy as np
import pytest
from sym3dad.symmetry import normalize, pca_frame, per_axis_distances, symmetry_score


def test_distances_match_independent_brute_force():
    rng = np.random.default_rng(7)
    xyz = rng.normal(size=(43, 3)) * [3, 2, 1]
    aligned = pca_frame(xyz)
    expected = []
    for a in range(3):
        mirrored = aligned.copy()
        mirrored[:, a] *= -1
        expected.append(np.linalg.norm(mirrored[:, None] - aligned[None], axis=2).min(1))
    np.testing.assert_allclose(per_axis_distances(xyz), np.column_stack(expected), atol=1e-12)


def test_rigid_motion_and_point_permutation():
    rng = np.random.default_rng(23)
    xyz = rng.normal(size=(61, 3)) * [4, 2, 1]
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    order = rng.permutation(len(xyz))
    np.testing.assert_allclose(symmetry_score((xyz @ q + [30, -10, 5])[order]),
                               symmetry_score(xyz)[order], atol=1e-12)


def test_reflected_shape_has_zero_score():
    # Full sign symmetry with distinct PCA eigenvalues.
    import itertools
    xyz = np.array(list(itertools.product([-3., 3.], [-2., 2.], [-1., 1.])))
    np.testing.assert_allclose(symmetry_score(xyz), 0, atol=1e-12)


@pytest.mark.parametrize("xyz", [np.zeros((2, 3)), np.ones((4, 2)), np.full((5, 3), np.nan)])
def test_invalid_cloud_fails(xyz):
    with pytest.raises(ValueError):
        symmetry_score(xyz)


def test_normalization_unit_ball_and_no_mutation():
    xyz = np.array([[2., 3, 4], [3, 2, 7], [8, 4, 3]])
    original = xyz.copy()
    normalized = normalize(xyz)
    np.testing.assert_array_equal(xyz, original)
    np.testing.assert_allclose(normalized.mean(0), 0, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1).max(), 1)
