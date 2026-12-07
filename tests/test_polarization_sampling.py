
import numpy as np

from spinnme.data.polarization import polarization_selection


def scene():
    rng = np.random.default_rng(42)
    stokes = rng.normal(0, .002, (41, 41, 4, 6))
    stokes[..., 0, :] = 1
    stokes[18:23, 18:23, 3, :] += .1
    y, x = np.ogrid[:41, :41]
    radius = np.hypot(x-20, y-20)/20
    return stokes, radius


def test_filter_excludes_limb_before_smoothing_and_is_scale_invariant():
    stokes, radius = scene()
    original = stokes.copy()
    mask, score, stats = polarization_selection(stokes, radius)
    np.testing.assert_array_equal(stokes, original)
    stokes[radius >= .95] = 1e8
    other, smoothed, _ = polarization_selection(stokes, radius)
    np.testing.assert_array_equal(mask, other)
    np.testing.assert_allclose(score, smoothed, equal_nan=True)
    scaled, _, _ = polarization_selection(original * 50000, radius)
    np.testing.assert_array_equal(mask, scaled)
    assert np.isnan(score[radius >= .95]).all()
    assert not mask[radius >= .95].any()
    assert abs(mask.sum()/stats['eligible_pixels'] - .1) < .002
    assert mask[20, 20]


def test_invalid_pixels_do_not_contaminate_neighbors():
    stokes, radius = scene()
    stokes[20, 20] = np.nan
    stokes[21, 20, 0] = 0
    mask, score, _ = polarization_selection(stokes, radius)
    assert np.isnan(score[20, 20]) and np.isnan(score[21, 20])
    assert not mask[20, 20] and not mask[21, 20]
    assert np.isfinite(score[20, 21])
