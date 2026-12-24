"""The fast histograms must return exactly what NumPy and SciPy return."""

from unittest.mock import patch

import numpy as np
import pytest
from scipy.stats import binned_statistic_2d

from napari_phasors import _binning
from napari_phasors._binning import (
    bin_indices,
    binned_median_2d,
    digitize,
    histogram2d,
)


def _samples(rng, size, dtype=np.float64):
    """Return a cloud of samples with some values repeated."""
    x = rng.normal(0.4, 0.2, size)
    x[::7] = np.round(x[::7], 1)
    return x.astype(dtype)


def _assert_identical(got, want):
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("dtypes", [("f8", "f8"), ("f4", "f4"), ("f8", "f4")])
@pytest.mark.parametrize("bins", [1, 150, (40, 75)])
@pytest.mark.parametrize("limits", [None, [[0, 1], [0.1, 0.6]]])
def test_histogram2d_matches_numpy(dtypes, bins, limits):
    """Counts, edges and types equal NumPy's, without falling back to it."""
    rng = np.random.default_rng(0)
    for size in (1, 100, 5000):
        x, y = (_samples(rng, size, dtype) for dtype in dtypes)
        want = np.histogram2d(x, y, bins=bins, range=limits)
        with patch.object(np, "histogram2d", side_effect=AssertionError):
            got = histogram2d(x, y, bins, limits)
        _assert_identical(got, want)


def test_histogram2d_spans_several_blocks():
    """Samples are counted once each when they fill more than one block."""
    rng = np.random.default_rng(1)
    x, y = (_samples(rng, _binning.BLOCK_SIZE * 2 + 5) for _ in range(2))
    _assert_identical(histogram2d(x, y, 150), np.histogram2d(x, y, 150))


@pytest.mark.parametrize("n_bins", [3, 10, 49, 150, 1000])
def test_samples_on_the_edges_match_numpy(n_bins):
    """Rounding never moves a sample lying on, or next to, a bin edge."""
    edges = np.linspace(-0.1, 1.1, n_bins + 1)
    x = np.concatenate(
        [edges, np.nextafter(edges, -9), np.nextafter(edges, 9), [np.nan]]
    )
    y = x[::-1]
    _assert_identical(
        histogram2d(x, y, [edges, edges]),
        np.histogram2d(x, y, bins=[edges, edges]),
    )
    index, inside = bin_indices(x, edges)
    counts = np.bincount(index[inside], minlength=n_bins)
    np.testing.assert_array_equal(counts, np.histogram(x, edges)[0])
    outside = np.array([-9.0, 9.0, -np.inf, np.inf])
    for values in (x, x.astype(np.float32), outside):
        _assert_identical(
            [digitize(values, edges)], [np.digitize(values, edges)]
        )


def test_unusual_input_is_left_to_numpy():
    """Uneven edges, integers and errors all behave as they do in NumPy."""
    rng = np.random.default_rng(2)
    x, y = _samples(rng, 300), _samples(rng, 300)
    uneven = np.array([0.0, 0.01, 0.5, 1.0])
    _assert_identical(
        histogram2d(x, y, [uneven, uneven]),
        np.histogram2d(x, y, bins=[uneven, uneven]),
    )
    index, inside = bin_indices(x, uneven)
    np.testing.assert_array_equal(
        np.bincount(index[inside], minlength=3), np.histogram(x, uneven)[0]
    )
    counts = np.arange(10)
    _assert_identical(
        histogram2d(counts, counts, 5), np.histogram2d(counts, counts, 5)
    )
    _assert_identical(
        histogram2d(x[:0], y[:0], 5), np.histogram2d(x[:0], y[:0], 5)
    )
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            histogram2d(np.array([0.0, bad]), np.zeros(2), 5)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("n_bins", [1, 12, 60])
def test_binned_median_matches_scipy(dtype, n_bins):
    """Medians equal SciPy's, for full, small and empty bins alike."""
    rng = np.random.default_rng(3)
    for size in (1, 50, 4000):
        x, y = _samples(rng, size, dtype), _samples(rng, size, dtype)
        values = _samples(rng, size)
        values[::11] = np.nan
        _, x_edges, y_edges = np.histogram2d(x, y, bins=n_bins)
        for edges in (
            [x_edges, y_edges],
            [np.linspace(0.2, 0.6, n_bins + 1)] * 2,
        ):
            want = binned_statistic_2d(
                x, y, values, statistic="median", bins=edges
            ).statistic
            got = binned_median_2d(x, y, values, edges)
            _assert_identical([got], [want])


def test_binned_median_last_edge_matches_scipy():
    """SciPy keeps samples that exceed the last edge by a rounding error."""
    edges = np.linspace(0, 1, 11)
    x = np.array([1.0, 1 + 1e-12, 1 + 1e-9, 1 + 1e-3, 0.95])
    y = np.full(5, 0.5)
    values = np.arange(5.0)
    want = binned_statistic_2d(
        x, y, values, statistic="median", bins=[edges, edges]
    ).statistic
    _assert_identical([binned_median_2d(x, y, values, [edges, edges])], [want])
    assert want[-1, 5] == 1.5


def test_binned_median_leaves_integers_to_scipy():
    """Coordinates that are not floats take SciPy's own path."""
    x = np.arange(6)
    edges = [np.linspace(0, 5, 4)] * 2
    want = binned_statistic_2d(x, x, x, statistic="median", bins=edges)
    _assert_identical([binned_median_2d(x, x, x, edges)], [want.statistic])
