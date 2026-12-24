"""Fast 2D histograms that return exactly what NumPy and SciPy return.

:func:`numpy.histogram2d` finds the bin of every sample with a binary search.
The bins drawn by this plugin are evenly spaced, so the bin can be computed
instead, which is several times faster on megapixel images.

The computed bin is only a first guess: every sample is compared with the
edges of that bin and moved to the neighbouring one when rounding put it on
the wrong side, so the counts are identical to NumPy's. Edges the shortcut
cannot be proven exact for are handed to NumPy.
"""

import numpy as np
from scipy.stats import binned_statistic_2d

__all__ = ["bin_indices", "binned_median_2d", "digitize", "histogram2d"]

#: Samples processed at a time, small enough for the scratch arrays to stay in
#: the CPU cache.
BLOCK_SIZE = 1 << 16


def _is_exact_float(array):
    """Return whether *array* converts to float64 without rounding."""
    return array.dtype.kind == "f" and array.dtype.itemsize <= 8


def _uniform_scale(edges):
    """Return the bins-per-unit factor of *edges*, or None.

    None means that the shortcut may not find the right bin for these edges.

    The first guess for a sample ``x`` is ``trunc((x - edges[0]) * scale)``.
    Rounding never reverses the order of two results, so the guess never
    decreases with ``x``. Checking that each edge is guessed as its own bin or
    the one below it therefore bounds the error to one bin for every sample
    between two edges, and one bin is what :func:`_locate` corrects.
    """
    n_bins = len(edges) - 1
    if n_bins < 1 or not np.all(np.isfinite(edges)):
        return None
    if not np.all(edges[1:] > edges[:-1]):
        return None
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scale = n_bins / (edges[-1] - edges[0])
        guess = (edges - edges[0]) * scale
    if not np.isfinite(scale) or not np.all(np.isfinite(guess)):
        return None
    error = guess.astype(np.intp) - np.arange(n_bins + 1)
    if np.any(error < -1) or np.any(error > 0):
        return None
    return scale


def _locate(values, edges, scale):
    """Return the bin of each of *values*, which all lie within *edges*."""
    last = len(edges) - 2
    index = ((values - edges[0]) * scale).astype(np.intp)
    np.minimum(index, last, out=index)
    index -= values < edges[index]
    index += (values >= edges[index + 1]) & (index < last)
    return index


def bin_indices(values, edges):
    """Return the bin each value falls in, and which values are in any bin.

    Follows the convention of :func:`numpy.histogram`: a bin holds its lower
    edge, and the last bin holds its upper edge too.

    Parameters
    ----------
    values : numpy.ndarray
        1-D array of samples. NaN is in no bin.
    edges : numpy.ndarray
        Increasing bin edges.

    Returns
    -------
    index : numpy.ndarray
        Bin of each value, meaningless where *inside* is False.
    inside : numpy.ndarray
        Whether each value lies between the first and the last edge.
    """
    values = np.asarray(values)
    edges = np.asarray(edges)
    inside = (values >= edges[0]) & (values <= edges[-1])

    if _is_exact_float(values) and _is_exact_float(edges):
        exact_edges = edges.astype(np.float64)
        scale = _uniform_scale(exact_edges)
        if scale is not None:
            index = np.zeros(len(values), dtype=np.intp)
            for start in range(0, len(values), BLOCK_SIZE):
                block = slice(start, start + BLOCK_SIZE)
                index[block] = _locate(
                    np.where(
                        inside[block], values[block], exact_edges[0]
                    ).astype(np.float64),
                    exact_edges,
                    scale,
                )
            return index, inside

    index = np.searchsorted(edges, values, side="right") - 1
    index[values == edges[-1]] = len(edges) - 2
    return index, inside


def digitize(values, edges):
    """Return the same result as :func:`numpy.digitize`, faster.

    Unlike in :func:`bin_indices`, a value equal to the last edge is beyond
    the last bin.

    Parameters
    ----------
    values : numpy.ndarray
        1-D array of samples.
    edges : numpy.ndarray
        Increasing bin edges.
    """
    values = np.asarray(values)
    index, _inside = bin_indices(values, edges)
    index += 1
    index[values < edges[0]] = 0
    # Written so that NaN, which NumPy sorts last, is included.
    index[~(values < edges[-1])] = len(edges)
    return index


def _outer_edges(values, limits):
    """Return the ``(first, last)`` edge NumPy uses, or None if it raises."""
    if limits is None:
        if len(values) == 0:
            return None
        first, last = values.min(), values.max()
    else:
        first, last = limits
    if not (np.isfinite(first) and np.isfinite(last)) or first > last:
        return None
    if first == last:
        first, last = first - 0.5, last + 0.5
    return first, last


def _resolve_edges(values, bins, limits):
    """Return the edges NumPy uses for one axis, or None to leave it to it."""
    if np.ndim(bins) == 1:
        edges = np.asarray(bins)
        return edges if _is_exact_float(edges) and len(edges) > 1 else None
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        return None
    outer = _outer_edges(values, limits)
    if outer is None:
        return None
    return np.linspace(*outer, int(bins) + 1)


def histogram2d(x, y, bins, range=None):  # noqa: A002
    """Return the same result as :func:`numpy.histogram2d`, faster.

    Parameters
    ----------
    x, y : numpy.ndarray
        Coordinates of the samples.
    bins : int or pair
        Number of bins for both axes, or one entry per axis: either the number
        of bins or the array of bin edges.
    range : sequence, optional
        ``[[xmin, xmax], [ymin, ymax]]``. By default, the extent of the data.

    Returns
    -------
    counts, x_edges, y_edges : numpy.ndarray
        As returned by :func:`numpy.histogram2d`.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    result = _histogram2d_uniform(x, y, bins, range)
    if result is None:
        return np.histogram2d(x, y, bins=bins, range=range)
    return result


def _histogram2d_uniform(x, y, bins, limits):
    """Return the histogram of evenly spaced bins, or None if it cannot."""
    if x.ndim != 1 or x.shape != y.shape:
        return None
    if not (_is_exact_float(x) and _is_exact_float(y)):
        return None
    # NumPy stacks both coordinates into one array before it derives the
    # edges, so the edges have the type the two have in common.
    dtype = np.result_type(x, y)
    x = x.astype(dtype, copy=False)
    y = y.astype(dtype, copy=False)

    if isinstance(bins, (int, np.integer)):
        x_bins = y_bins = bins
    elif isinstance(bins, (tuple, list)) and len(bins) == 2:
        x_bins, y_bins = bins
    else:
        return None
    x_limits, y_limits = (None, None) if limits is None else limits
    x_edges = _resolve_edges(x, x_bins, x_limits)
    y_edges = _resolve_edges(y, y_bins, y_limits)
    if x_edges is None or y_edges is None:
        return None

    exact_x = x_edges.astype(np.float64)
    exact_y = y_edges.astype(np.float64)
    x_scale = _uniform_scale(exact_x)
    y_scale = _uniform_scale(exact_y)
    if x_scale is None or y_scale is None:
        return None

    nx = len(x_edges) - 1
    ny = len(y_edges) - 1
    counts = np.zeros(nx * ny, dtype=np.intp)
    # Counting costs a pass over the bins per block, so a fine grid gets
    # larger blocks.
    block_size = max(BLOCK_SIZE, nx * ny)
    for start in range(0, len(x), block_size):
        x_block = x[start : start + block_size].astype(np.float64)
        y_block = y[start : start + block_size].astype(np.float64)
        inside = (
            (x_block >= exact_x[0])
            & (x_block <= exact_x[-1])
            & (y_block >= exact_y[0])
            & (y_block <= exact_y[-1])
        )
        if not inside.all():
            x_block = x_block[inside]
            y_block = y_block[inside]
        index = _locate(x_block, exact_x, x_scale)
        index *= ny
        index += _locate(y_block, exact_y, y_scale)
        counts += np.bincount(index, minlength=nx * ny)
    return counts.reshape(nx, ny).astype(float), x_edges, y_edges


def _median_bins(samples, edges):
    """Return the bin of each sample as SciPy assigns them, -1 for none.

    SciPy counts samples above the last edge into the last bin as long as
    they are equal to that edge after rounding.
    """
    index, inside = bin_indices(samples, edges)
    index[~inside] = -1
    above = np.flatnonzero(samples > edges[-1])
    if above.size:
        decimals = int(-np.log10(np.diff(edges).min())) + 6
        on_edge = np.around(samples[above], decimals) == np.around(
            edges[-1], decimals
        )
        index[above[on_edge]] = len(edges) - 2
    return index


def binned_median_2d(x, y, values, edges):
    """Return the median of the *values* in each bin, NaN for empty bins.

    Returns the same as :func:`scipy.stats.binned_statistic_2d` with
    ``statistic="median"``, faster.

    Parameters
    ----------
    x, y : numpy.ndarray
        Finite coordinates of the samples.
    values : numpy.ndarray
        Value of each sample.
    edges : pair of numpy.ndarray
        Bin edges along x and y.

    Returns
    -------
    numpy.ndarray
        Medians, of shape ``(len(x_edges) - 1, len(y_edges) - 1)``.
    """
    x, y, values = np.asarray(x), np.asarray(y), np.asarray(values)
    # SciPy compares the samples with edges of their own precision.
    dtype = np.result_type(x, y)
    x_edges, y_edges = (np.asarray(e, dtype=dtype) for e in edges)
    shape = len(x_edges) - 1, len(y_edges) - 1
    if (
        x.ndim != 1
        or not x.shape == y.shape == values.shape
        or not all(_is_exact_float(a) for a in (x, y, values))
        or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)))
        or not 0 < min(shape) <= max(shape) <= np.iinfo(np.uint16).max
        or not (np.all(np.diff(x_edges) > 0) and np.all(np.diff(y_edges) > 0))
    ):
        return binned_statistic_2d(
            x, y, values, statistic="median", bins=list(edges)
        ).statistic

    row = _median_bins(x.astype(dtype, copy=False), x_edges)
    column = _median_bins(y.astype(dtype, copy=False), y_edges)
    inside = (row >= 0) & (column >= 0)
    # NumPy sorts 16-bit integers in linear time.
    row = row[inside].astype(np.uint16)
    column = column[inside].astype(np.uint16)
    values = values[inside]

    result = np.full(shape, np.nan)
    if not values.size:
        return result
    # Sort by bin, and by value within each bin.
    order = np.argsort(values)
    order = order[np.lexsort((column[order], row[order]))]
    row, column, values = row[order], column[order], values[order]
    changes = (row[1:] != row[:-1]) | (column[1:] != column[:-1])
    start = np.concatenate(([0], np.flatnonzero(changes) + 1))
    count = np.diff(start, append=len(values))
    lower = values[start + (count - 1) // 2]
    upper = values[start + count // 2]
    result[row[start], column[start]] = (lower + upper) / 2
    return result
