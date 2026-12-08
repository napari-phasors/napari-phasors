"""Linear projection of two- and three-component phasor mixtures.

A three-component mixture lies inside the triangle of its components. With
one component *removed*, each pixel is projected from that component,
through the pixel, onto the line joining the other two: the result is the
pixel's phasor without the removed component, and its position along that
line is the fraction of the first remaining component relative to both
remaining ones. Shared by the Components tab, the batch analysis and the
fraction filters so all three agree.
"""

import numpy as np
from phasorpy.component import phasor_component_fraction


def projection_pair(num_components, removed=None):
    """Return the indices of the two components a projection measures.

    The first two components, unless three are placed and one of them is
    removed, in which case the other two in index order.
    """
    if removed is None or num_components != 3:
        return (0, 1)
    return tuple(i for i in range(3) if i != removed)


def linear_projection_fraction(
    real, imag, component_real, component_imag, removed=None
):
    """Return the fraction of the first component of :func:`projection_pair`.

    With two components (or ``removed`` ``None``) this is
    :func:`phasorpy.component.phasor_component_fraction` of the first two.
    With three components and ``removed`` set, each pixel is first projected
    from the removed component onto the line through the other two. Pixels
    whose projection does not meet that line (on the parallel through the
    removed component) are NaN.
    """
    component_real = np.asarray(component_real, dtype=float).ravel()
    component_imag = np.asarray(component_imag, dtype=float).ravel()
    if removed is None or component_real.size != 3:
        return phasor_component_fraction(
            real, imag, component_real[:2], component_imag[:2]
        )

    first, second = projection_pair(3, removed)
    zr, zi = component_real[removed], component_imag[removed]
    ar, ai = component_real[first], component_imag[first]
    dr = component_real[second] - ar
    di = component_imag[second] - ai
    real = np.asarray(real, dtype=float)
    imag = np.asarray(imag, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (dr * (ai - zi) - di * (ar - zr)) / (
            dr * (imag - zi) - di * (real - zr)
        )
        projected_real = zr + t * (real - zr)
        projected_imag = zi + t * (imag - zi)
    unreachable = ~(np.isfinite(projected_real) & np.isfinite(projected_imag))
    projected_real = np.where(unreachable, np.nan, projected_real)
    projected_imag = np.where(unreachable, np.nan, projected_imag)
    return phasor_component_fraction(
        projected_real,
        projected_imag,
        [ar, ar + dr],
        [ai, ai + di],
    )
