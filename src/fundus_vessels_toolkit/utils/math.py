import itertools
from typing import Dict, Literal, Tuple, overload

import numpy as np
import numpy.typing as npt
from glakit.geometry import PointArray, PointArrayLike, as_points
from glakit.typing import Float1DArrayLike, Float3DArray, Int1DArray, IntPairArray, as_float_1d
from scipy.special import expit


def curve_length(curve: PointArray | IntPairArray) -> float:
    """
    Compute the length of a curve.

    Parameters
    ----------
    curve : PointArray | IntPair
        The curve as an array of shape (N, 2) or a pair of arrays of shape (N,).

    Returns
    -------
    float
        The length of the curve.
    """
    return np.sum(np.linalg.norm(np.diff(curve, axis=0), axis=-1))


def ensure_superior_multiple(x, m=32):
    """
    Return y such that y >= x and y is a multiple of m.
    """
    return m - (x - 1) % m + x - 1


def lerp(a, b, t):
    """
    Linear interpolation between a and b with factor t.
    """
    return a + (b - a) * t


def gaussian(x, sigma):
    return np.exp(-(x**2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))


def gaussian_filter1d(x, sigma, integrate=False):
    from scipy.signal import convolve

    t = np.arange(-sigma * 3, sigma * 3 + 1)
    kernel = gaussian(t, sigma)
    kernel = kernel / kernel.sum()
    return convolve(x, kernel, mode="same")


def gaussian_kernel2d(sigma, size=None, normalize=True):
    if size is None:
        size = int(ensure_superior_multiple(sigma * 6, 2) + 1)
    elif size % 2 == 0:
        size += 1
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    if normalize:
        kernel = kernel / kernel.sum()
    return kernel


def angle_diff(a, b, degrees=False):
    """
    Return the difference between angles a and b in the range [-pi, pi].
    """
    diff = a - b
    if degrees:
        return (diff + 180) % 360 - 180
    else:
        return (diff + np.pi) % (2 * np.pi) - np.pi


def quantized_higher(x: npt.NDArray[np.float64], threshold: float, medfilt_size: int = 5):
    from scipy.signal import medfilt

    if len(x) <= 1:
        return np.array([])

    x_quant = (x > threshold) * 1

    if all(x_quant == 0):
        return np.array([])
    elif all(x_quant == 1):
        return np.array([len(x_quant) // 2])

    if len(x) > medfilt_size:
        x_quant = medfilt(x_quant * 1, medfilt_size)

    x_change = np.argwhere(np.diff(x_quant) != 0).flatten() + 1
    roots = []
    for i0, i1 in itertools.pairwise([0] + list(x_change) + [len(x_quant) - 1]):
        if i0 == i1 and i0 != len(x_quant) - 1:
            continue
        if x_quant[i0] == 1:
            roots.append((i1 + i0) // 2)

    return np.array(roots).astype(int)


def quantified_roots(
    x: Float1DArrayLike, threshold: float = 0, percentil_threshold: bool = False, medfilt_size: int = 5
) -> Int1DArray:
    """Find the roots of a noisy signal.

    Below ``-threshold`` the signal values are considered negative, above ``threshold`` they are considered positive, in between they are considered zero.
    The returned roots are the indices where the signal changes from negative to positive or vice versa, or the indices at the middle of the intervals where the signal is zero.

    Parameters
    ----------
    x : npt.NDArray[np.float64]
        The signal to analyze.

    threshold : int, optional
        The threshold to consider the signal as positive or negative, by default 0
        If ``percentil_threshold`` is True, the threshold is ``np.percentile(np.abs(x), threshold * 100)``.

    percentil_threshold : bool, optional
        If True, the threshold is a percentile of the absolute values of the signal, by default False.

    medfilt_size : int, optional
        The size of the median filter to apply to the quantified signal, by default 5.

    Returns
    -------
    np.ndarray
        The indices of the roots.
    """  # noqa: E501
    from scipy.signal import medfilt

    x = as_float_1d(x)
    if len(x) <= 1:
        return np.array([], dtype=int)

    if percentil_threshold:
        threshold = np.percentile(np.abs(x), threshold * 100)

    x_quant = np.digitize(x, [-threshold, threshold]) - 1
    if len(x) > medfilt_size:
        x_quant = medfilt(x_quant * 1, medfilt_size)

    x_change = np.argwhere(np.diff(x_quant) != 0).flatten() + 1
    roots = []
    for i0, i1 in itertools.pairwise([0] + list(x_change) + [len(x_quant) - 1]):
        if i0 == i1 and i0 != len(x_quant) - 1:
            continue
        if x_quant[i0] == 0:
            roots.append((i1 + i0) // 2)
        elif i1 < len(x_quant) and x_quant[i1] != 0:
            roots.append(i1 - 1)

    return np.array(roots, dtype=int)

    # LEGACY
    # root_intervals = []
    # # Search first non-zero value
    # i = 0
    # while i < len(x_quant) - 1 and x_quant[i] == 0:
    #     i += 1
    # if i > 0:
    #     root_intervals.append((0, i - 1))

    # last_x = x_quant[i]
    # while i < len(x_quant) - 1:
    #     next_x = x_quant[i + 1]
    #     if next_x == 0:
    #         for j in range(i + 1, len(x_quant)):
    #             next_x = x_quant[j]
    #             if next_x != 0:
    #                 break
    #         root_intervals.append((i, j))
    #         i = j
    #     elif last_x != next_x:
    #         root_intervals.append((i, i))
    #     last_x = next_x
    #     i += 1

    # roots = [(start + end + 1) // 2 for start, end in root_intervals]

    return np.array(roots).astype(int)


def quantified_local_minimum(x, dthreshold=None):
    from scipy.signal import medfilt

    dx = np.diff(x)
    if dthreshold is None:
        dthreshold = np.percentile(np.abs(dx), 10)
    dx_quant = np.digitize(dx, [-dthreshold, dthreshold]) - 1
    dx_quant = medfilt(dx_quant * 1, 5)

    local_minimum_interval = []
    start = None
    for i in range(1, len(dx_quant)):
        if dx_quant[i - 1] == -1:
            if dx_quant[i] == 0:
                start = i - 1
            elif dx_quant[i] == 1:
                local_minimum_interval.append((i - 1, i))
                start = None
        elif start and dx_quant[i] == 1:
            local_minimum_interval.append((start, i))
            start = None

    roots = [(start + end + 1) // 2 for start, end in local_minimum_interval]
    return np.array(roots).astype(int)


def extract_splits(x, medfilt_size=5, min_size=0) -> Dict[Tuple[int, int], float | int]:
    from scipy.signal import medfilt

    if len(x) > medfilt_size:
        x = medfilt(x, medfilt_size)
    change = np.argwhere(np.diff(x) != 0).flatten() + 1

    if len(change) == 0:
        return {(0, len(x)): x[0]}

    splits = {
        (0, change[0]): x[0],
        **{(change[i], change[i + 1]): x[change[i]] for i in range(len(change) - 1)},
        (change[-1], len(x)): x[change[-1]],
    }

    if min_size == 0:
        return splits

    # Merge too small splits
    merged_splits = []
    for (start, end), value in splits.items():
        if not merged_splits or merged_splits[-1][1] - merged_splits[-1][0] >= min_size:
            merged_splits.append([start, end, {value: end - start}])
        else:
            merged_splits[-1][1] = end
            merged_splits[-1][2][value] = merged_splits[-1][2].setdefault(value, 0) + end - start

    return {(start, end): max(value_counts, key=value_counts.get) for start, end, value_counts in merged_splits}


def modulo_pi(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def intercept_segment(
    a0: npt.ArrayLike,
    a1: npt.ArrayLike,
    b0: npt.ArrayLike,
    b1: npt.ArrayLike,
    a0_bound=True,
    a1_bound=True,
    b0_bound=True,
    b1_bound=True,
) -> np.ndarray:
    """
    Return the intersection point of two segments a0-a1 and b0-b1.

    Parameters
    ----------
    a0 : npt.ArrayLike
        The first points of the first segments as an array of shape (Na, 2).

    a1 : npt.ArrayLike
        The second points of the first segments as an array of shape (Na, 2).

    b0 : npt.ArrayLike
        The first points of the second segments as an array of shape (Nb, 2).

    b1 : npt.ArrayLike
        The second points of the second segments as an array of shape (Nb, 2).

    a0_bound : bool, optional
        Whether the intersection point can't be beyond a0 on the first segment, by default True.

    a1_bound : bool, optional
        Whether the intersection point can't be beyond a1 on the first segment, by default True.

    b0_bound : bool, optional
        Whether the intersection point can't be beyond b0 on the second segment, by default True.

    b1_bound : bool, optional
        Whether the intersection point can't be beyond b1 on the second segment, by default True.

    Returns
    -------
    np.ndarray
        The intersection points as an array of shape (Na, Nb, 2).
        If the segments do not intersect, the points are set to NaN.
    """
    ps = [np.atleast_2d(_).astype(float) for _ in [a0, a1, b0, b1]]
    assert all(p.ndim == 2 and p.shape[1] == 2 for p in ps), "All points must 2D arrays of shape (N, 2)."
    a0, a1, b0, b1 = ps
    assert a0.shape[0] == a1.shape[0], "a0 and a1 must have the same number of points."
    assert b0.shape[0] == b1.shape[0], "b0 and b1 must have the same number of points."

    ya0, xa0 = a0.T[:, :, None]
    ya1, xa1 = a1.T[:, :, None]
    yb0, xb0 = b0.T[:, None, :]
    yb1, xb1 = b1.T[:, None, :]

    d = (xa1 - xa0) * (yb1 - yb0) - (ya1 - ya0) * (xb1 - xb0)

    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((ya0 - yb0) * (xb1 - xb0) - (xa0 - xb0) * (yb1 - yb0)) / d
        out = np.stack([ya0 + t * (ya1 - ya0), xa0 + t * (xa1 - xa0)], axis=-1)
        if a0_bound:
            out[t < 0] = np.nan
        if a1_bound:
            out[t > 1] = np.nan
        if b0_bound or b1_bound:
            u = ((ya0 - yb0) * (xa1 - xa0) - (xa0 - xb0) * (ya1 - ya0)) / d
            if b0_bound:
                out[u < 0] = np.nan
            if b1_bound:
                out[u > 1] = np.nan
    return out


def intercept_segment_norm_dist(
    a0: PointArrayLike,
    a1: PointArrayLike,
    b0: PointArrayLike,
    b1: PointArrayLike,
) -> Float3DArray:
    """
    Return the distance from the intersection point of two segments a0-a1 and b0-b1 to the segments, normalized by the length of the segments.

    Parameters
    ----------
    a0 : PointArrayLike
        The first points of the first segments as an array of shape (Na, 2).
    a1 : PointArrayLike
        The second points of the first segments as an array of shape (Na, 2).
    b0 : PointArrayLike
        The first points of the second segments as an array of shape (Nb, 2).
    b1 : PointArrayLike
        The second points of the second segments as an array of shape (Nb, 2).

    Returns
    -------
    Float3DArray
        The signed distances from the intersection points to the segments, normalized by the length of the segments as an array of shape (Na, Nb, 2). The first channel is the distance to a0 normalized by the length of a0-a1. The second channel is the distance to b0 normalized by the length of b0-b1.
    """  # noqa: E501
    ps = [as_points(_) for _ in [a0, a1, b0, b1]]
    assert all(p.ndim == 2 and p.shape[1] == 2 for p in ps), "All points must 2D arrays of shape (N, 2)."
    a0, a1, b0, b1 = ps
    assert a0.shape[0] == a1.shape[0], "a0 and a1 must have the same number of points."
    assert b0.shape[0] == b1.shape[0], "b0 and b1 must have the same number of points."

    ya0, xa0 = a0.T[:, :, None]
    ya1, xa1 = a1.T[:, :, None]
    yb0, xb0 = b0.T[:, None, :]
    yb1, xb1 = b1.T[:, None, :]

    d = (xa1 - xa0) * (yb1 - yb0) - (ya1 - ya0) * (xb1 - xb0)

    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((ya0 - yb0) * (xb1 - xb0) - (xa0 - xb0) * (yb1 - yb0)) / d
        u = ((ya0 - yb0) * (xa1 - xa0) - (xa0 - xb0) * (ya1 - ya0)) / d
    return np.stack([t, u], axis=-1)  # type: ignore


@overload
def nearest_point_on_segment(
    p: npt.ArrayLike, a: npt.ArrayLike, b: npt.ArrayLike, *, return_distance: Literal[False] = False
) -> npt.NDArray[np.float64]: ...
@overload
def nearest_point_on_segment(
    p: npt.ArrayLike, a: npt.ArrayLike, b: npt.ArrayLike, *, return_distance: Literal[True]
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
def nearest_point_on_segment(
    p: npt.ArrayLike, a: npt.ArrayLike, b: npt.ArrayLike, *, return_distance: bool = False
) -> npt.NDArray[np.float64] | Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Return the nearest point on segment a-b to point p.

    Parameters
    ----------
    p : npt.ArrayLike
        The points as an array of shape (P, 2).

    a : npt.ArrayLike
        The first point of the segments as an array of shape (S, 2).

    b : npt.ArrayLike
        The second point of the segments as an array of shape (S, 2).

    Returns
    -------
    npt.NDArray[np.float64]
        The nearest points on each segment as an array of shape (P, S, 2).

    npt.NDArray[np.float64]
        The distances to the nearest points as an array of shape (P, S).
    """
    p = np.atleast_2d(p).astype(float)
    a = np.atleast_2d(a).astype(float)
    b = np.atleast_2d(b).astype(float)

    ap = p[:, None, :] - a[None, :, :]
    ab = b[None, :, :] - a[None, :, :]
    ab_squared = np.sum(ab**2, axis=-1) + 1e-10  # Prevent division by zero
    t = np.clip(np.sum(ap * ab, axis=-1) / ab_squared, 0, 1)
    nearest = a[None, :, :] + t[:, :, None] * ab

    if not return_distance:
        return nearest

    distance = np.linalg.norm(nearest - p[:, None, :], axis=-1)
    return nearest, distance


def project_norm_on_segment(p: npt.ArrayLike, a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    Return the normalized projection of point p on segment a-b.

    Parameters
    ----------
    p : npt.ArrayLike
        The points as an array of shape (P, 2).

    a : npt.ArrayLike
        The first point of the segments as an array of shape (S, 2).

    b : npt.ArrayLike
        The second point of the segments as an array of shape (S, 2).

    Returns
    -------
    npt.NDArray[np.float64]
        The normalized projections on each segment as an array of shape (P, S).
        The values are in the range [0, 1], where 0 corresponds to point a and 1 corresponds to point b.
    """
    p = np.atleast_2d(p).astype(float)
    a = np.atleast_2d(a).astype(float)
    b = np.atleast_2d(b).astype(float)

    ap = p[:, None, :] - a[None, :, :]
    ab = b[None, :, :] - a[None, :, :]
    ab_squared = np.sum(ab**2, axis=-1) + 1e-10  # Prevent division by zero
    t = np.clip(np.sum(ap * ab, axis=-1) / ab_squared, 0, 1)
    return t


def same_sign(x, y, tolerance: float | bool = False):
    """
    Return True if x and y have the same sign, False otherwise.
    """
    sign_x, sign_y = np.sign(x), np.sign(y)
    if tolerance is False:
        return x == y
    elif tolerance is True:
        return (sign_x == sign_y) | (sign_x == 0) | (sign_y == 0)
    else:
        return (sign_x == sign_y) | (np.abs(x) < tolerance) | (np.abs(y) < tolerance)


def sigmoid(x, antisymmetric=False):
    with np.errstate(over="raise"):
        return expit(x) * 2 - 1 if antisymmetric else expit(x)


def softmax(x, axis=None):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / e_x.sum(axis=axis, keepdims=True)
