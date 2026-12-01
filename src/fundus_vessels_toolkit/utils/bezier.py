from __future__ import annotations, print_function

from typing import Literal, Self, overload

import numpy as np
import numpy.typing as npt
import torch
from glakit.bezier import BezierCubic as _BezierCubic
from glakit.bezier import BezierCubicLike, BSplineLike
from glakit.bezier import BSpline as _BSpline
from glakit.geometry import IntPointArray, Point, PointArray, PointArrayLike, as_points
from glakit.typing import Float1DArray, Int1DArrayLike, as_int_1d


class BezierCubic(_BezierCubic):
    def is_curvature_constant(self) -> bool:
        c0_elevation = (self.p1 - self.p0).cross(self.c0 - self.p0, normalize=True)
        c1_elevation = -(self.p0 - self.p1).cross(self.c1 - self.p1, normalize=True)
        return bool(np.isclose(c0_elevation, c1_elevation)) or np.sign(c1_elevation) == np.sign(c0_elevation)

    def rasterize(self, out: npt.NDArray | tuple[int, int], width: float = 1.0, fill_value=1) -> npt.NDArray[np.int_]:
        """Rasterize the Bezier curve into a binary mask.

        Parameters
        ----------
        out : npt.NDArray | tuple[int, int]
            The output array or shape of the output binary mask.
        width : float, optional
            The width of the curve in pixels, by default 1.0.

        Returns
        -------
        npt.NDArray[np.float32]
            A binary mask of shape `image_shape` with the rasterized Bezier curve.
        """
        from glakit.safe_import import cv2

        # TODO: use fvt_cpp.discretize_bspline

        # Sample points along the Bezier curve
        n = int(self.arc_length(fast_approximation=True))
        step = 1 / n
        t_values = np.arange(0, 1 + 0.5 * step, step / 2)
        bezier_points = np.round(self.evaluate(t_values)).astype(np.int32)
        bezier_points = np.unique(bezier_points, axis=0)

        # Drop out of bounds points
        H, W = out if isinstance(out, tuple) else out.shape
        max_shape = np.array([[H, W]])
        bezier_points = bezier_points[np.all((bezier_points >= 0) & (bezier_points < max_shape), axis=1)]

        out_array = np.zeros(out, dtype=np.int_) if isinstance(out, tuple) else out

        # Apply Gaussian blur to simulate width
        if width > 1.0:
            k = int(width * 3)
            half_k = k // 2
            K = cv2.getGaussianKernel(k, width / 3)
            K = K * K.T
            K /= K[half_k, half_k]  # Normalize the kernel

            mask_smooth = np.zeros((H, W), dtype=np.float32)
            for y, x in bezier_points:
                y0, x0 = max(0, y - half_k), max(0, x - half_k)
                ky, kx = half_k - (y - y0), half_k - (x - x0)
                h, w = min(k - ky, H - y0), min(k - kx, W - x0)
                mask_smooth[y0 : y0 + h, x0 : x0 + w] += K[ky : ky + h, kx : kx + w]
            mask = mask_smooth > 0.5
            out_array[mask] = fill_value
        else:
            out_array[bezier_points[:, 0], bezier_points[:, 1]] = fill_value
        return out_array


as_bcubic = BezierCubic.as_bcubic


class BSpline(_BSpline[BezierCubic]):
    _BCUBIC_CLS = BezierCubic

    @classmethod
    def fit(
        cls,
        yx_points: PointArrayLike,
        tangents: PointArrayLike | None = None,
        curvature_roots: Int1DArrayLike | None = None,
        *,
        max_error: float = 3.0,
    ) -> tuple[Self, float]:
        import torch

        from .cpp_extensions.fvt_cpp import fit_bspline

        yx_points = as_points(yx_points)
        if yx_points.shape[0] == 0:
            return cls(), float("inf")

        curve = torch.from_numpy(yx_points.copy()).int()
        if tangents is not None:
            tangents = as_points(tangents)
            if tangents.shape[0] != yx_points.shape[0]:
                raise ValueError(
                    "tangents must have the same number of points as yx_points, "
                    f"got {tangents.shape[0]} and {yx_points.shape[0]}"
                )
            tangent_torch = torch.from_numpy(as_points(tangents)).double()
        else:
            tangent_torch = torch.empty((0, 2), dtype=torch.float64)

        curv_roots_torch = torch.tensor([-1], dtype=torch.int)
        if curvature_roots is not None:
            curv_roots_torch = torch.from_numpy(as_int_1d(curvature_roots)).int()

        opt = {"bspline_target_error": max_error, "ignore_gaps": 2.0, "curvature_roots_percentile_threshold": 0.1}

        bsplines, max_error = fit_bspline(curve, tangent_torch, curv_roots_torch, opt)
        return cls([BezierCubic(curve) for curve in bsplines.numpy()]), max_error

    @overload
    def nodes(self, return_tangent: Literal[False] = False) -> PointArray: ...
    @overload
    def nodes(self, return_tangent: Literal[True]) -> tuple[PointArray, PointArray]: ...
    def nodes(self, return_tangent=False) -> PointArray | tuple[PointArray, PointArray]:
        if len(self) == 0:
            return PointArray.empty(), PointArray.empty() if return_tangent else PointArray.empty()

        points: list[Point] = []
        tangents: list[Point] = []

        for curve in self:
            if len(points) == 0 or return_tangent or points[-1] != curve.p0:
                points.append(curve.p0)
            points.append(curve.p1)
            if return_tangent:
                tangents.append(curve.c0 - curve.p0)
                tangents.append(curve.c1 - curve.p1)
        return as_points(points), as_points(tangents) if return_tangent else as_points(points)

    def discretize(self, flat_tolerance: float = 0) -> tuple[IntPointArray, Float1DArray]:
        """Discretize the BSpline into a set of integer points.

        Parameters
        ----------
        flat_tolerance : float, optional
            The flatness tolerance for the discretization. If 0 (default), return consecutive points to form a continuous line.

        Returns
        -------
        points: Int2DArray
            The discretized points as a (n, 2) array of integers.

        u: Float1DArray
            The corresponding parameters on the BSpline for each discretized point as a (n,) array of floats.
        """  # noqa: E501
        from .cpp_extensions.fvt_cpp import discretize_bspline

        if len(self) == 0:
            return IntPointArray.empty(), np.empty((0,), dtype=np.float64)

        bspline = torch.tensor(self, dtype=torch.float32)
        points, u = discretize_bspline(bspline, float(flat_tolerance))

        return IntPointArray.as_array(points.numpy()), u.numpy().astype(np.float64)

    def ensure_constant_curvature(self) -> BSpline:
        if all(curve.is_curvature_constant() for curve in self):
            return self

        bezier_cubics = []
        for bezier in self:
            if bezier.is_curvature_constant():
                bezier_cubics.append(bezier)
            else:
                bezier_cubics.extend(bezier.split(0.5))  # TODO: split at curvature roots instead of 0.5
        return BSpline(bezier_cubics)


as_bspline = BSpline.as_bspline
