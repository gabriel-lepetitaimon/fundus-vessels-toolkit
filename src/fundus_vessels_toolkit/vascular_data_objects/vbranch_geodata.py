from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any, ClassVar, Literal, NamedTuple, Self, TypeVar
import warnings

import numpy as np
import numpy.typing as npt
from glakit.geometry import (
    IntPointArray,
    IntPointMap,
    Point,
    PointArray,
)
from glakit.transform import Transform, Translation
from glakit.typing import Int1DArray, Int1DArrayLike, as_int_1d

from ..utils.bezier import BezierCubic, BSpline, BSplineLike
from ..utils.lookup_array import invert_lookup
from ..utils.numpy import readonly


class BranchGeoDataEditContext(NamedTuple):
    """Context passed to branch geometric data during topological/geometric edits."""

    attr_name: str
    branch_id: int
    curve: IntPointArray
    geodata_attrs: dict[str, VBranchGeoDataBase]
    info: dict[str, Any] = {}

    def set_name(self, name: str) -> BranchGeoDataEditContext:
        return self._replace(attr_name=name)

    def set_info(self, **kwargs: Any) -> BranchGeoDataEditContext:
        return self._replace(info={**self.info, **kwargs})


# ==============================================================================
#  BASE CLASS
# ==============================================================================
type VBranchGeoDataLike[T: VBranchGeoDataBase] = np.ndarray | T


class VBranchGeoDataBase:
    """Base mixin for all branch geometric data attributes."""

    _REGISTRY: ClassVar[dict[str, type[VBranchGeoDataBase]]] = {}
    _ABSTRACT_BASES: ClassVar[set[str]] = {
        "VBranchSkeletonData",
        "VBranchTipData",
        "VBranchSkeletonIndex",
        "VBranchGeoData",
    }

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not cls.__name__.startswith("_") and cls.__name__ not in VBranchGeoDataBase._ABSTRACT_BASES:
            VBranchGeoDataBase._REGISTRY[cls.__name__] = cls

    def __new__(cls, data: Any = ()) -> Self:
        return cls.from_numpy(data)

    def __array_finalize__(self, obj: Any) -> None:
        if obj is not None and np.shares_memory(self, obj):
            self.flags.writeable = False  # type: ignore[attr-defined]

    def __array_wrap__(self, out_arr: np.ndarray, context: Any = None, return_scalar: bool = False) -> Any:
        if out_arr.ndim == 0:
            return out_arr.item() if return_scalar else out_arr.view(np.ndarray)
        return out_arr.view(np.ndarray)  # Prevent crash on  mean and other reduction due to writeable flag being False.

    @classmethod
    def get_registered_type(cls, name: str) -> type[VBranchGeoDataBase]:
        if name not in cls._REGISTRY:
            raise ValueError(f"Unknown VBranchGeoData type '{name}'. Ensure its module is imported.")
        return cls._REGISTRY[name]

    @classmethod
    def from_numpy(cls, arr: Any) -> Self:
        """Reconstruct an instance from a pure numpy ndarray."""
        raise NotImplementedError

    def to_numpy(self) -> np.ndarray:
        """Return a pure numpy ndarray representation for pickle-free serialization."""
        return np.asarray(self)

    @classmethod
    def empty(cls) -> Self:
        raise NotImplementedError

    def copy(self, order: Literal["C", "F", "A", "K"] | None = None) -> Self:
        arr = np.array(self, copy=True, order=order or "K").view(type(self))  # type: ignore[arg-type]
        return readonly(arr)  # type: ignore[return-value]

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        return ""

    def is_empty(self) -> bool:
        return np.asarray(self).size == 0

    def __bool__(self) -> bool:
        return not self.is_empty()

    @classmethod
    def merge(cls, others: Sequence[Self], ctx: BranchGeoDataEditContext) -> Self:
        raise NotImplementedError

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        raise NotImplementedError

    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> list[Self]:
        raise NotImplementedError

    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        raise NotImplementedError

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and np.array_equal(np.asarray(self), np.asarray(other))


T_VBranchGeoData = TypeVar("T_VBranchGeoData", bound=VBranchGeoDataBase)


# ==============================================================================
#  1. SKELETON-ALIGNED DATA: shape (S, *P)
# ==============================================================================
class VBranchSkeletonData(VBranchGeoDataBase):
    """Base class for per-skeleton-point attributes of shape (S, ...) where S is the number of skeleton points.
    When subclassing, you need to also inherit from a suitable numpy subclass (e.g. np.ndarray, IntPointMap, PointArray) to define the underlying data type.
    """  # noqa: E501

    _ELEMENT_SHAPE: ClassVar[tuple[int, ...]] = ()
    _DTYPE: ClassVar[np.dtype[Any]] = np.dtype(np.float32)

    @classmethod
    def from_numpy(cls, arr: npt.ArrayLike) -> Self:
        raw = np.asarray(arr, dtype=cls._DTYPE)
        if raw.size == 0 and raw.ndim == 1:
            raw = raw.reshape((0, *cls._ELEMENT_SHAPE))
        expected_ndim = 1 + len(cls._ELEMENT_SHAPE)
        if raw.ndim != expected_ndim or raw.shape[1:] != cls._ELEMENT_SHAPE:
            raise ValueError(f"{cls.__name__} expects shape (S, {cls._ELEMENT_SHAPE}), got {raw.shape}.")
        obj = raw.copy().view(cls)
        return readonly(obj)  # type: ignore[return-value]

    @classmethod
    def empty(cls) -> Self:
        return cls.from_numpy(np.empty((0, *cls._ELEMENT_SHAPE), dtype=cls._DTYPE))

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        raw = np.asarray(self)
        if raw.shape[0] != ctx.curve.shape[0]:
            return (
                f"{type(self).__name__} length ({raw.shape[0]}) must match branch curve length ({ctx.curve.shape[0]})."
            )
        return ""

    @classmethod
    def merge(cls, others: Sequence[Self], ctx: BranchGeoDataEditContext) -> Self:
        valid = [np.asarray(o) for o in others if o is not None and len(o) > 0]
        if not valid:
            return cls.empty()
        return cls(np.concatenate(valid, axis=0))

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        return type(self)(np.flip(np.asarray(self), axis=0))

    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> list[Self]:
        raw = np.asarray(self)
        return [type(self)(raw[start:end]) for start, end in itertools.pairwise(splits_id)]

    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        return type(self)(np.asarray(self)[index])

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        return self

    def __len__(self) -> int:
        return np.asarray(self).shape[0]


class VBranchCurvature(VBranchSkeletonData, np.ndarray[tuple[int], np.dtype[np.float32]]):
    """Curvature scalar at each skeleton point: shape (S,)."""

    _ELEMENT_SHAPE = ()
    _DTYPE = np.dtype(np.float32)


class VBranchCalibre(VBranchSkeletonData, np.ndarray[tuple[int], np.dtype[np.float32]]):
    """Vessel calibre (diameter) at each skeleton point: shape (S,)."""

    _ELEMENT_SHAPE = ()
    _DTYPE = np.dtype(np.float32)

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        local_scale = ctx.info.get("local_scale", 1.0)
        return type(self)(np.asarray(self) * local_scale)


class VBranchTangent(VBranchSkeletonData, PointArray):
    """Unit tangent vector (dy, dx) at each skeleton point: shape (S, 2)."""

    _ELEMENT_SHAPE = (2,)
    _DTYPE = np.dtype(np.float64)

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        return type(self)(-np.flip(np.asarray(self), axis=0))

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty() or isinstance(projection, Translation):
            return self
        p1 = projection.transform(ctx.curve + np.asarray(self))
        if (p0 := ctx.info.get("transformed_curve")) is None:
            p0 = projection.transform(ctx.curve)
        return type(self)(p1 - p0)


class VBranchBoundaries(VBranchSkeletonData, IntPointMap):
    """Left and right vessel boundary coordinates at each skeleton point: shape (S, 2, 2)."""

    _ELEMENT_SHAPE = (2, 2)
    _DTYPE = np.dtype(np.int64)

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        return type(self)(np.flip(np.asarray(self), axis=(0, 1)))

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty():
            return self
        raw = np.asarray(self)
        transformed = projection.transform(raw.reshape((-1, 2))).round().reshape(raw.shape)
        return type(self)(transformed)


# ==============================================================================
#  2. TIP DATA: shape (2, *P)
# ==============================================================================
class VBranchTipData(VBranchGeoDataBase):
    """Base class for branch endpoint attributes of shape (2, ...).
    When subclassing, you need to also inherit from a suitable numpy subclass (e.g. np.ndarray, IntPointMap, PointArray) to define the underlying data type.
    """  # noqa: E501

    _ELEMENT_SHAPE: ClassVar[tuple[int, ...]] = ()
    _DTYPE: ClassVar[np.dtype[Any]] = np.dtype(np.float64)
    SKELETON_TYPE: ClassVar[type[VBranchSkeletonData] | None] = None

    @classmethod
    def from_numpy(cls, arr: npt.ArrayLike) -> Self:
        raw = np.asarray(arr, dtype=cls._DTYPE)
        expected_shape = (2, *cls._ELEMENT_SHAPE)
        if raw.shape != expected_shape:
            raise ValueError(f"{cls.__name__} expects shape {expected_shape}, got {raw.shape}.")
        obj = raw.copy().view(cls)
        return readonly(obj)  # type: ignore[return-value]

    @classmethod
    def _empty_tip(cls) -> np.ndarray:
        out = np.empty(cls._ELEMENT_SHAPE, dtype=cls._DTYPE)
        out.fill(np.nan if np.issubdtype(cls._DTYPE, np.floating) else 0)
        return out

    @classmethod
    def empty(cls) -> Self:
        return cls(np.stack([cls._empty_tip(), cls._empty_tip()], axis=0))

    def is_empty(self) -> bool:
        raw = np.asarray(self)
        if np.issubdtype(self._DTYPE, np.floating):
            return bool(np.all(np.isnan(raw)))
        return bool(np.all(raw == 0))

    @classmethod
    def from_skeleton(cls, skel: VBranchSkeletonData) -> Self:
        """Infer tip values from the corresponding skeleton-aligned attribute."""
        if len(skel) == 0:
            return cls.empty()
        raw = np.asarray(skel)
        return cls(np.stack([raw[0], raw[-1]], axis=0))

    @classmethod
    def merge(cls, others: Sequence[Self], ctx: BranchGeoDataEditContext) -> Self:
        if not others or all(o is None for o in others):
            return cls.empty()
        first = np.asarray(others[0])[0] if others[0] is not None else cls._empty_tip()
        last = np.asarray(others[-1])[1] if others[-1] is not None else cls._empty_tip()
        return cls(np.stack([first, last], axis=0))

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        return type(self)(np.flip(np.asarray(self), axis=0))

    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> list[Self]:
        raw = np.asarray(self)
        nan_tip = self._empty_tip()
        cls = type(self)
        n_segments = len(splits_id) - 1
        if n_segments == 1:
            return [self]
        return (
            [cls(np.stack([raw[0], nan_tip], axis=0))]
            + [cls.empty() for _ in range(n_segments - 2)]
            + [cls(np.stack([nan_tip, raw[1]], axis=0))]
        )

    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        return self

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        return self

    def __len__(self) -> Literal[2]:
        return 2


class VBranchTipCalibre(VBranchTipData, np.ndarray[tuple[Literal[2]], np.dtype[np.float32]]):
    """Calibre at the two branch tips: shape (2,)."""

    _ELEMENT_SHAPE = ()
    _DTYPE = np.dtype(np.float32)
    SKELETON_TYPE = VBranchCalibre

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if (local_scale := ctx.info.get("local_scale")) is None:
            return self
        return type(self)(np.asarray(self) * local_scale[[0, -1]])


class VBranchTipBoundaries(VBranchTipData, IntPointMap):
    """Left/right boundary coordinates at the two branch tips: shape (2, 2, 2)."""

    _ELEMENT_SHAPE = (2, 2)
    _DTYPE = np.dtype(np.int64)
    SKELETON_TYPE = VBranchBoundaries

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty():
            return self
        raw = np.asarray(self)
        transformed = projection.transform(raw.reshape(-1, 2)).reshape(raw.shape)
        return type(self)(np.rint(transformed))


class VBranchTipTangent(VBranchTipData, PointArray):
    """Inward unit tangent vectors at the two branch tips: shape (2, 2)."""

    _ELEMENT_SHAPE = (2,)
    _DTYPE = np.dtype(np.float64)
    SKELETON_TYPE = VBranchTangent

    @classmethod
    def _empty_tip(cls) -> np.ndarray:
        return np.zeros(2, dtype=cls._DTYPE)

    def is_empty(self) -> bool:
        raw = np.asarray(self)
        return bool(np.all(np.isnan(raw) | (raw == 0)))

    @classmethod
    def from_skeleton(cls, skel: VBranchSkeletonData) -> Self:
        if len(skel) == 0:
            return cls.empty()
        raw = np.asarray(skel)
        return cls(np.stack([raw[0], -raw[-1]], axis=0))

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty() or isinstance(projection, Translation):
            return self
        p0 = np.stack([ctx.curve[0], ctx.curve[-1]])
        p1 = p0 + np.asarray(self)
        return type(self)(projection.transform(p1) - projection.transform(p0))


# ==============================================================================
#  3. WHOLE-BRANCH DATA
# ==============================================================================
class VBranchSkeletonIndex(VBranchGeoDataBase, np.ndarray[tuple[int], np.dtype[np.int64]]):
    """Base class for sorted 1D arrays of indices referencing skeleton points."""

    @classmethod
    def from_numpy(cls, arr: Int1DArrayLike) -> Self:
        return readonly(np.sort(as_int_1d(arr)).view(cls))

    @classmethod
    def empty(cls) -> Self:
        return cls(np.empty((0,), dtype=np.int64))

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        raw = np.asarray(self)
        if len(raw) and (raw.max() >= ctx.curve.shape[0] or raw.min() < 0):
            return f"{type(self).__name__} values must be within [0, {ctx.curve.shape[0] - 1}]."
        return ""

    @classmethod
    def merge(cls, others: Sequence[Self], ctx: BranchGeoDataEditContext) -> Self:
        curves_start = np.cumsum([0] + [0 if c is None else c.shape[0] for c in ctx.info["curves"][:-1]])
        parts = [
            np.asarray(d) + start for d, start in zip(others, curves_start, strict=True) if d is not None and len(d) > 0
        ]
        return cls(np.concatenate(parts, axis=0)) if parts else cls.empty()

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        return type(self)(np.flip(ctx.curve.shape[0] - 1 - np.asarray(self), axis=0))

    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> list[Self]:
        raw = np.asarray(self)
        if len(raw) == 0:
            return [type(self).empty() for _ in range(len(splits_id) - 1)]

        out: list[Self] = []
        start = 0
        start_id = 0
        for split_id in splits_id[1:-1]:
            end = int(np.searchsorted(raw[start:], split_id, side="left"))
            out.append(type(self)(raw[start : start + end] - start_id))
            start += end
            start_id = split_id
        out.append(type(self)(raw[start:] - start_id))
        return out

    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty():
            return self
        if (inverted := ctx.info.get("inverted_resample_index")) is None:
            inverted = invert_lookup(index, max_index=ctx.curve.shape[0] - 1)
            ctx.info["inverted_resample_index"] = inverted
        data = np.unique(inverted[np.asarray(self)])
        if data.size > 0 and data[0] == -1:
            data = data[1:]
        return type(self)(data)

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        return self


class VBranchCurvatureRoots(VBranchSkeletonIndex):
    """Sorted 1D array of skeleton indices where curvature changes sign."""


class VBranchBSpline(VBranchGeoDataBase, BSpline):
    """Cubic B-spline representation of a branch: ndarray of shape (N, 4, 2)."""

    @classmethod
    def from_numpy(cls, arr: BSplineLike = ()) -> Self:
        bs = BSpline.as_bspline(arr, copy=True)
        obj = bs.view(cls)
        return readonly(obj)

    @classmethod
    def empty(cls) -> Self:
        return cls(())

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        curve = ctx.curve
        if curve is None or len(curve) < 3:
            if len(self) != 0 and (curve is None or len(curve) < 2):
                warnings.warn("B-spline of a curve-less branch must be empty.", stacklevel=2)
        elif len(self) == 0:
            return "B-spline of a branch must have at least one segment."
        elif self[0].p0 != curve[0] or self[-1].p1 != curve[-1]:
            return f"B-spline endpoints ({self[0].p0}, {self[-1].p1}) do not match curve ({curve[0]}, {curve[-1]})."
        return ""

    @classmethod
    def merge(cls, others: Sequence[Self], ctx: BranchGeoDataEditContext) -> Self:
        bspline = BSpline()
        for o, other in enumerate(others):
            if other is not None and len(other) != 0:
                bspline |= other
            else:
                curve = ctx.info["curves"][o]
                if curve.shape[0] == 1:
                    p = Point(*curve[0])
                    if o == 0:
                        if len(others) > 1 and others[1] is not None and len(others[1]) != 0:
                            p1 = others[1][0].p0
                            c1 = others[1][0].c1_sym(relative=False)
                            bspline |= BezierCubic(p, p, c1, p1)
                        else:
                            bspline |= BezierCubic(p, p, p, p)
                    elif o == len(others) - 1:
                        if len(bspline) > 0:
                            p0 = bspline[-1].p1
                            c0 = bspline[-1].c0_sym(relative=False)
                            bspline |= BezierCubic(p0, c0, p, p)
                        else:
                            bspline |= BezierCubic(p, p, p, p)
        return cls(bspline)

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        return type(self)(BSpline.flip(self))

    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> list[Self]:
        return [type(self)(BSpline.fit(c)[0]) for c in ctx.info["new_curves"]]

    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        return self

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty():
            return self
        return type(self)(BSpline.transform(self, projection, round_p=True))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchBSpline) and np.array_equal(np.asarray(self), np.asarray(other))


class VBranchGeoData:
    Base = VBranchGeoDataBase
    SkeletonData = VBranchSkeletonData
    TipData = VBranchTipData
    SkeletonIndex = VBranchSkeletonIndex
    Curvature = VBranchCurvature
    Calibre = VBranchCalibre
    Tangent = VBranchTangent
    Boundaries = VBranchBoundaries
    TipCalibre = VBranchTipCalibre
    TipTangent = VBranchTipTangent
    TipBoundaries = VBranchTipBoundaries
    CurvatureRoots = VBranchCurvatureRoots
    BSpline = VBranchBSpline
