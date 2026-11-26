from __future__ import annotations

import itertools
from abc import ABC, ABCMeta, abstractmethod
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Self, Sequence, Tuple, Type, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt
from glakit.geometry import IntPointArray, Point, PointArrayLike, as_points
from glakit.transform import Transform, Translation
from glakit.typing import Int1DArray, Int1DArrayLike, as_int_1d

from ..utils.bezier import BezierCubic, BSpline, BSplineLike
from ..utils.data_io import NumpyDict, load_numpy_dict, save_numpy_dict
from ..utils.lookup_array import invert_lookup

_registered_vbranch_geo_data_types: Dict[str, Type[VBranchGeoDataBase]] = {}


class BranchGeoDataEditContext(NamedTuple):
    """``BranchGeoDataEditContext`` is a named tuple that stores the context in which a branch geometrical data is edited."""  # noqa: E501

    #: Attribute name
    attr_name: str

    #: The branch index.
    branch_id: int

    #: The curve of the branch.
    curve: IntPointArray

    #: The branch geometrical data (may not have been edited yet)
    geodata_attrs: Dict[str, VBranchGeoDataBase]

    #: Other information related to this edition
    info: Dict[str, Any] = {}

    def set_name(self, name: str) -> BranchGeoDataEditContext:
        return self._replace(attr_name=name)

    def set_info(self, **kwargs: Any) -> BranchGeoDataEditContext:
        return self._replace(info={**self.info, **kwargs})


class MetaVBranchGeoDataBase(ABCMeta):
    """
    Meta class for the abstract class ``VBranchGeoDataBase``.

    This meta class automatically registers all subclasses of ``VBranchGeoDataBase`` in the module.
    """

    def __new__(mcs, name, bases, namespace):
        cls = super().__new__(mcs, name, bases, namespace)
        if name != "VBranchGeoDataBase" and name not in _registered_vbranch_geo_data_types:
            _registered_vbranch_geo_data_types[name] = cls  # type: ignore
        return cls


T_VBranchGeoData = TypeVar("T_VBranchGeoData", bound="VBranchGeoDataBase")
T_VBranchTipsData = TypeVar("T_VBranchTipsData", bound="VBranchTipsData")


class VBranchGeoDataBase(ABC, metaclass=MetaVBranchGeoDataBase):
    """:class:``VBranchGeoDataBase`` is an abstract class that stores the parametric data of a vascular graph.

    .. warning::
        VBranchGeoDataBase are considered immutable objects. Any modification to the data should be done by creating a new object.
        If the geo data is stored as a numpy array, we advise to use the flag ``array.flags.writeable = False`` to ensure the data is not modified.

    """  # noqa: E501

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        """Check that the attribute data is valid. If not return an error message.

        Parameters
        ----------
        ctx : Dict[str, Any]
            The context in which the attribute data is checked.

        Returns
        -------
        str
            An error message if the attribute data is invalid, otherwise an empty string.
        """
        return ""

    def copy(self) -> Self:
        """Return a copy of the attribute data."""
        ...

    def __bool__(self) -> bool:
        return not self.is_empty()

    @abstractmethod
    def is_empty(self) -> bool:
        """Check if the attribute data is empty.

        Returns
        -------
        bool
            True if the attribute data is empty, False otherwise.
        """
        ...

    @classmethod
    @abstractmethod
    def merge(
        cls: Type[T_VBranchGeoData], others: Sequence[T_VBranchGeoData], ctx: BranchGeoDataEditContext
    ) -> T_VBranchGeoData:
        """Merge the parametric data .

        Parameters
        ----------
        other : VBranchParametricData
            The parametric data to merge.

        Returns
        -------
        VBranchParametricData
            The merged parametric data.
        """
        ...

    @abstractmethod
    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        """Flip the parametric data.

        Returns
        -------
        VBranchParametricData
            The flipped parametric data.
        """
        ...

    @abstractmethod
    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> Sequence[Self]:
        """Split the parametric data at a given position.

        Parameters
        ----------
        splits_id : list[int]
            The curve indices at which to split the parametric data. The first and last indices should correspond to the start and end of the curve (i.e., 0 and len(curve)).

        Returns
        -------
        Tuple[VBranchParametricData, VBranchParametricData]
            The parametric data of the two branches after the split.
        """  # noqa: E501
        ...

    @abstractmethod
    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        """Resample the parametric data at the given indices.

        Parameters
        ----------
        index : npt.NDArray[np.int_]
            The indices at which to resample the parametric data.

        Returns
        -------
        Sequence[Self]
            The resampled parametric data.
        """
        ...

    @abstractmethod
    def __eq__(self, other: object) -> bool:
        """Check if two parametric data are equal.

        Parameters
        ----------
        other : object
            The parametric data to compare.

        Returns
        -------
        bool
            True if the parametric data are equal, False otherwise.
        """
        ...

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        """Transform the parametric data using a projection.

        Parameters
        ----------
        projection : FundusProjection
            The projection to apply to the parametric data.

        Returns
        -------
        VBranchParametricData
            The transformed parametric data.
        """
        raise NotImplementedError


####################################################################################################
class VBranchCurveData(VBranchGeoDataBase):
    """``VBranchCurveData`` is a class that stores the parametric data of a vascular graph."""

    def __init__(self, data: np.ndarray) -> None:
        super().__init__()
        self.data: npt.NDArray = data
        self.data.flags.writeable = False

    def copy(self) -> Self:
        return self.__class__(self.data)

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        curve = ctx.curve
        if self.data.shape[0] != curve.shape[0]:
            return (
                f"Branch curve data must have the same length as the branch curve."
                f"(Data provided has shape: {self.data.shape}, but curve length is {curve.shape[0]})"
            )
        return ""

    def is_empty(self) -> bool:
        return not len(self.data)

    @classmethod
    def merge(cls, others: Sequence[Self], ctx: BranchGeoDataEditContext) -> Self:  # type: ignore
        if all(_ is None for _ in others):
            raise ValueError("Cannot merge empty data.")
        return cls(np.concatenate([_.data for _ in others if _ is not None], axis=0))

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        data = np.flip(self.data, axis=0)
        return self.__class__(data)

    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> list[Self]:  # noqa: F821
        return [self.__class__(self.data[start:end]) for start, end in itertools.pairwise(splits_id)]

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        return self

    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        data = self.data[index]
        return self.__class__(data)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchCurveData) and np.array_equal(self.data, other.data)


####################################################################################################
class VBranchCurveScalableData(VBranchCurveData):
    """``VBranchCurveData`` is a class that stores the parametric data of a vascular graph."""

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        data = self.data * ctx.info.get("local_scale", 1)
        return self.__class__(data.astype(self.data.dtype))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchCurveScalableData) and np.array_equal(self.data, other.data)


####################################################################################################
class LeftRightCurveData(VBranchCurveData):
    """``LeftRightCurveData`` is a class that stores the parametric data of a vascular graph."""

    def __init__(self, data: np.ndarray) -> None:
        super().__init__(data)

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        if self.data.ndim < 2 or self.data.shape[1] != 2:
            return "LeftRightCurveData must be a 2D array with 2 columns."
        return super().is_invalid(ctx)

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        data = np.flip(self.data, axis=(0, 1))
        return self.__class__(data)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, LeftRightCurveData) and np.array_equal(self.data, other.data)


####################################################################################################
class BoundariesData(LeftRightCurveData):
    """``BoundariesData`` is a class that stores the parametric data of a vascular graph."""

    def __init__(self, data: np.ndarray) -> None:
        super().__init__(data)

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        if self.data.ndim != 3 or self.data.shape[1:] != (2, 2):
            return "BoundariesData must be a 3D array with shape (N, 2, 2)."
        return super().is_invalid(ctx)

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        data = projection.transform(self.data.reshape((-1, 2))).reshape(self.data.shape)
        return self.__class__(data.astype(self.data.dtype))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BoundariesData) and np.array_equal(self.data, other.data)


####################################################################################################
class VBranchCurveIndex(VBranchGeoDataBase):
    """``VBranchCurveIndex`` stores specific indices of the branch curves."""

    def __init__(self, data: Int1DArrayLike) -> None:
        super().__init__()
        self.data = as_int_1d(data)
        self.data.flags.writeable = False

    def copy(self) -> Self:
        return self.__class__(self.data)

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        self.data = np.sort(self.data)
        self.data.flags.writeable = False
        if len(self.data) and (self.data.max() >= ctx.curve.shape[0] or self.data.min() < 0):
            return f"Branch curve index data must have values between 0 and {ctx.curve.shape[0] - 1}."
        return ""

    def is_empty(self) -> bool:
        return not len(self.data)

    @classmethod
    def merge(cls, others: Sequence[Self], ctx: BranchGeoDataEditContext) -> Self:  # type: ignore
        if all(_ is None for _ in others):
            raise ValueError("Cannot merge empty data.")
        curves_start_index = np.cumsum(
            [0] + [0 if curve is None else curve.shape[0] for curve in ctx.info["curves"][:-1]]
        )
        data = np.concatenate(
            [d.data + start for d, start in zip(others, curves_start_index, strict=True) if d is not None], axis=0
        )
        return cls(data)

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        data = np.flip(ctx.curve.shape[0] - 1 - self.data, axis=0)
        return self.__class__(data)

    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> list[Self]:
        if len(self.data) == 0:
            return [self.__class__(self.data) for _ in range(len(splits_id) - 1)]

        splitted_curveId = []
        start = 0
        start_id = 0
        for split_id in splits_id[1:-1]:
            end = np.searchsorted(self.data[start:], split_id, side="left")
            section_data = self.data[start : start + end]
            splitted_curveId.append(self.__class__(section_data - start_id))
            start += end
            start_id = split_id
        splitted_curveId.append(self.__class__(self.data[start:] - start_id))

        return splitted_curveId

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        return self

    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty():
            return self
        if (inverted := ctx.info.get("inverted_resample_index")) is None:
            inverted = invert_lookup(index, max_index=ctx.curve.shape[0] - 1)
            ctx.info["inverted_resample_index"] = inverted
        data = inverted[self.data]
        data = np.unique(data)
        if data.size > 0 and data[0] == -1:
            data = data[1:]
        return self.__class__(data)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchCurveIndex) and np.array_equal(self.data, other.data)


####################################################################################################
class VBranchTangents(VBranchGeoDataBase):
    """``VBranchTangents`` is a class that stores the tangents of a branch of a vascular graph."""

    def __init__(self, data: PointArrayLike) -> None:
        super().__init__()
        self.data = as_points(data)
        self.data.flags.writeable = False

    def copy(self) -> Self:
        return self.__class__(self.data)

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        curve = ctx.curve
        if self.data.shape[0] != curve.shape[0]:
            return (
                f"Branch tangents data must have the same length as the branch curve."
                f"(Data provided has shape: {self.data.shape}, but curve length is {curve.shape[0]}.)"
            )
        return ""

    def is_empty(self) -> bool:
        return not len(self.data)

    @classmethod
    def merge(cls, others: list[Self], ctx: BranchGeoDataEditContext) -> Self:  # type: ignore
        if all(_ is None for _ in others):
            raise ValueError("Cannot merge empty data.")
        return cls(np.concatenate([_.data for _ in others if _ is not None], axis=0))

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        data = -np.flip(self.data, axis=0)
        return self.__class__(data)

    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> list[Self]:
        return [self.__class__(self.data[start:end]) for start, end in itertools.pairwise(splits_id)]

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty() or isinstance(projection, Translation):
            return self
        p1 = projection.transform(ctx.curve + self.data)
        if (p0 := ctx.info.get("transformed_curve", None)) is None:
            p0 = projection.transform(ctx.curve)
        return self.__class__(p1 - p0)

    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        data = self.data[index]
        return self.__class__(data)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchTangents) and np.array_equal(self.data, other.data)


####################################################################################################
class VBranchTipsData(VBranchGeoDataBase):
    """``VBranchTipsData`` is a class that stores a data associated with the tips of a vascular branch."""

    def __init__(self, data: npt.ArrayLike) -> None:
        super().__init__()
        data = np.asarray(data, dtype=self.dtype())
        expected_shape = (2, *self.data_shape())
        assert data.shape == expected_shape, (
            f"{self.__class__.__qualname__} data shape must be {expected_shape} but {data.shape} was provided."
        )
        self.data = data
        self.data.flags.writeable = False

    def copy(self) -> Self:
        return self.__class__(self.data)

    @classmethod
    @abstractmethod
    def data_shape(cls) -> Tuple[int, ...]: ...

    @classmethod
    def dtype(cls):
        return float

    @classmethod
    def create_empty(cls) -> Self:
        return cls([cls.empty_data()] * 2)

    @classmethod
    def empty_data(cls) -> np.ndarray:
        nan = np.empty(cls.data_shape(), dtype=cls.dtype())
        nan.fill(float("nan"))
        return nan

    def is_empty(self) -> bool:
        return not np.all(np.isnan(self.data))

    @classmethod
    def merge(cls, others: list[Self], ctx: BranchGeoDataEditContext) -> Self:  # type: ignore
        if all(_ is None for _ in others):
            return cls.create_empty()
        return cls(
            [
                others[0].data[0] if others[0] is not None else cls.empty_data(),
                others[-1].data[1] if others[-1] is not None else cls.empty_data(),
            ]
        )

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        data = np.flip(self.data, axis=0)
        return self.__class__(data)

    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> list[Self]:
        nan = self.empty_data()
        cls = self.__class__
        return (
            [cls(np.array([self.data[0], nan]))]
            + [self.create_empty() for _ in range(len(splits_id) - 3)]
            + [cls(np.array([nan, self.data[1]]))]
        )

    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        return self

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchTipsData) and np.array_equal(self.data, other.data)


####################################################################################################
class VBranchTipsScalarData(VBranchTipsData):
    """``VBranchTipsScalarData`` is a class that stores a scalar associated with the tips of a vascular branch."""

    @classmethod
    def data_shape(cls) -> Tuple[int, ...]:
        return ()

    @classmethod
    def empty_data(cls) -> np.ndarray:
        return np.array(float("nan"), dtype=float)

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        return self

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchTipsScalarData) and np.array_equal(self.data, other.data)


####################################################################################################
class VBranchTipsScalableScalarData(VBranchTipsScalarData):
    """``VBranchTipsScalableScalarData`` is a class that stores a scalar associated with the tips of a vascular branch."""  # noqa: E501

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if (local_scale := ctx.info.get("local_scale", None)) is None:
            return self
        data = self.data * local_scale[[0, -1]]
        return self.__class__(data.astype(self.data.dtype))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchTipsScalableScalarData) and np.array_equal(self.data, other.data)


####################################################################################################
class VBranchTipsDoublePointsData(VBranchTipsData):
    """``VBranchTipsScalarData`` is a class that stores a scalar associated with the tips of a vascular branch."""

    @classmethod
    def data_shape(cls) -> Tuple[int, ...]:
        return (2, 2)

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty():
            return self
        data = projection.transform(self.data.reshape(-1, 2)).reshape(self.data.shape)
        return self.__class__(data.astype(self.data.dtype))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchTipsDoublePointsData) and np.array_equal(self.data, other.data)


####################################################################################################
class VBranchTipsTangents(VBranchTipsData):
    """``VBranchTipsTangents`` is a class that stores the tangents associated with the tips of a vascular branch."""

    @classmethod
    def data_shape(cls) -> Tuple[int, ...]:
        return (2,)

    @classmethod
    def empty_data(cls) -> np.ndarray:
        return np.zeros(2, dtype=float)

    def is_empty(self) -> bool:
        return not np.all(np.isnan(self.data) | (self.data == 0))

    def flip(self, ctx: BranchGeoDataEditContext) -> Self:
        data = np.flip(self.data, axis=0)  # No need to negate tangent tips are oriented in opposite direction
        return self.__class__(data)

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty() or isinstance(projection, Translation):
            return self
        p0 = np.stack([ctx.curve[0], ctx.curve[-1]])
        p1 = p0 + self.data
        p0, p1 = projection.transform(p0), projection.transform(p1)
        return self.__class__(p1 - p0)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchTipsTangents) and np.array_equal(self.data, other.data)


####################################################################################################
class VBranchBSpline(VBranchGeoDataBase):
    """``VBranchBSpline`` is a class that stores the B-spline representation of a branch of a vascular graph."""

    def __init__(self, data: BSplineLike) -> None:
        super().__init__()
        if not isinstance(data, BSpline):
            data = BSpline.as_bspline(data)
        self.data: BSpline = data

    def copy(self) -> Self:
        return self.__class__(self.data)

    def is_invalid(self, ctx: BranchGeoDataEditContext) -> str:
        curve = ctx.curve
        if curve is None or len(curve) <= 1:
            if len(self.data):
                return "The B-spline representation of a curve-less branch must be empty."
            else:
                return ""
        elif len(self.data) == 0:
            return "The B-spline representation of a branch must have at least one segment."
        if self.data[0].p0 != curve[0] or self.data[-1].p1 != curve[-1]:
            return (
                f"The B-spline representation of the branch must start at the first point of the curve "
                f"and end at the last point of the curve. "
                f"(Data provided: "
                f"{self.data[0].p0} != {curve[0]} or {self.data[-1].p1} != {curve[-1]})"
            )
        return ""

    def is_empty(self) -> bool:
        return not len(self.data)

    @classmethod
    def merge(cls, others: list[Self], ctx: BranchGeoDataEditContext) -> Self:  # type: ignore
        bspline = BSpline()
        for o, other in enumerate(others):
            if other is not None and len(other.data) != 0:
                bspline |= other.data
            else:
                curve = ctx.info["curves"][o]
                if curve.shape[0] == 1:
                    p = Point(*curve[0])
                    if o == 0:
                        if len(others) > 1 and others[1] is not None and len(others[1].data) != 0:
                            p1 = others[1].data[0].p0
                            c1 = others[1].data[0].c1_sym(relative=False)
                            bspline += [BezierCubic(p, p, c1, p1)]
                        else:
                            bspline += [BezierCubic(p, p, p, p)]
                    elif o == len(others) - 1:
                        if len(bspline) > 0:
                            p0 = bspline[-1].p1
                            c0 = bspline[-1].c0_sym(relative=False)
                            bspline += [BezierCubic(p0, c0, p, p)]
                        else:
                            bspline += [BezierCubic(p, p, p, p)]

        return cls(bspline)

    def flip(self, ctx: BranchGeoDataEditContext) -> VBranchBSpline:
        return self.__class__(self.data.flip())

    def split(self, splits_id: list[int], ctx: BranchGeoDataEditContext) -> list[Self]:
        return [self.__class__(BSpline.fit(c)[0]) for c in ctx.info["new_curves"]]

    def __repr__(self) -> str:
        return f"VBranchBSpline({self.data})"

    def transform(self, projection: Transform, ctx: BranchGeoDataEditContext) -> Self:
        if self.is_empty():
            return self
        return self.__class__(self.data.transform(projection, round_p=True))

    def resample(self, index: Int1DArray, ctx: BranchGeoDataEditContext) -> Self:
        return self

    def __eq__(self, other: object) -> bool:
        return isinstance(other, VBranchBSpline) and self.data == other.data


####################################################################################################
class VBranchGeoDescriptor[T: VBranchGeoDataBase](str):
    """``VBranchGeoDescriptor`` is a class that describes a branch geometrical attribute."""

    def __new__(cls, name: str, geo_type: Type[T], empty: T) -> Self:
        return super().__new__(cls, name)

    def __getnewargs__(self) -> Tuple[str, Type[T], T]:  # type: ignore
        return (self.name, self.geo_type, self._empty)

    def __init__(self, name: str, geo_type: Type[T], empty: T) -> None:
        self.geo_type = geo_type
        self._empty = empty

    def __copy__(self) -> Self:
        return self.__class__(self, self.geo_type, self._empty)

    @property
    def name(self) -> str:
        return str(self)

    @property
    def empty(self) -> T:
        return self._empty

    def __hash__(self) -> int:
        return super().__hash__()

    def __eq__(self, value: object) -> bool:
        if isinstance(value, VBranchGeoDescriptor):
            return super().__eq__(value) and self.geo_type == value.geo_type
        elif isinstance(value, str):
            return super().__eq__(value)
        return False

    @staticmethod
    def parse(key: VBranchGeoDataKey, geo_type: Type[T] | None = None) -> VBranchGeoDescriptor[T]:
        if isinstance(key, Type) and issubclass(key, VBranchGeoDataBase):
            key = VBranchGeoData.Fields.by_type(key)
        if isinstance(key, VBranchGeoDescriptor):
            if geo_type is not None and (key.geo_type is None or not issubclass(key.geo_type, geo_type)):
                raise ValueError(
                    f"Invalid branch geometrical attribute type: "
                    f"{None if key.geo_type is None else key.geo_type.__name__} (for attribute: {key}). "
                    f"Expected type is: {geo_type.__name__}."
                )
            return key  # type: ignore
        elif isinstance(key, str):
            assert VBranchGeoData.Fields.has_name(key), f"Unknown VBranchGeoField name: {key}"
            desc = VBranchGeoData.Fields.by_name(key)
            if geo_type is not None and (desc.geo_type is None or not issubclass(desc.geo_type, geo_type)):
                raise ValueError(
                    "Invalid branch geometrical attribute type: "
                    f"{None if desc.geo_type is None else desc.geo_type.__name__} "
                    f"(for attribute: {key}). Expected type is: {geo_type.__name__}."
                )
            return desc
        raise ValueError(f"Invalid type for geo descriptor: {type(key)}")


class VBranchGeoFields:
    """``VBranchGeoFields`` is an enumeration of the fields of a branch of a vascular graph."""

    #: The tangent of the branch at each skeleton point.
    TANGENTS = VBranchGeoDescriptor("TANGENTS", VBranchTangents, VBranchTangents(np.empty((0, 2), dtype=np.float32)))

    #: The calibre of the branch at each skeleton point.
    CALIBRES = VBranchGeoDescriptor(
        "CALIBRES", VBranchCurveScalableData, VBranchCurveScalableData(np.empty((0,), dtype=np.float32))
    )

    #: The position of the left and right boundaries of the branch.
    BOUNDARIES = VBranchGeoDescriptor("BOUNDARIES", BoundariesData, BoundariesData(np.empty((0, 2, 2), dtype=np.int_)))

    #: The curvature of the branch at each skeleton point.
    CURVATURES = VBranchGeoDescriptor(
        "CURVATURES", VBranchCurveData, VBranchCurveData(np.empty((0,), dtype=np.float32))
    )

    #: The curvature roots of the branch.
    CURVATURE_ROOTS = VBranchGeoDescriptor(
        "CURVATURE_ROOTS", VBranchCurveIndex, VBranchCurveIndex(np.empty((0,), dtype=np.int_))
    )

    #: The B-spline representation of the branch.
    BSPLINE = VBranchGeoDescriptor("BSPLINE", VBranchBSpline, VBranchBSpline(BSpline([])))

    #: The tangents at the branches tips.
    TIPS_TANGENT = VBranchGeoDescriptor("TIPS_TANGENT", VBranchTipsTangents, VBranchTipsTangents.create_empty())

    #: The calibre at the branches tips.
    TIPS_CALIBRE = VBranchGeoDescriptor(
        "TIPS_CALIBRE", VBranchTipsScalableScalarData, VBranchTipsScalableScalarData.create_empty()
    )

    #: The position of the left and right boundaries of the branches tips.
    TIPS_BOUNDARIES = VBranchGeoDescriptor(
        "TIPS_BOUNDARIES", VBranchTipsDoublePointsData, VBranchTipsDoublePointsData.create_empty()
    )

    @classmethod
    def by_type[T: VBranchGeoDataBase](cls, geo_type: type[T]) -> VBranchGeoDescriptor[T]:
        if geo_type is VBranchTangents:
            return cls.TANGENTS  # pyright: ignore[reportReturnType]
        if geo_type is VBranchBSpline:
            return cls.BSPLINE  # pyright: ignore[reportReturnType]
        if geo_type is VBranchTipsTangents:
            return cls.TIPS_TANGENT  # pyright: ignore[reportReturnType]

        raise ValueError(f"Impossible to infer VBranchGeoField from geo type: {geo_type}.")

    @classmethod
    def has_name(cls, name: str) -> bool:
        """Check if a field with the given name exists.

        Parameters
        ----------
        name : str
            The name of the field.

        Returns
        -------
        bool
            True if the field exists, False otherwise.
        """
        return isinstance(cls.__dict__.get(name), VBranchGeoDescriptor)

    @classmethod
    def by_name(cls, name: str) -> VBranchGeoDescriptor[T_VBranchGeoData]:
        """Get a VBranchGeoDescriptor by its name.

        Parameters
        ----------
        name : str
            The name of the field.

        Returns
        -------
        VBranchGeoDescriptor[T_VBranchGeoData]
            The corresponding VBranchGeoDescriptor.

        Raises
        ------
        ValueError
            If the field name is unknown.

        Examples
        --------
        >>> VBranchGeoFields.by_name("TANGENTS").geo_type == VBranchTangents
        True
        >>> VBranchGeoFields.by_name("BSPLINE").geo_type == VBranchBSpline
        True
        """
        if name in cls.__dict__:
            return cls.__dict__[name]
        raise ValueError(f"Unknown VBranchGeoField name: {name}")


#: The type of curated dictionary of geometric data for branches.
VBranchGeoDict: TypeAlias = Dict[str, list[VBranchGeoDataBase]]

#: All the types which may be converted to a VBranchGeoData object.
type VBranchGeoDataLike[T: VBranchGeoDataBase] = np.ndarray | BSpline | T

#: All the types which may be used to refer to a VBranchGeoData object.
type VBranchGeoDataKey[T: VBranchGeoDataBase] = VBranchGeoDescriptor[T] | str | T

#: The type of uncurated dictionary of geometric data for branches.
VBranchGeoDictUncurated: TypeAlias = Dict[VBranchGeoDataKey, list[VBranchGeoDataLike | None]]


class VBranchGeoData:
    """``VBranchGeoData`` is a utility class [...] ."""

    Type: TypeAlias = Type[VBranchGeoDataBase]
    Base = VBranchGeoDataBase
    CurveData = VBranchCurveData
    Descriptor = VBranchGeoDescriptor
    Fields = VBranchGeoFields

    Dict = VBranchGeoDict
    DataLike = VBranchGeoDataLike
    Key = VBranchGeoDataKey

    BSpline = VBranchBSpline
    Curve = VBranchCurveData
    Tangents = VBranchTangents
    TipsData = VBranchTipsData
    TipsTangents = VBranchTipsTangents
    TipsScalar = VBranchTipsScalarData
    Tips2Points = VBranchTipsDoublePointsData

    @staticmethod
    def from_data(
        data: np.ndarray | BSpline | VBranchGeoDataBase, typehint: Type[VBranchGeoDataBase] | None = None
    ) -> VBranchGeoDataBase:
        """Create a parametric data object from an array.

        Parameters
        ----------
        array : np.ndarray
            The array to create the parametric data from.

        Returns
        -------
        VBranchParametricData
            The parametric data object.
        """
        if typehint is not None:
            if isinstance(data, typehint):
                return data
            elif isinstance(data, VBranchGeoDataBase):
                if isinstance(data, VBranchCurveData) and typehint is VBranchCurveScalableData:
                    return VBranchCurveScalableData(data.data)
                elif isinstance(data, VBranchTipsScalarData) and typehint is VBranchTipsScalableScalarData:
                    return VBranchTipsScalableScalarData(data.data)
                else:
                    raise ValueError(f"Invalid VBranchGeoData type: {type(data)}. Expected {typehint}.")
            return typehint(data)
        else:
            if isinstance(data, VBranchGeoDataBase):
                return data
            if isinstance(data, BSpline):
                return VBranchGeoData.BSpline(data)
            if isinstance(data, np.ndarray):
                return VBranchGeoData.Curve(data)
            raise ValueError(f"Invalid VBranchGeoData type: {type(data)}.")

    @staticmethod
    def registered_type_name(data: VBranchGeoDataBase | list[VBranchGeoDataBase | None]) -> str:
        if isinstance(data, list):
            data = next(_ for _ in data if _ is not None)
        try:
            return next(name for name, t in _registered_vbranch_geo_data_types.items() if data.__class__ is t)
        except StopIteration:
            raise ValueError(f"Unknown type: {type(data)}. Make sure corresponding type was imported.") from None

    @staticmethod
    def parse_geo_dict(
        data: VBranchGeoDictUncurated, vgeo_data_object
    ) -> Tuple[VBranchGeoDict, Dict[str, VBranchGeoDescriptor]]:
        """Parse a dictionary of geometric data.

        Parameters
        ----------
        data : VBranchGeoDictExtended
            The dictionary of geometric data to parse.

        Returns
        -------
        VBranchGeoDict
            The parsed geometric data.
        """
        branches_geo_data: VBranchGeoDict = {}
        branches_geo_descriptors: Dict[str, VBranchGeoDescriptor] = {}

        for geo_desc, branches_data in data.items():
            geo_desc = VBranchGeoDescriptor.parse(geo_desc)
            geo_type = geo_desc.geo_type

            for branch_id, attr_data in enumerate(branches_data):
                try:
                    attr_data = (
                        VBranchGeoData.from_data(attr_data, geo_type) if attr_data is not None else geo_desc.empty
                    )
                except ValueError as e:
                    raise ValueError(
                        f"Invalid type for attribute {geo_desc} of branch {branch_id}. " + str(e)
                    ) from None
                if geo_type is None:
                    geo_type = type(attr_data)

                is_invalid = attr_data.is_invalid(vgeo_data_object._geodata_edit_ctx(branch_id))
                if is_invalid:
                    raise ValueError(f"Invalid attribute {geo_desc} of branch {branch_id}.\n{is_invalid}")
            if geo_desc.geo_type is None:
                geo_desc = VBranchGeoDescriptor(geo_desc, geo_type)
            branches_geo_data[geo_desc] = branches_data
            branches_geo_descriptors[geo_desc] = geo_desc

        return branches_geo_data, branches_geo_descriptors

    @staticmethod
    def isinstance_key(type_key: object) -> bool:
        """Check if an object is a valid VBranchGeoDataKey.

        Parameters
        ----------
        type_key : object
            The object to check.

        Returns
        -------
        bool
            True if the object is a valid VBranchGeoDataKey, False otherwise.
        """
        return (
            isinstance(type_key, VBranchGeoDescriptor)
            or isinstance(type_key, str)
            or (isinstance(type_key, type) and issubclass(type_key, VBranchGeoDataBase))
        )

    @staticmethod
    def save(data: VBranchGeoDict, filename: str | Path | None = None) -> NumpyDict:
        """Save a dictionary of branches geometric data to a numpy dictionary.

        Parameters
        ----------
        data :
            The dictionary of branches geometric data to save.
        filename : str  |  Path | None, optional
            The file to save the branches geometric data to. If not provided, the data is not saved to a file.


        Returns
        -------
        NumpyDict
            The branches geometric data as a dictionary of numpy arrays.
        """
        out = {}
        for k, v in data.items():
            type_name = VBranchGeoData.registered_type_name(v)
            out[type_name + "::" + k] = v

        if filename is not None:
            save_numpy_dict(out, filename)
        return out

    @staticmethod
    def load(filename: str | Path | NumpyDict, branch_count: int) -> VBranchGeoDict:
        """
        Load a dictionary of geometric data from a file.

        Parameters
        ----------
        filename : str | Path | NumpyDict
            The file to load the geometric data from.

        Returns
        -------
        VBranchGeoDict
            The loaded geometric data.
        """
        if isinstance(filename, (str, Path)):
            file_data = load_numpy_dict(filename)
        else:
            file_data = filename

        data = {}
        for k, v in file_data.items():
            type_name, k = k.split("::")
            assert type_name in _registered_vbranch_geo_data_types, (
                f"Unknown type: {type_name}. Make sure corresponding type was imported."
            )
            geodata_type = _registered_vbranch_geo_data_types[type_name]
            if VBranchGeoFields.has_name(k) and (geo_fields := VBranchGeoFields.by_name(k)).geo_type is geodata_type:
                empty = geo_fields.empty
            else:
                raise ValueError(f"Unknown field: {k}. Make sure corresponding type was imported.")
            if isinstance(v, list):
                field_data: dict[int, np.ndarray] = {i: _ for i, _ in enumerate(v)}  # type: ignore
            else:
                assert isinstance(v, dict), f"Invalid data format for field: {k}. Expected list or dict, got {type(v)}."
                field_data = {int(k): v for k, v in v.items()}  # type: ignore
            geo_data = [
                empty if (b_data := field_data.get(b)) is None else VBranchGeoData.from_data(b_data, geodata_type)
                for b in range(branch_count)
            ]
            data[k] = geo_data

        return data

    @staticmethod
    def geodata_type(name: Type[VBranchGeoDataBase] | str) -> Type[VBranchGeoDataBase]:
        """Return the type of a registered branch geometrical attribute.

        Parameters
        ----------
        name : str
            The name of the branch geometrical attribute.

        Returns
        -------
        Type[VBranchGeoDataBase]
            The type of the branch geometrical attribute.
        """
        if isinstance(name, str):
            try:
                return _registered_vbranch_geo_data_types[name]
            except KeyError:
                raise ValueError(f"Unknown branch geometrical attribute type: {name}.") from None
        elif issubclass(name, VBranchGeoDataBase):
            return name
        raise ValueError(f"Invalid type for branch geometrical attribute: {name}.")
