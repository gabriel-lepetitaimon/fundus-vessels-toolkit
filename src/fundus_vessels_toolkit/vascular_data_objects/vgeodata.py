from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, overload
from weakref import ref

import numpy as np
import numpy.typing as npt

from fundus_toolkits import FundusData
from fundus_toolkits.transform import AffineTransform, IdentityTransform, Transform, Translation
from glakit.geometry import (
    Float2DArray,
    IntPoint,
    IntPointArray,
    IntPointArrayLike,
    IntPointMap,
    IntRect,
    IntRectLike,
    Point,
    PointArray,
    PointArrayLike,
    PointMap,
    as_int_points,
    as_int_rect,
    as_points,
)
from glakit.typing import (
    Bool1DArray,
    Bool1DArrayLike,
    Float1DArray,
    Int1DArray,
    Int1DArrayLike,
    Int1DArrayLikeStrict,
    Int2DArray,
    IntPairArray,
    as_bool_1d,
    as_float_1d,
    as_int_1d,
)

from ..utils.bezier import BSpline, BSplineLike
from ..utils.cluster import remove_consecutive_duplicates
from ..utils.cpp_optimized import discontiguous_index
from ..utils.data_io import NumpyDict, load_numpy_dict, save_numpy_dict
from ..utils.exceptions import CheckReport
from ..utils.lookup_array import invert_lookup, reorder_array
from ..utils.math import nearest_point_on_segment
from ..utils.numpy import array_is_equal, array_list_is_equal, readonly
from ..utils.rasterization import line
from .vbranch_geodata import (
    BranchGeoDataEditContext,
    VBranchBoundaries,
    VBranchBSpline,
    VBranchCalibre,
    VBranchCurvature,
    VBranchCurvatureRoots,
    VBranchGeoDataBase,
    VBranchGeoDataLike,
    VBranchSkeletonData,
    VBranchTangent,
    VBranchTipBoundaries,
    VBranchTipCalibre,
    VBranchTipData,
    VBranchTipTangent,
)

if TYPE_CHECKING:
    from .vgraph import VGraph

EMPTY_CURVE = readonly(IntPointArray.empty())
INTEGRITY_CHECK: Literal[False, "raise", "warn"] = False


class VBranchGeoKey[T: VBranchGeoDataBase](str):
    """Typed string key associating an attribute name to its VBranchGeoDataBase subclass."""

    _REGISTRY: ClassVar[dict[str, VBranchGeoKey[Any]]] = {}
    data_type: type[T]

    def __new__(cls, name: str, data_type: type[T]) -> Self:
        obj = super().__new__(cls, name)
        obj.data_type = data_type
        cls._REGISTRY[name] = obj
        return obj

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (str(self), self.data_type))

    @classmethod
    def resolve[U: VBranchGeoDataBase](cls, key: VBranchGeoKey[U] | str) -> VBranchGeoKey[U]:
        if isinstance(key, VBranchGeoKey):
            cls._REGISTRY.setdefault(str(key), key)
            return key
        if isinstance(key, str) and key in cls._REGISTRY:
            return cls._REGISTRY[key]
        raise KeyError(f"Unknown VBranchGeoKey '{key}'. Instantiate a VBranchGeoKey first.")


class VBranchTipGeoKey[T: VBranchTipData, SkelT: VBranchSkeletonData](VBranchGeoKey[T]):
    """Typed key for branch tip attributes with optional inference from a skeleton key."""

    skeleton_key: VBranchGeoKey[SkelT] | None

    def __new__(
        cls,
        name: str,
        data_type: type[T],
        skeleton_key: VBranchGeoKey[SkelT] | None = None,
    ) -> Self:
        assert issubclass(data_type, VBranchTipData), (
            f"The provided data_type must be a subclass of VBranchTipData, got {data_type.__name__}"
        )
        obj = super().__new__(cls, name, data_type)
        obj.skeleton_key = skeleton_key
        return obj

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (str(self), self.data_type, self.skeleton_key))


class Keys:
    TANGENTS = VBranchGeoKey("TANGENTS", VBranchTangent)
    CALIBRES = VBranchGeoKey("CALIBRES", VBranchCalibre)
    BOUNDARIES = VBranchGeoKey("BOUNDARIES", VBranchBoundaries)
    CURVATURES = VBranchGeoKey("CURVATURES", VBranchCurvature)
    CURVATURE_ROOTS = VBranchGeoKey("CURVATURE_ROOTS", VBranchCurvatureRoots)
    BSPLINE = VBranchGeoKey("BSPLINE", VBranchBSpline)

    TIPS_TANGENT = VBranchTipGeoKey("TIPS_TANGENT", VBranchTipTangent, skeleton_key=TANGENTS)
    TIPS_CALIBRE = VBranchTipGeoKey("TIPS_CALIBRE", VBranchTipCalibre, skeleton_key=CALIBRES)
    TIPS_BOUNDARIES = VBranchTipGeoKey("TIPS_BOUNDARIES", VBranchTipBoundaries, skeleton_key=BOUNDARIES)

    resolve = VBranchGeoKey.resolve

    @classmethod
    def all_keys(cls) -> list[VBranchGeoKey[Any]]:
        return list(VBranchGeoKey._REGISTRY.values())


type VBranchGeoDict = dict[VBranchGeoKey[Any], list[VBranchGeoDataBase]]
type VBranchGeoDictUncurated = Mapping[VBranchGeoKey[Any] | str, Sequence[Any]]


class VGeoData:
    """``VGeometricData`` stores the geometric data of a vascular graph."""

    @classmethod
    def resolve_key[T: VBranchGeoDataBase](cls, key: VBranchGeoKey[T] | str) -> VBranchGeoKey[T]:
        return VBranchGeoKey.resolve(key)

    _node_coord: PointArray
    _branch_curve: list[IntPointArray]
    _branch_attr: VBranchGeoDict
    _domain: IntRect
    _parent_graph: ref[VGraph] | None
    _fundus_data: FundusData | None

    def __init__(
        self,
        node_coord: PointArrayLike,
        branch_curve: list[IntPointArray | None],
        domain: IntRectLike,
        branch_attr: VBranchGeoDictUncurated | None = None,
        parent_graph: VGraph | None = None,
        fundus_data: FundusData | None = None,
    ):
        self._node_coord = as_points(node_coord)
        self._branch_curve = [readonly(as_int_points(c)) if c is not None else EMPTY_CURVE for c in branch_curve]
        self._domain = as_int_rect(domain, positive_size=True)

        self._branch_attr: VBranchGeoDict = {}
        if branch_attr is not None:
            for raw_key, items in branch_attr.items():
                self.set_branch_data(raw_key, items)

        self.parent_graph = parent_graph
        self.fundus_data = fundus_data.to_immutable() if fundus_data is not None else None

        if INTEGRITY_CHECK:
            self.check_integrity()

    def save(self, filename: str | Path | None = None) -> NumpyDict:
        out: NumpyDict = {
            "node_coord": np.asarray(self._node_coord),
            "domain": np.asarray(self._domain),
            "branch_count": np.array(self.branch_count, dtype=np.int64),
            "branch_curves": {f"{i:04d}": c for i, c in enumerate(self._branch_curve)},
            "branch_attrs": {
                str(key): {f"{b_id:04d}": item.to_numpy() for b_id, item in enumerate(values) if not item.is_empty()}
                for key, values in self._branch_attr.items()
            },
        }
        if filename is not None:
            save_numpy_dict(out, filename)
        return out

    @classmethod
    def load(
        cls,
        filename: str | Path | NumpyDict,
        parent_graph: VGraph | None = None,
        fundus_data: FundusData | None = None,
    ) -> VGeoData:
        """Load the geometric data from a numpy dictionary.

        Parameters
        ----------
        filename : str | Path | NumpyDict
            The path to the file where to save the data or a dictionary generated by :meth:`save`.

        parent_graph : VGraph | None
            The parent graph to associate with the loaded data.
        fundus_data : FundusData | None
            The fundus data to associate with the loaded data.

        Returns
        -------
        VGeoData
            The geometric data object.
        """
        data = load_numpy_dict(filename)

        B = range(int(data["branch_count"]))  # type: ignore
        return cls(
            node_coord=data["node_coord"],  # type: ignore
            domain=data["domain"],  # type: ignore
            branch_curve=[data["branch_curves"].get(f"{b:04d}") for b in B],  # type: ignore
            branch_attr={  # type: ignore
                key: [attr.get(f"{b:04d}") for b in B]  # type: ignore
                for key, attr in data.get("branch_attrs", {}).items()  # type: ignore
            },
            parent_graph=parent_graph,
            fundus_data=fundus_data,
        )

    @classmethod
    def load_legacy(
        cls,
        filename: str | Path | NumpyDict,
        parent_graph: VGraph | None = None,
        fundus_data: FundusData | None = None,
    ) -> VGeoData:
        data = load_numpy_dict(filename, legacy=True)
        B = len(data["branches_curve"])  # type: ignore
        branch_attr = {}
        old_branch_attr = data.get("branches_attr", {})
        if old_branch_attr:
            for old_key in {
                "VBranchTipsTangents::TIPS_TANGENT",
                "VBranchTipsScalarData::TIPS_CALIBRE",
                "VBranchTipsBoundaries::TIPS_BOUNDARIES",
                "VBranchTangents::TANGENTS",
                "VBranchCurveData::CALIBRES",
                "BoundariesData::BOUNDARIES",
                "VBranchCurveData::CURVATURES",
                "VBranchCurveIndex::CURVATURE_ROOTS",
                "VBranchBSpline::BSPLINE",
            }:
                if old_key in old_branch_attr:
                    new_key = old_key.split("::")[-1]
                    attr_data = old_branch_attr[old_key]
                    branch_attr[new_key] = [_.data if _ is not None else None for _ in attr_data]  # type: ignore

        return cls(
            node_coord=data["nodes_coord"],  # type: ignore
            domain=data["domain"],  # type: ignore
            branch_curve=list(data["branches_curve"]),  # type: ignore
            branch_attr=branch_attr,
            parent_graph=parent_graph,
            fundus_data=fundus_data,
        )

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if (
            not isinstance(other, VGeoData)
            or len(self._branch_curve) != len(other._branch_curve)
            or self._domain != other._domain
            or not array_is_equal(self._node_coord, other._node_coord)
            or not array_list_is_equal(self._branch_curve, other._branch_curve)
        ):
            return False
        if set(self._branch_attr.keys()) != set(other._branch_attr.keys()):
            return False
        return all(self._branch_attr[k] == other._branch_attr[k] for k in self._branch_attr)

    @classmethod
    def empty(cls, parent_graph: VGraph | None = None) -> VGeoData:
        """Create an empty geometric data object."""
        return cls(
            node_coord=np.empty((0, 2), dtype=np.float32),
            branch_curve=[],
            domain=IntRect.EMPTY(),
            parent_graph=parent_graph,
        )

    @classmethod
    def empty_like(cls, other: VGeoData, parent_graph: VGraph | Literal["other"] | None = "other") -> VGeoData:
        """Create an empty geometric data object with the same domain and nodes as another geometric data object."""
        return cls(
            node_coord=np.empty((0, 2), dtype=np.float32),
            branch_curve=[],
            domain=other.domain,
            parent_graph=other.parent_graph if parent_graph == "other" else parent_graph,
        )

    def copy(self, parent_graph: VGraph | Literal["same"] | None = "same") -> VGeoData:
        """Return a shallow copy of the object."""
        other = copy(self)
        other._node_coord = self._node_coord.copy()
        other._branch_curve = copy(self._branch_curve)
        other._branch_attr = {k: copy(v) for k, v in self._branch_attr.items()}
        if parent_graph == "same":
            other._parent_graph = None
            if self._parent_graph is not None and (parent_graph := self._parent_graph()) is not None:
                other._parent_graph = ref(parent_graph)
        else:
            other._parent_graph = ref(parent_graph) if parent_graph is not None else None
        return other

    def __getstate__(self) -> dict[str, Any]:
        # Swap the weakref to a regular reference for serialization
        state = self.__dict__.copy()
        parent_graph = state.pop("_parent_graph", None)
        state["parent_graph"] = parent_graph() if parent_graph is not None else None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Swap the regular reference to a weakref after deserialization
        parent_graph = state.pop("parent_graph", None)
        state["_parent_graph"] = ref(parent_graph) if parent_graph is not None else None
        self.__dict__.update(state)

    ####################################################################################################################
    #  === BASE PROPERTIES ===
    ####################################################################################################################
    @property
    def parent_graph(self) -> VGraph:
        """Return the parent graph of this geometric data."""
        if self._parent_graph is None:
            raise AttributeError("The parent graph of this geometric data is not set.")
        return self._parent_graph()  # type: ignore

    @parent_graph.setter
    def parent_graph(self, graph: VGraph | None) -> None:
        """Set the parent graph of the geometric data."""
        if graph is None:
            self._parent_graph = None
        else:
            if getattr(self, "_parent_graph", None) is not None:
                raise AttributeError("The parent graph of this geometric data is already set.")
            self._parent_graph = ref(graph)

    @property
    def domain(self) -> IntRect:
        """Return the domain of the geometric data."""
        return self._domain

    @property
    def node_count(self) -> int:
        """Return the number of nodes whose geometric data are stored in this object."""
        return self._node_coord.shape[0]

    @overload
    def node_coord(self, ids: int, *, apply_domain: bool = False) -> Point: ...
    @overload
    def node_coord(self, ids: Int1DArrayLikeStrict | None = None, *, apply_domain: bool = False) -> PointArray: ...
    def node_coord(self, ids: Int1DArrayLike | None = None, *, apply_domain: bool = False) -> Point | PointArray:
        """Return the coordinates of the nodes in the graph."""

        if ids is None:
            coord = self._node_coord
            is_single = False
        else:
            is_single = np.isscalar(ids)
            coord = self._node_coord[as_int_1d(ids)]
        if apply_domain:
            coord += np.array(self.domain.top_left)[None, :]
        return coord if not is_single else coord[0]

    def set_node_coord(self, coord: PointArrayLike, ids: Int1DArrayLike | None = None) -> None:
        """Set the coordinates of the nodes in the graph."""
        coord = as_points(coord)
        if ids is None:
            assert coord.shape[0] == self.node_count, (
                f"Invalid number of coordinates. Expected {self.node_count}, got {coord.shape[0]}."
            )
            self._node_coord = coord
        else:
            ids = as_int_1d(ids)
            assert coord.shape[0] == len(ids), "The number of coordinates should be the same as the number of nodes."
            self._node_coord[ids] = coord

    @property
    def branch_count(self) -> int:
        """Return the number of branches whose geometric data are stored in this object."""
        return len(self._branch_curve)

    @overload
    def has_branch_curve(self, ids: int) -> bool: ...
    @overload
    def has_branch_curve(self, ids: Int1DArrayLikeStrict | None = None) -> Bool1DArray: ...
    def has_branch_curve(self, ids: Int1DArrayLike | None = None) -> bool | Bool1DArray:
        """Return whether the branches have a curve defined.

        Parameters
        ----------
        ids : Int1DArrayLike | None, optional
            The id of the branch(es). If None (by default), the function returns whether all branches have a curve defined.

        Returns
        -------
        bool | Bool1DArray
            - If ``ids`` is a scalar: a boolean indicating whether the requested branch has a curve defined.
            - If ``ids`` is an iterable of int: a 1D array of booleans indicating whether the requested branches have a curve defined.
        """  # noqa: E501
        if ids is None:
            return np.array([len(c) > 0 for c in self._branch_curve], dtype=bool)
        is_single = np.isscalar(ids)
        ids = as_int_1d(ids)
        if is_single:
            return len(self._branch_curve[ids[0]]) > 0
        else:
            return np.array([len(self._branch_curve[i]) > 0 for i in ids], dtype=bool)

    @overload
    def branch_curve(self, ids: int, *, fill_with_nodes=False, min_length=1) -> IntPointArray: ...
    @overload
    def branch_curve(
        self, ids: Int1DArrayLikeStrict | None = None, *, fill_with_nodes=False, min_length=1
    ) -> list[IntPointArray]: ...
    def branch_curve(
        self, ids: Int1DArrayLike | None = None, *, fill_with_nodes=False, min_length=1
    ) -> IntPointArray | list[IntPointArray]:
        """Return the curves of the branches in the graph.

        Parameters
        ----------
        ids : Int1DArrayLike | None, optional
            The id of the branch(es). If None (by default), the function returns the curves of all branches.
        fill_with_nodes : bool, optional
            If True, the function will fill the curve with the nodes of the branch if the curve is too short.
        min_length : int, optional
            The minimum length of the curve. If the curve is shorter than this, it will be filled with the nodes of the branch.

        Returns
        -------
        IntPointArray | list[IntPointArray]
            - If ``ids`` is a scalar: an array of points representing the curve of the requested branch.
            - If ``ids`` is an iterable of int: a list of arrays of points representing the curves of the requested branches.
        """  # noqa: E501

        def from_node(b_id: int) -> IntPointArray:
            nodes = self.parent_graph.branch_list[b_id]
            return line(*self.node_coord(nodes).round())

        if ids is None:
            is_single = False
            ids = np.arange(self.branch_count)
        else:
            is_single = np.isscalar(ids)
            ids = as_int_1d(ids)

        curves = [self._branch_curve[i] for i in ids]
        if fill_with_nodes:
            curves = [from_node(int(i)) if len(c) < min_length else c for i, c in zip(ids, curves, strict=True)]
        return curves[0] if is_single else curves

    @overload
    def set_branch_curve(self, curve: IntPointArrayLike | None, branch_id: int) -> None: ...
    @overload
    def set_branch_curve(
        self, curve: list[IntPointArrayLike | None], branch_id: Int1DArrayLikeStrict | None = None
    ) -> None: ...
    def set_branch_curve(
        self, curve: None | IntPointArrayLike | list[IntPointArrayLike | None], branch_id: Int1DArrayLike | None = None
    ) -> None:
        """Set a geometric attribute of one or more branch.

        Parameters
        ----------
        curve : None | IntPointArrayLike | list[IntPointArrayLike]
            The coordinates of the pixels that compose the branches. If None, the branch curve is set to an empty array.
        branch_id : Int1DArrayLike | None, optional
            The id of the branch(es), by default None
        """  # noqa: E501
        if branch_id is not None and np.isscalar(branch_id):
            curve = [as_int_points(curve) if curve is not None else EMPTY_CURVE]
        branch_id = as_int_1d(branch_id) if branch_id is not None else np.arange(self.branch_count)
        assert isinstance(curve, list) and len(branch_id) == len(curve)
        for i, c in zip(branch_id, curve, strict=True):
            self._branch_curve[i] = EMPTY_CURVE if c is None else readonly(as_int_points(c))

    ####################################################################################################################
    #  === COMPUTABLE GEOMETRIC PROPERTIES ===
    ####################################################################################################################
    @overload
    def branch_arc_length(self, branch_id: int, fast_approximation=True) -> float: ...
    @overload
    def branch_arc_length(
        self, branch_id: Int1DArrayLikeStrict | None = None, fast_approximation=True
    ) -> Float1DArray: ...
    def branch_arc_length(
        self, branch_id: Int1DArrayLike | None = None, fast_approximation=True
    ) -> float | Float1DArray:
        if branch_id is None:
            is_single, branch_id = False, np.arange(self.branch_count)
        else:
            is_single, branch_id = np.isscalar(branch_id), as_int_1d(branch_id)

        arc = []
        for curve in self.branch_curve(branch_id):
            if curve is None or len(curve) == 0:
                arc.append(0.0)
            elif fast_approximation:
                arc.append(float(len(curve)))
            else:
                arc.append(float(np.sum(np.linalg.norm(np.diff(curve, axis=0), axis=1))))
        return float(arc[0]) if is_single else as_float_1d(arc)

    @overload
    def branch_chord_length(self, branch_id: int) -> float: ...
    @overload
    def branch_chord_length(self, branch_id: Int1DArrayLikeStrict | None = None) -> Float1DArray: ...
    def branch_chord_length(self, branch_id: Int1DArrayLike | None = None) -> float | Float1DArray:
        if branch_id is None:
            is_single, branch_id = False, np.arange(self.branch_count)
        else:
            is_single, branch_id = np.isscalar(branch_id), as_int_1d(branch_id)

        chord = [0.0 if (c is None or len(c) == 0) else float((c[-1] - c).norm) for c in self.branch_curve(branch_id)]
        return float(chord[0]) if is_single else as_float_1d(chord)

    @overload
    def branch_midpoint(self, ids: int, pos: float = 0.5) -> IntPoint: ...
    @overload
    def branch_midpoint(self, ids: Int1DArrayLikeStrict | None = None, pos: float = 0.5) -> IntPointArray: ...
    def branch_midpoint(self, ids: Int1DArrayLike | None = None, pos: float = 0.5) -> IntPoint | IntPointArray:
        """Return the midpoint of the branches in the graph.

        Parameters
        ----------
        ids : Int1DArrayLike | None, optional
            The id of the branch(es). If None (by default), the function returns the midpoint of all branches.
        pos : float, optional
            The position of the midpoint along the branch. Default is 0.5 (the middle).

        Returns
        -------
        IntPoint | IntPointArray
            - If ``ids`` is a scalar: an array of points representing the midpoint of the requested branch.
            - If ``ids`` is an iterable of int: a list of arrays of points representing the midpoints of the requested branches.
        """  # noqa: E501

        def midpoint(internal_id: np.int_ | int) -> IntPoint:
            curve = self._branch_curve[internal_id]
            if curve is None or curve.shape[0] == 0:
                nodes = self.parent_graph.branch_list[internal_id]
                return self.node_coord(nodes).mean(axis=0).round()
            return curve[int(pos * curve.shape[0])]

        if ids is None:
            return as_int_points([midpoint(c) for c in range(self.branch_count)])
        is_single = np.isscalar(ids)
        ids = as_int_1d(ids)
        return midpoint(ids[0]) if is_single else as_int_points([midpoint(i) for i in ids])

    @overload
    def branch_closest_index(
        self,
        pts: PointArrayLike,
        branch_ids: Int1DArrayLike | None = None,
        *,
        return_distance: Literal[False] = False,
        interpolate: bool = False,
    ) -> Int2DArray: ...
    @overload
    def branch_closest_index(
        self,
        pts: PointArrayLike,
        branch_ids: Int1DArrayLike | None = None,
        *,
        return_distance: Literal[True],
        interpolate: bool = False,
    ) -> tuple[Int2DArray, Float2DArray]: ...
    def branch_closest_index(
        self,
        pts: PointArrayLike,
        branch_ids: Int1DArrayLike | None = None,
        *,
        return_distance: bool = False,
        interpolate: bool = False,
    ) -> Int2DArray | tuple[Int2DArray, Float2DArray]:
        """Return the index of the closest point on the branches to the given points.

        Parameters
        ----------
        pts : PointArrayLike
            The points to find the closest branch points to.
        branch_ids : Int1DArrayLike | None, optional
            The ids of the branches to consider. If None (by default), all branches are considered.
        return_distance : bool, optional
            If True, also return the distance to the closest point. Default is False.
        interpolate : bool, optional
            If True, interpolate the closest point on the branch curve. Default is False.

        Returns
        -------
        closest_indices : Int2DArray
            A 2D array of shape (P, B) where B is the number of branches considered and P is the number of points. Each element (p, b) is the index of the closest point on branch b to point p.

        closest_distances : Float2DArray
            If ``return_distance`` is True, also return a 2D array of shape (P, B) where each element (p, b) is the distance from point p to the closest point on branch b.
        """  # noqa: E501
        pts = as_points(pts)

        def closest_index(
            branch_id: np.int_, curve: IntPointArray, points: PointArray
        ) -> tuple[Int1DArray, Float1DArray]:
            if curve is None or curve.shape[0] == 0:
                if interpolate:
                    nodes_yx = self.node_coord(self.parent_graph.branch_list[branch_id])
                    _, d = nearest_point_on_segment(points, *nodes_yx, return_distance=True)
                    return np.full(points.shape[0], -1), d[:, 0]
                return np.full(points.shape[0], -1), np.full(points.shape[0], np.inf)

            distances = (curve[:, None, :] - points[None, :, :]).norm
            curve_ids = np.argmin(distances, axis=0)
            distances = distances[curve_ids, np.arange(points.shape[0])]

            if interpolate:
                nodes_yx = self.node_coord(self.parent_graph.branch_list[branch_id])
                discontinuity = np.array([0] + discontiguous_index(curve) + [len(curve)], dtype=np.int_)
                discontinuity_yx_a = np.concatenate([nodes_yx[0, None], curve[discontinuity[1:] - 1]])
                discontinuity_yx_b = np.concatenate([curve[discontinuity[:-1]], nodes_yx[1, None]])

                _, dist = nearest_point_on_segment(points, discontinuity_yx_a, discontinuity_yx_b, return_distance=True)
                closest_discontinuity = np.argmin(dist, axis=1)
                closest_discontinuity_dist = dist[np.arange(points.shape[0]), closest_discontinuity]
                mask = closest_discontinuity_dist < distances
                curve_ids[mask] = discontinuity[closest_discontinuity[mask]]
                distances[mask] = closest_discontinuity_dist[mask]

            return curve_ids, distances

        branch_ids = np.arange(self.branch_count) if branch_ids is None else as_int_1d(branch_ids)

        branches_closest_index, branches_closest_distance = [], []
        for i in branch_ids:
            curve_id, dist = closest_index(i, self._branch_curve[i], pts)
            branches_closest_index.append(curve_id)
            branches_closest_distance.append(dist)

        if not return_distance:
            return np.stack(branches_closest_index, axis=1)
        return (np.stack(branches_closest_index, axis=1), np.stack(branches_closest_distance, axis=1))

    @overload
    def closest_branches(
        self, pts: PointArrayLike, *, return_distance: Literal[False] = False, interpolate: bool = False
    ) -> IntPairArray: ...
    @overload
    def closest_branches(
        self, pts: PointArrayLike, *, return_distance: Literal[True], interpolate: bool = False
    ) -> tuple[IntPairArray, Float1DArray]: ...
    def closest_branches(
        self, pts: PointArrayLike, *, return_distance=False, interpolate: bool = False
    ) -> IntPairArray | tuple[IntPairArray, Float1DArray]:
        """Return the closest branch for each point.

        Parameters
        ----------
        pts : PointArrayLike
            The coordinates of the point(s) as a 2D array of shape (N, 2).

        Returns
        -------
        closest_branch : IntPairArray
            A (N, 2) array containing the id of the closest branch and the index of the closest point on the branch for each input point.

        distance: Float1DArray
            If ``return_distance`` is True, also return a 1D array of shape (N,) containing the distance to the closest point on the closest branch for each input point.

        """  # noqa: E501
        pts = as_points(pts)

        closest_index, closest_distance = self.branch_closest_index(
            pts, branch_ids=None, return_distance=True, interpolate=interpolate
        )
        closest_branch = np.argmin(closest_distance, axis=1)
        closest_index = closest_index[np.arange(pts.shape[0]), closest_branch]
        closest_distance = closest_distance[np.arange(pts.shape[0]), closest_branch]

        closest = np.stack((closest_branch, closest_index), axis=1)
        return closest if not return_distance else (closest, closest_distance)

    @overload
    def closest_nodes(self, pts: PointArrayLike, *, return_distance: Literal[False] = False) -> Int1DArray: ...
    @overload
    def closest_nodes(
        self, pts: PointArrayLike, *, return_distance: Literal[True]
    ) -> tuple[Int1DArray, Float1DArray]: ...
    def closest_nodes(
        self, pts: PointArrayLike, *, return_distance=False
    ) -> Int1DArray | tuple[Int1DArray, Float1DArray]:
        """Return the closest node for each point.

        Parameters
        ----------
        pts : PointArrayLike
            The coordinates of the point(s) as a 2D array of shape (N, 2).

        Returns
        -------
        closest_node : Int1DArray
            A 1D array of shape (N,) containing the id of the closest node for each input point.

        distance: Float1DArray
            If ``return_distance`` is True, also return a 1D array of shape (N,) containing the distance to the closest node for each input point.
        """  # noqa: E501
        pts = as_points(pts)

        dist = (self._node_coord[:, None, :] - pts[None, :, :]).sqr_norm
        closest_node = np.argmin(dist, axis=0)
        closest_distance = np.sqrt(dist[closest_node, np.arange(pts.shape[0])])

        return closest_node if not return_distance else (closest_node, closest_distance)

    ############################################################################

    Keys: ClassVar[type[Keys]] = Keys
    type Key = VBranchGeoKey

    def has_branch_data(self, attr_name: VBranchGeoKey[Any] | str) -> bool:
        """Return True if the branch has the attribute."""
        try:
            return Keys.resolve(attr_name) in self._branch_attr
        except KeyError:
            return False

    @overload
    def branch_data[T: VBranchGeoDataBase](self, key: VBranchGeoKey[T], branch_id: int) -> T: ...
    @overload
    def branch_data[T: VBranchGeoDataBase](
        self, key: VBranchGeoKey[T], branch_id: Int1DArrayLikeStrict | None = None
    ) -> list[T]: ...
    @overload
    def branch_data(self, key: str, branch_id: int) -> VBranchGeoDataBase: ...
    @overload
    def branch_data(self, key: str, branch_id: Int1DArrayLikeStrict | None = None) -> list[VBranchGeoDataBase]: ...
    @overload
    def branch_data(
        self, key: Sequence[VBranchGeoKey[Any] | str], *, branch_id: int
    ) -> dict[str, VBranchGeoDataBase]: ...
    @overload
    def branch_data(
        self, key: Sequence[VBranchGeoKey[Any] | str], *, branch_id: Int1DArrayLikeStrict | None = None
    ) -> dict[str, list[VBranchGeoDataBase]]: ...
    @overload
    def branch_data(self, key: None = None, *, branch_id: int) -> dict[str, VBranchGeoDataBase]: ...
    @overload
    def branch_data(
        self, key: None = None, *, branch_id: Int1DArrayLikeStrict | None = None
    ) -> dict[str, list[VBranchGeoDataBase]]: ...
    def branch_data(
        self,
        key: VBranchGeoKey[Any] | str | Sequence[VBranchGeoKey[Any] | str] | None = None,
        branch_id: Int1DArrayLike | None = None,
    ) -> Any:
        """Return the geometric attribute of one or more branch.

        Parameters
        ----------
        key : VBranchGeoKey | str | Sequence[VBranchGeoKey | str] | None
            The attribute to retrieve. If None, all attributes are returned.

        branch_id : Int1DArrayLike | None, optional
            The id of the branch(es) to retrieve the attribute for. If None, all branches are returned.

        Returns
        -------
        - VBranchGeoDataBase if key is a single attribute and branch_id is a single branch;
        - list[VBranchGeoDataBase] if key is a single attribute and branch_id is multiple branches or None;
        - dict[str, VBranchGeoDataBase] if key is multiple attributes or None and branch_id is a single branch;
        - dict[str, list[VBranchGeoDataBase]] if key and branch_id are both multiple or None.
        """

        if key is None:
            if branch_id is None:
                return self._branch_attr
            if np.isscalar(branch_id):
                b = int(branch_id)
                return {attr: data[b] for attr, data in self._branch_attr.items()}
            ids = as_int_1d(branch_id)
            return {attr: [data[i] for i in ids] for attr, data in self._branch_attr.items()}

        attr_single = False
        if isinstance(key, Sequence) and not isinstance(key, str):
            if not key:
                raise ValueError("At least one attribute key must be provided.")
            resolved_keys = [Keys.resolve(a) for a in key]
        else:
            resolved_keys = [Keys.resolve(key)]
            attr_single = True

        attr_data: dict[str, list[VBranchGeoDataBase]] = {}
        for rk in resolved_keys:
            if rk not in self._branch_attr:
                raise KeyError(f"Attribute '{str(rk)}' not found.")
            attr_data[str(rk)] = self._branch_attr[rk]

        if branch_id is None:
            return next(iter(attr_data.values())) if attr_single else attr_data

        is_branch_scalar = np.isscalar(branch_id)
        ids = as_int_1d(branch_id)
        sliced = {attr: [data[i] for i in ids] for attr, data in attr_data.items()}
        if is_branch_scalar:
            sliced_single = {attr: data[0] for attr, data in sliced.items()}
            return next(iter(sliced_single.values())) if attr_single else sliced_single
        return next(iter(sliced.values())) if attr_single else sliced

    def set_branch_data[T: VBranchGeoDataBase](
        self,
        key: VBranchGeoKey[T] | str,
        attr_data: VBranchGeoDataLike[T] | Sequence[VBranchGeoDataLike[T] | None],
        branch_id: Int1DArrayLike | None = None,
        *,
        no_check: bool = False,
    ) -> None:
        """Set a geometric attribute of one or more branch.

        Parameters
        ----------
        key : VBranchGeoKey | str
            The attribute to set.

        attr_data : VBranchGeoDataLike | Sequence[VBranchGeoDataLike | None]
            The data to set for the attribute. If a sequence is provided, it must have the same length as the number of branches specified by ``branch_id``.

        branch_id : Int1DArrayLike | None, optional
            The id of the branch(es) to set the attribute for. If None, all branches are set.

        no_check : bool, optional
            If True, the function will not check the validity of the attribute data. Default is False.
        """  # noqa: E501
        rk = Keys.resolve(key)
        name, attr_type = str(rk), rk.data_type
        ids = np.arange(self.branch_count) if branch_id is None else as_int_1d(branch_id)

        if isinstance(attr_data, (VBranchGeoDataBase, np.ndarray)):
            assert len(ids) == 1, "When setting a single attribute value, branch_id must be a single branch."
            items_seq: Sequence[VBranchGeoDataLike[T] | None] = [attr_data]
        else:
            items_seq = list(attr_data)
            assert len(items_seq) == len(ids), (
                f"The number of attribute values ({len(items_seq)}) must match the number of branches ({len(ids)})."
            )

        if rk not in self._branch_attr:
            self._branch_attr[rk] = [attr_type.empty() for _ in range(self.branch_count)]
        target_list = self._branch_attr[rk]

        for b_id, raw_item in zip(ids, items_seq, strict=True):
            if raw_item is None:
                val = attr_type.empty()
            elif isinstance(raw_item, VBranchGeoDataBase):
                if not isinstance(raw_item, attr_type):
                    raise TypeError(f"Expected {attr_type.__name__} for key '{name}', got {type(raw_item).__name__}.")
                val = raw_item
            else:
                val = attr_type.from_numpy(raw_item)

            if not no_check:
                if err := val.is_invalid(self._geodata_edit_ctx(int(b_id), name)):
                    raise ValueError(f"Invalid attribute '{name}' for branch {b_id}:\n{err}")
            target_list[int(b_id)] = val

        if INTEGRITY_CHECK:
            self.check_integrity()

    def clear_branch_gdata(self, branch_id: Int1DArrayLike) -> None:
        """Clear the geometric data of a branch.

        Parameters
        ----------
        branch_id : Int1DArrayLike
            The index of the branch(es) to clear.

        """
        branch_id = as_int_1d(branch_id)
        for b in branch_id:
            self._branch_curve[int(b)] = EMPTY_CURVE
        for key, attr_data in self._branch_attr.items():
            empty_val = key.data_type.empty()
            for b in branch_id:
                attr_data[int(b)] = empty_val

    def clear_attribute(
        self,
        *attr: VBranchGeoKey[Any] | str,
        all_except: VBranchGeoKey[Any] | str | Iterable[VBranchGeoKey[Any] | str] | None = None,
    ) -> None:
        """Clear a geometric attribute from all branches.

        Parameters
        ----------
        attr_name : VBranchGeoDataKey | Iterable[VBranchGeoDataKey]
            The name of the attribute(s) to clear.
        """
        keys = {Keys.resolve(a) for a in attr}
        if len(keys) == 0 and all_except is not None:
            keys = set(self._branch_attr.keys())
        if all_except is not None:
            all_except = [all_except] if isinstance(all_except, (VBranchGeoKey, str)) else all_except
            keys -= {Keys.resolve(k) for k in all_except}
        for key in keys & set(self._branch_attr.keys()):
            self._remove_branch_data(key)

    def _infer_or_get_tip_branch(
        self, key: VBranchTipGeoKey[Any, Any], branch_id: int, *, infer: bool = True
    ) -> VBranchTipData:
        assert isinstance(key, VBranchTipGeoKey)

        if key in self._branch_attr:
            return self._branch_attr[key][branch_id]  # type: ignore

        if infer and key.skeleton_key is not None:
            if key.skeleton_key in self._branch_attr:
                skel_val = self._branch_attr[key.skeleton_key][branch_id]
                if not skel_val.is_empty():
                    return key.data_type.from_skeleton(skel_val)

        return key.data_type.empty()

    @overload
    def tip_data[T: VBranchTipData](
        self,
        attr: VBranchTipGeoKey[T, Any] | VBranchGeoKey[T] | str,
        branch_id: int,
        first_tip: bool,
        *,
        infer: bool = True,
    ) -> T: ...
    @overload
    def tip_data[T: VBranchTipData](
        self,
        attr: VBranchTipGeoKey[T, Any] | VBranchGeoKey[T] | str,
        branch_id: Int1DArrayLike | None = None,
        first_tip: Bool1DArrayLike | None = None,
        *,
        infer: bool = True,
    ) -> np.ndarray: ...
    @overload
    def tip_data(
        self,
        attr: Sequence[VBranchTipGeoKey[Any, Any] | VBranchGeoKey[Any] | str] | None = None,
        branch_id: Int1DArrayLike | None = None,
        first_tip: Bool1DArrayLike | None = None,
        *,
        infer: bool = True,
    ) -> dict[str, np.ndarray]: ...
    def tip_data[T: VBranchTipData](
        self,
        attr: VBranchTipGeoKey[T, Any] | VBranchGeoKey[T] | str | Sequence[VBranchGeoKey[Any] | str] | None = None,
        branch_id: Int1DArrayLike | None = None,
        first_tip: Bool1DArrayLike | None = None,
        *,
        infer: bool = True,
    ) -> T | np.ndarray | dict[str, np.ndarray]:
        """Return the tip data of one or more branch.

        Parameters
        ----------
        attr : VBranchTipGeoKey | VBranchGeoKey | str | Sequence[VBranchTipGeoKey | VBranchGeoKey | str] | None
            The attribute(s) to retrieve. If None, all tip attributes are returned.

        branch_id : Int1DArrayLike | None, optional
            The id of the branch(es) to retrieve the attribute for. If None, all branches are returned.

        first_tip : Bool1DArrayLike | None, optional
            If provided, a boolean array indicating which tip to retrieve for each branch. If None, both tips are returned.

        infer : bool, optional
            If True, the function will attempt to infer the tip data from the skeleton data if the tip data is not available.

        Returns
        -------
        - npt.NDArray if attr is a single attribute and branch_id is a single branch;
        - dict[str, npt.NDArray] if attr is multiple attributes or None and branch_id is a single branch;
        - npt.NDArray if attr is a single attribute and branch_id is multiple branches or None;
        - dict[str, npt.NDArray] if attr and branch_id are both multiple or None.
        """  # noqa: E501
        attr_single = False
        if attr is None:
            if infer:
                tip_keys = [k for k in Keys.all_keys() if isinstance(k, VBranchTipGeoKey)]
            else:
                tip_keys = [k for k in self._branch_attr if isinstance(k, VBranchTipGeoKey)]
        else:
            if isinstance(attr, Sequence) and not isinstance(attr, str):
                if not attr:
                    raise ValueError("At least one attribute key must be provided.")
                tip_keys = [Keys.resolve(a) for a in attr]
            else:
                tip_keys = [Keys.resolve(attr)]
                attr_single = True
            assert all(issubclass(k.data_type, VBranchTipData) for k in tip_keys)

        if branch_id is None:
            is_branch_scalar, ids = False, np.arange(self.branch_count)
        else:
            is_branch_scalar, ids = np.isscalar(branch_id), as_int_1d(branch_id)

        out: dict[str, npt.NDArray] = {}
        for k in tip_keys:
            name = str(k)
            if isinstance(k, VBranchTipGeoKey):
                branch_tips = [np.asarray(self._infer_or_get_tip_branch(k, int(b), infer=infer)) for b in ids]
            else:
                if k not in self._branch_attr:
                    raise KeyError(f"Attribute '{name}' not found.")
                branch_tips = [np.asarray(self._branch_attr[k][int(b)]) for b in ids]

            if first_tip is None:
                out[name] = np.stack(branch_tips)
            elif isinstance(first_tip, (bool, np.bool_)):
                tip_idx = 0 if first_tip else 1
                out[name] = np.stack([bt[tip_idx] for bt in branch_tips])
            else:
                out[name] = np.stack([bt[0 if t else 1] for bt, t in zip(branch_tips, first_tip, strict=True)])

        if is_branch_scalar:
            out = {k: v[0] for k, v in out.items()}
        return next(iter(out.values())) if attr_single else out

    @overload
    def tip_data_around_node[T: VBranchTipData](
        self, attrs: VBranchTipGeoKey[T, Any] | VBranchGeoKey[T] | str, node_id: int, *, infer: bool = True
    ) -> npt.NDArray: ...
    @overload
    def tip_data_around_node[T: VBranchTipData](
        self,
        attrs: VBranchTipGeoKey[T, Any] | VBranchGeoKey[T] | str,
        node_id: Int1DArray | None,
        *,
        infer: bool = True,
    ) -> list[npt.NDArray]: ...
    @overload
    def tip_data_around_node(
        self, attrs: Sequence[VBranchGeoKey[Any] | str], node_id: int, *, infer: bool = True
    ) -> dict[str, npt.NDArray]: ...
    @overload
    def tip_data_around_node(
        self,
        attrs: Sequence[VBranchGeoKey[Any] | str] | None = None,
        node_id: Int1DArray | None = None,
        *,
        infer: bool = True,
    ) -> dict[str, list[npt.NDArray]]: ...
    def tip_data_around_node(
        self,
        attrs: VBranchGeoKey[Any] | str | Sequence[VBranchGeoKey[Any] | str] | None = None,
        node_id: int | Int1DArray | None = None,
        *,
        infer: bool = True,
    ) -> npt.NDArray | list[npt.NDArray] | dict[str, npt.NDArray] | dict[str, list[npt.NDArray]]:
        """Return the tip data of one or more branch around a node.

        Parameters
        ----------
        attrs : VBranchTipGeoKey | VBranchGeoKey | str | Sequence[VBranchTipGeoKey | VBranchGeoKey | str] | None
            The attribute(s) to retrieve. If None, all tip attributes are returned.

        node_id : int | Int1DArray | None, optional
            The id of the node(s) to retrieve the attribute for. If None, all nodes are returned.

        infer : bool, optional
            If True, the function will attempt to infer the tip data from the skeleton data if the tip data is not available.

        Returns
        -------
        - npt.NDArray if attrs is a single attribute and node_id is a single node;
        - list[npt.NDArray] if attrs is a single attribute and node_id is multiple nodes or None;
        - dict[str, npt.NDArray] if attrs is a sequence of attributes and node_id is a single node;
        - dict[str, list[npt.NDArray]] if attrs is a sequence of attributes and node_id is multiple nodes or None.
        """  # noqa: E501
        attr_single = False
        if attrs is None:
            if infer:
                tip_keys = [k for k in Keys.all_keys() if isinstance(k, VBranchTipGeoKey)]
            else:
                tip_keys = [k for k in self._branch_attr if isinstance(k, VBranchTipGeoKey)]
        elif isinstance(attrs, Sequence) and not isinstance(attrs, str):
            tip_keys = [Keys.resolve(a) for a in attrs]
        else:
            tip_keys = [Keys.resolve(attrs)]
            attr_single = True

        if node_id is None:
            is_single, node_ids = False, np.arange(self.node_count)
        else:
            is_single, node_ids = np.isscalar(node_id), as_int_1d(node_id)

        branch_ids, branch_dirs = self.parent_graph.adjacent_branches_per_node(node_ids, return_branch_direction=True)

        if attr_single:
            k = tip_keys[0]
            out: list[np.ndarray] = []
            for bids, bdirs in zip(branch_ids, branch_dirs, strict=True):
                items = [
                    np.asarray(
                        self._infer_or_get_tip_branch(k, int(b), infer=infer)
                        if isinstance(k, VBranchTipGeoKey)
                        else self._branch_attr[k][int(b)]
                    )
                    for b in bids
                ]
                out.append(np.stack([d[0 if bdir else 1] for d, bdir in zip(items, bdirs, strict=True)]))
            return out[0] if is_single else out

        curves = [self.branch_curve(bids) for bids in branch_ids]
        out_dict: dict[str, list[npt.NDArray]] = {"branches": branch_ids} | {str(k): [] for k in tip_keys}
        nan = np.array([np.nan, np.nan], dtype=np.float32)
        out_dict["yx"] = [
            np.stack([c[0 if d else -1] if len(c) else nan for c, d in zip(node_curves, dirs, strict=True)])
            for node_curves, dirs in zip(curves, branch_dirs, strict=True)
        ]

        for k in tip_keys:
            name = str(k)
            for bids, bdirs in zip(branch_ids, branch_dirs, strict=True):
                items = [
                    np.asarray(
                        self._infer_or_get_tip_branch(k, int(b), infer=infer)
                        if isinstance(k, VBranchTipGeoKey)
                        else self._branch_attr[k][int(b)]
                    )
                    for b in bids
                ]
                out_dict[name].append(np.stack([d[0 if bdir else 1] for d, bdir in zip(items, bdirs, strict=True)]))

        return {k: v[0] for k, v in out_dict.items()} if is_single else out_dict

    @overload
    def tip_coord(self, branch_id: int, first_tip: bool) -> IntPoint: ...
    @overload
    def tip_coord(self, branch_id: int, first_tip: None = None) -> IntPointArray[Literal[2]]: ...
    @overload
    def tip_coord(
        self, branch_id: Int1DArrayLikeStrict | None = None, *, first_tip: Bool1DArrayLike
    ) -> IntPointArray[Any]: ...
    @overload
    def tip_coord(
        self, branch_id: Int1DArrayLikeStrict | None = None, first_tip: None = None
    ) -> IntPointMap[Any, Literal[2]]: ...
    def tip_coord(
        self, branch_id: Int1DArrayLike | None = None, first_tip: Bool1DArrayLike | None = None
    ) -> IntPoint | IntPointArray[Literal[2]] | IntPointMap[Any, Literal[2]]:
        """Return the coordinates of the tip of one or more branch.

        Parameters
        ----------
        branch_id : Int1DArrayLike | None, optional
            The id of the branch(es) to retrieve the tip coordinates for. If None, all branches are returned.
        first_tip : Bool1DArrayLike | None, optional
            If provided, a boolean array indicating which tip to retrieve for each branch. If None, both tips are returned.

        Returns
        -------
        - IntPoint if branch_id is a single branch and first_tip is a single tip;
        - IntPointArray[2] if branch_id is a single branch and first_tip is None or multiple tips;
        - IntPointArray[B] if branch_id is multiple branches and first_tip is a single tip;
        - IntPointMap[B, 2] if branch_id is multiple branches and first_tip is None or multiple tips.
        """  # noqa: E501
        if branch_id is None:
            single_branch, branch_id = False, np.arange(self.branch_count)
        else:
            single_branch, branch_id = np.isscalar(branch_id), as_int_1d(branch_id)
        branch_curves = self.branch_curve(branch_id)

        tips_coord = []
        for b, curve in enumerate(branch_curves):
            if curve is None or len(curve) <= 1:
                assert self.parent_graph is not None, "The parent graph is not set."
                tips_coord.append(self.node_coord(self.parent_graph.branch_list[branch_id[b]]).round())
            else:
                tips_coord.append(curve[[0, -1]])
        tips_coord = IntPointMap.as_map(tips_coord)

        if first_tip is not None:
            if type(first_tip) in (bool, np.bool_):
                tips_coord = tips_coord[:, 0] if first_tip else tips_coord[:, 1]
            else:
                first_tip = np.atleast_1d(first_tip).astype(bool).flatten()
                tip_id = np.where(first_tip[:, None, None], 0, 1)
                tips_coord = np.take_along_axis(tips_coord, tip_id, axis=1).squeeze(1).view(IntPointArray)
        return tips_coord[0] if single_branch else tips_coord

    @overload
    def tip_tangent(
        self,
        branch_id: int,
        first_tip: bool,
        *,
        attr: VBranchTipGeoKey[VBranchTipTangent, Any] | VBranchGeoKey[VBranchTipTangent] | str = Keys.TIPS_TANGENT,
    ) -> Point: ...
    @overload
    def tip_tangent(
        self,
        branch_id: int,
        first_tip: None = None,
        *,
        attr: VBranchTipGeoKey[VBranchTipTangent, Any] | VBranchGeoKey[VBranchTipTangent] | str = Keys.TIPS_TANGENT,
    ) -> PointArray[Literal[2]]: ...
    @overload
    def tip_tangent(
        self,
        branch_id: Int1DArrayLikeStrict | None = None,
        *,
        first_tip: Bool1DArrayLike,
        attr: VBranchTipGeoKey[VBranchTipTangent, Any] | VBranchGeoKey[VBranchTipTangent] | str = Keys.TIPS_TANGENT,
    ) -> PointArray[Any]: ...
    @overload
    def tip_tangent(
        self,
        branch_id: Int1DArrayLikeStrict | None = None,
        first_tip: None = None,
        *,
        attr: VBranchTipGeoKey[VBranchTipTangent, Any] | VBranchGeoKey[VBranchTipTangent] | str = Keys.TIPS_TANGENT,
    ) -> PointMap[Any, Literal[2]]: ...
    def tip_tangent(
        self,
        branch_id: Int1DArrayLike | None = None,
        first_tip: Bool1DArrayLike | None = None,
        *,
        attr: VBranchTipGeoKey[VBranchTipTangent, Any] | VBranchGeoKey[VBranchTipTangent] | str = Keys.TIPS_TANGENT,
    ) -> Point | PointArray | PointMap:
        """Return the tangent vector at the tip of one or more branch.

        Parameters
        ----------
        branch_id : Int1DArrayLike | None, optional
            The id of the branch(es) to retrieve the tangent for. If None, all branches are returned.
        first_tip : Bool1DArrayLike | None, optional
            If provided, a boolean array indicating which tip to retrieve for each branch. If None, both tips are returned.
        attr : VBranchTipGeoKey | VBranchGeoKey | str, optional
            The attribute to retrieve. Default is Keys.TIPS_TANGENT.

        Returns
        -------
        - Point if branch_id is a single branch and first_tip is a single tip;
        - PointArray[2] if branch_id is a single branch and first_tip is None or multiple tips;
        - PointArray[2] if branch_id is multiple branches and first_tip is a single tip;
        - PointMap[B, 2] if branch_id is multiple branches and first_tip is None or multiple tips.
        """  # noqa: E501
        assert issubclass(Keys.resolve(attr).data_type, VBranchTipTangent), (
            f"Attribute '{attr}' is not a tip tangent attribute."
        )
        if branch_id is None:
            single_branch, branch_id = False, np.arange(self.branch_count)
        else:
            single_branch, branch_id = np.isscalar(branch_id), as_int_1d(branch_id)
        tangents = self.tip_data(attr, branch_id, first_tip, infer=True)
        unknown_tangents: npt.NDArray[np.bool_] = np.isnan(tangents).any(axis=1) | np.all(tangents == 0, axis=1)

        if unknown_tangents.any():
            assert self.parent_graph is not None, "The parent graph is not set."
            branch_list = self.parent_graph.branch_list

            return_both_tips = first_tip is None
            if return_both_tips:
                first_tip = np.tile([True, False], len(tangents))
                tangents = tangents.reshape(-1, 2)
            elif isinstance(first_tip, bool):
                first_tip = np.full(len(tangents), first_tip)
            else:
                first_tip = as_bool_1d(first_tip)

            unknown_tangents = np.isnan(tangents).any(axis=1) | np.all(tangents == 0, axis=1)
            if unknown_tangents.any():
                unk_branches = (np.repeat(branch_id, 2) if return_both_tips else branch_id)[unknown_tangents]
                nodes = branch_list[unk_branches]
                loop_branches = nodes[:, 0] == nodes[:, 1]
                if loop_branches.any():
                    warnings.warn(
                        f"Branch(es): {np.unique(unk_branches[loop_branches])} are self-loop branches "
                        "with invalid tangents.",
                        stacklevel=2,
                    )
                    nodes = nodes[~loop_branches]
                    loop_idx = np.argwhere(unknown_tangents).flatten()[loop_branches]
                    tangents[loop_idx] = 0
                    unknown_tangents[loop_idx] = False

                unk_first_tip: npt.NDArray[np.bool_] = first_tip[unknown_tangents]
                if nodes.shape != 0:
                    t = np.diff(self.node_coord(nodes.flatten()).reshape(-1, 2, 2), axis=1).squeeze(1)
                    t_zero = np.all(t == 0, axis=1)
                    if not t_zero.all():
                        t[~t_zero] = t[~t_zero] / np.linalg.norm(t[~t_zero], axis=1)[:, None]
                        t[~unk_first_tip] *= -1
                    tangents[unknown_tangents] = t

            if return_both_tips:
                tangents = tangents.reshape(-1, 2, 2)
        tangents = tangents.view(PointMap if first_tip is None else PointArray)
        return tangents[0] if single_branch else tangents

    def _remove_branch_data(self, key: VBranchGeoKey[Any] | str) -> None:
        self._branch_attr.pop(Keys.resolve(key), None)

    @overload
    def branch_bspline(
        self, branch_id: int, attr: VBranchGeoKey[VBranchBSpline] | str = Keys.BSPLINE, fill: bool = False
    ) -> VBranchBSpline: ...
    @overload
    def branch_bspline(
        self,
        branch_id: Int1DArrayLikeStrict | None = None,
        attr: VBranchGeoKey[VBranchBSpline] | str = Keys.BSPLINE,
        fill: bool = False,
        recompute_if_missing: bool = True,
    ) -> list[VBranchBSpline]: ...
    def branch_bspline(
        self,
        branch_id: Int1DArrayLike | None = None,
        attr: VBranchGeoKey[VBranchBSpline] | str = Keys.BSPLINE,
        fill: bool = False,
        recompute_if_missing: bool = True,
    ) -> VBranchBSpline | list[VBranchBSpline]:
        """Return the B-spline of one or more branch.

        Parameters
        ----------
        branch_id : Int1DArrayLike | None, optional
            The id of the branch(es) to retrieve the B-spline for. If None, all branches are returned.

        attr : VBranchGeoKey | str, optional
            The attribute to retrieve. Default is Keys.BSPLINE.

        fill : bool, optional
            If True, the B-spline will be filled with interpolated points at the tips of the branch. Default is False.

        Returns
        -------
        - VBranchBSpline if branch_id is a single branch;
        - list[VBranchBSpline] if branch_id is multiple branches or None.
        """
        key = Keys.resolve(attr)
        assert issubclass(key.data_type, VBranchBSpline)
        if key not in self._branch_attr:
            if recompute_if_missing:
                if branch_id is None:
                    is_single, branch_ids = False, np.arange(self.branch_count)
                else:
                    is_single, branch_ids = np.isscalar(branch_id), as_int_1d(branch_id)

                bsplines: list[VBranchBSpline] = []
                for b in branch_ids:
                    b = int(b)
                    curve = self.branch_curve(b)
                    if curve is None or len(curve) < 3:
                        bsplines.append(VBranchBSpline.empty())
                        continue

                    TAN_DATA, ROOTS_DATA = VGeoData.Keys.TANGENTS, VGeoData.Keys.CURVATURE_ROOTS
                    tangents = self.branch_data(TAN_DATA, b) if self.has_branch_data(TAN_DATA) else None
                    roots = self.branch_data(ROOTS_DATA, b) if self.has_branch_data(ROOTS_DATA) else None
                    bspline, _ = BSpline.fit(
                        curve,
                        tangents=tangents,
                        curvature_roots=roots,
                        max_error=1,
                    )
                    bsplines.append(VBranchBSpline(bspline))
            else:
                raise KeyError(f"Attribute '{str(key)}' not found.")
        else:
            all_bsplines: list[VBranchBSpline] = self._branch_attr[key]  # type: ignore
            if branch_id is None:
                is_single, branch_ids = False, np.arange(self.branch_count)
                bsplines: list[VBranchBSpline] = all_bsplines
            else:
                is_single, branch_ids = np.isscalar(branch_id), as_int_1d(branch_id)
                bsplines = [all_bsplines[int(b)] for b in branch_ids]

        if fill:

            def fill_bspline(b_id: np.int_, bspline: VBranchBSpline) -> VBranchBSpline:
                """Fill a VBranchBSpline with interpolated points."""
                tips_yx = self.node_coord(self.parent_graph.branch_list[b_id])
                return VBranchBSpline(bspline.interpolate(tips_yx, tips_yx, smoothing=0.5))

            bsplines = [fill_bspline(b, d) for b, d in zip(branch_ids, bsplines, strict=True)]
        return bsplines[0] if is_single else bsplines

    @overload
    def set_branch_bspline(
        self,
        bspline: BSplineLike,
        branch_id: int,
        *,
        attr: VBranchGeoKey[VBranchBSpline] | str = Keys.BSPLINE,
        no_check: bool = False,
    ) -> None: ...
    @overload
    def set_branch_bspline(
        self,
        bspline: Sequence[BSplineLike | None],
        branch_id: Int1DArrayLikeStrict | None = None,
        *,
        attr: VBranchGeoKey[VBranchBSpline] | str = Keys.BSPLINE,
        no_check: bool = False,
    ) -> None: ...
    def set_branch_bspline(
        self,
        bspline: BSplineLike | Sequence[BSplineLike | None],
        branch_id: Int1DArrayLike | None = None,
        *,
        attr: VBranchGeoKey[VBranchBSpline] | str = Keys.BSPLINE,
        no_check: bool = False,
    ) -> None:
        """Set the B-spline of one or more branch.

        Parameters
        ----------
        bspline : BSplineLike | Sequence[BSplineLike | None]
            The B-spline(s) to set for the branch(es). If a sequence is provided, it must have the same length as the number of branches specified by ``branch_id``.

        branch_id : Int1DArrayLike | None, optional
            The id of the branch(es) to set the B-spline for. If None, all branches are set.

        attr : VBranchGeoKey | str, optional
            The attribute to set. Default is Keys.BSPLINE.

        no_check : bool, optional
            If True, the function will not check the validity of the B-spline. Default is False.
        """  # noqa: E501
        if branch_id is not None and np.isscalar(branch_id):
            bs_list = [VBranchBSpline(bspline) if bspline is not None else VBranchBSpline.empty()]  # type: ignore
        else:
            bs_list = [VBranchBSpline(b) if b is not None else VBranchBSpline.empty() for b in bspline]  # type: ignore
        self.set_branch_data(attr, bs_list, branch_id, no_check=no_check)

    ####################################################################################################################
    #  === GRAPH MANIPULATION ===
    ####################################################################################################################
    def _reindex_nodes(self, new_node_index: Int1DArrayLike) -> None:
        self._node_coord = reorder_array(self._node_coord, new_node_index)

    def _append_nodes(self, node_coords: PointArrayLike) -> None:
        self._node_coord = np.vstack([self._node_coord, as_points(node_coords)]).view(PointArray)

    def _drop_nodes(self, node_ids: Int1DArray) -> None:
        self._node_coord = np.delete(self._node_coord, node_ids, axis=0).view(PointArray)

    def _merge_nodes(self, cluster: Int1DArray, weight: Float1DArray | None = None) -> None:
        if weight is None or (wt := np.sum(weight)) == 0:
            weight = np.ones(len(cluster), dtype=np.float64) / len(cluster)
        else:
            weight /= wt
        self._node_coord[cluster[0]] = np.sum(weight[:, None] * self.node_coord(cluster), axis=0)

    def _reindex_branches(self, new_branch_index: Int1DArray) -> None:
        inverted_index = invert_lookup(new_branch_index)
        self._branch_curve = [self._branch_curve[i] for i in inverted_index]
        self._branch_attr = {k: [v[i] for i in inverted_index] for k, v in self._branch_attr.items()}

    def _append_nodes_and_branches(self, other: VGeoData, apply_domain: bool = True) -> None:
        if apply_domain:
            other = other.transform(warped_domain=self.domain)
        self._node_coord = np.concatenate([self._node_coord, other._node_coord]).view(PointArray)
        self._branch_curve.extend(other._branch_curve)
        for attr_name, attr_data in self._branch_attr.items():
            if attr_name in other._branch_attr:
                attr_data.extend(other._branch_attr[attr_name])
            else:
                attr_data.extend([Keys.resolve(attr_name).data_type.empty()] * len(other._branch_curve))

    def _append_empty_branches(self, n: int) -> None:
        self._branch_curve.extend([EMPTY_CURVE] * n)
        for attr_name, attr_list in self._branch_attr.items():
            attr_list.extend([Keys.resolve(attr_name).data_type.empty()] * n)

    def _append_branch_duplicates(self, branches_id: Int1DArrayLike, new_branches_id: Int1DArrayLike) -> None:
        branches_id = np.atleast_1d(branches_id).flatten().astype(int)
        new_branches_id = np.atleast_1d(new_branches_id).flatten().astype(int)
        B = len(self._branch_curve)
        new_ids = new_branches_id - B
        self._branch_curve.extend([self._branch_curve[branches_id[i]] for i in new_ids])
        for attr_list in self._branch_attr.values():
            attr_list.extend([attr_list[branches_id[i]].copy() for i in new_ids])

    def _geodata_edit_ctx(self, branch_id: int, attr_name: str = "") -> BranchGeoDataEditContext:
        return BranchGeoDataEditContext(
            attr_name=attr_name,
            branch_id=branch_id,
            curve=self._branch_curve[branch_id],
            geodata_attrs=self.branch_data(branch_id=branch_id),
            info={},
        )

    def _branch_data_by_types(
        self,
    ) -> tuple[
        dict[VBranchGeoKey[Any], list[VBranchSkeletonData]],
        dict[VBranchTipGeoKey[Any, Any], list[VBranchTipData]],
        dict[VBranchGeoKey[Any], list[VBranchGeoDataBase]],
    ]:
        """Split the branch data into three dictionaries based on their data type: skeleton data, tip data, and other."""  # noqa: E501
        skel_attr: dict[VBranchGeoKey[Any], list[VBranchSkeletonData]] = {}
        tip_attr: dict[VBranchTipGeoKey[Any, Any], list[VBranchTipData]] = {}
        global_attr: dict[VBranchGeoKey[Any], list[VBranchGeoDataBase]] = {}
        for key in self._branch_attr:
            if isinstance(key, VBranchTipGeoKey):
                tip_attr[key] = self._branch_attr[key]  # type: ignore
            elif issubclass(key.data_type, VBranchSkeletonData):
                skel_attr[key] = self._branch_attr[key]  # type: ignore
            else:
                global_attr[key] = self._branch_attr[key]
        return skel_attr, tip_attr, global_attr

    def _merge_branches(self, consecutive_branches: Int1DArray) -> None:
        """Merge consecutive branches into a single branch.
        This function only merges the branch data on the first provided id.
        It does not remove the other branches from the geometric representation!
        The user should call `remove_branches` to remove the other branches after merging.
        """
        b_ids = [int(b) for b in consecutive_branches]
        b0 = b_ids[0]

        # === Merge the branches curves ===
        curves = self.branch_curve(consecutive_branches)
        not_empty_curves = [b for b in curves if b is not EMPTY_CURVE and b is not None]
        if len(not_empty_curves):
            self._branch_curve[b0] = readonly(IntPointArray.concatenate(not_empty_curves))
        else:
            return

        # === Merge the branches data ===
        ctx = self._geodata_edit_ctx(b0).set_info(curves=curves)
        skel_attr, tip_attr, global_attr = self._branch_data_by_types()

        def merge_attr(key: VBranchGeoKey[Any], attr: list[Any]) -> None:
            attr[b0] = key.data_type.merge([attr[b] for b in b_ids], ctx.set_name(str(key)))

        for key, attr in skel_attr.items():
            merge_attr(key, attr)
            assert len(attr) == self.branch_count
        for key, attr in tip_attr.items():
            if key.skeleton_key is not None and key.skeleton_key in skel_attr:
                attr[b0] = key.data_type.from_skeleton(skel_attr[key.skeleton_key][b0])
            else:
                merge_attr(key, attr)
            assert len(attr) == self.branch_count
        for key, attr in global_attr.items():
            merge_attr(key, attr)
            assert len(attr) == self.branch_count

    def _split_branch[N: int](
        self, b0: int, split_curve_ids: Float1DArray[N] | Int1DArray[N], split_coord: PointArray[N] | None
    ) -> None:
        """Split a branch into two branches at a given position. This function assumes that N branches and nodes were appended at the end of the graph (where N=len(split_curve_ids)).

        Parameters
        ----------
        branch_id : int
            The graph index of the branch to split.

        split_curve_ids : Float1DArray[N] | Int1DArray[N]
            The the curve index where the branch must be splitted as an array of shape (N,). The values are either the index of the curve point or the relative position along the curve (between 0 and 1).

        split_coord : IntPointArray[N] | None
            The position where the split nodes should be added as an array of shape (N, 2).
            If None, the split position is inferred from the curve.
        """  # noqa: E501
        if len(split_curve_ids) == 0:
            return
        assert split_curve_ids.ndim == 1, "Invalid split positions."
        if split_coord is not None:
            assert split_coord.shape == (len(split_curve_ids), 2), "Invalid split coordinates."

        curve = self.branch_curve(b0)
        C = len(curve)
        n_splits = len(split_curve_ids)

        # === Prepare new curves and split coordinates ===
        if C == 0:
            split_bin = [0] * (n_splits + 2)
            new_curves = [EMPTY_CURVE] * (n_splits + 1)

            n1, n2 = self.node_coord(self.parent_graph.branch_list[b0])
            if split_coord is None:
                a = np.linspace(0, 1, n_splits + 2, endpoint=True)[1:-1, None]
                explicit_split_coord = as_points(a * n1[None, :] + (1 - a) * n2[None, :])
            else:
                explicit_split_coord = as_points(split_coord)
        else:
            split_bin = [0] + [int(sp * C) if 0 < sp < 1 else int(sp) for sp in split_curve_ids] + [C]
            new_curves = [readonly(curve[s:e]) for s, e in itertools.pairwise(split_bin)]
            explicit_split_coord = as_points(curve[split_bin[1:-1]] if split_coord is None else split_coord)

        # === Split the curve and add new curves ===
        self._branch_curve[b0] = new_curves[0]
        new_branch_ids = list(range(self.branch_count, self.branch_count + n_splits))
        self._branch_curve.extend(new_curves[1:])

        # === Add the new nodes ===
        self._node_coord = PointArray.concatenate([self._node_coord, explicit_split_coord])

        # === Split the branch geo data ===
        ctx = self._geodata_edit_ctx(b0)
        ctx.info["new_curves"] = new_curves
        skel_attr, tip_attr, global_attr = self._branch_data_by_types()

        def split_attr(key: VBranchGeoKey[Any], attr: list[Any]) -> None:
            split_attrs = key.data_type.split(attr[b0], split_bin, ctx.set_name(str(key)))
            assert len(split_attrs) == n_splits + 1, (
                f"Invalid number of split attributes for '{str(key)}'. "
                f"(Got {len(split_attrs)} but expected {n_splits + 1})"
            )
            attr[b0] = split_attrs[0]
            attr.extend(split_attrs[1:])

        for key, attr in skel_attr.items():
            split_attr(key, attr)
            assert len(attr) == self.branch_count
        for key, attr in tip_attr.items():
            if key.skeleton_key is not None and key.skeleton_key in skel_attr:
                attr[b0] = key.data_type.from_skeleton(skel_attr[key.skeleton_key][b0])
                attr.extend([key.data_type.from_skeleton(skel_attr[key.skeleton_key][b]) for b in new_branch_ids])
            else:
                split_attr(key, attr)
            assert len(attr) == self.branch_count
        for key, attr in global_attr.items():
            split_attr(key, attr)
            assert len(attr) == self.branch_count

    def _flip_branch_direction(self, branch_id: Int1DArrayLike) -> None:
        """Flip the direction of one or more branches."""
        branch_id = [int(_) for _ in as_int_1d(branch_id)]
        skel_attr, tip_attr, global_attr = self._branch_data_by_types()
        ordered_attr = {**skel_attr, **tip_attr, **global_attr}
        for b in branch_id:
            # === Flip the branch curve ===
            if not len(curve := self._branch_curve[b]) > 0:
                continue
            self._branch_curve[b] = readonly(np.flip(curve, axis=0))

            # === Flip the branch data ===
            ctx = self._geodata_edit_ctx(b)
            for key, attr in ordered_attr.items():
                attr[b] = attr[b].flip(ctx.set_name(str(key)))

    def check_integrity(
        self,
        ignore_parent_data=False,
        on_error: Literal["raise", "warn", "report"] | None = None,
        stacklevel: int = 1,
    ) -> CheckReport:
        check_parent = not ignore_parent_data and self._parent_graph is not None
        if on_error is None:
            if INTEGRITY_CHECK is False:
                return CheckReport()
            on_error = INTEGRITY_CHECK or "report"
        report = CheckReport(on_error=on_error, stacklevel=stacklevel + 1)

        # === NODES CHECK ===
        if check_parent and self._node_coord.shape[0] != self.parent_graph.node_count:
            report.log_error(
                "Geometric Data",
                f"Invalid nodes count: {self._node_coord.shape[0]} (expected: {self.parent_graph.node_count})",
            )
        if (np.diff(self._node_coord[np.lexsort(self._node_coord.T)], axis=0) == 0).all(axis=1).any():
            report.log_error(
                "Geometric Data",
                "The geometric data contains duplicated nodes coordinates.",
            )

        # === BRANCHES CURVES CHECK ===
        for b, c in enumerate(self._branch_curve):
            if not c.ndim == 2 or c.shape[1] != 2:
                report.log_error("Geometric Data", f"Invalid curve shape for branch {b}: {c.shape} (expected: (n, 2))")

        if check_parent and len(self._branch_curve) != self.parent_graph.branch_count:
            report.log_error(
                "Geometric Data",
                f"Invalid number of branches curves: {len(self._branch_curve)} "
                f"(expected: {self.parent_graph.branch_count})",
            )

        # === BRANCH GEOMETRIC DATA CHECK ===
        for key, attr in self._branch_attr.items():
            if len(attr) != len(self._branch_curve):
                report.log_error(
                    "Geometric Data",
                    f"Invalid number of branches for attribute '{key}': {len(attr)} "
                    f"(expected: {self.parent_graph.branch_count})",
                )
            else:
                for b, data in enumerate(attr):
                    if data is None:
                        report.log_error(
                            "Geometric Data",
                            f"Missing attribute '{key}' for branch {b}.",
                        )
                        continue
                    ctx = self._geodata_edit_ctx(b, key)
                    is_invalid = data.is_invalid(ctx=ctx)
                    if is_invalid:
                        report.log_error(
                            "Geometric Data", f"Invalid attribute data '{key}' for branch {b}.", is_invalid
                        )

        return report

    def transform(
        self,
        projection: Transform | None = None,
        *,
        warped_domain: IntRect | Literal["full", "same"] = "full",
        inplace: bool = False,
    ) -> VGeoData:
        """Apply a transformation to the geometric data.

        All branch geometric attributes that can't be transformed will be removed.

        Parameters
        ----------
        transform : FundusProjection
            The transformation to apply.

        warped_domain : Rect or 'full' or 'same', optional
            The domain to use for the warped coordinates. If 'full' (by default), the full domain of the projection is used. If 'same', the same domain as the original coordinates is used. If a Rect is given, it is used as the domain for the warped coordinates.

        inplace : bool, optional
            If True, apply the transformation in place, by default False.

        Returns
        -------
        VGeometricData
            The transformed geometric data.
        """  # noqa: E501
        if not inplace:
            self = self.copy()
        if projection is None:
            projection = IdentityTransform()
        if warped_domain == "full":
            new_domain = projection.transform_domain(self._domain)
        elif warped_domain == "same":
            new_domain = self._domain
        else:  # warped_domain is a Rect
            new_domain = warped_domain

        projection = Translation(self._domain.top_left) @ projection @ Translation(-new_domain.top_left)
        self._domain = new_domain.as_positive_size()

        all_curves = IntPointArray.concatenate(self._branch_curve)
        curves_splits = np.cumsum([len(c) for c in self._branch_curve[:-1]])
        all_curves_transformed = projection.transform(all_curves)
        self._node_coord = projection.transform(self._node_coord)

        skel_attr, tip_attr, global_attr = self._branch_data_by_types()
        ordered_attr = {**skel_attr, **tip_attr, **global_attr}

        transformed_curves = [as_points(c) for c in np.split(all_curves_transformed, curves_splits)]
        for b, (curve, t_curve) in enumerate(zip(self._branch_curve, transformed_curves, strict=True)):
            if curve is None or len(curve) == 0:
                continue
            prev_d, new_d = curve.diff().norm, t_curve.diff().norm

            if new_d.shape[0] != 0:
                ls = new_d / (prev_d + 1e-8)
                ls = np.concatenate([ls[:1], ls, ls[-1:]])
                local_scale = (ls[1:] + ls[:-1]) / 2
            else:
                local_scale = np.ones(len(t_curve), dtype=np.float64)
            t_curve = t_curve.round()

            if not isinstance(projection, AffineTransform) or projection.as_translation() is None:
                # If the projection is not a translation, remove consecutive duplicate points
                new_id = as_int_1d(remove_consecutive_duplicates(t_curve, return_index=True)[1])  # type: ignore
                if np.all(new_id == np.arange(len(new_id))):
                    cleaned_curve, new_id = t_curve, None
                else:
                    cleaned_curve, new_id = t_curve[new_id], new_id
            else:
                cleaned_curve, new_id = t_curve, None

            ctx = self._geodata_edit_ctx(b).set_info(local_scale=local_scale, transformed_curve=t_curve)
            for key, attr in ordered_attr.items():
                try:
                    ctx_attr = ctx.set_name(str(key))
                    attr[b] = attr[b].transform(projection, ctx_attr)
                    if new_id is not None:
                        attr[b] = attr[b].resample(new_id, ctx_attr)
                except NotImplementedError:
                    self._remove_branch_data(key)
                    ordered_attr.pop(key)

            self._branch_curve[b] = readonly(cleaned_curve)

        return self

    def resample_branch_curve(self, branch_id: int, idx: npt.NDArray[np.int_]) -> None:
        curve = self._branch_curve[branch_id][idx, :]
        ctx = self._geodata_edit_ctx(branch_id)
        skel_attr, tip_attr, global_attr = self._branch_data_by_types()
        ordered_attr = {**skel_attr, **tip_attr, **global_attr}
        for key, attr in ordered_attr.items():
            attr[branch_id] = attr[branch_id].resample(idx, ctx.set_name(str(key)))
        self._branch_curve[branch_id] = readonly(curve)

    def sample_branch_curves(self, n_points: int) -> None:
        for branch_id, curve in enumerate(self._branch_curve):
            if (N := len(curve)) > n_points:
                self.resample_branch_curve(branch_id, np.linspace(0, N - 1, n_points, endpoint=True, dtype=np.int_))

    ####################################################################################################################
    #  === VISUALISATION TOOLS ===
    ####################################################################################################################
    def skeleton_label_map(
        self,
        skeleton: bool = True,
        boundaries: bool = False,
        calibre: bool | Literal["tip"] = False,
        *,
        boundaries_attr: VBranchGeoKey[Any] | str | None = None,
        connect_nodes: bool = False,
        interpolate: bool = False,
    ) -> Int2DArray:
        """Return a label map of the branches.

        Parameters
        ----------
        skeleton : bool, optional
            Whether to draw the skeleton of the branches, by default True.

        boundaries : bool, optional
            Whether to draw the boundaries of the branches, by default False.

        calibre : bool | Literal["tip"], optional
            Whether to draw the calibre of the branches, by default False.

        boundaries_attr : str | None, optional
            The name of the attribute to use for the boundaries of the branches. If None (by default), the function will try to use the attribute ``BOUNDARIES`` or ``TIPS_BOUNDARIES``. If the attribute is not found, a KeyError is raised.

        connect_nodes : bool, optional
            Whether to connect the nodes of the branches with a line, by default False.

        interpolate : bool, optional
            Whether to interpolate the branch curve when it is composed of several disjoint segments, or when no curve points are present, by default False.
            The interpolation is a linear interpolation between the disjoint segments, or between the branch nodes if no curve points are present.

        Returns
        -------
        np.ndarray
            An array of the same shape as the image where each pixel is labeled with the id of the branch it belongs to.
        """  # noqa: E501
        import torch

        from ..utils.cpp_extensions.fvt_cpp import draw_skeleton_labels

        domain_shape = self.domain.to_shape()
        top_left = self.domain.top_left
        curves = [torch.from_numpy(c - top_left).int() for c in self.branch_curve()]
        branch_label_map = np.zeros(domain_shape, dtype=np.int32)

        if skeleton:
            if connect_nodes:
                nodes_coord = torch.from_numpy(self.node_coord() - top_left).int()
                branch_list = torch.from_numpy(self.parent_graph.branch_list).int()
            else:
                nodes_coord = torch.empty(0, 2, dtype=torch.int)
                branch_list = torch.empty(0, 2, dtype=torch.int)
            draw_skeleton_labels(curves, torch.from_numpy(branch_label_map), nodes_coord, branch_list, interpolate)

        if boundaries or calibre:
            if boundaries_attr is None:
                if self.has_branch_data(Keys.BOUNDARIES):
                    bound_key = Keys.BOUNDARIES
                elif self.has_branch_data(Keys.TIPS_BOUNDARIES):
                    bound_key = Keys.TIPS_BOUNDARIES
                else:
                    raise KeyError("No boundaries attribute found.")
            else:
                bound_key = Keys.resolve(boundaries_attr)
                if not self.has_branch_data(bound_key):
                    raise KeyError(f"Attribute {bound_key} not found.")

            assert issubclass(bound_key.data_type, (VBranchTipData, VBranchSkeletonData))
            boundaries_data = self.branch_data(bound_key)

            if calibre:
                only_tip = calibre == "tip"
                lines = []
                for branch_id, b_bound_data in zip(range(self.branch_count), boundaries_data, strict=True):
                    if b_bound_data.is_empty() or np.isnan(b_bound_data).any():
                        continue
                    if isinstance(b_bound_data, VBranchTipData):
                        for boundL, boundR in np.asarray(b_bound_data).astype(np.int_):
                            lines += [(Point(*boundL), Point(*boundR), branch_id + 1)]
                    elif isinstance(b_bound_data, VBranchSkeletonData):
                        bounds_lr = np.asarray(b_bound_data).astype(np.int_)
                        if bounds_lr.shape == 0:
                            continue
                        for boundL, boundR in [bounds_lr] if only_tip else bounds_lr[::4]:
                            lines += [(Point(*boundL), Point(*boundR), branch_id + 1)]
                        lines += [(Point(*bounds_lr[-1, 0]), Point(*bounds_lr[-1, 1]), branch_id + 1)]

                domain = IntRect(branch_label_map.shape)
                for p0, p1, color in lines:
                    if p0 != p1 and domain.contains_point([p0, p1]).all():
                        branch_label_map[*line(p0, p1).T] = color

            if boundaries:
                bounds_lr = [np.asarray(_).astype(np.int32) for _ in boundaries_data]
                bounds_l = [torch.from_numpy(bound[:, 0]) for bound in bounds_lr]
                bounds_r = [torch.from_numpy(bound[:, 1]) for bound in bounds_lr]
                empty = torch.empty(0, 2, dtype=torch.int)
                branch_label_map_torch = torch.from_numpy(branch_label_map)
                draw_skeleton_labels(bounds_l, branch_label_map_torch, empty, empty, interpolate)
                draw_skeleton_labels(bounds_r, branch_label_map_torch, empty, empty, interpolate)

        return branch_label_map  # type: ignore

    def branch_label_map(self) -> Int2DArray:
        """Return a label map of the branches.

        Returns
        -------
        np.ndarray
            An array of the same shape as the image where each pixel is labeled with the id of the branch it belongs to.
        """
        from ..utils.rasterization import rasterize_branch

        out: Int2DArray = np.zeros(self.domain.to_shape(), dtype=np.int32)  # type: ignore
        if not self.has_branch_data(Keys.BOUNDARIES):
            raise KeyError(f"Attribute {Keys.BOUNDARIES} not found. Cannot rasterize branches without boundaries.")
        for i, curve in enumerate(self.branch_curve()):
            if curve is not None and len(curve) > 0:
                boundaries = self.branch_data(Keys.BOUNDARIES, i)
                if not boundaries.is_empty():
                    rasterize_branch(curve, np.asarray(boundaries), out, fill_value=i + 1)
        return out

    def jppype_bspline_tangents[T: VBranchBSpline](
        self, bspline_name: VBranchGeoKey = Keys.BSPLINE, scaling: float = 1, normalize=False
    ):
        from jppype.layers import LayerQuiver
        from jppype.utils.geometric import Rect as JPP_Rect

        points = []
        tangents = []
        bsplines = self.branch_bspline(attr=bspline_name)
        for bspline in bsplines:
            if bspline is None or not len(bspline):
                continue
            p, t = bspline.nodes(return_tangent=True)
            nan = np.isnan(p).any(axis=1) | np.isnan(t).any(axis=1)
            p = p[~nan]
            t = t[~nan]
            points.extend(p)
            if normalize:
                t_norm = np.linalg.norm(t, axis=1)
                t[t_norm != 0] /= t_norm[t_norm != 0][:, None]
                t *= 10
            tangents.extend(t)

        domain = JPP_Rect(h=self.domain.h, w=self.domain.w, y=self.domain.top, x=self.domain.left)
        return LayerQuiver(
            np.stack(points), np.stack(tangents) * scaling, domain, "view_sqrt" if normalize else "scene"
        )

    def jppype_branch_tip_tangent(
        self,
        attr: VBranchGeoKey = Keys.TIPS_TANGENT,
        scaling: float = 1,
        normalize: bool = False,
        invert_direction: bool | npt.NDArray[np.bool_] | Literal["tree"] | None = None,
        show_only: npt.NDArray[np.bool_] | Literal["endpoints", "junctions"] | None = None,
    ):
        """Draw the tangents of the branch tips in a jppype LayerQuiver.

        Parameters
        ----------
        attr : str, optional
            The name of the attribute containing the tangent data, by default VGeoData.Keys.TIPS_TANGENT

        scaling : float, optional
            The factor by which the tangent vectors are to be scaled, by default 1.

        normalize : bool, optional
            If True, the tangent vectors are normalized to unit length, by default False

        invert_direction : bool | np.ndarray | str, optional
            Reverse the direction of all or some of the tangents, by default None

            - If None or False, the direction of the tangents will not be inverted.
            - If True, invert the direction of all the tangents.
            - If an array is provided, it should have the same length as the number of branches.
            - If "tree", the direction of the tangents will be inverted according to the tree structure of the graph.

        show_only : np.ndarray | str, optional
            An array of boolean values indicating which branch tips should be displayed, by default None

            - If None, all the branch tips will be displayed.
            - If "endpoints", only the branch tips that are endpoints will be displayed.
            - If "junctions", only the branch tips that are junctions will be displayed.
            - If an array is provided, it should have the same length as the number of branches.

        Returns
        -------
        LayerQuiver
            The jppype LayerQuiver object containing the branch tips tangents.
        """

        from jppype.layers import LayerQuiver
        from jppype.utils.geometric import Rect as JPP_Rect

        if isinstance(show_only, str):
            if show_only == "endpoints":
                show_only = np.isin(self.parent_graph.branch_list, self.parent_graph.endpoint_nodes())
            elif show_only == "junctions":
                show_only = np.isin(self.parent_graph.branch_list, self.parent_graph.junction_nodes())
            else:
                raise ValueError(f"Invalid value for show_only: {show_only}")
        if show_only is not None and not show_only.any():
            domain = JPP_Rect(h=self.domain.h, w=self.domain.w, y=self.domain.top, x=self.domain.left)
            return LayerQuiver(np.empty((0, 2)), np.empty((0, 2)), domain, "view_sqrt" if normalize else "scene")

        if isinstance(invert_direction, str):
            if invert_direction == "tree":
                from .vtree import VTree

                assert isinstance(self.parent_graph, VTree), "The parent graph is not a tree."
                invert_direction = np.tile([False, True], self.branch_count).reshape(-1, 2)
                invert_direction[~self.parent_graph.branch_dirs()] = [True, False]
            else:
                raise ValueError(f"Invalid value for invert_direction: {invert_direction}")

        branch_list = self.parent_graph.branch_list

        arrows_p = []
        arrows_v = []
        curves = self.branch_curve()
        tangents = self.tip_tangent(attr=attr)
        for i, curve, tangent in zip(np.arange(self.branch_count), curves, tangents, strict=True):
            if show_only is not None and not show_only[i].any():
                continue
            if curve is None or len(curve) <= 1 or curve[0] == curve[-1]:
                tail_p, head_p = self.node_coord(branch_list[i])
            else:
                tail_p = curve[0]
                head_p = curve[-1]

            tail_t, head_t = tangent
            if invert_direction is not None and invert_direction is not False:
                if invert_direction is True:
                    tail_t = -tail_t
                    head_t = -head_t
                else:
                    if invert_direction[i, 0]:
                        tail_t = -tail_t
                    if invert_direction[i, 1]:
                        head_t = -head_t

            if show_only is not None:
                if show_only[i, 0]:
                    arrows_p.append(tail_p)
                    arrows_v.append(tail_t)
                if show_only[i, 1]:
                    arrows_p.append(head_p)
                    arrows_v.append(head_t)
            else:
                arrows_p.extend([tail_p, head_p])
                arrows_v.extend([tail_t, head_t])

        domain = JPP_Rect(h=self.domain.h, w=self.domain.w, y=self.domain.top, x=self.domain.left)
        return LayerQuiver(
            np.stack(arrows_p), np.stack(arrows_v) * scaling, domain, "view_sqrt" if normalize else "scene"
        )
