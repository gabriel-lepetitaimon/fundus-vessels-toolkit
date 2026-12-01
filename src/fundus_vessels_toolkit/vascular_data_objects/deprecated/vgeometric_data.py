from __future__ import annotations

import itertools
import warnings
from collections.abc import Sequence
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal, Type, overload
from weakref import ref

import numpy as np
import numpy.typing as npt
from glakit.geometry import (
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
    as_float_1d,
    as_int_1d,
)

from fundus_toolkits import FundusData
from fundus_toolkits.transform import IdentityTransform, Transform, Translation

from ...utils.bezier import BSpline, BSplineLike
from ...utils.cluster import remove_consecutive_duplicates
from ...utils.cpp_optimized import discontiguous_index
from ...utils.data_io import NumpyDict, load_numpy_dict, save_numpy_dict
from ...utils.exceptions import CheckReport
from ...utils.lookup_array import invert_lookup, reorder_array
from ...utils.math import nearest_point_on_segment
from ...utils.numpy import array_is_equal, array_list_is_equal, readonly
from ...utils.rasterization import rasterize_line
from .vbranch_geodata import (
    BranchGeoDataEditContext,
    VBranchBSpline,
    VBranchGeoData,
    VBranchGeoDataBase,
    VBranchGeoDataKey,
    VBranchGeoDataLike,
    VBranchGeoDescriptor,
    VBranchGeoDict,
    VBranchGeoDictUncurated,
    VBranchTipsData,
    VBranchTipsTangents,
)

if TYPE_CHECKING:
    from ..vgraph import VGraph

EMPTY_CURVE = readonly(IntPointArray.empty())
INTEGRITY_CHECK: Literal[False, "raise", "warn"] = False


class VGeometricData:
    """``VGeometricData`` is a class that stores the geometric data of a vascular graph."""

    _node_coord: PointArray
    _branch_curve: list[IntPointArray]
    _domain: IntRect

    def __init__(
        self,
        nodes_coord: PointArrayLike,
        branches_curve: list[IntPointArray],
        domain: IntRectLike,
        branches_attr: VBranchGeoDictUncurated | None = None,
        parent_graph: VGraph | None = None,
        fundus_data: FundusData | None = None,
    ):
        """Create a VGeometricData object.

        Parameters
        ----------
        image_shape : Point
            The shape (height, width) in pixel of the image from which was extracted the geometric data.

        node_coord : IntPointArray of shape (n_nodes, 2)
            The coordinates (y, x) of the nodes in the graph.

        branch_curves_yx : list[IntPointArray]
            The coordinates of the pixels that compose the branches of the graph. The list is of length n_branches and all of its elements are 2D array with shape (n_points, 2) storing the (y, x) coordinates of the pixels. The number of points of each branch can be different.

        branch_curves_attr : BranchesCurvesAttributes | None, optional
            The attributes of the branches, by default None. The keys are the attribute names and the values are a dictionary where the keys are the branch ids and the values are the attribute values.

        Raises
        ------
        ValueError
            If the length of the curves attributes is not the same as the length of the branch curve.
        """  # noqa: E501
        # Define domain
        self._parent_graph: ref[VGraph] | None = None
        self.parent_graph = parent_graph
        self.fundus_data = fundus_data.to_immutable() if fundus_data is not None else None
        self._domain = as_int_rect(domain, positive_size=True)

        # Check and define nodes coordinates and index
        self._node_coord = as_points(nodes_coord)

        # Check and define branches curves and index
        if not all(isinstance(c, np.ndarray) and c.ndim == 2 and c.shape[1] == 2 for c in branches_curve):
            raise ValueError("The branch curves should be a list of 2D arrays with shape (n_points, 2).")
        self._branch_curve = [readonly(as_int_points(c)) if c is not None else EMPTY_CURVE for c in branches_curve]

        # Check and define branches curves attributes
        self._branch_data_dict: VBranchGeoDict = {}
        self._branches_attrs_descriptors: dict[str, VBranchGeoDescriptor] = {}

        if branches_attr is not None:
            self._branch_data_dict, self._branches_attrs_descriptors = VBranchGeoData.parse_geo_dict(
                branches_attr, self
            )

        if INTEGRITY_CHECK:
            self.check_integrity()

    def save(self, filename: str | Path | None = None) -> NumpyDict:
        """Save the geometric data to a numpy dictionary.

        The geometric data is saved as a dictionary with the following keys:
        - ``nodes_coord``: The coordinates of the nodes.
        - ``nodes_id``: The ids of the nodes.
        - ``branches_curve``: The coordinates of the pixels that compose the branches.
        - ``branches_id``: The ids of the branches.
        - ``domain``: The domain of the geometric data: (height, width, top, left).
        - ``branches_attr``: The attributes of the branches.


        Parameters
        ----------
        filename : str | Path | None, optional
            The path to the file where to save the data. If None, the data is not saved to a file.

        Returns
        -------
        NumpyDict
            The geometric data as a dictionary of numpy arrays.
        """
        data: NumpyDict = dict(
            nodes_coord=self._node_coord,
            branches_curve={f"{i:04d}": c for i, c in enumerate(self._branch_curve)},
            domain=self._domain.ndarray,
            branches_attr=VBranchGeoData.save(self._branch_data_dict),
        )  # type: ignore

        if filename is not None:
            save_numpy_dict(data, filename)
        return data

    @classmethod
    def load(cls, filename: str | Path | NumpyDict, parent_graph=None, fundus_data=None) -> VGeometricData:
        """Load the geometric data from a numpy dictionary.
        Parameters
        ----------
        filename : str | Path | NumpyDict
            The path to the file where to save the data or a dictionary generated by :meth:`save`.

        Returns
        -------
        VGeometricData
            The geometric data object.
        """
        if isinstance(filename, (str, Path)):
            data = load_numpy_dict(filename)
        else:
            data = filename

        assert isinstance(data, dict), "The provided input is not a valid numpy dictionary."

        return cls(
            nodes_coord=data["nodes_coord"],  # type: ignore
            branches_curve=data["branches_curve"],  # type: ignore
            domain=data["domain"],  # type: ignore
            branches_attr=VBranchGeoData.load(data["branches_attr"]),  # type: ignore
            parent_graph=parent_graph,
            fundus_data=fundus_data,
        )

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if (
            not isinstance(other, VGeometricData)
            or len(self._branch_curve) != len(other._branch_curve)
            or self._domain != other._domain
            or not array_is_equal(self._node_coord, other._node_coord)
            or not array_list_is_equal(self._branch_curve, other._branch_curve)
        ):
            return False

        if set(self._branch_data_dict.keys()) != set(other._branch_data_dict.keys()):
            return False
        for key in self._branch_data_dict.keys():
            data1 = self._branch_data_dict[key]
            data2 = other._branch_data_dict[key]
            if not data1 == data2:
                return False
        return True

    @classmethod
    def empty(cls, parent_graph: VGraph | None = None) -> VGeometricData:
        """Create an empty geometric data object."""
        return cls(
            nodes_coord=np.empty((0, 2), dtype=np.float32),
            branches_curve=[],
            domain=IntRect.EMPTY(),
            parent_graph=parent_graph,
        )

    @classmethod
    def empty_like(
        cls, other: VGeometricData, parent_graph: VGraph | Literal["other"] | None = "other"
    ) -> VGeometricData:
        """Create an empty geometric data object with the same domain and nodes as another geometric data object."""
        return cls(
            nodes_coord=np.empty((0, 2), dtype=np.float32),
            branches_curve=[],
            domain=other.domain,
            parent_graph=other.parent_graph if parent_graph == "other" else parent_graph,
        )

    def copy(self, parent_graph: VGraph | Literal["same"] | None = "same") -> VGeometricData:
        """Return a copy of the object."""
        other = copy(self)
        other._node_coord = self._node_coord.copy()
        other._branch_curve = copy(self._branch_curve)
        other._branch_data_dict = {k: copy(v) for k, v in self._branch_data_dict.items()}
        other._branches_attrs_descriptors = {k: copy(v) for k, v in self._branches_attrs_descriptors.items()}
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
        """Return the parent graph of the geometric data."""
        if self._parent_graph is None:
            raise AttributeError("The parent graph of this geometric data is not set.")
        return self._parent_graph()  # type: ignore

    @parent_graph.setter
    def parent_graph(self, graph: VGraph | None) -> None:
        """Set the parent graph of the geometric data."""
        if getattr(self, "_parent_graph", None) is not None:
            raise AttributeError("The parent graph of this geometric data is already set.")
        self._parent_graph = ref(graph) if graph is not None else None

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
    def has_branch_curve(self, ids: Int1DArrayLike | None = None, *, graph_index=True) -> bool | Bool1DArray:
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
            c = self._branch_curve[ids[0]]
            return len(c) > 0
        else:
            return np.array([len(c) > 0 for c in self._branch_curve[ids]], dtype=bool)

    @overload
    def branch_curve(self, ids: int, *, fill_with_nodes=False, min_length=1) -> IntPointArray: ...
    @overload
    def branch_curve(
        self, ids: Int1DArrayLikeStrict | None = None, *, fill_with_nodes=False, min_length=1
    ) -> list[IntPointArray]: ...
    def branch_curve(
        self, ids: Int1DArrayLike | None = None, *, fill_with_nodes=False, min_length=1
    ) -> IntPointArray | list[IntPointArray]:
        """Return the coordinates of the pixels that compose the branches of the graph.

        Parameters
        ----------
        ids : Int1DArrayLike | None, optional
            The id of the branch(es) whose curve is requested. If None (by default), the function returns the curves of all branches.

        fill_with_nodes : bool, optional
            If True, the curve is filled with the coordinates of the nodes of the branch if the curve is not available. By default False.

        min_length : int, optional
            The minimum length of the curve to be considered as valid. If the curve is shorter than this length, it is considered as not available and the function returns an empty array or the nodes coordinates if ``fill_with_nodes`` is True.

        Returns
        -------
        IntPointArray | list[IntPointArray]

            - If ``ids`` is a scalar: a 2D array of shape (n_points, 2) containing the coordinates of the pixels defining the skeleton of the requested branch.
            - If ``ids`` is an iterable of int: a list of such arrays.
        """  # noqa: E501

        def from_node(b_id) -> IntPointArray:
            nodes = self.parent_graph.branch_list[b_id]
            return rasterize_line(*self.node_coord(nodes).round())

        if ids is None:
            is_single = False
            ids = np.arange(self.branch_count)
        else:
            is_single = np.isscalar(ids)
            ids = as_int_1d(ids)

        curves = [as_int_points(self._branch_curve[i]) for i in ids]
        if fill_with_nodes:
            curves = [from_node(i) if len(c) < min_length else c for i, c in zip(ids, curves, strict=True)]
        return curves[0] if is_single else curves

    @overload
    def branch_midpoint(self, ids: int, pos: float = 0.5) -> IntPoint: ...
    @overload
    def branch_midpoint(self, ids: Int1DArrayLikeStrict | None = None, pos: float = 0.5) -> IntPointArray: ...
    def branch_midpoint(self, ids: Int1DArrayLike | None = None, pos: float = 0.5) -> IntPoint | IntPointArray:
        """Return the coordinates of a point from each branch skeleton.

        Parameters
        ----------
        ids : int | np.ndarray | None, optional
            The id of the branch(es), by default None

        p : float, optional
            The position of the midpoint on the branch. If p=0.5, the midpoint is the middle of the branch. If p=0, the midpoint is the first point of the branch. If p=1, the midpoint is the last point of the branch.

        infer_from_nodes : bool, optional
            If True, the midpoint is inferred from the nodes of the branch if the branch curve is not available. By default True.

        Returns
        -------
        IntPoint | None | list[IntPoint | None] | list[IntPoint]
            - If ``ids`` is a scalar: a 1D array of shape (2,) containing the coordinate of the midpoint of the requested branch.
            - If ``ids`` is an iterable of int: a list of such arrays.
        """  # noqa: E501

        def midpoint(internal_id: np.int_ | int) -> IntPoint:
            curve = self._branch_curve[internal_id]
            if curve is None or curve.shape[0] == 0:
                nodes = self.parent_graph.branch_list[internal_id]
                return self.node_coord(nodes).mean(axis=0).round()
            else:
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
    ) -> Int1DArray: ...
    @overload
    def branch_closest_index(
        self,
        pts: PointArrayLike,
        branch_ids: Int1DArrayLike | None = None,
        *,
        return_distance: Literal[True],
        interpolate: bool = False,
    ) -> tuple[Int1DArray, Float1DArray]: ...
    def branch_closest_index(
        self,
        pts: PointArrayLike,
        branch_ids: Int1DArrayLike | None = None,
        *,
        return_distance: bool = False,
        interpolate: bool = False,
    ) -> Int1DArray | tuple[Int1DArray, Float1DArray]:
        """Return the closest point(s) on the branch(es) to a set of point(s).

        Parameters
        ----------
        points : np.ndarray
            The coordinates of the point(s) as a 2D array of shape (N, 2).

        branch_ids : int | np.ndarray | None, optional
            The id of the branch(es), by default None

        return_distance : bool, optional
            Whether to return the distance to the closest point(s) as well, by default False.

        interpolate : bool, optional
            Whether to interpolate the branch curve when it is composed of several disjoint segments, or when no curve points are present, by default False.
            The interpolation is a linear interpolation between the disjoint segments, or between the branch nodes if no curve points are present.

        Returns
        -------
        np.ndarray
            The index of the closest point on the branch(es) to the input point(s).

            - If ``branch_ids`` is a scalar, the output is a 1D array of shape (N) containing the indices of the closest points on the branch.
            - If ``branch_ids`` is an iterable of int, the output is a 2D array of shape (len(ids), N,) containing the indices of the closest points on each branch.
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
                else:
                    return np.full(points.shape[0], -1), np.full(points.shape[0], np.inf)
            distances = np.linalg.norm(curve[:, None, :] - points[None, :, :], axis=2)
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

        branches_closest_index = []
        branches_closest_distance = []
        for i in branch_ids:
            curve_id, dist = closest_index(i, self._branch_curve[i], pts)
            branches_closest_index.append(curve_id)
            branches_closest_distance.append(dist)

        if not return_distance:
            return np.stack(branches_closest_index)

        return (np.stack(branches_closest_index), np.stack(branches_closest_distance))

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
        closest_branch = np.argmin(closest_distance, axis=0)
        closest_index = closest_index[closest_branch, np.arange(pts.shape[0])]
        closest_distance = closest_distance[closest_branch, np.arange(pts.shape[0])]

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

        assert isinstance(curve, list), "The curve should be a list of arrays."
        assert len(branch_id) == len(curve), "The number of branches and curves should be the same."
        for i, c in zip(branch_id, curve, strict=True):
            if c is None:
                self._branch_curve[i] = EMPTY_CURVE
            else:
                self._branch_curve[i] = readonly(as_int_points(c))

    def _geodata_edit_ctx(self, branch_id: int, attr_name: str = "") -> BranchGeoDataEditContext:
        """Return the context of a branch."""
        return BranchGeoDataEditContext(
            attr_name=attr_name,
            branch_id=branch_id,
            curve=self._branch_curve[branch_id],
            geodata_attrs=self.branch_data(branch_id=branch_id),
            info={},
        )

    ####################################################################################################################
    #  === COMPUTABLE GEOMETRIC PROPERTIES ===
    ####################################################################################################################
    def skeleton_label_map(
        self,
        skeleton: bool = True,
        boundaries: bool = False,
        calibre: bool | Literal["tip"] = False,
        *,
        boundaries_attr=None,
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

        from ...utils.cpp_extensions.fvt_cpp import draw_skeleton_labels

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
            branch_label_map_torch = torch.from_numpy(branch_label_map)
            draw_skeleton_labels(curves, branch_label_map_torch, nodes_coord, branch_list, interpolate)

        if boundaries or calibre:
            from skimage.draw import line

            if boundaries_attr is None:
                try:
                    calibre_desc = self._fetch_branch_data_descriptor(VBranchGeoData.Fields.BOUNDARIES)
                except KeyError:
                    try:
                        calibre_desc = self._fetch_branch_data_descriptor(VBranchGeoData.Fields.TIPS_BOUNDARIES)
                    except KeyError:
                        raise KeyError("No calibre attribute found.") from None
            else:
                calibre_desc = self._fetch_branch_data_descriptor(boundaries_attr)
            assert issubclass(calibre_desc.geo_type, (VBranchGeoData.TipsData, VBranchGeoData.Curve)), (
                f"Invalid attribute for boundaries of branches tips: {calibre_desc.name}."
            )
            boundaries_data = self.branch_data(calibre_desc)

            if calibre:
                only_tip = calibre == "tip"
                lines = []
                for branch_id, b_bound_data in zip(range(self.branch_count), boundaries_data, strict=True):
                    if isinstance(b_bound_data, VBranchGeoData.TipsData):
                        for boundL, boundR in b_bound_data.data.astype(np.int_):
                            lines += [(Point(*boundL), Point(*boundR), branch_id + 1)]
                    elif isinstance(b_bound_data, VBranchGeoData.Curve):
                        bounds_lr = b_bound_data.data.astype(np.int_)
                        if bounds_lr.shape[0] == 0:
                            continue
                        for boundL, boundR in [bounds_lr[0]] if only_tip else bounds_lr[::4]:
                            lines += [(Point(*boundL), Point(*boundR), branch_id + 1)]
                        lines += [(Point(*bounds_lr[-1, 0]), Point(*bounds_lr[-1, 1]), branch_id + 1)]

                for p0, p1, color in lines:
                    if p0 != p1 and p0 in self.domain and p1 in self.domain:
                        branch_label_map[line(*p0, *p1)] = color

            if boundaries:
                bounds_lr = [
                    _.data.astype(np.int32) if _ is not None else VBranchGeoData.TipsData.empty_data()
                    for _ in boundaries_data
                ]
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
        from ...utils.rasterization import rasterize_branch

        out: Int2DArray = np.zeros(self.domain.to_shape(), dtype=np.int32)  # type: ignore
        for i, curve in enumerate(self.branch_curve()):
            if curve is not None and len(curve) > 0:
                boundaries = self.branch_data(VBranchGeoData.Fields.BOUNDARIES, i)
                if boundaries is None:
                    continue

                rasterize_branch(curve, boundaries.data, out, fill_value=i + 1)

        return out

    @overload
    def branch_arc_length(self, branch_id: int, fast_approximation=True) -> float: ...
    @overload
    def branch_arc_length(
        self, branch_id: Int1DArrayLikeStrict | None = None, fast_approximation=True
    ) -> Float1DArray: ...
    def branch_arc_length(
        self, branch_id: Int1DArrayLike | None = None, fast_approximation=True
    ) -> float | Float1DArray:
        """Return the arc length of the branches.

        Parameters
        ----------
        branch_id : Int1DArrayLike | None, optional
            The id of the branch(es) to retrieve the length.
            If None (by default), the length of all branches is returned.

        fast_approximation : bool, optional
            If True (by default), the arc length is approximated by the number of pixels in the branch curve.
            If False, the arc length is computed as the sum of the Euclidean distances between consecutive points in the branch curve.

        Returns
        -------
        float | Float1DArray
            The arc length of the branches. If ``branch_id`` is a scalar, a float is returned. If ``branch_id`` is an iterable of int, a 1D array of floats is returned.
        """  # noqa: E501
        if branch_id is None:
            is_single = False
            branch_id = np.arange(self.branch_count)
        else:
            is_single = np.isscalar(branch_id)
            branch_id = as_int_1d(branch_id)

        arc = []
        for curve in self.branch_curve(branch_id):
            if curve is None:
                arc.append(0)
            elif fast_approximation:
                arc.append(curve.shape[0])
            else:
                arc.append(np.linalg.norm(curve[-1] - curve[0]))
        return float(arc[0]) if is_single else as_float_1d(arc)

    @overload
    def branch_chord_length(self, branch_id: int) -> float: ...
    @overload
    def branch_chord_length(self, branch_id: Int1DArrayLikeStrict | None = None) -> Float1DArray: ...
    def branch_chord_length(self, branch_id: Int1DArrayLike | None = None) -> float | Float1DArray:
        """Return the chord length of the branches.

        Parameters
        ----------
        branch_id : Int1DArrayLike | None, optional
            The id of the branch(es) to retrieve the length.
            If None (by default), the length of all branches is returned.

        Returns
        -------
        float | Float1DArray
            The chord length of the branches. If ``branch_id`` is a scalar, a float is returned. If ``branch_id`` is an iterable of int, a 1D array of floats is returned.
        """  # noqa: E501
        if branch_id is None:
            is_single = False
            branch_id = np.arange(self.branch_count)
        else:
            is_single = np.isscalar(branch_id)
            branch_id = as_int_1d(branch_id)
        chord = []

        for curve in self.branch_curve(branch_id):
            if curve is None:
                chord.append(0)
            else:
                chord.append((curve[-1] - curve[0]).norm)
        return float(chord[0]) if is_single else as_float_1d(chord)

    ####################################################################################################################
    #  === BRANCH GEOMETRIC ATTRIBUTES ===
    ####################################################################################################################
    def has_branch_data(self, attr_name: VBranchGeoDataKey) -> bool:
        """Return True if the branch has the attribute."""
        try:
            desc = self._fetch_branch_data_descriptor(attr_name)
            return desc is not None
        except KeyError:
            return False

    @overload
    def branch_data[T: VBranchGeoDataBase](self, attr_name: VBranchGeoDataKey[T], branch_id: int) -> T: ...
    @overload
    def branch_data[T: VBranchGeoDataBase](
        self, attr_name: VBranchGeoDataKey[T], branch_id: Int1DArrayLikeStrict | None = None
    ) -> list[T]: ...
    @overload
    def branch_data[T: VBranchGeoDataBase](
        self, attr_name: list[VBranchGeoDataKey[T]], *, branch_id: int
    ) -> dict[str, T]: ...
    @overload
    def branch_data[T: VBranchGeoDataBase](
        self, attr_name: list[VBranchGeoDataKey[T]], *, branch_id: Int1DArrayLikeStrict | None = None
    ) -> dict[str, list[T]]: ...
    @overload
    def branch_data(self, *, branch_id: int) -> dict[str, VBranchGeoDataBase]: ...
    @overload
    def branch_data(self, *, branch_id: Int1DArrayLikeStrict | None = None) -> dict[str, list[VBranchGeoDataBase]]: ...
    def branch_data[T: VBranchGeoDataBase](
        self,
        attr_name: VBranchGeoDataKey[T] | list[VBranchGeoDataKey[T]] | None = None,
        branch_id: Int1DArrayLike | None = None,
    ) -> (
        T
        | list[T]
        | dict[str, T]
        | dict[str, VBranchGeoDataBase]
        | dict[str, list[T]]
        | dict[str, list[VBranchGeoDataBase]]
    ):
        """Return the attribute of a branch.

        Parameters
        ----------
        branch_id : int
            The id of the branch.

        attr_name : str
            The name of the attribute.

        Returns
        -------
        VBranchGeoAttr
            The attribute of the branch.
        """
        if attr_name is None:
            if branch_id is None:
                return self._branch_data_dict
            if np.isscalar(branch_id):
                return {
                    attr: data
                    for attr, attr_data in self._branch_data_dict.items()
                    if (data := attr_data[int(branch_id)]) is not None
                }
            else:
                branch_id = as_int_1d(branch_id)
                return {attr: [attr_data[i] for i in branch_id] for attr, attr_data in self._branch_data_dict.items()}

        attr_single = False
        if isinstance(attr_name, list):
            attr_desc = [self._fetch_branch_data_descriptor(attr) for attr in attr_name]
        else:
            attr_desc = [self._fetch_branch_data_descriptor(attr_name)]
            attr_single = True
        attr_data = {desc.name: self._fetch_branches_attr(desc) for desc in attr_desc}

        if branch_id is None:
            return attr_data if not attr_single else next(iter(attr_data.values()))

        is_branch_scalar = np.isscalar(branch_id)
        branch_id = as_int_1d(branch_id)
        if any(branch_id < 0):
            warnings.warn(
                f"Data for negative branch ID ({branch_id}) used to be replaced with None. "
                "This behavior was deprecated and removed. "
                "Now negative values are interpreted as indices from the end.",
                DeprecationWarning,
                stacklevel=2,
            )

        attr_data = {attr: [attr_data[attr][i] for i in branch_id] for attr in attr_data}
        if is_branch_scalar:
            attr_data = {attr: data[0] for attr, data in attr_data.items()}
        return attr_data if not attr_single else next(iter(attr_data.values()))

    @overload
    def tip_data[T: VBranchTipsData](
        self,
        attr: VBranchGeoDataKey[T],
        branch_id: Int1DArrayLike | None = None,
        first_tip: Bool1DArrayLike | None = None,
    ) -> npt.NDArray: ...
    @overload
    def tip_data[T: VBranchTipsData](
        self,
        attr: Sequence[VBranchGeoDataKey[T]] | None = None,
        branch_id: Int1DArrayLike | None = None,
        first_tip: Bool1DArrayLike | None = None,
    ) -> dict[str, npt.NDArray]: ...
    def tip_data[T: VBranchTipsData](
        self,
        attr: VBranchGeoDataKey[T] | Sequence[VBranchGeoDataKey[T]] | None = None,
        branch_id: Int1DArrayLike | None = None,
        first_tip: Bool1DArrayLike | None = None,
    ) -> npt.NDArray | dict[str, npt.NDArray]:
        """Return the geometric data of the tips of the given branch(es).

        Parameters
        ----------
        branch_id : int | np.ndarray | None, optional
            The id of the branch(es), by default None

        attr : str | list[str] | None, optional
            The name of the attribute(s) to return. If None, all the attributes are returned, by default None

        first_tip : bool | np.ndarray | None, optional

            - If None (by default), return both tips of the branch(es).
            - If True, return the first tip of the branch(es).
            - If False, return the second tip of the branch(es).
            - If an array of bool, return the first or the second tip of each branch according to the value of the array.

        Returns
        -------
        np.ndarray
            When ``attrs`` is a name of a single :class:`VBranchTipsData` attribute, only its data is returned.
            - If first_tip is not None, the data is an array of shape (b, ...) where b is the length of ``branch_ids`` or (, ...) if ``branch_ids`` is a scalar.
            - If first_tip is None, the data is an array of shape (b, 2, ...) where b is the length of ``branch_ids`` or (2, ...) if ``branch_ids`` is a scalar.

        dict[str, np.ndarray]
            When ``attrs`` is a list of names of :class:`VBranchTipsData` attributes, a dictionary is returned with the attribute names as keys and the corresponding numpy arrays as values.

        """  # noqa: E501
        attr_single = False
        if attr is None:
            attr_desc: list[VBranchGeoDescriptor[T]] = [
                desc
                for desc in self._branches_attrs_descriptors.values()
                if issubclass(desc.geo_type, VBranchGeoData.TipsData)
            ]
        else:
            if isinstance(attr, Sequence) and not isinstance(attr, str):
                attr_desc = [self._fetch_branch_data_descriptor(attr) for attr in attr]
            else:
                attr_desc = [self._fetch_branch_data_descriptor(attr)]
                attr_single = True
            assert all(
                attr.geo_type is not None and issubclass(attr.geo_type, VBranchGeoData.TipsData) for attr in attr_desc
            ), "All requested attributes must be of type VBranchGeoData.TipsData."

        if branch_id is None:
            is_branch_scalar = False
            branch_id = np.arange(self.branch_count)
        else:
            is_branch_scalar = np.isscalar(branch_id)
            branch_id = as_int_1d(branch_id)

        tip_data = {}

        for desc in attr_desc:
            # Select the attribute
            all_branches_data = self._fetch_branches_attr(desc)
            # then select the requested branch and tip(s) data
            if first_tip is None:
                tip_data[desc.name] = np.stack([all_branches_data[b].data for b in branch_id])
            elif isinstance(first_tip, (bool, np.bool_)):
                tip = 0 if first_tip else 1
                tip_data[desc.name] = np.stack([all_branches_data[b].data[tip] for b in branch_id])
            else:
                tip_data[desc.name] = np.stack(
                    [all_branches_data[b].data[0 if tip else 1] for b, tip in zip(branch_id, first_tip, strict=True)]
                )

        # If the branch_id is a scalar, return only the data of the first branch
        if is_branch_scalar:
            tip_data = {attr: data[0] for attr, data in tip_data.items()}
        # If the attr is a scalar, return only the data of the first attribute
        return tip_data if not attr_single else next(iter(tip_data.values()))

    @overload
    def tip_data_around_node[T: VBranchTipsData](self, attrs: VBranchGeoDataKey[T], node_id: int) -> npt.NDArray: ...
    @overload
    def tip_data_around_node[T: VBranchTipsData](
        self, attrs: VBranchGeoDataKey[T], node_id: Int1DArray | None
    ) -> list[npt.NDArray]: ...
    @overload
    def tip_data_around_node[T: VBranchTipsData](
        self, attrs: list[VBranchGeoDataKey[T]], node_id: int
    ) -> dict[str, npt.NDArray]: ...
    @overload
    def tip_data_around_node[T: VBranchTipsData](
        self,
        attrs: list[VBranchGeoDataKey[T]] | None = None,
        node_id: Int1DArray | None = None,
    ) -> dict[str, list[npt.NDArray]]: ...
    def tip_data_around_node[T: VBranchTipsData](
        self,
        attrs: VBranchGeoDataKey[T] | list[VBranchGeoDataKey[T]] | None = None,
        node_id: int | Int1DArray | None = None,
    ) -> npt.NDArray | list[npt.NDArray] | dict[str, npt.NDArray] | dict[str, list[npt.NDArray]]:
        """Return the geometric data of the tips of the branches incident to a node.

        Parameters
        ----------
        attrs : str | list[str] | None, optional
            The name of the attribute(s) to return. If None, all the attributes are returned, by default None

        node_id : int | np.ndarray | None, optional
            The id of the node(s), by default None

        Returns
        -------
        np.ndarray | list[np.ndarray]
            If ``attrs`` is a name of a single :class:`VBranchTipsData` attribute, only its data is returned.

            - If ``nodes_id`` is a scalar, the data is an array of shape (b, ...) where b is the number of branches incident to the node.
            - If ``nodes_id`` is an iterable of int, the data is a list of such arrays.

        dict[str, np.ndarray] | dict[str, list[np.ndarray]]
            A dictionary storing the requested tips data and a "branches" entry containing the ids of the branches incident to the nodes.

            - If ``nodes_id`` is a scalar, the "branches" entry is a 1D array of length b, and all other entries are arrays of shape (b, ...) where b is the number of branches incident to the node.
            - If ``nodes_id`` is an iterable of int, all entries are lists of such arrays.
        """  # noqa: E501
        attr_single = False
        if attrs is None:
            attrs_ = list(self._branches_attrs_descriptors.values())
        elif isinstance(attrs, list):
            attrs_ = [self._fetch_branch_data_descriptor(attr) for attr in attrs]
        else:
            attrs_ = [self._fetch_branch_data_descriptor(attrs)]
            attr_single = True
        attr_names = [attr.name for attr in attrs_ if issubclass(attr.geo_type, VBranchGeoData.TipsData)]

        if node_id is None:
            is_single = False
            node_id = np.arange(self.node_count)
        else:
            is_single = np.isscalar(node_id)
            node_id = as_int_1d(node_id)

        branch_ids, branch_dirs = self.parent_graph.adjacent_branches_per_node(node_id, return_branch_direction=True)

        if attr_single:
            attr_data = self._branch_data_dict[attr_names[0]]
            out: list[np.ndarray] = []
            for bids, bdirs in zip(branch_ids, branch_dirs, strict=True):
                data = [attr_data[_] for _ in bids]
                data = np.stack([d.data[0 if bdir else 1] for d, bdir in zip(data, bdirs, strict=True)])
                out.append(data)
            return out[0] if is_single else out

        else:
            curves = [self.branch_curve(bids) for bids in branch_ids]
            out_dict: dict[str, list[npt.NDArray]] = {"branches": branch_ids} | {attr: [] for attr in attr_names}
            nan = np.array([np.nan, np.nan], dtype=np.float32)
            out_dict["yx"] = [
                np.stack([c[0 if d else -1] if len(c) else nan for c, d in zip(node_curves, dirs, strict=True)])
                for node_curves, dirs in zip(curves, branch_dirs, strict=True)
            ]

            for attr in attr_names:
                attr_data = self._branch_data_dict[attr]
                for bids, bdirs in zip(branch_ids, branch_dirs, strict=True):
                    data = [attr_data[_] for _ in bids]
                    data = np.stack([bdata.data[0 if bdir else 1] for bdata, bdir in zip(data, bdirs, strict=True)])
                    out_dict[attr].append(data)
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
    ) -> IntPoint | IntPointArray | IntPointMap:
        """Return the coordinates of the tips of the branches. If the branch curve is not set, the coordinates of the connected node is used.

        Parameters
        ----------
        branch_id : int | np.ndarray | None, optional
            The id of the branch(es), by default None

        first_tip : bool | np.ndarray | None, optional
            - If None, return the coordinates of both tips of the branch(es).
            - If True, return the coordinates of the first tip of the branch(es).
            - If False, return the coordinates of the second tip of the branch(es).
            - If an array of bool, return the coordinates of the first or the second tip of each branch according to the value of the array.

            .. warning::
                This option requires the parent graph to be set.

        Returns
        -------
        np.ndarray
            The coordinates of the tips of the branch(es).

            - If first_tip is not None, the data is an array of shape (b, 2) where b is the length of ``branch_ids`` or (2, ) if ``branch_ids`` is a scalar.
            - If first_tip is None, the data is an array of shape (b, 2, 2) where b is the length of ``branch_ids`` or (2, 2) if ``branch_ids`` is a scalar.
        """  # noqa: E501
        if branch_id is None:
            single_branch = False
            branch_id = np.arange(self.branch_count)
        else:
            single_branch = np.isscalar(branch_id)
            branch_id = as_int_1d(branch_id)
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
        attr: VBranchGeoDataKey[VBranchTipsTangents] = VBranchGeoData.Fields.TIPS_TANGENT,
    ) -> Point: ...
    @overload
    def tip_tangent(
        self,
        branch_id: int,
        first_tip: None = None,
        *,
        attr: VBranchGeoDataKey[VBranchTipsTangents] = VBranchGeoData.Fields.TIPS_TANGENT,
    ) -> PointArray[Literal[2]]: ...
    @overload
    def tip_tangent(
        self,
        branch_id: Int1DArrayLikeStrict | None = None,
        *,
        first_tip: Bool1DArrayLike,
        attr: VBranchGeoDataKey[VBranchTipsTangents] = VBranchGeoData.Fields.TIPS_TANGENT,
    ) -> PointArray[Any]: ...
    @overload
    def tip_tangent(
        self,
        branch_id: Int1DArrayLikeStrict | None = None,
        first_tip: None = None,
        *,
        attr: VBranchGeoDataKey[VBranchTipsTangents] = VBranchGeoData.Fields.TIPS_TANGENT,
    ) -> PointMap[Any, Literal[2]]: ...
    def tip_tangent(
        self,
        branch_id: Int1DArrayLike | None = None,
        first_tip: Bool1DArrayLike | None = None,
        *,
        attr: VBranchGeoDataKey[VBranchTipsTangents] = VBranchGeoData.Fields.TIPS_TANGENT,
    ) -> Point | PointArray | PointMap:
        """Return the tangent of the tips of the branches. Tangents are unit vectors oriented towards the inside of the branch. If the tangent is not set, it is inferred from the branch curve or the nodes.

        Parameters
        ----------
        branch_id : int | np.ndarray | None, optional
            The id of the branch(es), by default None

        first_tip : bool | np.ndarray | None, optional
            - If None, return the tangent of both tips of the branch(es).
            - If True, return the tangent of the first tip of the branch(es).
            - If False, return the tangent of the second tip of the branch(es).
            - If an array of bool, return the tangent of the first or the second tip of each branch according to the value of the array.

        infer_from_nodes_if_missing : bool, optional
            If True, infer the branch directions from the nodes if the tangent is missing, by default True.

            .. warning::
                This option requires the parent graph to be set.

        attr : str, optional
            The name of the attribute to return, by default "TIPS_TANGENT"

        Returns
        -------
        np.ndarray
            The tangent of the tips of the branch(es).

            - If first_tip is not None, the data is an array of shape (b, 2) where b is the length of ``branch_ids`` or (2, ) if ``branch_ids`` is a scalar.
            - If first_tip is None, the data is an array of shape (b, 2, 2) where b is the length of ``branch_ids`` or (2, 2) if ``branch_ids`` is a scalar.
        """  # noqa: E501
        if branch_id is None:
            single_branch = False
            branch_id = np.arange(self.branch_count)
        else:
            single_branch = np.isscalar(branch_id)
            branch_id = as_int_1d(branch_id)

        tangents = self.tip_data(attr, branch_id, first_tip)
        unknown_tangents: npt.NDArray[np.bool_] = np.isnan(tangents).any(axis=1) | np.all(tangents == 0, axis=1)

        if unknown_tangents.any():
            assert self.parent_graph is not None, (
                "The parent graph is not set, impossible to infer the branch directions."
            )
            branch_list = self.parent_graph.branch_list

            return_both_tips = first_tip is None
            if return_both_tips:
                first_tip = np.tile([True, False], len(tangents))
                tangents = tangents.reshape(-1, 2)
            elif isinstance(first_tip, bool):
                first_tip = np.full(len(tangents), first_tip)
            else:
                first_tip = np.atleast_1d(first_tip).astype(bool).flatten()

            unknown_tangents: npt.NDArray[np.bool_] = np.isnan(tangents).any(axis=1) | np.all(tangents == 0, axis=1)
            if unknown_tangents.any():
                unk_branches = branch_id
                if return_both_tips:
                    unk_branches = np.repeat(unk_branches, 2)
                unk_branches = unk_branches[unknown_tangents]
                nodes = branch_list[unk_branches]
                loop_branches = nodes[:, 0] == nodes[:, 1]
                if loop_branches.any():
                    warnings.warn(
                        f"Branch(es): {np.unique(unk_branches[loop_branches])} are self-loop branches "
                        "with invalid tangents, their tips tangent will be set to (0, 0).",
                        stacklevel=2,
                    )
                    nodes = nodes[~loop_branches]
                    loop_branches = np.argwhere(unknown_tangents).flatten()[loop_branches]
                    tangents[loop_branches] = 0
                    unknown_tangents[loop_branches] = False

                unk_first_tip: npt.NDArray[np.bool_] = first_tip[unknown_tangents]

                if nodes.shape[0] != 0:
                    t = np.diff(self.node_coord(nodes.flatten()).reshape(-1, 2, 2), axis=1).squeeze(1)
                    t_zero = np.all(t == 0, axis=1)
                    if t_zero.any():
                        warnings.warn(
                            f"The nodes of branch(es) {np.unique(unk_branches[t_zero])} are superposed,"
                            "their tips tangent will be set to (0, 0).",
                            stacklevel=2,
                        )
                    if not t_zero.all():
                        t[~t_zero] = t[~t_zero] / np.linalg.norm(t[~t_zero], axis=1)[:, None]
                        t[~unk_first_tip] *= -1
                    tangents[unknown_tangents] = t

            if return_both_tips:
                tangents = tangents.reshape(-1, 2, 2)
        tangents = tangents.view(PointMap if first_tip is None else PointArray)
        return tangents[0] if single_branch else tangents

    def set_branch_data[T: VBranchGeoDataBase](
        self,
        attr_name: VBranchGeoDataKey[T],
        attr_data: VBranchGeoDataLike[T] | Sequence[VBranchGeoDataLike[T] | None],
        branch_id: Int1DArrayLike | None = None,
        *,
        no_check=False,
    ) -> None:
        """Set a geometric attribute of one or more branch.

        Parameters
        ----------
        attr_name : str
            The name of the attribute
        attr_data : VBranchGeoAttr | np.ndarray | list[VBranchGeoAttr | np.ndarray | None]
            The attribute data to set. If a list is provided, the length should be the same as the number of branches.
        branch_id : int  |  npt.NDArray[np.int32] | None, optional
            The id of the branch(es), by default None
        no_check : bool, optional
            If True, do not check the validity of the attribute data, by default False

        """  # noqa: E501
        # === Check Arguments ===
        # Check: branch_id
        if branch_id is None:
            branch_id = np.arange(self.branch_count)
        else:
            branch_id = as_int_1d(branch_id)

        # Check: attr_data
        if isinstance(attr_data, VBranchGeoDataBase):
            assert len(branch_id) == 1, "Invalid number of branches for attribute data."
            attr_data = [attr_data]
        else:
            attr_data = copy(attr_data)
            assert len(attr_data) == len(branch_id), "Invalid number of branches for attribute data."

        attr_desc = VBranchGeoData.Descriptor.parse(attr_name)
        attr_name = attr_desc.name
        attr_type = attr_desc.geo_type

        attr_processed: list[VBranchGeoDataBase] = [attr_desc.empty] * len(attr_data)
        for i, data in enumerate(attr_data):
            if data is None:
                continue

            ctx = self._geodata_edit_ctx(branch_id[i], attr_name)

            if isinstance(data, np.ndarray):
                if attr_type is None:
                    attr_type = VBranchGeoData.Curve
                data = attr_type(data)  # pyright: ignore[reportCallIssue]
            if attr_type is not None:
                assert isinstance(data, attr_type), (
                    f"Inconsistent type for attribute {attr_name} of branch {branch_id[i]}: {type(data)}. "
                    f"Previous branches were of type: {attr_type}."
                )
            elif isinstance(data, VBranchGeoDataBase):
                attr_type = type(data)
            else:
                raise ValueError(f"Invalid type for attribute data: {type(data)}.")
            if not no_check:
                is_invalid = data.is_invalid(ctx=ctx)
                if is_invalid:
                    raise ValueError(f"Invalid attribute {attr_name} of branch {branch_id[i]}.\n{is_invalid}.")
            attr_processed[i] = data

        # === Set Attribute ===
        attr = self._fetch_branches_attr(attr_name, attr_type, emplace=True)
        for i, data in zip(branch_id, attr_processed, strict=True):
            assert data is not None, "Unexpected None attribute data."
            if issubclass(attr_type, VBranchGeoData.TipsData) and data is None:
                data = attr_type.create_empty()
            attr[i] = data

        if INTEGRITY_CHECK:
            self.check_integrity()

    def _fetch_branches_attr[T: VBranchGeoDataBase](
        self, attr_name: VBranchGeoDataKey[T], attr_type: Type[T] | None = None, *, emplace: bool = False
    ) -> list[T]:
        """Fetch the attribute data of all branches."""
        desc = self._fetch_branch_data_descriptor(attr_name, attr_type, emplace=emplace)
        attr_data: list[T | None] | None = self._branch_data_dict.get(desc.name, None)  # type: ignore

        if attr_data is None:
            empty_data: list[T] = [desc.empty] * self.branch_count
            self._branch_data_dict[desc.name] = empty_data  # type: ignore
            return empty_data

        return [_ if _ is not None else desc.empty for _ in attr_data]

    def _fetch_branch_data_descriptor[T: VBranchGeoDataBase](
        self, attr_name: VBranchGeoDataKey[T], attr_type: Type[T] | None = None, *, emplace: bool = False
    ) -> VBranchGeoDescriptor[T]:
        """Fetch the attribute descriptor of a branch."""

        attr_desc = VBranchGeoData.Descriptor.parse(attr_name, attr_type)
        attr_type = attr_desc.geo_type

        desc = self._branches_attrs_descriptors.get(attr_desc.name, None)
        if desc is None:
            if emplace:
                if attr_desc.geo_type is None:
                    raise TypeError(f"Creation of attribute {attr_desc.name} failed: impossible to infer its type.")
                self._branches_attrs_descriptors[attr_desc.name] = attr_desc
                return attr_desc
            else:
                raise KeyError(f"Attribute {attr_name} not found.")
        elif attr_type is not None:
            if not issubclass(attr_type, desc.geo_type):
                raise TypeError(f"Invalid type for attribute {attr_name}: {attr_type}. Expected type: {desc.geo_type}.")
        return desc

    def _remove_branch_data(self, attr_name: VBranchGeoDataKey) -> None:
        """Remove an attribute data of a branch."""
        self._branch_data_dict.pop(attr_name, None)
        self._branches_attrs_descriptors.pop(attr_name, None)

    ####################################################################################################################
    #  === BRANCHES GEOMETRIC ATTRIBUTES SPECIALIZATION  ===
    ####################################################################################################################
    @overload
    def set_branch_bspline(
        self,
        bspline: BSplineLike,
        branch_id: int,
        *,
        attr_name: VBranchGeoDataKey[VBranchBSpline] = VBranchGeoData.Fields.BSPLINE,
        no_check=False,
    ) -> None: ...
    @overload
    def set_branch_bspline(
        self,
        bspline: list[BSplineLike],
        branch_id: Int1DArrayLikeStrict | None = None,
        *,
        attr_name: VBranchGeoDataKey[VBranchBSpline] = VBranchGeoData.Fields.BSPLINE,
        no_check=False,
    ) -> None: ...
    def set_branch_bspline(
        self,
        bspline: BSplineLike | list[BSplineLike],
        branch_id: Int1DArrayLike | None = None,
        *,
        attr_name: VBranchGeoDataKey[VBranchBSpline] = VBranchGeoData.Fields.BSPLINE,
        no_check=False,
    ) -> None:
        """Set a BSpline representation of one or more branch.

        Parameters
        ----------
        name : str
            The name of the attribute

        bspline : BSpline | list[BSpline]
            The BSpline representation of the branch. If a list is provided, the length should be the same as the number of branches.

        branch_id : int  |  npt.NDArray[np.int32] | None, optional
            The id of the branch(es), by default None

        graph_index : bool, optional
            Whether the branch_id is indexed according to the graph (True) or to the internal representation (False), by default True.

        no_check : bool, optional
            If True, do not check the validity of the attribute data, by default False
        """  # noqa: E501
        if branch_id is not None and np.isscalar(branch_id):
            bspline_ = [VBranchGeoData.BSpline(bspline)]  # pyright: ignore[reportArgumentType]
        else:
            empty = VBranchGeoData.Fields.BSPLINE.empty
            bspline_ = [VBranchGeoData.BSpline(b) if b is not None else empty for b in bspline]  # pyright: ignore[reportArgumentType]
        self.set_branch_data(attr_name, bspline_, branch_id, no_check=no_check)

    @overload
    def branch_bspline(
        self,
        branch_id: int,
        attr: VBranchGeoDataKey[VBranchBSpline] = VBranchGeoData.Fields.BSPLINE,
        fill: bool = False,
    ) -> BSpline: ...
    @overload
    def branch_bspline(
        self,
        branch_id: Int1DArrayLikeStrict | None = None,
        attr: VBranchGeoDataKey[VBranchBSpline] = VBranchGeoData.Fields.BSPLINE,
        fill: bool = False,
    ) -> list[BSpline]: ...
    def branch_bspline(
        self,
        branch_id: Int1DArrayLike | None = None,
        attr: VBranchGeoDataKey[VBranchBSpline] = VBranchGeoData.Fields.BSPLINE,
        fill: bool = False,
    ) -> BSpline | list[BSpline]:
        """Return the BSpline representation of a branch.

        Parameters
        ----------
        branch_id : int | np.ndarray, optional
            The index of the branch(es) to retrieve the BSpline representation.

            If None (by default), return the BSpline representation of all the branches.

        attr : str
            The name of the attribute

        fill : bool, optional
            If True, interpolate missing BSpline data.


        Returns
        -------
        BSpline
            The BSpline representation of the branch.
        """
        # Check that the attribute is a BSpline
        self._fetch_branch_data_descriptor(attr, VBranchGeoData.BSpline)

        # Fetch the data
        if branch_id is None:
            is_single = False
            branch_ids = np.arange(self.branch_count)
            bsplines = self.branch_data(attr)
        else:
            is_single = np.isscalar(branch_id)
            branch_ids = as_int_1d(branch_id)
            bsplines = self.branch_data(attr, branch_ids)
        bsplines = [b.data for b in bsplines]

        if fill:

            def fill_bspline(b_id: np.int_, bspline: BSpline) -> BSpline:
                tips_yx = self.node_coord(self.parent_graph.branch_list[b_id])
                return bspline.interpolate(tips_yx[0], tips_yx[1], smoothing=0.5)

            bsplines = [fill_bspline(b, d) for b, d in zip(branch_ids, bsplines, strict=True)]

        return bsplines[0] if is_single else bsplines

    ####################################################################################################################
    #  === GRAPH MANIPULATION ===
    ####################################################################################################################
    def _reindex_nodes(self, new_node_index: Int1DArrayLike) -> None:
        """Reindex the nodes in the graph.  # noqa: E501

        Parameters
        ----------
        node_index : np.ndarray
            The new index of the nodes: node_index[old_index] = new_index or -1 if the node should be removed.
        """
        self._node_coord = reorder_array(self._node_coord, new_node_index)

    def _append_nodes(self, node_coords: PointArrayLike) -> None:
        """Append new nodes to the graph.

        Parameters
        ----------
        node_coords : np.ndarray
            The coordinates of the new nodes to append.
        """
        self._node_coord = np.vstack([self._node_coord, as_points(node_coords)]).view(PointArray)

    def _drop_nodes(self, node_ids: Int1DArray):
        """Remove nodes from the graph.

        Parameters
        ----------
        node_ids : np.ndarray
            The ids of the nodes to remove.
        """
        self._node_coord = np.delete(self._node_coord, node_ids, axis=0).view(PointArray)

    def _merge_nodes(self, cluster: Int1DArray, weight: Float1DArray | None = None):
        """Merge the nodes of a cluster into a single node.

        Parameters
        ----------
        cluster : np.ndarray
            The indices of the nodes to merge.
        weight : np.ndarray, optional
            The weights of the nodes to merge.
        """
        if weight is None:
            weight = np.ones(len(cluster), dtype=np.float64)
        else:
            if (weight_total := np.sum(weight)) == 0:
                weight = np.ones(len(cluster)) / len(cluster)
            else:
                weight /= weight_total

        new_node = np.sum(weight[:, None] * self.node_coord(cluster), axis=0)
        self._node_coord[cluster[0]] = new_node

    def _reindex_branches(self, new_branch_index: Int1DArray) -> None:
        """Reindex the branches in the graph.

        Parameters
        ----------
        branch_index : np.ndarray
            The new index of the branches. branch_index[old_index] = new_index or -1 if the branch should be removed.
        """
        inverted_index = invert_lookup(new_branch_index)
        self._branch_curve = [self._branch_curve[i] for i in inverted_index]
        self._branch_data_dict = {k: [v[i] for i in inverted_index] for k, v in self._branch_data_dict.items()}

    def _append_nodes_and_branches(self, other: VGeometricData, apply_domain: bool = True):
        """Append nodes and branches from another graph to the current graph.

        Parameters
        ----------
        other : VBranchGeoData
            The other graph to append branches from.
        branch_id : np.ndarray | None, optional
            The ids of the branches to append, by default None (all branches are appended).
        """

        if apply_domain:
            other = other.transform(warped_domain=self.domain)

        # Append nodes
        self._node_coord = np.concatenate([self._node_coord, other._node_coord]).view(PointArray)

        # Append branches
        self._branch_curve += other._branch_curve
        for attr_name, attr_data in self._branch_data_dict.items():
            if attr_name in other._branch_data_dict:
                attr_data += other._branch_data_dict[attr_name]
            else:
                # Ensure the attribute is registered
                attr_data += [self._branches_attrs_descriptors[attr_name].empty] * len(other._branch_curve)

        if INTEGRITY_CHECK:
            self.check_integrity()

    def _append_empty_branches(self, n: int):
        """Append empty branches to the graph geometry data.

        Parameters
        ----------
        n : int
            The number of branches to add.
        """
        self._branch_curve += [EMPTY_CURVE] * n

        for attr_name, attr in self._branch_data_dict.items():
            empty = self._branches_attrs_descriptors[attr_name].empty
            attr += [empty] * n
        if INTEGRITY_CHECK:
            self.check_integrity()

    def _append_branch_duplicates(self, branches_id: Int1DArrayLike, new_branches_id: Int1DArrayLike):
        """Append duplicates of the branches to the graph geometry data.

        Parameters
        ----------
        branches_id : npt.ArrayLike[int]
            The ids of the branches to duplicate.
        """
        branches_id = np.atleast_1d(branches_id).flatten().astype(int)
        new_branches_id = np.atleast_1d(new_branches_id).flatten().astype(int)
        assert len(branches_id) == len(new_branches_id), "Invalid number of new branches ids."

        if INTEGRITY_CHECK:
            self.check_integrity(ignore_parent_data=True)

        B = len(self._branch_curve)
        assert (bmin := branches_id.min()) >= 0, f"Invalid branches index: {bmin}"
        assert (bmax := branches_id.max()) < B, f"Invalid branches index: {bmax} (branches count: {B})"
        unique_new_ids = np.unique(new_branches_id)
        if (
            len(unique_new_ids) != len(new_branches_id)
            or unique_new_ids[0] != B
            or unique_new_ids[-1] != B + len(new_branches_id) - 1
        ):
            # TODO: switch to sparse indexing
            raise NotImplementedError("Invalid new branches ids.")
        new_ids = new_branches_id - B
        self._branch_curve += [self._branch_curve[branches_id[i]] for i in new_ids]

        for attr in self._branch_data_dict.values():
            attr += [attr_v.copy() if (attr_v := attr[branches_id[i]]) is not None else None for i in new_ids]

        if INTEGRITY_CHECK:
            self.check_integrity()

    def _merge_branches(self, consecutive_branches: Int1DArray):
        """Merge consecutive branches into a single branch.

        Parameters
        ----------
        consecutive_branches : np.ndarray
            The indices of the branches to merge.
        """  # noqa: E501

        if INTEGRITY_CHECK:
            self.check_integrity()

        branch0 = consecutive_branches[0]

        branches_curve = self.branch_curve(consecutive_branches)
        not_none_branches_curve = [b for b in branches_curve if b is not EMPTY_CURVE and b is not None]
        if len(not_none_branches_curve):
            self._branch_curve[branch0] = readonly(np.concatenate(not_none_branches_curve))

        ctx = self._geodata_edit_ctx(branch0)
        ctx = ctx.set_info(curves=branches_curve)
        for attr_name, attr_data in self._branch_data_dict.items():
            attr_type = self._branches_attrs_descriptors[attr_name].geo_type
            if any(attr_data[b] is not None for b in consecutive_branches):
                attr_data[branch0] = attr_type.merge(
                    [attr_data[branch_id] for branch_id in consecutive_branches], ctx.set_name(attr_name)
                )

        if INTEGRITY_CHECK:
            self.check_integrity()

    def _split_branch[N: int](
        self,
        branch_id: int,
        split_curve_ids: Float1DArray[N] | Int1DArray[N],
        split_coord: PointArray[N] | None,
        new_branch_ids: Int1DArray[N],
        new_node_ids: Int1DArray[N],
    ):
        """Split a branch into two branches at a given position.

        Parameters
        ----------
        branch_id : int
            The graph index of the branch to split.

        split_curve_ids : Float1DArray[N] | Int1DArray[N]
            The the curve index where the branch must be splitted as an array of shape (N,). The values are either the index of the curve point or the relative position along the curve (between 0 and 1).

        split_coord : IntPointArray[N] | None
            The position where the split nodes should be added as an array of shape (N, 2).
            If None, the split position is inferred from the curve.

        new_branch_ids : Int1DArray[N]
            The ids of the new branches as an array of shape (N,).

        new_node_ids : Int1DArray[N]
            The ids of the new nodes as an array of shape (N,).

        """  # noqa: E501
        if len(new_branch_ids) == 0:
            return
        assert len(split_curve_ids) == len(new_branch_ids), (
            f"Invalid number of new branch ids. (Got {len(new_branch_ids)} but expected {len(split_curve_ids)})"
        )
        assert len(split_curve_ids) == len(new_node_ids), (
            f"Invalid number of new node ids. (Got {len(new_node_ids)} but expected {len(split_curve_ids)})"
        )

        curve = self.branch_curve(branch_id)

        assert split_curve_ids.ndim == 1, "Invalid split positions."
        n_splits = len(split_curve_ids)

        if split_coord is not None:
            assert split_coord.shape == (n_splits, 2), "Invalid split coordinates."

        # === Split the curves ===
        if len(curve) == 0:
            split_bin = [0 for _ in range(n_splits + 2)]
            new_curves = [IntPointArray.empty() for _ in range(n_splits + 1)]

            nodes = self.parent_graph.branch_list[branch_id]
            n1, n2 = self.node_coord(nodes)
            if split_coord is None:
                a = np.linspace(0, 1, n_splits + 2, endpoint=True)[1:-1, None]
                explicit_split_coord = a * n1[None, :] + (1 - a) * n2[None, :]
            else:
                explicit_split_coord = split_coord
        else:
            #: The indices in the curve where it should be splitted (including the start and last index of the curve)
            split_bin = [0]
            for split_pos in split_curve_ids:
                if 0 < split_pos < 1:
                    split_pos = int(split_pos * len(curve))
                split_bin.append(int(split_pos))
            split_bin.append(len(curve))
            new_curves = [curve[start_id:end_id] for start_id, end_id in itertools.pairwise(split_bin)]
            explicit_split_coord = curve[split_bin[1:-1]] if split_coord is None else split_coord

        # === Split the curve and add new curves ===
        self._branch_curve[branch_id] = new_curves[0]
        self._branch_curve.extend(new_curves[1:])

        # === Add the new nodes ===
        self._node_coord = np.concatenate([self._node_coord, as_points(explicit_split_coord)]).view(PointArray)

        # === Split the branch geo data ===
        ctx = self._geodata_edit_ctx(branch_id)
        ctx.info["new_curves"] = new_curves
        for attr_name, attr_data in self._branch_data_dict.items():
            attr = attr_data[branch_id]
            if attr is not None:
                branch_attrs = attr.split(split_bin, ctx.set_name(attr_name))
                assert len(branch_attrs) == len(new_branch_ids) + 1, "Invalid number of attributes after split."
                self._branch_data_dict[attr_name][branch_id] = branch_attrs[0]
                self._branch_data_dict[attr_name].extend(branch_attrs[1:])
            else:
                desc = self._fetch_branch_data_descriptor(attr_name)
                self._branch_data_dict[attr_name].extend([desc.empty] * (len(new_branch_ids)))

        if INTEGRITY_CHECK:
            self.check_integrity(ignore_parent_data=True)

    def _flip_branch_direction(self, branch_id: Int1DArrayLike) -> None:
        """Swap the direction of a branch.

        Parameters
        ----------
        branch_id : int | np.ndarray
            The id of the branch to swap.
        """
        branch_id = as_int_1d(branch_id)

        if INTEGRITY_CHECK:
            self.check_integrity()

        for b in branch_id:
            ctx = self._geodata_edit_ctx(int(b))
            branch_curve = self._branch_curve[b]
            if branch_curve is not None:
                flipped_curve = readonly(np.flip(branch_curve, axis=0))
                self._branch_curve[b] = flipped_curve
            for attr_name, attr_data in self._branch_data_dict.items():
                attr = attr_data[b]
                if attr is not None:
                    attr_data[b] = attr.flip(ctx.set_name(attr_name))

        if INTEGRITY_CHECK:
            self.check_integrity()

    def check_integrity(
        self,
        ignore_parent_data=False,
        on_error: Literal["raise", "warn", "report"] | None = None,
        stacklevel: int = 1,
    ) -> CheckReport:
        """Check the integrity of the geometric fields."""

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
        for i, c in enumerate(self._branch_curve):
            if not c.ndim == 2 or c.shape[1] != 2:
                report.log_error("Geometric Data", f"Invalid curve shape for branch {i}: {c.shape} (expected: (n, 2))")

        if check_parent and len(self._branch_curve) != self.parent_graph.branch_count:
            report.log_error(
                "Geometric Data",
                f"Invalid number of branches curves: {len(self._branch_curve)} "
                f"(expected: {self.parent_graph.branch_count})",
            )

        # === BRANCH GEOMETRIC DATA CHECK ===
        for attr_name, attr in self._branches_attrs_descriptors.items():
            attr_data = self._branch_data_dict[attr_name]
            if check_parent and len(attr_data) != self.parent_graph.branch_count:
                report.log_error(
                    "Geometric Data",
                    f"Invalid number of branches for attribute '{attr_name}': {len(attr_data)} "
                    f"(expected: {self.parent_graph.branch_count})",
                )

            for i, data in enumerate(attr_data):
                if data is None:
                    report.log_error(
                        "Geometric Data",
                        f"Missing attribute '{attr_name}' for branch {i}.",
                    )
                    continue
                ctx = self._geodata_edit_ctx(i, attr_name)
                is_invalid = data.is_invalid(ctx=ctx)
                if is_invalid:
                    report.log_error(
                        "Geometric Data", f"Invalid attribute data '{attr_name}' for branch {i}.", is_invalid
                    )

        return report

    def clear_branch_gdata(self, branch_id: Int1DArrayLike) -> None:
        """Clear the geometric data of a branch.

        Parameters
        ----------
        branch_id : Int1DArrayLike
            The index of the branch(es) to clear.

        """
        branch_id = as_int_1d(branch_id)
        for b in branch_id:
            self._branch_curve[b] = EMPTY_CURVE
        for attr_name, attr in self._branches_attrs_descriptors.items():
            attr_data = self._branch_data_dict[attr_name]
            for b in branch_id:
                attr_data[b] = attr.empty

    def clear_attribute(
        self, *attr: VBranchGeoDataKey, all_except: VBranchGeoDataKey | Iterable[VBranchGeoDataKey] | None = None
    ) -> None:
        """Clear a geometric attribute from all branches.

        Parameters
        ----------
        attr_name : VBranchGeoDataKey | Iterable[VBranchGeoDataKey]
            The name of the attribute(s) to clear.
        """
        attr_ = set(attr)
        if len(attr) == 0 and all_except is not None:
            attr_ = set(self._branch_data_dict.keys())
        if all_except is not None:
            attr_ -= {all_except} if VBranchGeoData.isinstance_key(all_except) else set(all_except)
        attr_ &= set(self._branch_data_dict.keys())

        for name in attr_:
            self._remove_branch_data(name)

    def transform(
        self,
        projection: Transform | None = None,
        *,
        warped_domain: IntRect | Literal["full", "same"] = "full",
        inplace: bool = False,
    ) -> VGeometricData:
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
        all_curves_transformed = projection.transform(all_curves)

        self._node_coord = projection.transform(self._node_coord)
        start_idx = 0
        for branch_id, curve in enumerate(self._branch_curve):
            if curve is None or len(curve) == 0:
                continue

            prev_curve_delta_d = np.linalg.norm(np.diff(curve, axis=0), axis=1)
            curve = all_curves_transformed[start_idx : start_idx + len(curve)]
            new_curve_delta_d = np.linalg.norm(np.diff(curve, axis=0), axis=1)

            if new_curve_delta_d.shape[0] != 0:
                local_scale = new_curve_delta_d / (prev_curve_delta_d + 1e-8)
                local_scale = np.concatenate([local_scale[:1], local_scale, local_scale[-1:]])
                local_scale = (local_scale[1:] + local_scale[:-1]) / 2
            else:
                local_scale = np.ones(len(curve), dtype=np.float64)
            curve = curve.round()

            if not isinstance(projection, Translation):
                _: tuple[IntPairArray, Int1DArray] = remove_consecutive_duplicates(curve, return_index=True)  # type: ignore
                cleaned_curve, new_id = _
                if np.all(new_id == np.arange(len(new_id))):
                    cleaned_curve, new_id = curve, None
            else:
                cleaned_curve, new_id = curve, None

            ctx = self._geodata_edit_ctx(branch_id)
            ctx = ctx.set_info(local_scale=local_scale, transformed_curve=curve)

            for attr_name, attr in ctx.geodata_attrs.items():
                try:
                    ctx_attr = ctx._replace(attr_name=attr_name)
                    attr = attr.transform(projection, ctx_attr)
                    if new_id is not None:
                        attr = attr.resample(new_id, ctx_attr)
                    self._branch_data_dict[attr_name][branch_id] = attr
                except NotImplementedError:
                    self._remove_branch_data(attr_name)
                    break

            self._branch_curve[branch_id] = readonly(as_int_points(cleaned_curve))
            start_idx += len(curve)

        return self

    def resample_branch_curve(self, branch_id: int, idx: npt.NDArray[np.int_]) -> None:
        """Resample a branch curve to only keep the points at the given indices.

        Parameters
        ----------
        branch_id : int
            The id of the branch to resample.

        idx : npt.NDArray[np.int_]
            The indices of the points to keep.
        """
        curve = self._branch_curve[branch_id][idx, :]
        ctx = self._geodata_edit_ctx(branch_id)
        for attr_name, attr in ctx.geodata_attrs.items():
            ctx_attr = ctx._replace(attr_name=attr_name)
            self._branch_data_dict[attr_name][branch_id] = attr.resample(idx, ctx_attr)
        self._branch_curve[branch_id] = curve

    def sample_branch_curves(self, n_points: int) -> None:
        """Resample all branch curves to have a fixed number of points.

        Parameters
        ----------
        n_points : int
            The number of points to sample each branch curve to.
        """
        for branch_id, curve in enumerate(self._branch_curve):
            if (N := len(curve)) <= n_points:
                continue
            ids = np.linspace(0, N - 1, n_points, endpoint=True, dtype=np.int_)
            self.resample_branch_curve(branch_id, ids)

    ####################################################################################################################
    #  === VISUALISATION TOOLS ===
    ####################################################################################################################
    def jppype_bspline_tangent(
        self, bspline_name: VBranchGeoDataKey = VBranchGeoData.Fields.BSPLINE, scaling=1, normalize=False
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
        attr: VBranchGeoDataKey = VBranchGeoData.Fields.TIPS_TANGENT,
        scaling=1,
        normalize=False,
        invert_direction: bool | npt.NDArray[np.bool_] | Literal["tree"] | None = None,
        show_only: npt.NDArray[np.bool_] | Literal["endpoints", "junctions"] | None = None,
    ):
        """Draw the tangents of the branch tips in a jppype LayerQuiver.

        Parameters
        ----------
        attr : str, optional
            The name of the attribute containing the tangent data, by default VBranchGeoData.Fields.TIPS_TANGENT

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
                from ..vtree import VTree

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

            # tail_to_head = (head_p - tail_p).astype(float)
            # tail_to_head /= np.linalg.norm(tail_to_head)
            # if tangent is None:
            #     tail_t = tail_to_head
            #     head_t = -tail_t
            # else:
            #     tangent = tangent.data
            #     tail_t, head_t = tangent[0], tangent[-1]
            #     if np.isnan(tail_t).any() or np.sum(tail_t) == 0:
            #         tail_t = tail_to_head
            #     if np.isnan(head_t).any() or np.sum(head_t) == 0:
            #         head_t = -tail_to_head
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
