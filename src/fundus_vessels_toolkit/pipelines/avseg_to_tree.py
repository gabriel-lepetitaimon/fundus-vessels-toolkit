__all__ = ["AVSegToTreeBase", "NaiveAVSegToTree"]

from abc import ABCMeta, abstractmethod
from functools import reduce
from operator import ior
from pathlib import Path
from types import EllipsisType
from typing import Literal, Tuple, overload

import numpy as np
import numpy.typing as npt
import torch
from skimage.morphology import isotropic_erosion

from fundus_toolkits import AVLabel, FundusData
from glakit.geometry import IntPoint, Point
from glakit.profiling import watch

from ..segment_to_graph.av_tree_parsing import assign_av_label, assign_av_label_centerline
from ..segment_to_graph.graph_simplification import GraphSimplifyArg, ReconnectEndpointsArg
from ..segment_to_graph.vbranch_digraph import VBranchDigraph
from ..utils import if_none
from ..vascular_data_objects import VGraph, VTree
from ..vascular_data_objects.vgraph import VGraphBranch
from .seg_to_graph import SegToGraph


class AVSegToTreeBase(metaclass=ABCMeta):
    def __init__(self, mask_optic_disc=True, vessel_closing_size=None):
        self.mask_optic_disc = mask_optic_disc
        self.vessel_closing_size = vessel_closing_size

    @abstractmethod
    def __call__(
        self,
        fundus: FundusData | None = None,
        /,
        *,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
    ) -> Tuple[VTree, VTree]:
        pass

    def prepare_data(
        self,
        fundus: FundusData | None,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
    ) -> FundusData:
        if fundus is None:
            if av is ... or od is ...:
                raise ValueError("Either `fundus` or `av` and `od` must be provided.")
            fundus = FundusData(av=av, od=od)
        else:
            fundus = fundus.update(av=av, od=od)
        if self.vessel_closing_size is not None:
            import skimage.morphology as skmorph

            disk = skmorph.disk(self.vessel_closing_size)
            av = skmorph.closing(fundus.av, disk)
            fundus = fundus.update(av=av)
        return fundus

    @abstractmethod
    def to_vgraph(
        self,
        fundus: FundusData | None = None,
        /,
        *,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
        simplify: bool = True,
    ) -> VGraph: ...


MINIMAL_FUNDUS_SEG_TO_GRAPH = SegToGraph(
    skeletonize_method="lee",
    fix_hollow=True,
    clean_branches_tips=30,
    min_terminal_branch_length=3,
    min_terminal_branch_calibre_ratio=1,
    simplify_graph_arg=GraphSimplifyArg(
        max_spurs_length=0,
        reconnect_endpoints=False,
        junctions_merge_distance=1,
        min_orphan_branches_length=3,
        max_cycles_length=20,
        simplify_topology=False,
    ),
    parse_geometry=True,
    adaptative_tangents=True,
)


class AVSegToTree(AVSegToTreeBase):
    def __init__(
        self,
        segToGraph: SegToGraph | None = None,
        mask_optic_disc: bool = True,
        vessel_closing_size: int | None = None,
    ):
        """

        Parameters
        ----------
        segToGraph: SegToGraph
            The SegToGraph instance to use for the segmentation to graph step.
        mask_optic_disc: bool
            If True, mask the optic disc in the input image.
        vessel_closing_size: int | None
            The size of the structuring element used for vessel closing.
        """

        super(AVSegToTree, self).__init__(mask_optic_disc=mask_optic_disc, vessel_closing_size=vessel_closing_size)
        self._segToGraph = segToGraph
        self.av_attr = "av"

    def __call__(
        self,
        fundus: FundusData | None = None,
        /,
        *,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
    ) -> Tuple[VTree, VTree]:
        fundus = self.prepare_data(fundus, av=av, od=od)
        if fundus.od_center is None:
            raise NotImplementedError("Parsing tree of image without optic disc is not implemented.")
        graph = self.to_vgraph(fundus, simplify=True)
        lines_digraph_info = self.build_line_digraph(graph, fundus, inplace=True)
        tree = self.resolve_digraph_to_vtree(*lines_digraph_info)
        return self.split_av_tree(tree)

    def seg_to_graph(self, max_calibre: float) -> SegToGraph:
        max_calibre = int(max_calibre)
        return SegToGraph(
            skeletonize_method="fvt",
            fix_hollow=True,
            clean_branches_tips=max_calibre,
            min_terminal_branch_length=3,
            min_terminal_branch_calibre_ratio=0.5,
            simplify_graph_arg=GraphSimplifyArg(
                max_spurs_length=0,
                reconnect_endpoints=False,
                junctions_merge_distance=1,
                min_orphan_branches_length=3,
                max_cycles_length=max_calibre,
                simplify_topology=False,
            ),
            parse_geometry=True,
            adaptative_tangents=True,
        )

    def graph_to_tree(self, graph: VGraph, fundus: FundusData) -> tuple[VTree, VTree]:
        lines_digraph_info = self.build_line_digraph(graph, fundus, inplace=False)
        tree = self.resolve_digraph_to_vtree(*lines_digraph_info)
        return self.split_av_tree(tree)

    # --- Intermediate steps ---
    def assign_av_labels(
        self,
        graph: VGraph,
        av_map: npt.NDArray[np.uint8],
        *,
        propagate_labels=True,
        inplace: bool = False,
    ) -> VGraph:
        return assign_av_label(
            graph,
            av_map=av_map,
            split_av_branch=True,
            av_attr=self.av_attr,
            propagate_labels=propagate_labels,
            joint_branch_process="split",
            inplace=inplace,
        )

    def simplify_av_graph(self, graph: VGraph, *, inplace: bool = False, max_calibre: float = 20) -> VGraph:
        from ..segment_to_graph.av_tree_parsing import simplify_av_graph

        return simplify_av_graph(
            graph,
            av_attr=self.av_attr,
            orphan_branch_min_length=3,
            node_merge_distance=max_calibre,
            unknown_node_merge_distance=max_calibre * 1.5,
            inplace=inplace,
        )

    def build_line_digraph(
        self, graph: VGraph, fundus_data: FundusData, inplace: bool = False
    ) -> Tuple[
        VGraph,
        npt.NDArray[np.int_],
        npt.NDArray[np.int_],
        npt.NDArray[np.float64],
        npt.NDArray[np.int_],
        npt.NDArray[np.float64],
    ]:
        from ..segment_to_graph.digraph_heuristic_solver import build_line_digraph

        return build_line_digraph(graph, fundus_data, av_attr=self.av_attr, inplace=inplace)

    def resolve_digraph_to_vtree(
        self,
        vgraph: VGraph,
        line_list: npt.NDArray[np.int_],
        line_tips: npt.NDArray[np.int_],
        line_probability: npt.NDArray[np.float64],
        line_through_node: npt.NDArray[np.int_],
        branches_dir_p: npt.NDArray[np.float64],
    ) -> VTree:
        from ..segment_to_graph.digraph_heuristic_solver import resolve_digraph_to_vtree

        vtree = resolve_digraph_to_vtree(
            vgraph, line_list, line_tips, line_probability, line_through_node, branches_dir_p
        )
        return vtree

    def split_av_tree(self, tree: VTree) -> Tuple[VTree, VTree]:
        from ..segment_to_graph.av_tree_parsing import split_av_graph_by_subtree

        return split_av_graph_by_subtree(tree, av_attr=self.av_attr)

    # --- Utility methods ---
    def to_vgraph(
        self,
        fundus=None,
        /,
        *,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
        label_av=True,
        simplify=True,
    ):
        fundus = self.prepare_data(fundus, av=av, od=od)
        if self.mask_optic_disc and fundus.has_od:
            from glakit.safe_import import cv2

            mask = cv2.distanceTransform(fundus.od.astype(np.uint8), cv2.DIST_L2, 5) < 0.2 * fundus.od_diameter
        else:
            mask = None

        max_calibre = int(190 / fundus.scale)
        seg2graph = self.seg_to_graph(max_calibre)

        skel = seg2graph.skeletonize(fundus.av, mask=mask)
        vessels = fundus.vessels if mask is None else fundus.vessels * mask

        graph = seg2graph.from_skel(skel=skel, vessels=vessels, parse_geometry=True, simplify=False)
        if label_av:
            self.assign_av_labels(graph, fundus.av, inplace=True)
            if simplify:
                self.simplify_av_graph(graph, inplace=True, max_calibre=max_calibre)
        return graph


class GNNAVSegToTree(AVSegToTree):
    def __init__(
        self,
        segToGraph: SegToGraph | None = None,
        mask_optic_disc: bool = True,
        vessel_closing_size: int | None = None,
    ):
        """

        Parameters
        ----------
        segToGraph: SegToGraph
            The SegToGraph instance to use for the segmentation to graph step.
        """
        from ..models.topology.model import BranchDigraphModel

        segToGraph = if_none(segToGraph, MINIMAL_FUNDUS_SEG_TO_GRAPH)
        super().__init__(
            segToGraph=segToGraph, mask_optic_disc=mask_optic_disc, vessel_closing_size=vessel_closing_size
        )
        root = Path(__file__).parent.parent.parent.parent
        # checkpoint = torch.load(root / "train/Topo-GNN/GNN-Topo-v1/c2kx8j5h/checkpoints/epoch=239-step=8880.ckpt")
        # checkpoint = torch.load(root / "train/Topo-GNN/GNN-Topo-v1/ft6svpfg/checkpoints/epoch=179-step=3420.ckpt")
        # checkpoint = torch.load(root / "train/Topo-GNN/tmp/models/epoch=159-step=2080.ckpt")
        # model = checkpoint["hyper_parameters"]["config"]["model"]
        # model["gcn"]["architecture"] = (
        #    "InstNorm Conv64x8-DropOut InstNorm Conv128x8-DropOut Conv128x8 Conv256x4 Conv512x2"
        # )
        # checkpoint = torch.load(root / "train/Topo-GNN/tmp/models/epoch=159-step=2080.ckpt")
        # model = checkpoint["hyper_parameters"]["config"]["model"]
        # model["gcn"]["legacy_pole_features_ratio"] = True
        # model["gcn"]["architecture"] = (
        #    "InstNorm Conv64x8-DropOut InstNorm Conv128x8-DropOut Conv128x8 Conv256x4 Conv512x2"
        # )
        map_location = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint = torch.load(
            root / "train/Topo-GNN/tmp/Topo-GNN/0jcxsnmt/checkpoints/epoch=289-step=3770.ckpt",
            map_location=map_location,
        )
        model = checkpoint["hyper_parameters"]["config"]["model"]
        model = BranchDigraphModel(model)
        model.load_state_dict(
            {
                k[6:]: v
                for k, v in checkpoint["state_dict"].items()
                if k.startswith("model.") and not k.startswith("model.img_feature_extractor.efficient_net")
            }
        )
        if torch.cuda.is_available():
            model = model.cuda()
        self.model = model.eval()

    @overload
    def __call__(
        self,
        fundus: FundusData | None = None,
        /,
        *,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
        populate_geometry=True,
        single_tree: Literal[False] = False,
    ) -> Tuple[VTree, VTree]: ...
    @overload
    def __call__(
        self,
        fundus: FundusData | None = None,
        /,
        *,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
        populate_geometry=True,
        single_tree: Literal[True] = True,
    ) -> VTree: ...
    def __call__(
        self,
        fundus: FundusData | None = None,
        /,
        *,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
        populate_geometry=True,
        single_tree: bool = False,
    ) -> Tuple[VTree, VTree] | VTree:
        from ..models.topology.data import BranchDigraphData

        with watch("Parse AV graph"):
            fundus = self.prepare_data(fundus, av=av, od=od)
            if fundus.od_center is None or fundus.od_center.is_nan():
                raise NotImplementedError("Parsing tree of image without optic disc is not implemented.")
            graph = self.to_vgraph(fundus, simplify=True, populate_geometry=populate_geometry)
        # line_digraph = self.build_line_digraph(graph, fundus, inplace=True)
        # tree = line_digraph.optimize_tree(assign_av="subtree", fix_major_av_error=True, fix_branch_skip=False)
        # a_tree, v_tree = self.split_av_tree(tree)
        with watch("Process AV graph with GNN"):
            sample, digraph = BranchDigraphData.from_graph(graph, fundus, return_digraph=True)
            with torch.inference_mode():
                out = self.model(sample.to(self.model.device))  # type: ignore
            digraph = out.to_digraph(graph=digraph.graph)
        with watch("Resolve digraph to tree"):
            tree = digraph.optimize_tree(assign_av="subtree", fix_major_av_error=True, fix_branch_skip=True)
        with watch("Simplify AV graph"):
            self.simplify_av_graph(tree, inplace=True)

        if single_tree:
            return tree
        else:
            return self.split_av_tree(tree)

    def graph_to_tree(self, graph: VGraph, fundus: FundusData) -> tuple[VTree, VTree]:
        line_digraph = self.build_line_digraph(graph, fundus, inplace=False)
        tree = line_digraph.optimize_tree(assign_av="subtree", fix_major_av_error=True, fix_branch_skip=True)
        return self.split_av_tree(tree)

    # --- Intermediate steps ---
    def to_vgraph(
        self,
        fundus: FundusData | None = None,
        /,
        *,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
        populate_geometry=True,
        simplify=True,
    ):
        from ..segment_to_graph.geometry_parsing import populate_geometry as _populate_geometry
        from ..segment_to_graph.skeleton_parsing import skeleton_to_vgraph
        from ..segment_to_graph.skeletonize import av_skeletonize

        with watch("Prepare fundus data"):
            fundus = self.prepare_data(fundus, av=av, od=od)
            av = fundus.av

            if self.mask_optic_disc and fundus.od is not None:
                mask = isotropic_erosion(fundus.od, fundus.od_diameter)  # type: ignore
                av[mask] = 0

        max_calibre = int(190 / fundus.scale)
        with watch("Skeletonize"):
            av_skel = av_skeletonize(av)
        with watch("Parse AV graph"):
            graph = skeleton_to_vgraph(
                av_skel,
                vessels=av,
                clean_branches_tips=max_calibre,
                min_terminal_branch_length=3,
                min_terminal_branch_calibre_ratio=0.5,
                max_spurs_length=0,
            )

        if populate_geometry:
            with watch("Populate geometry"):
                _populate_geometry(graph, av, inplace=True)

        def merge_av_labels(branch_av: npt.NDArray[np.uint8]) -> np.uint8:
            adj_av = np.bitwise_or.reduce(branch_av)
            return np.uint8(AVLabel.UNK) if np.uint8(AVLabel.UNK) & adj_av else adj_av

        if "av" in graph.branch_attr.columns:
            with watch("Label nodes"):
                branch_av = graph.branch_attr["av"].to_numpy(dtype=np.uint8)
                for n in graph.nodes():
                    n.attr["av"] = merge_av_labels(branch_av[n.adjacent_branch_ids])

        if simplify:
            with watch("Simplify AV graph"):
                from ..segment_to_graph.graph_simplification import (
                    merge_nodes_by_distance,
                    merge_small_cycles,
                    remove_orphan_branches,
                    simplify_passing_nodes,
                )

                merge_nodes_by_distance(
                    graph, max_distance=3, nodes_type="junction", relation="adjacent-iterative", inplace=True
                )
                merge_small_cycles(graph, max_calibre, inplace=True)

                # Merge branch starting and ending at the same nodes
                clusters = graph.branch_duplicates()
                if clusters:
                    merged_av = {}
                    for c in clusters:
                        merged_av[c[0]] = merge_av_labels(graph.branch_attr["av"].iloc[c].to_numpy(dtype=np.uint8))
                    graph.branch_attr.loc[merged_av.keys(), "av"] = list(merged_av.values())
                    graph.delete_branch(np.concatenate([c[1:] for c in clusters]), inplace=True)

                simplify_passing_nodes(graph, min_angle=110, with_same_branch_attr="av", inplace=True)
                remove_orphan_branches(graph, 3, inplace=True)

        return graph

        # === Skeletonize and build graph independently for Art and Vei===
        max_calibre = int(190 / fundus.scale)
        seg2graph = SegToGraph(
            skeletonize_method="fvt",
            fix_hollow=True,
            clean_branches_tips=max_calibre,
            min_terminal_branch_length=3,
            min_terminal_branch_calibre_ratio=0.5,
            simplify_graph_arg=GraphSimplifyArg(
                max_spurs_length=0,
                reconnect_endpoints=False,
                junctions_merge_distance=3,
                min_orphan_branches_length=3,
                max_cycles_length=max_calibre,
                simplify_topology=False,
            ),
            parse_geometry=True,
            adaptative_tangents=True,
        )

        with watch("Parse artery graph"):
            art = (av == AVLabel.ART) | (av == AVLabel.BOTH)
            a_graph = seg2graph(art, parse_geometry=populate_geometry)
            # a_graph.branch_attr["av"] = a_graph.node_attr["av"] = AVLabel.ART
            with watch("Assign AV labels"):
                assign_av_label_centerline(
                    a_graph,
                    av,
                    default_label=AVLabel.ART,
                    split_av_branch=True,
                    split_high_curvature=0.04,
                    inplace=True,
                )

        with watch("Parse vein graph"):
            vei = (av == AVLabel.VEI) | (av == AVLabel.BOTH)
            v_graph = seg2graph(vei, parse_geometry=populate_geometry)
            # v_graph.branch_attr["av"] = v_graph.node_attr["av"] = AVLabel.VEI
            with watch("Assign AV labels"):
                assign_av_label_centerline(
                    v_graph,
                    av,
                    default_label=AVLabel.VEI,
                    split_av_branch=True,
                    split_high_curvature=0.04,
                    inplace=True,
                )

        # return a_graph.append(v_graph)

        # Delete branch with BOTH label in the vein graph and merge graphes
        with watch("Merge graphs and deduplicate branches"):
            a_branch_yx = a_graph.geometric_data().branch_midpoint()

            def closest_art(yx: IntPoint) -> VGraphBranch | None:
                dist = yx.distance(a_branch_yx)
                closest_id = int(np.argmin(dist))
                return a_graph.branch(closest_id) if dist[closest_id] < max_calibre else None

            branch_to_delete = []
            for branch in v_graph.branches(v_graph.branch_attr["av"] == AVLabel.BOTH):
                # Keep branch that are valid crossing (non-terminal, short and close to an similar artery)
                if branch.arc_length(fast=True) < max_calibre * 2:  # -> Short vein
                    closest_art_branch = closest_art(branch.midpoint())
                    if (
                        closest_art_branch is not None
                        # and closest_art_branch.arc_length(fast=True) < max_calibre * 2
                        and (not branch.is_terminal() or not closest_art_branch.is_terminal())
                    ):
                        # -> Close to non-terminal and short artery ...
                        # Restore the AV labels and skip the deletion of this branch
                        branch.attr["av"] = AVLabel.VEI
                        closest_art_branch.attr["av"] = AVLabel.ART
                        continue
                # Otherwise, mark the branch for deletion
                branch_to_delete.append(branch.id)
            v_graph.delete_branch(branch_to_delete, inplace=True)

            # Merge the two graphs into one and clean AV labels
            for branch in a_graph.branches():
                if int(branch.attr["av"]) != AVLabel.BOTH or (  # type: ignore
                    branch.arc_length(fast=True) < max_calibre * 2 and not branch.is_terminal()
                ):
                    # -> Non-both and remaining "both" non-terminal and short branch are relabeled artery
                    branch.attr["av"] = AVLabel.ART
                    a_graph.node_attr.loc[branch.node_ids, "av"] = AVLabel.ART

            v_graph.branch_attr["av"] = AVLabel.VEI
            v_graph.node_attr["av"] = AVLabel.VEI
            graph = a_graph.append(v_graph)

        if simplify:
            with watch("Simplify AV graph"):
                self.simplify_av_graph(graph, inplace=True, max_calibre=max_calibre)
        return graph

    def simplify_av_graph(self, graph: VGraph, *, inplace: bool = False, max_calibre: float = 20) -> VGraph:
        from ..segment_to_graph.graph_simplification import simplify_passing_nodes

        if not inplace:
            graph = graph.copy()

        simplify_passing_nodes(graph, min_angle=125, with_same_branch_attr="av", inplace=True)

        return graph

    def build_line_digraph(self, graph: VGraph, fundus_data: FundusData, inplace: bool = False) -> VBranchDigraph:
        from ..models.topology.data import BranchDigraphData

        sample, digraph = BranchDigraphData.from_graph(graph, fundus_data, return_digraph=True)
        with torch.no_grad():
            out = self.model(sample.cuda())  # type: ignore
        pred_digraph = out.to_digraph()
        pred_digraph.graph = digraph.graph
        return pred_digraph

    def split_av_tree(self, tree: VTree) -> Tuple[VTree, VTree]:
        from ..segment_to_graph.av_tree_parsing import split_av_graph_by_subtree

        return split_av_graph_by_subtree(tree, av_attr=self.av_attr)


FUNDUS_SEG_TO_GRAPH = SegToGraph(
    skeletonize_method="lee",
    fix_hollow=True,
    clean_branches_tips=15,
    min_terminal_branch_length=4,
    min_terminal_branch_calibre_ratio=0.5,
    max_spurs_length=10,
    simplify_graph_arg=GraphSimplifyArg(
        max_spurs_length=0,
        reconnect_endpoints=ReconnectEndpointsArg(endpoints_to_endpoints_max_distance=45),
        junctions_merge_distance=15,
        min_orphan_branches_length=30,
        max_cycles_length=20,
        simplify_topology="node",
    ),
    parse_geometry=True,
)


class NaiveAVSegToTree(AVSegToTreeBase):
    def __init__(
        self,
        segToGraph: SegToGraph | None = None,
        mask_optic_disc: bool = True,
        vessel_closing_size: int | None = None,
    ):
        """

        Parameters
        ----------
        segToGraph: SegToGraph
            The SegToGraph instance to use for the segmentation to graph step.
        """  # noqa: E501
        super(NaiveAVSegToTree, self).__init__(mask_optic_disc=mask_optic_disc, vessel_closing_size=vessel_closing_size)
        self.segToGraph = if_none(segToGraph, FUNDUS_SEG_TO_GRAPH)

    def __call__(
        self,
        fundus: FundusData | None = None,
        /,
        *,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
    ) -> Tuple[VTree, VTree]:
        fundus = self.prepare_data(fundus, av=av, od=od)
        if fundus.od_center is None:
            raise NotImplementedError("Parsing tree of image without optic disc is not implemented.")
        av = fundus.av.copy()
        if self.mask_optic_disc and fundus.od is not None:
            mask = isotropic_erosion(fundus.od, fundus.od_diameter * 0.2)  # type: ignore
            av[mask] = 0
        av_skeleton = self.av_skeletonize(av)

        graphs = [
            self.skel_to_vgraph(av_skeleton, av, simplify=True, populate_geometry=True, **art_vei)
            for art_vei in [{"artery": True, "vein": False}, {"artery": False, "vein": True}]
        ]

        trees = [self.vgraph_to_vtree(g, fundus.od_center) for g in graphs]
        return trees[0], trees[1]

    # --- Intermediate steps ---
    def av_skeletonize(self, av: npt.NDArray | torch.Tensor | FundusData) -> npt.NDArray[np.bool_] | torch.Tensor:
        av = av.av if isinstance(av, FundusData) else av
        art = reduce(ior, (av == label for label in (AVLabel.ART, AVLabel.BOTH)))
        vei = reduce(ior, (av == label for label in (AVLabel.VEI, AVLabel.BOTH)))
        art_skel = self.segToGraph.skeletonize(art)  # type: ignore
        vei_skel = self.segToGraph.skeletonize(vei)  # type: ignore
        skel = art_skel.astype(int) if isinstance(art_skel, np.ndarray) else art_skel.int()
        skel[art_skel > 0] = AVLabel.ART
        skel[vei_skel > 0] = AVLabel.VEI
        skel[(art_skel > 0) & (vei_skel > 0)] = AVLabel.BOTH
        return skel

    def skel_to_vgraph(
        self,
        skeleton: npt.NDArray | torch.Tensor,
        vessels: npt.NDArray | torch.Tensor | FundusData,
        artery: bool | None = None,
        vein: bool | None = None,
        unknown: bool | None = None,
        simplify: bool | None = True,
        populate_geometry: bool | None = True,
    ) -> VGraph:
        avlabel = AVLabel.select_label(artery=artery, vein=vein, unknown=unknown)

        skel = reduce(ior, (skeleton == label for label in avlabel))
        av = vessels.av if isinstance(vessels, FundusData) else vessels
        av = reduce(ior, (av == label for label in avlabel))

        vgraph = self.segToGraph.skel_to_vgraph(skel, av)
        if if_none(populate_geometry, self.segToGraph.populate_geometry):
            self.segToGraph.populate_geometry(vgraph, av, inplace=True)
        if if_none(simplify, self.segToGraph.simplify_graph):
            self.segToGraph.simplify(vgraph, inplace=True)

        return vgraph

    def vgraph_to_vtree(self, graph: VGraph, od_pos: Point) -> VTree:
        from ..segment_to_graph.av_tree_parsing import naive_infer_roots
        from ..segment_to_graph.tree_simplification import clean_vtree

        tree = naive_infer_roots(graph, od_pos)
        tree = clean_vtree(tree, passing_node_min_angle=self.segToGraph.simplify_graph_arg.passing_node_min_angle)
        return tree

    # --- Utility methods ---
    def to_vgraph(
        self,
        fundus: FundusData | None = None,
        /,
        *,
        av: npt.NDArray[np.uint8] | torch.Tensor | str | Path | EllipsisType = ...,
        od: npt.NDArray[np.bool_] | torch.Tensor | str | Path | EllipsisType = ...,
        simplify: bool | None = None,
    ) -> Tuple[VGraph, VGraph]:
        fundus = self.prepare_data(fundus, av=av, od=od)
        av = fundus.av.copy()
        if self.mask_optic_disc and fundus.od is not None:
            mask = isotropic_erosion(fundus.od, fundus.od_diameter * 0.2)  # type: ignore
            av[mask] = 0

        av_skeleton = self.av_skeletonize(av)

        a_graph = self.skel_to_vgraph(av_skeleton, av, artery=True, simplify=simplify, populate_geometry=True)
        v_graph = self.skel_to_vgraph(av_skeleton, av, vein=True, simplify=simplify, populate_geometry=True)

        return a_graph, v_graph
