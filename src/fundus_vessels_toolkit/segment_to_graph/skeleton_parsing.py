import warnings

import numpy as np
import numpy.typing as npt
import torch

from fundus_toolkits import FundusData

from ..segment_to_graph import skeletonize
from ..utils.lookup_array import create_removal_lookup
from ..utils.torch import autocast_torch
from ..vascular_data_objects import VGeoData, VGraph


def segmentation_to_vgraph(
    vessels: torch.Tensor | npt.NDArray[np.bool_],
    clean_branches_tips=20,
    clean_terminal_branches_tips=15,
    min_terminal_branch_length=4,
    min_terminal_branch_calibre_ratio=1,
    max_spurs_length=30,
) -> VGraph:
    """
    Parse a skeleton image into a graph of branches and nodes.

    Parameters
    ----------
    segmentation_map : np.ndarray | torch.Tensor | FundusData
        Segmentation map of the image. If provided, the function will remove small branches and clean the branches tips.

    fix_hollow:
        If True (by default), hollow cross pattern are filled and considered as a 4-branches junction.

    clean_branches_tips:
        If > 0, clean the skeleton extremities of each branches.
        This step ensure that the branch skeleton actually starts where the branch emerge from the junction/bifurcation and not at the center of the junction/bifurcation. Skeleton inside the junction/bifurcation is often not relevant and may affect the accuracy of tangent and calibre estimation.

        The value of ``clean_branches_tips`` is the maximum number of pixel that can be removed through this process.

    min_terminal_branch_length :
        If > 0, remove terminal branches that are shorter than this value in pixel.

    min_terminal_branch_calibre_ratio :
        If > 0, remove terminal branches that are shorter than this value times the calibre of its largest adjacent branch.

    max_spurs_length :
        If > 0, prevent the removal of a terminal branch longer than this value.

    Returns
    -------
    A :class:`VGraph` object containing the graph of the skeleton.
    """  # noqa: E501
    vessels_np = vessels if isinstance(vessels, np.ndarray) else vessels.numpy(force=True)
    skel = skeletonize(vessels_np > 0.5)
    return skeleton_to_vgraph(
        skel,
        vessels=vessels_np,
        clean_branches_tips=clean_branches_tips,
        clean_terminal_branches_tips=clean_terminal_branches_tips,
        min_terminal_branch_length=min_terminal_branch_length,
        min_terminal_branch_calibre_ratio=min_terminal_branch_calibre_ratio,
        max_spurs_length=max_spurs_length,
    )


def skeleton_to_vgraph(
    skeleton_map: torch.Tensor | np.ndarray,
    vessels: torch.Tensor | np.ndarray | FundusData | None = None,
    clean_branches_tips: int = 20,
    clean_terminal_branches_tips: int = 15,
    min_terminal_branch_length: int = 4,
    min_terminal_branch_calibre_ratio: float = 1,
    max_spurs_length: int = 30,
) -> VGraph:
    """
    Parse a skeleton image into a graph of branches and nodes.

    Parameters
    ----------
    skeleton_map : np.ndarray | torch.Tensor
        Binary image of the vessel skeleton.

    segmentation_map : np.ndarray | torch.Tensor | FundusData
        Segmentation map of the image. If provided, the function will remove small branches and clean the branches tips.

    fix_hollow:
        If True (by default), hollow cross pattern are filled and considered as a 4-branches junction.

    clean_branches_tips:
        If > 0, clean the skeleton extremities of each branches.
        This step ensure that the branch skeleton actually starts where the branch emerge from the junction/bifurcation and not at the center of the junction/bifurcation. Skeleton inside the junction/bifurcation is often not relevant and may affect the accuracy of tangent and calibre estimation.

        The value of ``clean_branches_tips`` is the maximum number of pixel that can be removed through this process.

    min_terminal_branch_length :
        If > 0, remove terminal branches that are shorter than this value in pixel.

    min_terminal_branch_calibre_ratio :
        If > 0, remove terminal branches that are shorter than this value times the calibre of its largest adjacent branch.

    max_spurs_length :
        If > 0, prevent the removal of a terminal branch longer than this value.

    Returns
    -------
    A :class:`VGraph` object containing the graph of the skeleton.
    """  # noqa: E501
    if isinstance(skeleton_map, np.ndarray):
        skeleton = torch.from_numpy(skeleton_map)
    else:
        skeleton = skeleton_map.cpu()

    fundus_data = None
    if vessels is not None:
        if isinstance(vessels, FundusData):
            fundus_data = vessels
            vessels = vessels.vessels
        if isinstance(vessels, np.ndarray):
            vessels = torch.from_numpy(vessels)
        vessels = vessels.cpu()

    outs = parse_skeleton(
        skeleton,
        segmentation_map=vessels,
        clean_branches_tips=clean_branches_tips,
        clean_terminal_branches_tips=clean_terminal_branches_tips,
        min_terminal_branch_length=min_terminal_branch_length,
        min_terminal_branch_calibre_ratio=min_terminal_branch_calibre_ratio,
        max_spurs_length=max_spurs_length,
    )
    branch_list, nodes_yx, branches_curve = outs[1:4]
    nodes_yx = nodes_yx.numpy()
    labels = outs[0]

    branch_list = branch_list.numpy()
    nodes_indexes = np.unique(branch_list)
    if len(nodes_indexes) != len(nodes_yx):
        orphan_nodes = np.setdiff1d(np.arange(len(nodes_indexes)), nodes_indexes)
        warnings.warn(
            f"Nodes {orphan_nodes} are not connected to any branch and will be ignored. "
            "This is however an abnormal behavior as they should have been removed already.",
            stacklevel=2,
        )
        del_lookup = create_removal_lookup(orphan_nodes, length=len(nodes_yx))
        branch_list = del_lookup[branch_list]
        nodes_yx = np.delete(nodes_yx, orphan_nodes, axis=0)

    geo_data = VGeoData(
        node_coord=nodes_yx,
        branch_curve=[_.numpy() for _ in branches_curve],
        domain=labels.shape,
        fundus_data=fundus_data,
    )
    if vessels is not None and clean_branches_tips > 0:
        tangents, calibres, boundaries = [], [], []
        for t in outs[-2]:
            tangents.append(VGeoData.Keys.TIPS_TANGENT.data_type(t[:, :2].numpy()))
            calibres.append(VGeoData.Keys.TIPS_CALIBRE.data_type(t[:, 2].numpy()))
            boundaries.append(VGeoData.Keys.TIPS_BOUNDARIES.data_type(t[:, 3:7].reshape(2, 2, 2).numpy()))
        geo_data.set_branch_data(VGeoData.Keys.TIPS_TANGENT, tangents)
        geo_data.set_branch_data(VGeoData.Keys.TIPS_CALIBRE, calibres)
        geo_data.set_branch_data(VGeoData.Keys.TIPS_BOUNDARIES, boundaries)

    graph = VGraph(branch_list, geo_data, node_count=len(nodes_yx))
    if outs[-1].numel() != 0:
        graph.branch_attr["av"] = outs[-1].numpy()
    return graph


@autocast_torch
def parse_skeleton(
    skeleton_map: torch.Tensor,
    segmentation_map: torch.Tensor | None = None,
    clean_branches_tips=20,
    clean_terminal_branches_tips=10,
    min_terminal_branch_length=3,
    min_terminal_branch_calibre_ratio=1,
    max_spurs_length=30,
    adaptative_tangents=True,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Label the skeleton map with the junctions and endpoints.

    Parameters
    ----------
    skeleton_map :
        The skeleton of the vessels either as a binary image or an integer map encoded as:
        - 0: background pixel
        - 1: Vessel branch pixel
        - 2: Vessel endpoint or junction

    segmentation_map :
        The segmentation map of the image as a binary image.

    clean_branches_tips :
        If > 0, clean at most this number of pixels at the node extremities of each branches.

    clean_terminal_branches_tips :
        If > 0, clean at most this number of pixels at the extremities of terminal branches.

    min_terminal_branch_length :
        If > 0, remove terminal branches that are shorter than this value in pixel.

    min_terminal_branch_calibre_ratio :
        If > 0, remove terminal branches that are shorter than this value times the calibre of its largest adjacent branch.

    max_spurs_length :
        If > 0, prevent the removal of a terminal branch longer than this value.

    Returns
    -------
    labels map :
        The skeletonized image where each pixel is described by an integer value as:
            - 0: background
            - > 0: Vessel branch (the branch ID is the pixel value -1)
            - < 0: Vessel endpoint or junction (the node ID is the absolute pixel value -1)

    branch list : Array[B, 2]
        Array of shape [B, 2] Adjacency list of the skeleton graph.

    node coordinates : Array[N, 2]
        Array of shape [N, 2]: the (y, x) positions of the nodes in the skeleton.

    branches coordinates : list[Array[, 2]]
        list of B arrays of shape [l, 2] containing the (y, x) positions of the consecutive pixels in the branch l.

    branches tips infos : Array[B, 2, 7]
        Array of shape [B, 2, 7] containing geometrical information about each branch extremities.
        The data are organized as follow:
            - [..., 0:2]: The tangents (ty, tx) at the branches tips.
            - [..., 2]: The calibre at the tips.
            - [..., 3:7]: The branch boundaries (b1y, b1x, b2y, b2x) at the tips.
    """  # noqa: E501
    from ..utils.cpp_extensions.fvt_cpp import parse_skeleton as parse_skeleton_cpp
    from ..utils.cpp_extensions.fvt_cpp import parse_skeleton_with_cleanup as parse_skeleton_with_cleanup_cpp

    skeleton_map = skeleton_map.cpu()

    if skeleton_map.dtype != torch.uint8:
        skeleton_map = skeleton_map.bool()

    if segmentation_map is not None:
        segmentation_map = segmentation_map.cpu()
        if segmentation_map.dtype != torch.uint8:
            segmentation_map = segmentation_map.bool()
        opts = dict(
            clean_branches_tips=clean_branches_tips,
            clean_terminal_branches_tips=clean_terminal_branches_tips,
            min_spurs_length=min_terminal_branch_length,
            spurs_calibre_factor=min_terminal_branch_calibre_ratio,
            max_spurs_length=max_spurs_length,
            adaptative_tangents=adaptative_tangents,
        )
        out = parse_skeleton_with_cleanup_cpp(skeleton_map, segmentation_map, opts)
    else:
        out = parse_skeleton_cpp(skeleton_map)
    return (skeleton_map,) + out


@autocast_torch
def detect_skeleton_nodes(
    skeleton_map: np.ndarray | torch.Tensor,
    fix_hollow=True,
    remove_endpoint_branches=True,
    *,
    debug=False,
):
    """
    Parse a skeleton mask to detect junctions and endpoints.

    This function may optionally fix hollow cross patterns and remove terminal branches that are made of only an endpoint.

    Parameters
    ----------
    skeleton_map : np.ndarray | torch.Tensor
        Binary image of the vessel skeleton.

    fix_hollow:
        If True (by default), hollow cross pattern are filled and considered as a 4-branches junction.

    remove_endpoint_branches:
        If True (by default), remove terminal branches that are made of only an endpoint.

    Returns
    -------
        The skeletonize image where each pixel is described by an integer value as:
            - 0: background
            - 1: Vessel branch
            - 2: Vessel endpoint or junction
    """  # noqa: E501
    if debug:
        from ..utils.cpp_extensions.fvt_cpp import detect_skeleton_nodes_debug as detect_skeleton_nodes_debug_cpp

        return detect_skeleton_nodes_debug_cpp(skeleton_map)
    assert isinstance(skeleton_map, torch.Tensor)
    if skeleton_map.dtype == torch.uint8:
        from ..utils.cpp_extensions.fvt_cpp import detect_skeleton_nodes_uint8 as detect_skeleton_nodes_cpp

        return detect_skeleton_nodes_cpp(skeleton_map.cpu(), fix_hollow, remove_endpoint_branches, False)  #
    else:
        from ..utils.cpp_extensions.fvt_cpp import detect_skeleton_nodes as detect_skeleton_nodes_cpp

        return detect_skeleton_nodes_cpp(skeleton_map.cpu().bool(), fix_hollow, remove_endpoint_branches, False)  # type: ignore
