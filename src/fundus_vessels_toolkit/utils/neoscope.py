from typing import Literal

from glakit.color import RGB, colormap
from glakit.profiling import watch
from neoscope import GraphLayer

from fundus_toolkits import AVLabel

from ..utils.bezier import BSpline
from ..vascular_data_objects import VGraph, VTree

AV_COLORS: dict[AVLabel, RGB] = {
    AVLabel.BKG: RGB("grey"),
    AVLabel.ART: RGB("coral"),
    AVLabel.VEI: RGB("cornflowerblue"),
    AVLabel.BOTH: RGB("darkorchid"),
    AVLabel.UNK: RGB("green"),
}


def draw_graph(
    graph: VGraph,
    branch_mode: Literal["bspline", "line", "curve", "auto"] = "auto",
    branch_color: Literal["av", "subgraph", "branch", "artery", "vein"] = "av",
    node_color: Literal["av", "subgraph", "node", "artery", "vein", "same"] = "same",
    branch_labels: bool | list[str] = False,
    node_labels: bool | list[str] = False,
    *,
    dash_interpolate: bool = True,
) -> GraphLayer:
    """Draw a vascular graph using neoscope.

    Parameters
    ----------
        graph:
            The vascular graph to draw.
        branch_mode:
            The mode to use for drawing branches. Options are "bspline", "line", or "curve".
        branch_color:
            The color to use for drawing branches. Options are:
                - "av": color branches based on artery/vein classification.
                - "subgraph": color branches based on connected components.
                - "branch": color all branches the same color.
                - "artery": color all branches as arteries.
                - "vein": color all branches as veins.
        node_color:
            The color to use for drawing nodes. Options are:
                - "av": color nodes based on artery/vein classification.
                - "subgraph": color nodes based on connected components.
                - "node": color all nodes the same color.
                - "artery": color all nodes as arteries.
                - "vein": color all nodes as veins.
                - "same": color nodes based on branch_color.
        branch_labels:
            Whether to display labels on the branches.
        node_labels:
            Whether to display labels on the nodes.

    Returns
    -------
        GraphLayer
            The graph layer representing the drawn vascular graph.

    """
    with watch("draw_graph()"):
        geodata = graph.geodata

        if isinstance(branch_labels, bool):
            edge_label = "index" if branch_labels else None
        else:
            edge_label = branch_labels
        if isinstance(node_labels, bool):
            node_label = "index" if node_labels else None
        else:
            node_label = node_labels

        with watch("Fetch BSplines"):
            bsplines = graph.geodata.branch_bspline(recompute_if_missing=True)
        with watch("Combine BSplines"):
            filled_bsplines = []
            for b, bspline in enumerate(bsplines):
                n0, n1 = graph.branch_list[b]
                n0, n1 = geodata.node_coord(int(n0)), geodata.node_coord(int(n1))
                if dash_interpolate:
                    fillings = bspline.filling_curves(n0, n1, smoothing=0.5)
                    filled_bspline: list[tuple[BSpline, str | None]] | BSpline = [(BSpline(fillings[0]), "7")]
                    for filling, curve in zip(fillings[1:], bspline, strict=True):
                        filled_bspline.append((BSpline(curve), None))
                        filled_bspline.append((BSpline(filling), "7"))
                else:
                    filled_bspline = bspline.interpolate(n0, n1, smoothing=0.5)
                filled_bsplines.append(filled_bspline)

        with watch("Build GraphLayer"):
            layer = GraphLayer(
                nodes=GraphLayer.Nodes(
                    pos=geodata.node_coord(),
                    label=node_label,
                ),
                edges=GraphLayer.Edges(
                    adj_list=graph.branch_list,
                    curve=geodata.branch_curve() if branch_mode in ["curve", "auto"] else None,
                    bspline=filled_bsplines if branch_mode in ["bspline", "auto"] else None,
                    mode=branch_mode,
                    label=edge_label,
                ),
            )

        with watch("Colorize GraphLayer"):
            if branch_color == "av":
                if "av" in graph.branch_attr:
                    layer.edges.color = graph.branch_attr["av"].fillna(0).map(AV_COLORS).to_dict()
            elif branch_color == "subgraph":
                cmap = colormap()
                branch_colormap = {}
                for branch, subgraph in enumerate(graph.subgraph_branch_labels()):
                    branch_colormap[branch] = cmap[subgraph % len(cmap)]
                layer.edges.color = branch_colormap
            elif branch_color == "artery":
                layer.edges.color = AV_COLORS[AVLabel.ART]
            elif branch_color == "vein":
                layer.edges.color = AV_COLORS[AVLabel.VEI]
            elif branch_color != "branch":
                layer.edges.color = "#666"

            if node_color == "same":
                node_color = branch_color if branch_color != "branch" else "node"
            if node_color == "av":
                if "av" in graph.node_attr:
                    layer.nodes.color = graph.node_attr["av"].fillna(0).map(AV_COLORS).to_dict()
            elif node_color == "subgraph":
                cmap = colormap()
                node_colormap = {}
                for nodes in graph.node_connected_components():
                    for node in nodes:
                        node_colormap[node] = cmap[node % len(cmap)]
                layer.nodes.color = node_colormap
            elif node_color == "artery":
                layer.nodes.color = AV_COLORS[AVLabel.ART]
            elif node_color == "vein":
                layer.nodes.color = AV_COLORS[AVLabel.VEI]
            elif node_color != "node":
                layer.nodes.color = "#666"

        return layer


def draw_tree(
    tree: VTree,
    branch_mode: Literal["bspline", "line", "curve", "auto"] = "auto",
    branch_color: Literal["av", "subgraph", "branch", "artery", "vein"] = "av",
    node_color: Literal["av", "subgraph", "node", "artery", "vein", "same"] = "same",
    branch_labels: bool | list[str] = False,
    node_labels: bool | list[str] = False,
    dir: Literal["blood"] | bool = True,
) -> GraphLayer:
    """Draw a vascular tree using neoscope.

    Parameters
    ----------
        tree:
            The vascular tree to draw.
        branch_mode:
            The mode to use for drawing branches. Options are "bspline", "line", or "curve".
        branch_color:
            The color to use for drawing branches.
        node_color:
            The color to use for drawing nodes.
        branch_labels:
            Whether to display labels on the branches.
        node_labels:
            Whether to display labels on the nodes.
        dir:
            Whether to display the direction of blood flow on the branches.
             - If True: arrows will be drawn from the optic disc towards capillaries.
             - If 'blood': arrows will be drawn following the blood flow direction (towards capillaries for arteries and towards optic disc for veins).
             - If False: no arrows will be drawn.

    Returns
    -------
        GraphLayer
            The graph layer representing the drawn vascular graph.

    """  # noqa: E501
    layer = draw_graph(
        graph=tree,
        branch_mode=branch_mode,
        branch_color=branch_color,
        node_color=node_color,
        branch_labels=branch_labels,
        node_labels=node_labels,
    )

    if dir:
        branch_dirs = tree.branch_dirs() * 2 - 1
        if dir == "blood" and "av" in tree.branch_attr:
            branch_dirs[tree.branch_attr["av"] == AVLabel.VEI] *= -1
        layer.edges.mid_arrow = branch_dirs.tolist()

    return layer
