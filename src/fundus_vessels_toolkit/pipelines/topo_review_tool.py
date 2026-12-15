from copy import copy
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Literal, overload

import numpy as np
from ipywidgets import HTML, Button, GridBox, Label, Layout

import neoscope as ns
from fundus_odmac_toolkit import segment_od_mac
from fundus_toolkits import AVLabel, FundusData
from fundus_toolkits.transform import ResizeTranslation
from fundus_toolkits.utils.data_io import most_common_image_ext
from fundus_vessels_toolkit.vmatching.registration import naive_register_trees
from glakit.geometry import IntRect, Point
from glakit.typing import DefaultKey, TypedKey
from neoscope.base import ClickEvent

from ..models import segment_av
from ..pipelines.avseg_to_tree import NaiveAVSegToTree
from ..segment_to_graph.av_tree_parsing import naive_infer_roots
from ..segment_to_graph.graph_simplification import merge_nodes_by_distance, simplify_passing_nodes
from ..segment_to_graph.tree_simplification import disconnect_crossing
from ..segment_to_graph.tree_topology import TopologicalLabel, TreeTopology, transfer_topology
from ..utils.neoscope import draw_tree
from ..vascular_data_objects.vgraph import NodeIndices
from ..vascular_data_objects.vtree import VTree, VTreeNode


@dataclass
class BranchSelection:
    artery: None | bool = None
    id: int = 0
    tip: int = 0  # 0 or 1

    def reset(self):
        self.artery = None
        self.id = 0
        self.tip = 0

    def select(self, artery: bool, id: int, tip: int):
        self.artery = artery
        self.id = id
        self.tip = tip

    def is_second_selection(self, artery: bool) -> bool:
        return self.artery is not None and self.artery == artery


@dataclass
class AnnotationContext:
    force_roots: list[VTreeNode] = field(default_factory=list)

    def copy_to(self, tree: VTree) -> "AnnotationContext":
        return AnnotationContext(
            force_roots=[tree.node(n.id) for n in self.force_roots if n.is_valid() and n.id < tree.node_count],
        )

    def clear(self):
        self.force_roots.clear()


@dataclass
class AnnotationState:
    trees: tuple[VTree, VTree]
    annotation_ctx: tuple[AnnotationContext, AnnotationContext]
    selected_branch: BranchSelection

    def tree_ctx(self, artery: bool) -> tuple[VTree, AnnotationContext]:
        art = 0 if artery else 1
        return self.trees[art], self.annotation_ctx[art]


M_FUNDUS = TypedKey("only_fundus", ns.View2D)
M_ART_VEI_TREES = TypedKey("all", ns.View2D)
M_ART_TREE = TypedKey("art_tree", ns.View2D)
M_ART_TOPO_MAP = TypedKey("art_seg", ns.View2D)
M_VEI_TREE = TypedKey("vei_tree", ns.View2D)
M_VEI_TOPO_MAP = TypedKey("vei_seg", ns.View2D)

BACKGROUND = DefaultKey("fundus", ns.layers.Image)
TREE = DefaultKey("tree", ns.layers.Graph)
TOPO_MAP = DefaultKey("topo_map", ns.layers.Image)


# TODO: Restore branch from initial tree (Ctrl + Left click)
class ReviewTool:
    def __init__(
        self,
        raw_path: Path,
        av_path: Path,
        save_path: Path,
        index: int | str | None = None,
        od_path: Path | None = None,
        macula_path: Path | None = None,
        *,
        raw_ext: str | None = None,
        av_ext: str | None = None,
        height=800,
        av2tree=None,
        N_MAX_STATES=20,
    ):
        self.raw_path = Path(raw_path)
        self.av_path = Path(av_path)
        self.save_path = Path(save_path)
        self.od_path = Path(od_path) if od_path is not None else None
        self.macula_path = Path(macula_path) if macula_path is not None else None
        if raw_ext is None:
            self.raw_ext = most_common_image_ext(self.raw_path)
        else:
            self.raw_ext = raw_ext if "." in raw_ext else "." + raw_ext
        if av_ext is None:
            self.av_ext = most_common_image_ext(self.av_path)
        else:
            self.av_ext = av_ext if "." in av_ext else "." + av_ext
        img_names = {_.name[: -len(self.raw_ext)] for _ in self.raw_path.glob(f"*{self.raw_ext}")} & {
            _.name[: -len(self.av_ext)] for _ in self.av_path.glob(f"*{self.av_ext}")
        }
        assert len(img_names) > 0, (
            "No images found in the specified directories:\n" + f"{self.raw_path}, {self.av_path}"
        )
        self.img_names = sorted(list(img_names))
        self.current_index = 0
        self.av2tree = av2tree or NaiveAVSegToTree(mask_optic_disc=False)
        self.av2tree_pred = NaiveAVSegToTree(mask_optic_disc=False)

        self.mosaic = ns.Mosaic((2, 3), rows_titles=["Art", "Vei"], height=height)
        self.mosaic[M_FUNDUS] = ns.View2D()
        self.mosaic[M_ART_TREE] = ns.View2D()
        self.mosaic[M_ART_TOPO_MAP] = ns.View2D()
        self.mosaic[M_ART_VEI_TREES] = ns.View2D()
        self.mosaic[M_VEI_TREE] = ns.View2D()
        self.mosaic[M_VEI_TOPO_MAP] = ns.View2D()
        self.mosaic.sync()

        self.mosaic[M_ART_TREE].on_click(partial(self.handle_click, artery=True))
        self.mosaic[M_VEI_TREE].on_click(partial(self.handle_click, artery=False))
        self.mosaic[M_ART_TOPO_MAP].on_click(partial(self.print_topo_info, art=0))
        self.mosaic[M_VEI_TOPO_MAP].on_click(partial(self.print_topo_info, art=1))

        for topo_view in self.mosaic[[M_ART_TOPO_MAP, M_VEI_TOPO_MAP]]:
            topo_view[BACKGROUND].brightness = 0.5

        self.label = Label(value="")
        btn_layout = Layout(width="80px")
        self.undo_btn = Button(description="Undo", disabled=True, layout=btn_layout)
        self.undo_btn.on_click(lambda btn: self.undo())
        self.save_btn = Button(description="Save", layout=btn_layout)
        self.save_btn.on_click(lambda btn: self.save_trees())
        self.debug_output = HTML()
        self.displayed_points = []

        # Annotation State
        self.debug_info = {}
        self.trees_topology = [None, None]
        self.trees_from_av: None | tuple[VTree, VTree] = None
        self.trees_from_av_pred: None | tuple[VTree, VTree] = None
        self._fundus: FundusData | None = None
        self._has_av_gt: bool = False
        self.img_name: str = ""

        self._states: list[AnnotationState] = []
        self.N_MAX_STATES = N_MAX_STATES

        # Load first image
        if index is None:
            for i, img_name in enumerate(self.img_names):
                art_file = self.save_path / f"{img_name}_art.npz"
                if not art_file.exists():
                    index = i
                    break
            else:
                index = 0
        elif isinstance(index, str):
            if index.endswith(f".{self.raw_ext}"):
                index = index[: -len(self.raw_ext) - 1]
            if index not in self.img_names:
                raise ValueError(f"Image {index} not found in the dataset.")
            index = self.img_names.index(index)
        self.load(index)

    def widget(self) -> GridBox:
        btn_layout = Layout(width="80px")
        bPrev = Button(description="Previous", layout=btn_layout)
        bPrev.on_click(lambda btn: self.previous_image())
        bNext = Button(description="Next", layout=btn_layout)
        bNext.on_click(lambda btn: self.next_image())
        bReset = Button(description="Reset", layout=btn_layout)
        bReset.on_click(lambda btn: self.reset_annotations())
        bCompleteReset = Button(description="Complete Reset", layout=btn_layout)
        bCompleteReset.on_click(lambda btn: self.complete_reset())
        bRemoveDuplicates = Button(description="Remove AV Duplicates", layout=btn_layout)
        bRemoveDuplicates.on_click(lambda btn: self.remove_av_duplicates())

        buttons = GridBox(
            children=[
                bPrev,
                bNext,
                self.undo_btn,
                self.save_btn,
                bReset,
                bCompleteReset,
                bRemoveDuplicates,
                self.label,
            ],
            layout=Layout(
                width="100%",
                grid_template_columns="repeat(8, 150px) auto",
                grid_template_rows="auto",
                justify_content="space-around",
            ),
        )

        view = GridBox(
            children=[buttons, self.mosaic.anywidget(), self.debug_output],
            layout=Layout(
                width="100%",
                grid_template_columns="100%",
                grid_template_rows="auto auto auto",
                row_gap="10px",
            ),
        )

        return view

    @property
    def state(self) -> AnnotationState:
        if len(self._states) == 0:
            raise ValueError("No annotation state available.")
        return self._states[-1]

    @property
    def trees(self) -> tuple[VTree, VTree]:
        if len(self._states) == 0:
            raise ValueError("No trees loaded.")
        return self._states[-1].trees

    @property
    def fundus(self) -> FundusData:
        if self._fundus is None:
            raise ValueError("No fundus loaded.")
        return self._fundus

    def load(self, index: int):
        img_name = self.img_names[index]
        self.img_name = img_name
        self.current_index = index
        self.label.value = f"{img_name} ({index + 1}/{len(self.img_names)})"

        fundus, self.fundus_scale_factor, self._has_av_gt = self.load_fundus(index)
        self.trees_from_av = (self.av2tree if self._has_av_gt else self.av2tree_pred)(fundus)
        self._fundus = fundus

        self.trees_from_av_pred = self.av2tree_pred(fundus)

        # Draw fundus
        for view in self.mosaic[[M_FUNDUS, M_ART_TREE, M_ART_TOPO_MAP, M_VEI_TREE, M_VEI_TOPO_MAP]]:
            view[BACKGROUND].image = fundus.image
        self.mosaic[M_ART_VEI_TREES]["fundus"] = fundus.neoscope()

        # Load or compute trees
        self.load_saved_trees(draw=False)
        self.draw_trees()

    def load_saved_trees(self, draw=True) -> tuple[VTree, VTree]:
        try:
            trees = self.load_trees(self.img_name)
            self.reset_annotation_states(trees, infer_force_roots=True)
            self.save_btn.disabled = True
        except ValueError:
            print(f"Saved trees not found for image {self.img_name}. Loading from AV map.")
            trees = self.load_trees_from_av(draw=False)
        if draw:
            self.draw_trees()
        return trees

    def load_trees_from_av(self, draw=True) -> tuple[VTree, VTree]:
        assert self.trees_from_av is not None, "AV trees have not been computed yet."
        a_tree, v_tree = self.trees_from_av
        self.reset_annotation_states((a_tree.copy(), v_tree.copy()))
        if draw:
            self.draw_trees()
        return (a_tree, v_tree)

    def load_fundus(self, id: int | str) -> tuple[FundusData, float, bool]:
        img_name = self.img_names[id] if isinstance(id, int) else id
        fundus = FundusData(image=self.raw_path / (img_name + self.raw_ext))
        if self.od_path is None or self.macula_path is None:
            segment_od_mac(fundus)
        if self.od_path is not None and (self.od_path / f"{img_name}.png").exists():
            fundus.update(od=self.od_path / f"{img_name}.png", inplace=True)
        if self.macula_path is not None and (self.macula_path / f"{img_name}.png").exists():
            fundus.update(macula=self.macula_path / f"{img_name}.png", inplace=True)
        if fundus.shape[0] > 1500:
            r = 1500 / fundus.shape[0]
            fundus = fundus.resize(r)
            scale_factor = r
        else:
            scale_factor = 1

        try:
            fundus = fundus.update(
                av=FundusData.load_av(self.av_path / (img_name + self.av_ext), ensure_valid_av=True),
                reshape_method="resize",
            )
            return fundus, scale_factor, True
        except ValueError:
            vessels = FundusData.load_vessels(
                self.av_path / (img_name + self.av_ext), target_shape=fundus.shape, reshape_method="resize"
            )
            av = segment_av(fundus.image, ignore_segmentation=True)
            av *= vessels
            fundus = fundus.update(av=av)
            return fundus, scale_factor, False

    def load_trees(self, id: int | str) -> tuple[VTree, VTree]:
        img_name = self.img_names[id] if isinstance(id, int) else id
        art_file = self.save_path / f"{img_name}_art.npz"
        vei_file = self.save_path / f"{img_name}_vei.npz"
        if not art_file.exists() or not vei_file.exists():
            raise ValueError(f"Saved trees not found for image {img_name}.")
        trees: tuple[VTree, VTree] = VTree.load(art_file), VTree.load(vei_file)
        transform = ResizeTranslation(s=self.fundus_scale_factor)
        trees = tuple(tree.transform(transform) for tree in trees)  # type: ignore
        for tree in trees:
            tree.geometric_data()._domain = IntRect(self.fundus.shape)
        return trees

    def save_trees(self, sanity_check=True):
        art_file = self.save_path / f"{self.img_name}_art.npz"
        vei_file = self.save_path / f"{self.img_name}_vei.npz"
        if sanity_check:
            art_file = art_file.with_suffix(".tmp.npz")
            vei_file = vei_file.with_suffix(".tmp.npz")
        trees = self.trees
        if self.fundus_scale_factor != 1:
            transform = ResizeTranslation(s=1 / self.fundus_scale_factor)
            trees = [tree.transform(transform) for tree in self.trees]

        trees[0].save(art_file)
        trees[1].save(vei_file)

        if sanity_check:
            try:
                loaded_art = VTree.load(art_file)
                loaded_vei = VTree.load(vei_file)
            except Exception as e:
                raise ValueError("Saved tree files could not be loaded back.") from e
            # if not self.trees[0] == loaded_art:
            #     raise ValueError("Saved artery tree does not match the original.")
            # if not self.trees[1] == loaded_vei:
            #     raise ValueError("Saved vein tree does not match the original.")
            art_file_tmp, vei_file_tmp = art_file, vei_file
            art_file = art_file.with_stem(art_file.stem.replace(".tmp", ""))
            vei_file = vei_file.with_stem(vei_file.stem.replace(".tmp", ""))

            art_file.unlink(missing_ok=True)
            vei_file.unlink(missing_ok=True)
            art_file_tmp.rename(art_file)
            vei_file_tmp.rename(vei_file)

        self.save_btn.disabled = True

    def remove_av_duplicates(self):
        if self.trees_from_av is None:
            raise ValueError("AV trees have not been computed yet.")
        self._push_annotation_state()
        a_tree, v_tree = self.trees

        node_mapping = np.all(a_tree.node_coord()[:, None, :] == v_tree.node_coord()[None, :, :], axis=-1)
        node_mapping = (node_mapping * np.arange(1, v_tree.node_count + 1)[None, :]).max(axis=1) - 1
        a_branch_list = np.sort(node_mapping[a_tree.branch_list], axis=1)
        v_branch_list = np.sort(v_tree.branch_list, axis=1)
        same_branches = np.argwhere((a_branch_list[:, None, :] == v_branch_list[None, :, :]).all(axis=-1))
        a_duplicates, v_duplicates = set(), set()
        for a_id, v_id in same_branches:
            a_curve = a_tree.branch(a_id).curve()
            v_curve = v_tree.branch(v_id).curve()
            if np.array_equal(a_curve, v_curve) or np.array_equal(a_curve, v_curve[::-1]):
                a_duplicates.add(a_id)
                v_duplicates.add(v_id)

        a_tree.delete_branch(list(a_duplicates), inplace=True)
        v_tree.delete_branch(list(v_duplicates), inplace=True)

        self.draw_trees()

    def merge_node_duplicates(self):
        if self.trees_from_av is None:
            raise ValueError("AV trees have not been computed yet.")
        self._push_annotation_state()

        a_tree, v_tree = self.trees
        merge_nodes_by_distance(a_tree, max_distance=1, inplace=True)
        merge_nodes_by_distance(v_tree, max_distance=1, inplace=True)

        self.draw_trees()

    def draw_trees(self, which: Literal["artery", "vein", "both"] = "both"):
        if which in ("artery", "both"):
            self.mosaic[M_ART_TREE][TREE] = draw_tree(self.trees[0], branch_color="artery")
            self.mosaic[M_ART_VEI_TREES][TREE] = draw_tree(self.trees[0], branch_color="artery")  # Enable interactive
        if which in ("vein", "both"):
            self.mosaic[M_VEI_TREE][TREE] = draw_tree(self.trees[1], branch_color="vein")
            self.mosaic[M_ART_VEI_TREES][TREE] = draw_tree(self.trees[1], branch_color="vein")  # Enable interactive

        for i, tree in enumerate(self.trees):
            if (which == "vein" and i == 0) or (which == "artery" and i == 1):
                continue

            tree_topo = TreeTopology.from_tree(tree)
            self.trees_topology[i] = tree_topo
            subtree_map = TopologicalLabel.decode_subtree(tree_topo.branch_map)
            N_subtree = int(subtree_map.max()) + 1
            color_map = np.zeros(self.fundus.shape + (3,), dtype=np.float32)
            alpha = np.zeros_like(tree_topo.rank_map)

            for s in range(0, N_subtree):
                mask = subtree_map == s
                color_map[mask] = TopologicalLabel.subtree_color(s, format="rgb") / 255.0
                subtree_topo = tree_topo.rank_map[mask]
                if len(subtree_topo) == 0:
                    continue

                alpha[mask] = 1 - 0.8 * (subtree_topo / subtree_topo.max())
            img = np.concatenate([color_map, alpha[..., None]], axis=2)
            self.mosaic[TypedKey((i, int(2)), ns.View2D)][TOPO_MAP].image = img

    def print_topo_info(self, event, art):
        y, x = int(event["y"]), int(event["x"])
        if event["modifiers"] == ["alt"]:
            self.displayed_points = []
        if self.trees_topology[art] is None or self.trees_topology[art].branch_map[y, x] == 0:
            return
        self.displayed_points.append(
            (
                art,
                y,
                x,
                TopologicalLabel(self.trees_topology[art].branch_map[y, x]),
                self.trees_topology[art].distance_map[y, x],
            )
        )

        self.debug_output.value = "<br>".join(
            [f"({py}, {px}): {str(topo).ljust(10)}, d={d:.4f}" for _, py, px, topo, d in self.displayed_points]
        )

    ##########################################################################
    # === STATES STACK HANDLERS ===
    ##########################################################################
    def reset_annotation_states(self, trees: tuple[VTree, VTree], infer_force_roots=False):
        self._states.clear()
        self.undo_btn.disabled = True

        contexts = (AnnotationContext(), AnnotationContext())
        if infer_force_roots:
            for tree, ctx in zip(trees, contexts, strict=True):
                roots = tree.root_nodes_ids()
                if (od := self.fundus.od_center) is not None:
                    roots_yx = tree.node_coord()[roots]
                    roots = roots[np.argsort(od.distance(roots_yx))]
                ctx.force_roots = list(tree.nodes(roots[::-1]))

        self._states.append(
            AnnotationState(
                trees=trees,
                annotation_ctx=contexts,
                selected_branch=BranchSelection(),
            )
        )

    def _push_annotation_state(self):
        state = self._states[-1]
        self._states.insert(
            -1,
            AnnotationState(
                trees=(state.trees[0].copy(), state.trees[1].copy()),
                annotation_ctx=(
                    state.annotation_ctx[0].copy_to(state.trees[0]),
                    state.annotation_ctx[1].copy_to(state.trees[1]),
                ),
                selected_branch=copy(state.selected_branch),
            ),
        )
        if len(self._states) > self.N_MAX_STATES:
            self._states.pop(0)
        elif len(self._states) > 1:
            self.undo_btn.disabled = False

    def _pop_annotation_state(self) -> bool:
        if len(self._states) > 1:
            self._states.pop()
        else:
            return False
        if len(self._states) <= 1:
            self.undo_btn.disabled = True
        return True

    def undo(self):
        if self._pop_annotation_state():
            self.draw_trees(which="both")

    ##########################################################################
    # === CLICK HANDLERS ===
    ##########################################################################
    def handle_click(self, event: ClickEvent, artery: bool):
        tree, ctx = self.state.tree_ctx(artery)
        yx = event.cursor
        self.debug_info.clear()
        self.debug_info["event"] = event
        self.debug_info["artery"] = artery
        self.debug_info["yx"] = yx
        self.debug_info["ctx"] = ctx

        roots_pos = []
        for art in (True, False):
            t, c = self.state.tree_ctx(art)
            roots_pos.append([t.node_coord()[n.id] if n.is_valid() else None for n in c.force_roots])
        self.debug_info["old_roots_pos"] = roots_pos
        self._push_annotation_state()

        modified_tree: Literal["artery", "vein", "both", "none"] = "artery" if artery else "vein"
        try:
            if event.mouse_button == "left" and event.modifiers == ("alt",):  # Left click + Alt
                match self.connect_branches(tree, yx, ctx, artery):
                    case "invalid":
                        modified_tree = "none"
                    case "selected":
                        return
                    case "connected":
                        pass

            if event.mouse_button == "left" and event.modifiers == ("shift",):  # Left click + Shift
                if not self.add_node(tree, yx, ctx):
                    modified_tree = "none"
            elif event.mouse_button == "left" and "ctrl" in event.modifiers:  # Left click + Ctrl
                if not self.add_branch_from_av(tree, yx, pred_av="shift" in event.modifiers, ctx=ctx):
                    modified_tree = "none"
            elif event.mouse_button == "right" and event.modifiers == ():  # Right click
                if not self.simplify_nodes(tree, yx):
                    modified_tree = "none"
            elif event.mouse_button == "right" and event.modifiers == ("shift",):  # Right click + Shift
                if not self.disconnect_crossing(tree, yx, ctx):
                    modified_tree = "none"
            elif event.mouse_button == "right" and ("alt" in event.modifiers or "ctrl" in event.modifiers):
                # Right click + Alt/Ctrl
                subtree = "ctrl" in event.modifiers
                if not self.delete_branch(tree, yx, ctx, subtree=subtree):
                    modified_tree = "none"
            elif event.mouse_button == "middle" and event.modifiers == ():  # Middle click
                if not self.toggle_force_root(tree, yx, ctx):
                    modified_tree = "none"
            elif event.mouse_button == "middle" and ("alt" in event.modifiers or "ctrl" in event.modifiers):
                # Middle click + Alt/Ctrl
                subtree = "ctrl" in event.modifiers
                if self.swap_av(artery, yx, subtree=subtree):
                    modified_tree = "both"
                else:
                    modified_tree = "none"
        except Exception as e:
            self._pop_annotation_state()
            raise e

        if modified_tree == "none":
            self._pop_annotation_state()
        else:
            self.draw_trees(which=modified_tree)
            self.save_btn.disabled = False
        self.state.selected_branch.reset()

        # Check root branch consistency
        roots_pos = []
        for art in (True, False):
            t, c = self.state.tree_ctx(art)
            roots_pos.append([t.node_coord()[n.id] if n.is_valid() else None for n in c.force_roots])
        self.debug_info["new_roots_pos"] = roots_pos

    def add_node(self, tree: VTree, yx: Point, ctx: AnnotationContext) -> bool:
        branch_id, dist, curve_id = self._closest_branch(tree, yx)
        if dist > 20:
            return False

        tree.split_branch(branch_id, curve_id, split_coord=yx, inplace=True)
        self.infer_roots(tree, ctx, inplace=True)
        return True

    def add_branch_from_av(self, tree: VTree, yx: Point, pred_av: bool, ctx: AnnotationContext) -> bool:
        art = 0 if tree == self.state.trees[0] else 1
        trees = self.trees_from_av_pred if pred_av else self.trees_from_av
        assert trees is not None, "AV trees have not been computed yet."
        av_tree = trees[art]
        branch_id, dist, _ = self._closest_branch(av_tree, yx)
        if dist > 20:
            return False

        tree.append(av_tree.subtree(branch_id), inplace=True)
        return True

    def connect_branches(self, tree, yx, ctx, artery) -> Literal["invalid", "selected", "connected"]:
        branch_id, dist, _ = self._closest_branch(tree, yx)
        if dist > 20:
            return "invalid"

        nodes_yx = tree.node_coord()[tree.branch_list[branch_id]]
        tip = int(np.argmin(np.linalg.norm(nodes_yx - np.array(yx)[None, :], axis=1)))

        if not self.state.selected_branch.is_second_selection(artery):
            # Select first branch
            self.state.selected_branch.select(artery, branch_id, tip)
            return "selected"

        # Connect branches
        nodes = [
            tree.branch_list[self.state.selected_branch.id][self.state.selected_branch.tip],
            tree.branch_list[branch_id][tip],
        ]
        if nodes[0] == nodes[1]:
            return "invalid"

        tree.add_branch(nodes)

        self.infer_roots(tree, ctx, inplace=True, simplify_nodes=nodes)
        self.state.selected_branch.reset()
        return "connected"

    def simplify_nodes(self, tree, yx) -> bool:
        node, dist = self._closest_node(tree, yx)
        if dist > 20 or node.id in tree.root_nodes_ids():
            return False

        simplify_passing_nodes(tree, only_fusable=node.id, inplace=True)
        return True

    def disconnect_crossing(self, tree, yx, ctx) -> bool:
        node, dist = self._closest_node(tree, yx)
        if dist > 20 or node.id in tree.root_nodes_ids():
            return False

        _, node = disconnect_crossing(
            tree, node.id, return_new_nodes=True, inplace=True, redefined_subtree_by="TANGENT"
        )
        self.infer_roots(tree, ctx, inplace=True, simplify_nodes=node)
        return True

    def delete_branch(self, tree, yx, ctx, *, subtree=False) -> bool:
        branch_id, dist, _ = self._closest_branch(tree, yx)
        if dist > 20:
            return False

        if subtree:
            subtrees = tree.branch_ids_by_subtree()
            for subtree in subtrees:
                if branch_id in subtree:
                    branch_id = subtree
                    break

        tree.delete_branch(branch_id, inplace=True)
        self.infer_roots(tree, ctx, inplace=True)
        return True

    def swap_av(self, artery, yx, *, subtree=False) -> bool:
        tree, ctx = self.state.tree_ctx(artery)
        other_tree, other_ctx = self.state.tree_ctx(not artery)

        branch_id, dist, _ = self._closest_branch(tree, yx)
        if dist > 20:
            return False

        if subtree:
            subtrees = tree.branch_ids_by_subtree()
            for subtree in subtrees:
                if branch_id in subtree:
                    branch_id = subtree
                    break

        subtree = tree.subtree(branch_id)

        # Add to other tree
        other_tree.append(subtree, inplace=True)
        self.infer_roots(other_tree, other_ctx, inplace=True)

        # Remove from current tree
        tree.delete_branch(branch_id, inplace=True)
        self.infer_roots(tree, ctx, inplace=True)

        return True

    def toggle_force_root(self, tree: VTree, yx, ctx) -> bool:
        node, dist = self._closest_node(tree, yx)
        if dist > 20:
            return False
        if node in ctx.force_roots:
            ctx.force_roots.remove(node)
        else:
            ctx.force_roots.append(node)
        tree = self.infer_roots(tree, ctx, inplace=True)
        return True

    def infer_roots(
        self, tree: VTree, ctx: AnnotationContext, *, inplace=False, simplify_nodes: None | NodeIndices = None
    ) -> VTree:
        # Clean force roots:
        # - Remove invalid nodes
        old_roots_id = [n.id for n in ctx.force_roots if n.is_valid()]
        # - Keep only one node per connected component
        new_force_roots = []
        while old_roots_id:
            root_id = old_roots_id.pop()
            new_force_roots.insert(0, tree.node(root_id))
            cc_node_ids = tree.node_connected_components(root_id)[0]
            old_roots_id = [n_id for n_id in old_roots_id if n_id not in cc_node_ids]
        ctx.force_roots = new_force_roots

        od_center = self.fundus.od_center
        if od_center is None:
            raise ValueError("Optic disc center is not defined in the fundus data.")
        tree = naive_infer_roots(
            tree,
            root_pos=od_center,
            force_roots=[n.id for n in ctx.force_roots],
            inplace=inplace,
        )
        if simplify_nodes is not None:
            tree = simplify_passing_nodes(tree, inplace=inplace, only_fusable=simplify_nodes)
        return tree

    def _closest_node(self, tree: VTree, yx) -> tuple[VTreeNode, float]:
        gdata = tree.geometric_data()
        [node_id], [dist] = gdata.closest_nodes(yx, return_distance=True)
        node = tree.node(int(node_id))
        return node, float(dist)

    @overload
    def _closest_branch(self, tree: VTree, yx, *, relative_pos: Literal[False] = False) -> tuple[int, float, float]: ...
    @overload
    def _closest_branch(self, tree: VTree, yx, *, relative_pos: Literal[True]) -> tuple[int, int, float]: ...
    def _closest_branch(
        self, tree: VTree, yx, *, relative_pos=False
    ) -> tuple[int, float, float] | tuple[int, int, float]:
        gdata = tree.geometric_data()
        [(branch_id, curve_id)], [dist] = gdata.closest_branches(yx, interpolate=True, return_distance=True)
        if relative_pos:
            curve_id = curve_id / gdata.branch_arc_length(branch_id, fast_approximation=True)
        return branch_id, float(dist), curve_id

    def debug_retrigger_event(self):
        if "event" not in self.debug_info:
            return
        event = self.debug_info["event"]
        artery = self.debug_info["artery"]
        self.handle_click(event, artery)

    def transfer_topology(self, id: int | str):
        ref_trees = self.load_trees(id)
        ref_fundus, _, _ = self.load_fundus(id)
        trees = self.trees
        ref_trees[0].node_attr["av"] = AVLabel.ART
        ref_trees[1].node_attr["av"] = AVLabel.VEI
        ref_tree = ref_trees[0].append(ref_trees[1])
        graph = trees[0].append(trees[1])
        return naive_register_trees(ref_tree, graph, ref_fundus, self.fundus)
        T12, _ = reg.refine_transform()
        ref_trees = tuple(tree.transform(T12) for tree in ref_trees)
        art_tree, vei_tree = transfer_topology(ref_trees[0], ref_trees[1], graph)
        self._push_annotation_state()
        self.state.trees = (art_tree, vei_tree)
        self.draw_trees()

    ##########################################################################
    # === BUTTON INTERACTIONS ===
    ##########################################################################
    def next_image(self):
        if self.current_index + 1 < len(self.img_names):
            self.load(self.current_index + 1)

    def previous_image(self):
        if self.current_index - 1 >= 0:
            self.load(self.current_index - 1)

    def reset_annotations(self):
        self.load_saved_trees(draw=True)

    def complete_reset(self):
        self.load_trees_from_av(draw=True)
