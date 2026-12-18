#include <pybind11/stl.h>

#include "bezier.h"
#include "branch.h"
#include "disjoint_set.h"
#include "edit_distance.h"
#include "graph.h"
#include "graph_matching.h"
#include "metrics.h"
#include "rasterize_topo.h"
#include "ray_iterators.h"
#include "skeleton.h"
#include "tree.h"
#include "vector_fields.h"

/*********************************************************************************************
 *             === SKELETON PARSING ===
 *********************************************************************************************/

std::tuple<torch::Tensor, torch::Tensor, std::vector<torch::Tensor>, torch::Tensor> parse_skeleton(
    torch::Tensor skeletonMap) {
    bool is_rank = skeletonMap.dtype() == torch::kInt;
    bool is_av = skeletonMap.dtype() == torch::kUInt8;
    auto skeletonRank = is_rank ? skeletonMap
                        : is_av ? detect_skeleton_nodes<uint8_t>(skeletonMap, true, true, false)
                                : detect_skeleton_nodes<bool>(skeletonMap, true, true, false);

    // --- Parse the skeleton ---
    auto [edge_list, branches_curves, node_yx] =
        is_av ? parse_skeleton_to_graph(skeletonRank, skeletonMap) : parse_skeleton_to_graph(skeletonRank);

    std::vector<uint8_t> branches_av;
    if (is_av) {
        auto skel_acc = skeletonMap.accessor<uint8_t, 2>();
        branches_av.reserve(edge_list.size());
        for (const auto& c : branches_curves) {
            if (c.empty())
                branches_av.push_back(4);  // Unknown
            else
                branches_av.push_back(skel_acc[c[0].y][c[0].x]);
        }
    }
    return {edge_list_to_tensor(edge_list), vector_to_tensor(node_yx), vectors_to_tensors(branches_curves),
            vector_to_tensor(branches_av)};
}

std::tuple<torch::Tensor, torch::Tensor, std::vector<torch::Tensor>, torch::Tensor, torch::Tensor>
parse_skeleton_with_cleanup(torch::Tensor skeletonMap, torch::Tensor segmentation,
                            std::map<std::string, double> options = {}) {
    bool is_rank = skeletonMap.dtype() == torch::kInt;
    bool is_av = skeletonMap.dtype() == torch::kUInt8;
    auto skeletonRank = is_rank ? skeletonMap
                        : is_av ? detect_skeleton_nodes<uint8_t>(skeletonMap, false, true, false)
                                : detect_skeleton_nodes<bool>(skeletonMap, true, true, false);

    // --- Parse the skeleton ---
    auto [edge_list, branches_curves, node_yx] =
        is_av ? parse_skeleton_to_graph(skeletonRank, skeletonMap) : parse_skeleton_to_graph(skeletonRank);
    auto labels_acc = skeletonRank.accessor<int, 2>();

    double min_spurs_length = get_if_exists(options, "min_spurs_length", 0.);
    if (min_spurs_length > 0) remove_small_spurs(min_spurs_length + 1, edge_list, branches_curves, node_yx, labels_acc);

    std::vector<uint8_t> branches_av;
    if (is_av) {
        auto skel_acc = skeletonMap.accessor<uint8_t, 2>();
        branches_av.reserve(edge_list.size());
        for (const auto& c : branches_curves) {
            if (c.empty())
                branches_av.push_back(4);  // Unknown
            else
                branches_av.push_back(skel_acc[c[0].y][c[0].x]);
        }
    }
    SegMap seg_map = segmentation.scalar_type() == torch::kBool
                         ? SegMap(segmentation.accessor<bool, 2>())
                         : SegMap(segmentation.accessor<uint8_t, 2>(), branches_av);

    // --- Clean the branches tips ---
    double clean_branches_tips = get_if_exists(options, "clean_branches_tips", 0.);
    double clean_terminal_branches_tips = get_if_exists(options, "clean_terminal_branches_tips", 0.);
    bool adaptativeTangent = get_if_exists(options, "adaptative_tangents", 1.) > 0;
    auto tangents_calibres_tensor = torch::empty({0}, torch::kFloat);
    if (clean_branches_tips > 0) {
        auto const& adj_list = edge_list_to_adjlist(edge_list, node_yx.size());
        auto const tangents_calibres =
            clean_branches_skeleton(branches_curves, labels_acc, seg_map, adj_list, clean_branches_tips,
                                    clean_terminal_branches_tips, adaptativeTangent);
        const long n_branches = (long)tangents_calibres.size();
        // Convert tip geometry to tensor
        tangents_calibres_tensor = torch::empty({n_branches, 2, 7}, torch::kFloat);
        auto accessor = tangents_calibres_tensor.accessor<float, 3>();
        for (int i = 0; i < n_branches; i++) {
            auto const& tc = tangents_calibres[i];
            for (int j = 0; j < 2; j++) {
                accessor[i][j][0] = std::get<0>(tc[j]).y;  // tangent.y
                accessor[i][j][1] = std::get<0>(tc[j]).x;  // tangent.x
                accessor[i][j][2] = std::get<1>(tc[j]);    // calibre
                accessor[i][j][3] = std::get<2>(tc[j]).y;  // leftBoundary.y
                accessor[i][j][4] = std::get<2>(tc[j]).x;  // leftBoundary.x
                accessor[i][j][5] = std::get<3>(tc[j]).y;  // rightBoundary.y
                accessor[i][j][6] = std::get<3>(tc[j]).x;  // rightBoundary.x
            }
        }
    }

    // --- Remove spurs and self-loop branches with empty curves ---
    std::vector<Edge> branch_to_remove;
    double spurs_calibre_factor = get_if_exists(options, "spurs_calibre_factor", 0.);
    if (min_spurs_length > 0 || spurs_calibre_factor > 0) {
        double max_spurs_length = get_if_exists(options, "max_spurs_length", std::numeric_limits<double>::max());
        branch_to_remove =
            find_spurs(branches_curves, edge_list, seg_map, min_spurs_length, spurs_calibre_factor, max_spurs_length);
    }
    for (auto& edge : edge_list)
        if (edge.start == edge.end && branches_curves[edge.id].size() == 0) branch_to_remove.push_back(edge);

    if (!branch_to_remove.empty()) {
        remove_branches(branch_to_remove, branches_curves, labels_acc, edge_list, branches_av);
        if (tangents_calibres_tensor.size(0) > 0) {
            std::vector<int> branch_ids;
            branch_ids.reserve(branch_to_remove.size());
            for (auto const& spur : branch_to_remove) branch_ids.push_back(spur.id);
            tangents_calibres_tensor = remove_rows(tangents_calibres_tensor, branch_ids);
        }
        // !! The adj_list is updated below !!
    }

    // --- Remove singleton nodes ---
    remove_singleton_nodes(edge_list, node_yx, labels_acc);

    // --- Snap terminal nodes to their branch curve ---
    auto const& final_adj_list = edge_list_to_adjlist(edge_list, node_yx.size());
    for (std::size_t n = 0; n < node_yx.size(); n++) {
        if (final_adj_list[n].size() == 1) {
            auto const& edge = *final_adj_list[n].begin();
            auto const& curve = branches_curves[edge.id];
            if (!curve.empty()) node_yx[n] = edge.is_first(n) ? curve.front() : curve.back();
        }
    }

    return {edge_list_to_tensor(edge_list), vector_to_tensor(node_yx), vectors_to_tensors(branches_curves),
            tangents_calibres_tensor, vector_to_tensor(branches_av)};
}
/*********************************************************************************************
 *             === BRANCH GEOMETRY ===
 *********************************************************************************************/

/**
 * @brief Extract geometry information from a vessel graph.
 *
 * @param branch_labels The branch labels of the vessel graph.
 * @param node_yx The coordinates of the nodes of the vessel graph.
 * @param branch_list The list of branches of the vessel graph.
 * @param segmentation The segmentation of the vessel graph.
 *
 * @return A tuple containing:
 *  - a list of the yx coordinates of the branches pixels,
 *  - a list of the tangents of the branches (or the bezier node and control points),
 *  - the width of the branches
 */
std::vector<std::vector<torch::Tensor>> extract_branches_geometry_from_curves(
    std::vector<torch::Tensor> branch_curves, const torch::Tensor& segmentation,
    std::map<std::string, double> options = {}, const torch::Tensor& branch_labels = torch::empty({0}, torch::kUInt8)) {
    std::vector<CurveYX> curves;
    tensors_to_curves(branch_curves, curves);

    bool use_labels = segmentation.scalar_type() == torch::kUInt8;
    std::vector<uint8_t> labels;
    if (use_labels) {
        TORCH_CHECK(branch_labels.numel() == curves.size(),
                    "branch_labels must be defined when segmentation is of type uint8");
        tensor_to_vector<uint8_t>(branch_labels, labels);
    }
    SegMap seg_map =
        use_labels ? SegMap(segmentation.accessor<uint8_t, 2>(), labels) : SegMap(segmentation.accessor<bool, 2>());

    auto const& [cleanedCurves, curveSplits, tangents, calibres, boundaries, curvatures, curv_roots, bsplines] =
        extract_branches_geometry(curves, seg_map, options);

    // --- Convert to tensor ---
    std::vector<std::vector<torch::Tensor>> out;
    out.push_back(vectors_to_tensors(cleanedCurves));
    out.push_back(vectors_to_tensors(curveSplits));
    out.push_back(vectors_to_tensors(tangents));
    if (calibres.size() > 0) out.push_back(vectors_to_tensors(calibres));
    if (boundaries.size() > 0) out.push_back(vectors_to_tensors(boundaries));
    if (curvatures.size() > 0) out.push_back(vectors_to_tensors(curvatures));
    if (curv_roots.size() > 0) out.push_back(vectors_to_tensors(curv_roots));
    if (bsplines.size() > 0) out.push_back(bsplines_to_tensor(bsplines));

    return out;
}

/**
 * @brief Extract geometry information from a vessel graph.
 *
 * @param branch_labels The branch labels of the vessel graph.
 * @param node_yx The coordinates of the nodes of the vessel graph.
 * @param branch_list The list of branches of the vessel graph.
 * @param segmentation The segmentation of the vessel graph.
 *
 * @return A tuple containing:
 *  - a list of the yx coordinates of the branches pixels,
 *  - a list of the tangents of the branches (or the bezier node and control points),
 *  - the width of the branches
 */
std::vector<std::vector<torch::Tensor>> extract_branches_geometry_from_skeleton(
    torch::Tensor branch_labels, const torch::Tensor& node_yx, const torch::Tensor& branch_list,
    const torch::Tensor& segmentation, std::map<std::string, double> options = {}) {
    auto const& seg_acc = segmentation.accessor<bool, 2>();
    auto labels_acc = branch_labels.accessor<int, 2>();

    // --- Track branches ---
    auto curves = track_branches(branch_labels, node_yx, branch_list);

    // --- Clean the branches tips ---
    int clean_branches_tips = get_if_exists(options, "clean_branches_tips", 0.);
    bool adaptativeTangent = get_if_exists(options, "adaptative_tangents", 1.) > 0;
    if (clean_branches_tips > 0) {
        std::vector<IntPair> branch_list_vec;
        tensor_to_vectorIntPair(branch_list, branch_list_vec);
        auto const& adj_list = edge_list_to_adjlist(branch_list_vec, node_yx.size(0));
        clean_branches_skeleton(curves, labels_acc, seg_acc, adj_list, clean_branches_tips, adaptativeTangent);
    }

    // --- Extract branches geometry ---
    auto const& [cleanedCurves, curveSplits, tangents, calibres, boundaries, curvatures, curv_roots, bsplines] =
        extract_branches_geometry(curves, seg_acc, options, true);

    // --- Convert to tensor ---
    std::vector<std::vector<torch::Tensor>> out;
    out.push_back(vectors_to_tensors(cleanedCurves));
    out.push_back(vectors_to_tensors(curveSplits));
    out.push_back(vectors_to_tensors(tangents));
    if (calibres.size() > 0) out.push_back(vectors_to_tensors(calibres));
    if (boundaries.size() > 0) out.push_back(vectors_to_tensors(boundaries));
    if (curvatures.size() > 0) out.push_back(vectors_to_tensors(curvatures));
    if (curv_roots.size() > 0) out.push_back(vectors_to_tensors(curv_roots));
    if (bsplines.size() > 0) out.push_back(bsplines_to_tensor(bsplines));

    return out;
}

std::vector<torch::Tensor> track_branches_to_torch(const torch::Tensor& branch_labels, const torch::Tensor& node_yx,
                                                   const torch::Tensor& branch_list) {
    auto const& branches_pixels = track_branches(branch_labels, node_yx, branch_list);
    return vectors_to_tensors(branches_pixels);
}

torch::Tensor fast_curve_tangent_torch(const torch::Tensor& curveYX, float gaussianStd = 2,
                                       const torch::Tensor& evaluateAtID = {}) {
    const CurveYX& curveYX_vec = tensor_to_curve(curveYX);
    std::vector<float> gaussKernel = gaussianHalfKernel1D(gaussianStd);

    std::vector<int> evaluateAtID_vec;
    evaluateAtID_vec.reserve(evaluateAtID.size(0));
    auto evaluateAtID_acc = evaluateAtID.accessor<int, 1>();
    for (int i = 0; i < (int)evaluateAtID.size(0); i++) evaluateAtID_vec.push_back(evaluateAtID_acc[i]);

    auto const& tangents = fast_curve_tangent(curveYX_vec, gaussKernel, evaluateAtID_vec);
    return vector_to_tensor(tangents);
}

torch::Tensor fast_branch_boundaries_torch(const torch::Tensor& curveYX, const torch::Tensor& segmentation,
                                           const torch::Tensor& evaluateAtID = {}) {
    const CurveYX& curveYX_vec = tensor_to_curve(curveYX);
    auto const& seg_acc = segmentation.accessor<bool, 2>();

    std::vector<int> evaluateAtID_vec;
    evaluateAtID_vec.reserve(evaluateAtID.size(0));
    auto evaluateAtID_acc = evaluateAtID.accessor<int, 1>();
    for (int i = 0; i < (int)evaluateAtID.size(0); i++) evaluateAtID_vec.push_back(evaluateAtID_acc[i]);

    auto const& tangents = fast_curve_tangent(curveYX_vec, TANGENT_HALF_GAUSS, evaluateAtID_vec);

    auto const& boundaries = fast_branch_boundaries(curveYX_vec, seg_acc, tangents, evaluateAtID_vec);
    return vector_to_tensor(boundaries);
}

torch::Tensor fast_branch_calibre_torch(const torch::Tensor& curveYX, const torch::Tensor& segmentation,
                                        const torch::Tensor& evaluateAtID = {}) {
    const CurveYX& curveYX_vec = tensor_to_curve(curveYX);
    auto const& seg_acc = segmentation.accessor<bool, 2>();

    std::vector<int> evaluateAtID_vec;
    evaluateAtID_vec.reserve(evaluateAtID.size(0));
    auto evaluateAtID_acc = evaluateAtID.accessor<int, 1>();
    for (int i = 0; i < (int)evaluateAtID.size(0); i++) evaluateAtID_vec.push_back(evaluateAtID_acc[i]);

    auto const& tangents = fast_curve_tangent(curveYX_vec, TANGENT_HALF_GAUSS, evaluateAtID_vec);

    auto&& boundaries = fast_branch_calibre(curveYX_vec, seg_acc, tangents, evaluateAtID_vec);
    torch::Tensor widths_tensor = torch::from_blob(boundaries.data(), {(long)boundaries.size()}, torch::kFloat);
    return widths_tensor.clone();
}

torch::Tensor compute_curvature(const torch::Tensor& curveYX, const torch::Tensor& tangents) {
    const CurveYX& curve = tensor_to_curve(curveYX);
    PointList tangents_vec;
    tensor_to_pointList(tangents, tangents_vec);
    auto const& contiguousCurvesStartEnd = split_contiguous_curves(curve);

    torch::Tensor curvatures_tensor = torch::empty({(long)curve.size()}, torch::kFloat);

    for (auto const& [start, end] : contiguousCurvesStartEnd) {
        auto const& curvatures = tangents_to_curvature(tangents_vec, 5, start, end);

        for (std::size_t i = start; i < end; i++) curvatures_tensor[i] = curvatures[i - start];
    }

    return curvatures_tensor;
}

torch::Tensor find_inflections_points(const torch::Tensor& curvatures, float K_threshold = 0.05) {
    Scalars curvatures_vec;
    tensor_to_scalars(curvatures, curvatures_vec);
    auto const& inflections = curve_inflections_points(curvatures_vec, K_threshold);
    return vector_to_tensor(inflections);
}

float curve_length(const torch::Tensor& curveYX, std::size_t start = 0, std::size_t end = 0) {
    auto acc = curveYX.accessor<int, 2>();
    std::size_t N = curveYX.size(0);
    if (end > N)
        end = N;
    else if (end == 0)
        end = curveYX.size(0);
    if (start >= end) return 0;

    float length = 0;
    IntPoint prev(acc[start][0], acc[start][1]);
    for (std::size_t i = start + 1; i < end; i++) {
        IntPoint curr(acc[i][0], acc[i][1]);
        length += curr.distance(prev);
        prev = curr;
    }
    return length;
}

std::tuple<torch::Tensor, double, torch::Tensor> fit_bezier_cubic(const torch::Tensor& curveYX,
                                                                  const torch::Tensor& tangents,
                                                                  double bspline_max_error, float tangent_std = 2,
                                                                  std::size_t start = 0, std::size_t end = 0) {
    const CurveYX& curve = tensor_to_curve(curveYX);
    PointList tangents_vec;
    tensor_to_pointList(tangents, tangents_vec);
    if (tangents_vec.empty()) tangents_vec = fast_curve_tangent(curve, gaussianHalfKernel1D(tangent_std));
    auto const& curvatures = tangents_to_curvature(tangents_vec, true, 5, start, end);
    auto const& [bezier, maxError, sqrError, u] = fit_bezier(curve, tangents_vec, bspline_max_error, start, end);
    return {bspline_to_tensor(bezier), maxError, vector_to_tensor(u)};
}

std::tuple<torch::Tensor, double> fit_bspline(const torch::Tensor& curveYX_tensor, const torch::Tensor& tangents_tensor,
                                              const torch::Tensor& curvature_roots_tensor,
                                              std::map<std::string, double> options) {
    // === Parse input tensors ===
    const CurveYX& curve = tensor_to_curve(curveYX_tensor);
    auto const& contiguousCurvesStartEnd = split_contiguous_curves(curve);
    float bspline_targetSqrError = pow(get_if_exists(options, "bspline_target_error", 3.0), 2);
    float ignoreGapsSqr = pow(get_if_exists(options, "ignore_gaps", 2.0), 2);

    PointList tangents;
    tensor_to_vector(tangents_tensor, tangents);
    if (tangents.size() != curve.size()) {
        // If tangents are not provided, compute them
        tangents.clear();
        tangents.reserve(curve.size());
        for (auto const& [start, end] : contiguousCurvesStartEnd) {
            const auto& t = fast_curve_tangent(curve, TANGENT_HALF_GAUSS, start, end);
            tangents.insert(tangents.end(), t.begin(), t.end());
        }
    }

    std::vector<int> curvatureRoots = {-1};  // tensor_to_vector<int>(curvature_roots_tensor);
    if (curvatureRoots.size() == 1 && curvatureRoots[0] == -1) {
        // If curvature roots are not provided, compute them
        curvatureRoots.clear();
        float curv_roots_percentileThreshold = get_if_exists(options, "curvature_roots_percentile_threshold", 0.1);

        for (auto const& [start, end] : contiguousCurvesStartEnd) {
            auto const& curvature = tangents_to_curvature(tangents, true, 5, start, end);
            auto const& curveInflections = curve_inflections_points(curvature, curv_roots_percentileThreshold, start);
            curvatureRoots.insert(curvatureRoots.end(), curveInflections.begin(), curveInflections.end());
        }
    }

    // === Compute bspline split candidates ===
    // Candidates are either curvatures roots or small gap in the curve
    std::list<SizePair> curveSections;
    std::vector<std::size_t> nodeCandidates;
    nodeCandidates.reserve(curvatureRoots.size() + contiguousCurvesStartEnd.size());
    std::size_t prevStart = 0, prevEnd = 0;
    auto itRoots = curvatureRoots.cbegin();

    for (auto const& [start, end] : contiguousCurvesStartEnd) {
        if (start != 0) {
            if ((curve[start] - curve[prevEnd]).squaredNorm() > ignoreGapsSqr) {
                // If the gap between two curves is larger than the ignoreGapsSqr, we create a new section
                curveSections.push_back({prevStart, prevEnd});
                prevStart = start;
            } else {
                // Otherwise extend the section and add the boundaries as a split candidates
                nodeCandidates.push_back(prevEnd);
                nodeCandidates.push_back(start);
            }
        }
        prevEnd = end;

        while (itRoots != curvatureRoots.cend() && static_cast<std::size_t>(*itRoots) < end) {
            nodeCandidates.push_back(*itRoots);
            itRoots++;
        }
    }
    curveSections.push_back({prevStart, prevEnd});

    // === Compute BSpline ===
    double maxError = 0;
    BSpline bspline;
    for (auto const& [start, end] : curveSections) {
        auto const& [bspline_curve, error] =
            bspline_regression(curve, tangents, nodeCandidates, bspline_targetSqrError, start, end);
        bspline.insert(bspline.end(), bspline_curve.begin(), bspline_curve.end());
        if (maxError < error) maxError = error;
    }

    return {bspline_to_tensor(bspline), maxError};
}

std::tuple<torch::Tensor, torch::Tensor> discretize_bspline(const torch::Tensor& bspline_tensor, float flatness) {
    const BSpline& bspline = tensor_to_bspline(bspline_tensor);
    const auto& B = bspline.size();

    std::vector<torch::Tensor> discreteCurve(B);
    std::vector<torch::Tensor> discreteU(B);

#pragma omp parallel for schedule(dynamic)
    for (std::size_t b = 0; b < B; b++) {
        const auto& [points, us] = discretizeBezier(bspline[b], flatness);
        discreteCurve[b] = vector_to_tensor(points, 0, b == B - 1 ? points.size() : points.size() - 1);
        discreteU[b] = vector_to_tensor(us, 0, b == B - 1 ? us.size() : us.size() - 1) + b;
    }

    return {torch::cat(discreteCurve, 0), torch::cat(discreteU, 0)};
}

torch::Tensor discretize_line(const std::array<int, 2>& p0, const std::array<int, 2>& p1) {
    auto line = Line(p0, p1);
    std::vector<IntPoint> linePoints;
    linePoints.reserve(line.length());
    for (auto const& p : Line(p0, p1)) linePoints.push_back(p);
    return vector_to_tensor(linePoints);
}

std::list<std::size_t> discontiguous_index(const torch::Tensor& curveYX) {
    const CurveYX& curve = tensor_to_curve(curveYX);
    auto const& contiguousCurvesStartEnd = split_contiguous_curves(curve);

    if (contiguousCurvesStartEnd.size() <= 1) return {};

    std::list<std::size_t> discontiguousIndices;
    auto it = std::next(contiguousCurvesStartEnd.cbegin(), 1);
    for (; it != contiguousCurvesStartEnd.end(); ++it) discontiguousIndices.push_back(it->front());

    return discontiguousIndices;
}

std::vector<torch::Tensor> compute_intercepts(const std::vector<torch::Tensor>& branchCurvesTensor,
                                              const torch::Tensor& branchListTensor, const torch::Tensor& nodesYXTensor,
                                              const torch::Tensor& startsTensor, const torch::Tensor& dirsTensor,
                                              float maxDist, float startMaxAngle, float endMaxAngle, float minSnapDist,
                                              float maxSnapDist, float maxSnapAngle, bool interpolateCurves = true) {
    std::vector<CurveYX> branchCurves;
    tensors_to_curves(branchCurvesTensor, branchCurves);
    std::vector<IntPair> branchList;
    tensor_to_vectorIntPair(branchListTensor, branchList);
    const GraphAdjList& graph = edge_list_to_adjlist(branchList);
    const std::vector<IntPoint>& nodesYX = tensor_to_curve(nodesYXTensor);
    const std::vector<IntPoint>& starts = tensor_to_curve(startsTensor);
    PointList dirs;
    tensor_to_pointList(dirsTensor, dirs);

    const auto& interceptPoints =
        intercept_curves(branchCurves, branchList, graph, nodesYX, starts, dirs, maxDist * maxDist,
                         cos(deg2rad(startMaxAngle)), cos(deg2rad(endMaxAngle)), minSnapDist * minSnapDist,
                         maxSnapDist * maxSnapDist, cos(deg2rad(maxSnapAngle)), interpolateCurves);

    std::vector<torch::Tensor> interceptTensors;
    interceptTensors.reserve(nodesYX.size());

    for (const auto& points : interceptPoints) {
        torch::Tensor interceptTensor = torch::empty({static_cast<int>(points.size()), 4}, torch::kInt);
        auto acc = interceptTensor.accessor<int, 2>();

        std::size_t i = 0;
        for (const auto& p : points) {
            acc[i][0] = p.curveID;
            acc[i][1] = p.posInCurve;
            acc[i][2] = p.point.y;
            acc[i][3] = p.point.x;
            i++;
        }
        interceptTensors.push_back(interceptTensor);
    }

    return interceptTensors;
}

torch::Tensor drawLine(std::array<int, 2> tip, std::array<float, 2> direction, int length) {
    auto scene = torch::zeros({512, 512}, torch::kInt);
    auto sceneAcc = scene.accessor<int, 2>();
    auto ray = RayIterator(IntPoint(tip[0], tip[1]), Point(direction[0], direction[1]));
    while (ray.step() < length) {
        auto const& p = *ray;
        if (!p.is_inside(512, 512)) break;
        sceneAcc[p.y][p.x] += 1;
        ++ray;
    }
    return scene;
}

void drawLines(const torch::Tensor& p0, const torch::Tensor& p1, torch::Tensor& out) {
    TORCH_CHECK_VALUE(p0.size(0) == p1.size(0), "p0 and p1 must have the same number of rows.");
    TORCH_CHECK_VALUE(p0.ndimension() == 2 && p0.size(1) == 2, "p0 and p1 must have 2 columns.");
    auto const& p0_acc = p0.accessor<int, 2>();
    auto const& p1_acc = p1.accessor<int, 2>();
    const std::size_t N = p0.size(0);

    TORCH_CHECK_VALUE(out.ndimension() == 2, "out must be a 2D tensor.");
    TORCH_CHECK_VALUE(out.dtype() == torch::kBool, "out must be a boolean tensor.");
    auto out_acc = out.accessor<bool, 2>();
    const IntPoint max_shape(out.size(1), out.size(0));

#pragma omp parallel for
    for (std::size_t i = 0; i < N; i++) {
        for (const auto& p : Line({p0_acc[i][0], p0_acc[i][1]}, {p1_acc[i][0], p1_acc[i][1]})) {
            if (p.is_inside(max_shape.x, max_shape.y)) out_acc[p.y][p.x] = true;
        }
    }
}

torch::Tensor drawCone(std::array<int, 2> tip, std::array<float, 2> direction, float angle, int length) {
    auto scene = torch::zeros({512, 512}, torch::kInt);
    auto sceneAcc = scene.accessor<int, 2>();
    auto coneIter = ConeIterator(IntPoint(tip[0], tip[1]), Point(direction[0], direction[1]), angle);
    while (true) {
        auto const& p = ++coneIter;
        if (!p.is_inside(512, 512) || coneIter.height() >= length) break;
        sceneAcc[p.y][p.x] += 1;
    }
    return scene;
}

torch::Tensor drawTriangle(std::array<int, 2> v0, std::array<int, 2> v1, std::array<int, 2> v2) {
    auto scene = torch::zeros({30, 30}, torch::kFloat);
    auto sceneAcc = scene.accessor<float, 2>();
    auto triangleIter = TriangleIterator(v0, v1, v2);
    // Draw the triangle edges
    while (!triangleIter.finished()) {
        auto const& p = triangleIter.point();
        if (!p.is_inside(30, 30)) break;
        sceneAcc[p.y][p.x] += 1.0 + triangleIter.relativeHeight();

        ++triangleIter;  // Move to the next point in the triangle
    }

    return scene;
}

/**************************************************************************************
 *             === UTILS ===
 **************************************************************************************/
void first_index_of(const torch::Tensor& tensor, const torch::Tensor& elements, torch::Tensor& out) {
    auto const& tensor_acc = tensor.accessor<int, 1>();
    const int N = tensor_acc.size(0);

    auto const& ele_acc = elements.accessor<int, 1>();
    const int E = ele_acc.size(0);
    std::list<IntPair> ele_list;
    for (int i = 0; i < E; i++) ele_list.push_back({i, ele_acc[i]});

    auto out_acc = out.accessor<int, 1>();
    TORCH_CHECK_VALUE(out_acc.size(0) == E, "The output tensor must have the same number of rows as the elements.");

    for (int i = 0; i < N; i++) {
        const auto& v = tensor_acc[i];
        auto it = ele_list.begin();
        const auto it_end = ele_list.end();
        while (it != it_end) {
            const int e_value = it->at(1);
            if (e_value == v) {
                out_acc[it->at(0)] = i;
                it = ele_list.erase(it);
                if (ele_list.empty()) return;
            } else
                it++;
        }
    }

    for (auto e : ele_list) out_acc[e[0]] = -1;
}

void first_two_index_of(const torch::Tensor& tensor, const torch::Tensor& elements, torch::Tensor& out) {
    auto const& tensor_acc = tensor.accessor<int, 1>();
    const int N = tensor_acc.size(0);
    auto const& ele_acc = elements.accessor<int, 1>();
    const int E = ele_acc.size(0);
    auto out_acc = out.accessor<int, 2>();

    TORCH_CHECK_VALUE(out_acc.size(1) == 2, "The output tensor must have 2 columns.");
    TORCH_CHECK_VALUE(out_acc.size(0) == E, "The output tensor must have the same number of rows as the elements.");

    std::vector<bool> first_found(E, false);
    std::list<IntPair> elements_left;
    for (int i = 0; i < E; i++) elements_left.push_back({i, ele_acc[i]});

    for (int i = 0; i < N; i++) {
        const auto& v = tensor_acc[i];

        auto it = elements_left.begin();
        const auto it_end = elements_left.end();
        while (it != it_end) {
            const int e_value = it->at(1);
            if (e_value == v) {
                const int e = it->at(0);
                if (!first_found[e]) {
                    first_found[e] = true;
                    out_acc[e][0] = i;
                } else {
                    out_acc[e][1] = i;
                    it = elements_left.erase(it);
                    if (elements_left.empty())
                        return;
                    else
                        continue;
                }
            }
            it++;
        }
    }

    for (int e = 0; e < E; e++) {
        if (!first_found[e]) out_acc[e][0] = -1;
    }
    for (auto e : elements_left) out_acc[e[0]][1] = -1;
}

std::vector<torch::Tensor> split_by(const torch::Tensor& tensor, const torch::Tensor& keys, int N = -1) {
    auto const& key_acc = keys.accessor<int, 1>();
    auto const& value_acc = tensor.accessor<int, 1>();
    if (N == -1) N = keys.max().item<int>() + 1;

    std::vector<std::list<uint64_t>> out(N);

    for (int i = 0; i < keys.size(0); i++) {
        int k = key_acc[i];
        if (k < 0 || k >= N) continue;
        out[k].push_back(value_acc[i]);
    }

    return vectors_to_tensors(out);
}

void branch_tips_connectivity_matrix(const torch::Tensor& branch_list, int N_nodes, torch::Tensor& out,
                                     bool erase_opposite_tips) {
    auto const& branch_list_acc = branch_list.accessor<int, 2>();
    const int B = branch_list_acc.size(0);
    auto out_acc = out.accessor<bool, 4>();

    TORCH_CHECK_VALUE(out_acc.size(0) == B, "The output tensor shape must by (B, 2, B, 2).");
    TORCH_CHECK_VALUE(out_acc.size(1) == 2, "The output tensor shape must by (B, 2, B, 2).");
    TORCH_CHECK_VALUE(out_acc.size(2) == B, "The output tensor shape must by (B, 2, B, 2).");
    TORCH_CHECK_VALUE(out_acc.size(3) == 2, "The output tensor shape must by (B, 2, B, 2).");

    std::vector<std::list<IntPair>> node_to_branch_tip(N_nodes);
    for (int b = 0; b < B; b++) {
        node_to_branch_tip[branch_list_acc[b][0]].push_back({b, 0});
        node_to_branch_tip[branch_list_acc[b][1]].push_back({b, 1});
    }

#pragma omp parallel for
    for (const auto& node : node_to_branch_tip) {
        for (auto it1 = node.cbegin(); it1 != node.cend(); ++it1) {
            const auto& [b1, t1] = *it1;
            for (auto it2 = std::next(it1); it2 != node.cend(); ++it2) {
                const auto& [b2, t2] = *it2;
                out_acc[b1][t1][b2][t2] = true;
                out_acc[b2][t2][b1][t1] = true;
            }
        }
    }

    if (!erase_opposite_tips) return;

#pragma omp parallel for
    for (auto& node : node_to_branch_tip) {
        // Separate self loop branches
        std::list<int> self_loops;
        for (auto it = node.begin(); it != node.end();) {
            if (std::next(it) != node.end() && it->at(0) == std::next(it)->at(0)) {
                it = node.erase(it, std::next(it, 2));
                self_loops.push_back(it->at(0));
            } else
                ++it;
        }
        // Erase opposite tips connections
        for (auto it1 = node.begin(); it1 != node.end(); ++it1) {
            const auto& [b1, t1] = *it1;
            for (auto it2 = std::next(it1); it2 != node.cend(); ++it2) {
                const auto& [b2, t2] = *it2;
                out_acc[b1][t1][b2][1 - t2] = false;
                out_acc[b2][1 - t2][b1][t1] = false;

                out_acc[b1][1 - t1][b2][t2] = false;
                out_acc[b2][t2][b1][1 - t1] = false;
            }

            for (const auto& b2 : self_loops) {
                for (int t2 = 0; t2 < 2; t2++) {
                    out_acc[b1][1 - t1][b2][t2] = false;
                    out_acc[b2][t2][b1][1 - t1] = false;
                }
            }
        }
    }
}

torch::Tensor terminal_tips(const torch::Tensor& branch_list, std::size_t N_nodes,
                            const torch::Tensor& branch_subgraph) {
    TORCH_CHECK_VALUE(branch_list.ndimension() == 2, "The branch_list tensor must have shape (B, 2).");
    TORCH_CHECK_VALUE(branch_list.size(1) == 2, "The branch_list tensor must have shape (B, 2).");
    auto B = branch_list.size(0);

    if (branch_subgraph.numel() == 0) {
        // If no subgraph ids are provided, consider all branches belong to the same subgraph
        std::vector<IntPair> branch_list_vec;
        tensor_to_vectorIntPair(branch_list, branch_list_vec);
        const auto& tips = terminal_nodes(branch_list_vec, N_nodes);
        return vector_to_tensor(tips);
    }

    TORCH_CHECK_VALUE(branch_subgraph.ndimension() == 2, "The branch_subgraph tensor must have shape (B).");
    TORCH_CHECK_VALUE(branch_subgraph.size(0) == B, "The branch_subgraph tensor must have shape (B).");
    TORCH_CHECK_VALUE(branch_subgraph.dtype() == torch::kBool, "The branch_subgraph tensor must be boolean.");
    auto n_subgraphs = branch_subgraph.size(1);
    auto const& branch_subgraph_acc = branch_subgraph.accessor<bool, 2>();
    auto const& branch_list_acc = branch_list.accessor<int, 2>();

    std::vector<std::vector<IntPair>> subgraph_branch_list(n_subgraphs);
    std::vector<std::vector<std::size_t>> subgraph_branch_lookup(n_subgraphs);
    for (auto& v : subgraph_branch_list) v.reserve(B);

    for (int64_t b = 0; b < B; b++) {
        for (int64_t s = 0; s < n_subgraphs; s++) {
            if (branch_subgraph_acc[b][s]) {
                subgraph_branch_list[s].emplace_back(std::array<int, 2>{branch_list_acc[b][0], branch_list_acc[b][1]});
                subgraph_branch_lookup[s].emplace_back(b);
            }
        }
    }
    // Process each subgraph separately
    std::vector<std::array<bool, 2>> tips_mask(B, {false, false});
    for (int s = 0; s < (int)n_subgraphs; s++) {
        for (const auto& tip : terminal_nodes(subgraph_branch_list[s], N_nodes))
            tips_mask[subgraph_branch_lookup[s][tip[1]]][tip[2]] = true;
    }
    // Recompose tips tensor from the tips mask
    std::vector<std::array<int, 3>> tips;
    tips.reserve(B * 2);
    for (int b = 0; b < (int)tips_mask.size(); b++) {
        for (int tip = 0; tip < 2; tip++) {
            if (tips_mask[b][tip]) tips.emplace_back(std::array<int, 3>{branch_list_acc[b][tip], b, tip});
        }
    }
    return vector_to_tensor(tips);
}

void facing_tips(const torch::Tensor& tips_yx, const torch::Tensor& tips_tan, float max_distance, float max_angle,
                 float tan_max_angle, float tan_to_hyp_max_angle, float pos_tolerance, const torch::Tensor& out) {
    auto const& tips_yx_acc = tips_yx.accessor<double, 3>();
    auto const& tips_tan_acc = tips_tan.accessor<double, 3>();
    const int B = tips_yx_acc.size(0);
    auto out_acc = out.accessor<bool, 4>();

    TORCH_CHECK_VALUE(tips_yx_acc.size(1) == 2, "The tips_yx tensor must have shape (B, 2, 2).");
    TORCH_CHECK_VALUE(tips_yx_acc.size(2) == 2, "The tips_yx tensor must have shape (B, 2, 2).");
    TORCH_CHECK_VALUE(tips_tan_acc.size(0) == B, "The tips_tan tensor must have shape (B, 2, 2).");
    TORCH_CHECK_VALUE(tips_tan_acc.size(1) == 2, "The tips_tan tensor must have shape (B, 2, 2).");
    TORCH_CHECK_VALUE(tips_tan_acc.size(2) == 2, "The tips_tan tensor must have shape (B, 2, 2).");
    TORCH_CHECK_VALUE(out_acc.size(0) == B, "The output tensor shape must by (B, 2, B, 2).");
    TORCH_CHECK_VALUE(out_acc.size(1) == 2, "The output tensor shape must by (B, 2, B, 2).");
    TORCH_CHECK_VALUE(out_acc.size(2) == B, "The output tensor shape must by (B, 2, B, 2).");
    TORCH_CHECK_VALUE(out_acc.size(3) == 2, "The output tensor shape must by (B, 2, B, 2).");

    float min_cos = cos(deg2rad(max_angle)), min_tan_cos = cos(deg2rad(tan_max_angle));
    float min_tan_to_hyp_cos = cos(deg2rad(tan_to_hyp_max_angle));
    float sqr_max_dist = max_distance * max_distance, sqr_pos_tolerance = pos_tolerance * pos_tolerance;

    for (int b0 = 0; b0 < B; b0++) {
        for (int tip0 = 0; tip0 < 2; tip0++) {
            Point p0(tips_yx_acc[b0][tip0]), t0(tips_tan_acc[b0][tip0]);

            for (int b1 = b0 + 1; b1 < B; b1++) {
                for (int tip1 = 0; tip1 < 2; tip1++) {
                    Point p1(tips_yx_acc[b1][tip1]);

                    // Distance check
                    float sqr_dist = (p1 - p0).squaredNorm();
                    if (sqr_dist > sqr_max_dist) continue;

                    // Facing tangent check
                    Point t1(tips_tan_acc[b1][tip1]);
                    if (t1.dot(-t0) < min_tan_cos) continue;

                    Point t_hyp = (p1 - p0).normalize();
                    if (t_hyp.dot(-t0) < min_tan_to_hyp_cos || t_hyp.dot(t1) < min_tan_to_hyp_cos) continue;

                    // Proximity or ...
                    if (sqr_dist > sqr_pos_tolerance) {
                        // ... inside cone check
                        auto inside_cone = [&](const Point& p, const Point& t, const Point& other_p) {
                            const Point& apex = p + t * pos_tolerance;
                            return (apex - other_p).normalize().dot(t) >= min_cos;
                        };
                        if (!inside_cone(p0, t0, p1) && !inside_cone(p1, t1, p0)) continue;
                    }

                    out_acc[b0][tip0][b1][tip1] = true;
                    out_acc[b1][tip1][b0][tip0] = true;
                }
            }
        }
    }
}

/**************************************************************************************
 *             === PYBIND11 BINDINGS ===
 **************************************************************************************/
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("parse_skeleton", &parse_skeleton, "Parse a skeleton to a graph.");
    m.def("parse_skeleton_with_cleanup", &parse_skeleton_with_cleanup, "Parse a skeleton to a graph with cleanup.");
    m.def("extract_branches_geometry", &extract_branches_geometry_from_curves,
          "Extract geometry information from a vessel graph.");
    m.def("extract_branches_geometry_from_skeleton", &extract_branches_geometry_from_skeleton,
          "Extract geometry information from a vessel graph.");
    m.def("track_branches", &track_branches_to_torch, "Track the orientation of branches in a vessel graph.");
    m.def("fast_curve_tangent", &fast_curve_tangent_torch, "Evaluate the tangent of a curve.");
    m.def("fast_branch_boundaries", &fast_branch_boundaries_torch, "Evaluate the boundaries of a branch.");
    m.def("fast_branch_calibre", &fast_branch_calibre_torch, "Evaluate the width of a branch.");
    m.def("curve_curvature", &compute_curvature, "Evaluate the curvature of a curve.");
    m.def("find_inflections_points", &find_inflections_points, "Find the inflection points of a curve.");
    m.def("curve_length", &curve_length, "Compute the length of a curve.");
    m.def("fit_bezier_cubic", &fit_bezier_cubic, "Fit a cubic bezier curve to a set of points.");
    m.def("fit_bspline", &fit_bspline, "Fit a B-Spline curve to a set of points.");
    m.def("discretize_bspline", &discretize_bspline, "Discretize a B-Spline curve.");
    m.def("discretize_line", &discretize_line, "Discretize a line.");
    m.def("discontiguous_index", &discontiguous_index, "Find the indices of discontiguous segments in a curve.");
    m.def("compute_intercepts", &compute_intercepts, "Compute the intercepts of a set of curves.");
    m.def("drawCone", &drawCone, "Draw a cone in a 2D image.");
    m.def("drawLine", &drawLine, "Draw a line in a 2D image.");
    m.def("drawLines", &drawLines, "Draw multiple lines in a 2D boolean image.");
    m.def("drawTriangle", &drawTriangle, "Draw a triangle in a 2D image.");

    m.def("first_two_index_of", &first_two_index_of,
          "Find the first and second index of a set of elements in a tensor.");
    m.def("first_index_of", &first_index_of, "Find the first index of a set of elements in a tensor.");
    m.def("split_by", &split_by, "Split a tensor by a set of keys.");
    m.def("branch_tips_connectivity_matrix", &branch_tips_connectivity_matrix,
          "Compute the branch tips connectivity matrix.");
    m.def("facing_tips", &facing_tips, "Find facing branch tips.");
    m.def("terminal_tips", &terminal_tips, "Find terminal branch tips.");

    // === Skeleton.h ===
    m.def("detect_skeleton_nodes", &detect_skeleton_nodes<bool>, "Detect junctions and endpoints in a skeleton.");
    m.def("detect_skeleton_nodes_uint8", &detect_skeleton_nodes<uint8_t>,
          "Detect junctions and endpoints in an uint8 skeleton.");
    m.def("detect_skeleton_nodes_debug", &detect_skeleton_nodes_debug, "Detect junctions and endpoints in a skeleton.");
    m.def("skeletonize", &skeletonize, "Skeletonize a binary image.");
    m.def("skeletonize_av", &skeletonize_av, "Skeletonize a uint8 image of AV labels.");
    m.def("dilate_av_labels", &dilate_av_labels, "Dilate AV labels in a uint8 image.");

    // === Branch.h ===
    m.def("find_branch_endpoints", &find_branch_endpoints, "Find the first and last endpoint of each branch.");
    m.def("find_closest_branches", &find_closest_branches, "Find the closest branches to a set of points.");
    m.def("draw_skeleton_labels", &draw_skeleton_labels, "Draw the branches on a tensor.");
    m.def("branch_connexion_candidates", &branch_connexion_candidates, "Find the closest branches to a set of points.");

    // === EditDistance.h ===
    m.def("shortest_secondary_path", &shortest_secondary_path, "Compute the shortest path between two sets of nodes.");
    m.def("backtrack_edges", &backtrack_edges, "Backtrack the edges in the graph.");

    // === graph_matching.h ===
    m.def("nodes_similarity", &nodes_similarity, "Compute the similarity between two sets of nodes.");

    // === graph.h ===
    m.def("maximum_weighted_independent_set", &maximum_weighted_independent_set,
          "Compute the maximum weighted independent set.");
    m.def("node_accessible_from_root", &node_accessible_from_root, "Compute the nodes accessible from a root node.");

    // === metrics.h ===
    m.def("valid_path_ratio", &valid_path_ratio, "Compute the valid path ratio between two skeletons.");
    m.def("shortest_skeleton_path_length", &shortest_skeleton_path_length,
          "Compute the shortest path length between pixels in a skeleton.");

    // === rasterize_topo.h ===
    m.def("rasterize_topology", &rasterize_topology, "Rasterize the topology of a set of branches.");
    m.def("rasterize_branch", &rasterize_branch, "Rasterize a branch from its curve and boundaries.");
    m.def("drawQuad", &drawQuad, "Draw a quadrilateral in a 2D image.");

    // === disjoint_set.h ===
    m.def("has_cycle", &has_cycle_tensor, "Find cycles in a list of parent.");
    m.def("find_cycles", &find_cycles_tensor, "Find all cycles in a list of parent.");

    // === tree.h ===
    m.def("read_branches_topology", &read_branches_topology, "Read the topology of branches.");
    m.def("optimal_topology", &optimal_topology, "Compute the optimal topology of branches.");
    m.def("tree_distance", &tree_distance, "Compute the distance between nodes of a tree.");
    m.def("tree_connected_components", &tree_connected_components, "Compute the connected components of a tree.");
    m.def("tree_node_rank", &tree_node_rank, "Compute the rank of each node in a tree.");

    // === vector_fields.h ===
    m.def("vec_bilinear_interpolate", &vec_bilinear_interpolate, "Bilinear interpolation of a vector field.");
    m.def("inverse_displacement", &inverse_displacement, "Inverse vector displacement at given sample coordinates.");
    m.def("smooth_binary_mask", &smooth_binary_mask, "Smooth a binary mask with a Gaussian kernel.");
}
