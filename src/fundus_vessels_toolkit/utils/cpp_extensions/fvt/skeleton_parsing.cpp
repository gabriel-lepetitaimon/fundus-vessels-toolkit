#include <optional>

#include "skeleton.h"

/********************************************************************************************
 *                                 DETECT SKELETON NODES *
 *******************************************************************************************/

enum SkeletonRank {
    NONE = 0,
    ENDPOINT_RANK = 1,
    BRANCH_RANK = 2,
    JUNCTION3 = 3,
    JUNCTION4 = 4,
    HOLLOW_CROSS = 5,

    JUNCTION3bis = -3,
    JUNCTION4Square = -4,
};

enum PixelRole {
    BACKGROUND = 0,
    BRANCH = 1,
    NODE = 2,
    ENDPOINT = 3,
};

static const std::vector<PixelRole> RANK_TO_ROLE = {PixelRole::BACKGROUND, PixelRole::ENDPOINT, PixelRole::BRANCH,
                                                    PixelRole::NODE,       PixelRole::NODE,     PixelRole::NODE};

/**
 * @brief Detect junction and endpoints base on neighborhood.
 *
 *
 * @param neighbors Value of the 8 neighbors of the pixel. The top-left neighbor
 * is the most significant bit.
 * @return int 1 if it is an endpoint, 3 or 4 if it is a junction, 2 otherwise.
 */
SkeletonRank detect_skeleton_rank(const bool pixelValue, const uint8_t neighbors) {
    if (!pixelValue) {
        return hit(neighbors, 0b01010101) ? SkeletonRank::HOLLOW_CROSS : SkeletonRank::NONE;
    }

    int n_neighbors = __builtin_popcount(neighbors);

    // -- Simple Endpoints --
    if (n_neighbors <= 1) return SkeletonRank::ENDPOINT_RANK;

    // -- Endpoints and 3-branches junctions --
    for (int s = 0; s < 8; s++) {
        const uint8_t neighbors_rolled = roll_neighbors(neighbors, s);

        // -- Endpoints --
        if (hit_and_miss(neighbors_rolled, 0b01000000, 0b00011111)) return SkeletonRank::ENDPOINT_RANK;

        // -- 3 branches junctions --
        // Y shape
        if (hit(neighbors_rolled, 0b10100100)) {
            if (miss(neighbors_rolled, 0b01010001) || miss(neighbors_rolled, 0b01010010))
                return SkeletonRank::JUNCTION3;
        }

        // T shape
        if (hit_and_miss(neighbors_rolled, 0b00010101, 0b01001010)) return SkeletonRank::JUNCTION3;
    }

    // -- Simple branches --
    if (n_neighbors <= 3) return SkeletonRank::BRANCH_RANK;

    // -- 4-branches junctions --
    if (hit_and_miss(neighbors, 0b10101010, 0b01010101) || hit_and_miss(neighbors, 0b01010101, 0b10101010) ||
        hit(neighbors, 0b00011100))
        return SkeletonRank::JUNCTION4;

    return SkeletonRank::BRANCH_RANK;
}

SkeletonRank detect_skeleton_rank_debug(const bool pixelValue, const uint8_t neighbors) {
    if (!pixelValue) {
        return hit(neighbors, 0b01010101) ? SkeletonRank::HOLLOW_CROSS : SkeletonRank::NONE;
    }

    // -- Single endpoints --
    if (neighbors == 0) return SkeletonRank::ENDPOINT_RANK;

    for (int s = 0; s < 8; s++) {
        const uint8_t neighbors_rolled = roll_neighbors(neighbors, s);

        // -- Endpoints --
        if (hit_and_miss(neighbors_rolled, 0b01000000, 0b00011111)) return SkeletonRank::ENDPOINT_RANK;

        // -- 3 branches junctions --
        // Y shape
        if (hit(neighbors_rolled, 0b10100100)) {
            if (miss(neighbors_rolled, 0b01010001)) return SkeletonRank::JUNCTION3;
            if (miss(neighbors_rolled, 0b01011010)) return SkeletonRank::JUNCTION3bis;
        }

        // T shape
        if (hit_and_miss(neighbors_rolled, 0b00010101, 0b01001010)) return SkeletonRank::JUNCTION3;
    }

    // -- 4 branches junctions --
    if (hit_and_miss(neighbors, 0b10101010, 0b01010101) || hit_and_miss(neighbors, 0b01010101, 0b10101010))
        return SkeletonRank::JUNCTION4;
    if (hit(neighbors, 0b00011100)) return SkeletonRank::JUNCTION4Square;

    return SkeletonRank::BRANCH_RANK;
}

template <typename S>
void fix_hollow_crosses(Tensor2DAcc<int>& parsedSkel, const std::vector<IntPoint>& hollow_crosses,
                        std::vector<IntPoint>& endpoints, bool remove_single_endpoints, torch::Tensor& skeletonNoPad) {
    for (const IntPoint& p : hollow_crosses) {
        for (const PointWithID& n : NEIGHBORHOOD) {  // Decrement neighbors
            if (parsedSkel[p.y + n.y][p.x + n.x] > 0) parsedSkel[p.y + n.y][p.x + n.x]--;
        }
    }

    auto skelNoPad = skeletonNoPad.accessor<S, 2>();
    for (const IntPoint& p : hollow_crosses) {
        // Remove single endpoints around hollow crosses
        S pLabel = skelNoPad[p.y - 1][p.x - 1];
        for (const PointWithID& n : NEIGHBORHOOD) {
            if (parsedSkel[p.y + n.y][p.x + n.x] == SkeletonRank::ENDPOINT_RANK) {
                parsedSkel[p.y + n.y][p.x + n.x] = SkeletonRank::NONE;
                skelNoPad[p.y + n.y - 1][p.x + n.x - 1] = 0;
            }
        }
        // Check if removing the central pixel of the hollow cross disconnect incoming branches ...
        const uint8_t neighbors = get_neighborhood(parsedSkel, p.y, p.x);
        bool usefullCross = false;
        if (__builtin_popcount(neighbors) > 1) {
            for (int s = 0; s < 4; s++) {
                auto const& rolledNeighbors = roll_neighbors(neighbors, s * 2);
                if (hit_and_miss(rolledNeighbors, 0b00010000, 0b01101100) ||
                    hit_and_miss(rolledNeighbors, 0b00100000, 0b01010000)) {
                    usefullCross = true;
                    break;
                }
            }
        }
        if (!usefullCross) {  // ... if not remove it
            parsedSkel[p.y][p.x] = SkeletonRank::NONE;
            skelNoPad[p.y - 1][p.x - 1] = 0;
        } else {  // ... otherwise compute its rank
            SkeletonRank rank = detect_skeleton_rank(true, neighbors);
            parsedSkel[p.y][p.x] = rank;
            if (rank > 0) skelNoPad[p.y - 1][p.x - 1] = pLabel;
            if (remove_single_endpoints && rank == SkeletonRank::ENDPOINT_RANK) endpoints.push_back(p);
        }

        // Detect skeleton rank again on the hollow crosses neighbors
        for (auto n : NEIGHBORHOOD) {
            const IntPoint n_p = p + n;
            if (parsedSkel[n_p.y][n_p.x] >= SkeletonRank::BRANCH_RANK) {
                const uint8_t n_neighbors = get_neighborhood(parsedSkel, n_p.y, n_p.x);
                SkeletonRank rank = detect_skeleton_rank(true, n_neighbors);
                parsedSkel[n_p.y][n_p.x] = rank;
                if (rank > 0) skelNoPad[n_p.y - 1][n_p.x - 1] = pLabel;
                if (remove_single_endpoints && rank == SkeletonRank::ENDPOINT_RANK) endpoints.push_back(n_p);
            }
        }
    }
}
template void fix_hollow_crosses<bool>(Tensor2DAcc<int>& parsedSkel, const std::vector<IntPoint>& hollow_crosses,
                                       std::vector<IntPoint>& endpoints, bool remove_single_endpoints,
                                       torch::Tensor& skeletonNoPad);
template void fix_hollow_crosses<uint8_t>(Tensor2DAcc<int>& parsedSkel, const std::vector<IntPoint>& hollow_crosses,
                                          std::vector<IntPoint>& endpoints, bool remove_single_endpoints,
                                          torch::Tensor& skeletonNoPad);

/**
 * @brief Fix the skeleton of a binary image.
 *
 * @param skeleton Binary 2d image representing the skeleton.
 * @param fix_hollow If true, fill the hollow crosses of the skeleton.
 * @param remove_single_endpoints If true, remove terminal branches made of a
 * single point.
 * @return torch::Tensor The fix skeleton were endpoints are set to 1, junctions
 * are set to 2 or 3 and the rest of the skeleton is set to 2.
 *
 */
template <typename S>
torch::Tensor detect_skeleton_nodes(torch::Tensor skeletonTensor, bool fix_hollow, bool remove_single_endpoints,
                                    bool return_skeleton_rank) {
    auto skelNoPad = skeletonTensor.accessor<S, 2>();
    auto skeleton = torch::constant_pad_nd(skeletonTensor, {1, 1, 1, 1}, 0);
    auto skel = skeleton.accessor<S, 2>();
    int H = skeleton.size(0), W = skeleton.size(1);

    torch::Tensor parsed_skeleton = torch::zeros_like(skeleton, torch::kInt);
    auto parsed_accessor = parsed_skeleton.accessor<int, 2>();

    std::vector<IntPoint> hollow_crosses;
    std::vector<IntPoint> endpoints;

#pragma omp parallel for collapse(2) reduction(merge : endpoints, hollow_crosses)
    for (int y = 1; y < H - 1; y++) {
        for (int x = 1; x < W - 1; x++) {
            if (!fix_hollow && skel[y][x] == 0) continue;  // Skip background pixels if not fixing hollow crosses
            const uint8_t neighbors = get_neighborhood(skel, y, x);
            const SkeletonRank point = detect_skeleton_rank((bool)skel[y][x], neighbors);
            if (point == SkeletonRank::NONE) continue;
            if (point == SkeletonRank::HOLLOW_CROSS) {
                if (fix_hollow) {
                    const auto top = skel[y - 1][x];
                    if (top == skel[y][x - 1] && top == skel[y][x + 1] && top == skel[y + 1][x]) {
                        hollow_crosses.push_back({y, x});
                        skelNoPad[y - 1][x - 1] = top;
                    } else
                        continue;  // Not a hollow cross, just a cross with a missing pixel
                }
            } else if (point == SkeletonRank::ENDPOINT_RANK) {
                if (remove_single_endpoints) endpoints.push_back({y, x});
            } else if (point == SkeletonRank::BRANCH_RANK) {
                const auto p = skel[y][x];
                if (((neighbors & 0b10000000) && skel[y - 1][x - 1] != p) ||
                    ((neighbors & 0b01000000) && skel[y - 1][x] != p) ||
                    ((neighbors & 0b00100000) && skel[y - 1][x + 1] != p) ||
                    ((neighbors & 0b00010000) && skel[y][x + 1] != p) ||
                    ((neighbors & 0b00001000) && skel[y + 1][x + 1] != p) ||
                    ((neighbors & 0b00000100) && skel[y + 1][x] != p) ||
                    ((neighbors & 0b00000010) && skel[y + 1][x - 1] != p) ||
                    ((neighbors & 0b00000001) && skel[y][x - 1] != p)) {
                    parsed_accessor[y][x] = SkeletonRank::ENDPOINT_RANK;
                    continue;
                }
            }

            parsed_accessor[y][x] = point;
        }
    }

    // Fix Hollow Cross
    if (fix_hollow)
        fix_hollow_crosses<S>(parsed_accessor, hollow_crosses, endpoints, remove_single_endpoints, skeletonTensor);

// Remove single endpoints
#pragma omp parallel for
    for (const IntPoint& p : endpoints) {
        bool singleEndpoint = true;
        for (const PointWithID& n : NEIGHBORHOOD) {
            int n_rank = parsed_accessor[p.y + n.y][p.x + n.x];
            if (n_rank >= SkeletonRank::JUNCTION3) {
                parsed_accessor[p.y + n.y][p.x + n.x] = n_rank - 1;
                singleEndpoint = true;
                break;
            } else if (n_rank > SkeletonRank::ENDPOINT_RANK) {
                singleEndpoint = false;
                break;
            }
        }
        if (singleEndpoint) {
            parsed_accessor[p.y][p.x] = SkeletonRank::NONE;
            skelNoPad[p.y - 1][p.x - 1] = 0;
        }
    }

    if (!return_skeleton_rank) {
        // Set pixel role for branches
#pragma omp parallel for collapse(2)
        for (int y = 1; y < H - 1; y++) {
            for (int x = 1; x < W - 1; x++) {
                auto& rank = parsed_accessor[y][x];
                if (rank != SkeletonRank::NONE) rank = RANK_TO_ROLE[rank];
            }
        }
    }

    return parsed_skeleton.index({torch::indexing::Slice(1, -1), torch::indexing::Slice(1, -1)});
}
template torch::Tensor detect_skeleton_nodes<bool>(torch::Tensor, bool, bool, bool);
template torch::Tensor detect_skeleton_nodes<uint8_t>(torch::Tensor, bool, bool, bool);

torch::Tensor detect_skeleton_nodes_debug(torch::Tensor skeleton) {
    skeleton = torch::constant_pad_nd(skeleton, {1, 1, 1, 1}, 0);
    auto skeleton_accessor = skeleton.accessor<bool, 2>();
    int H = skeleton.size(0), W = skeleton.size(1);

    torch::Tensor parsed_skeleton = torch::zeros_like(skeleton, torch::kInt);
    auto parsed_accessor = parsed_skeleton.accessor<int, 2>();

#pragma omp parallel for collapse(2)
    for (int y = 1; y < H - 1; y++) {
        for (int x = 1; x < W - 1; x++) {
            const uint8_t neighbors = get_neighborhood(skeleton_accessor, y, x);
            parsed_accessor[y][x] = detect_skeleton_rank_debug((bool)skeleton_accessor[y][x], neighbors);
        }
    }

    return parsed_skeleton.index({torch::indexing::Slice(1, -1), torch::indexing::Slice(1, -1)});
}

/********************************************************************************************
 *                                      SKELETON PARSING *
 *******************************************************************************************/

inline bool is_node(int pixelRole) { return pixelRole >= PixelRole::NODE; }

/**
 * @brief Track the next neighbors of a pixel in a skeleton.
 *
 * @param skeleton 2d image representing the skeleton with identified junctions
 * and branches.
 * @param current Coordinates of the pixel.
 * @param ignore_neighbor Id of the neighbor to ignore.
 * @param ignore_branches_close_to_node If true, ignore branches close to a
 * node.
 * @return std::pair<std::vector<PointWithID>, std::vector<PointWithID>>
 *     - The coordinates of neighbor nodes.
 *     - The coordinates of neighbor branches.
 */
std::pair<std::vector<IntPoint>, std::vector<PointWithID>> get_node_neighbors(
    Tensor2DAcc<int> skeleton, IntPoint current, IntPoint shape, const Tensor2DAcc<uint8_t>* labelMap = nullptr) {
    std::vector<IntPoint> nodes;
    std::vector<PointWithID> branches;
    std::array<bool, 8> _is_node = {false, false, false, false, false, false, false, false};

    const uint8_t pLabel = labelMap ? (*labelMap)[current.y][current.x] : 0b11111111;

    for (auto it = CLOSE_NEIGHBORHOOD.begin(); it != CLOSE_NEIGHBORHOOD.end(); ++it) {
        const IntPoint n = *it + current;
        int n_id = it->id;

        if (!n.is_inside(shape)) continue;
        int pixelRole = skeleton[n.y][n.x];
        if (pixelRole == PixelRole::BACKGROUND) continue;
        if (labelMap && !(pLabel & (*labelMap)[n.y][n.x])) continue;

        if (is_node(pixelRole)) {
            nodes.push_back({n.y, n.x});
            _is_node[n_id] = true;
        } else if (!_is_node[prev_neighbor_id(n_id)] && !_is_node[next_neighbor_id(n_id)]) {
            branches.push_back({n.y, n.x, n_id});
        }
    }

    return {nodes, branches};
}

/**
 * @brief Track the next neighbors of a pixel in a skeleton.
 *
 * @param skeleton 2d image representing the skeleton with identified junctions
 * and branches.
 * @param current Coordinates of the pixel.
 * @param ignore_neighbor Id of the neighbor to ignore.
 * @param ignore_branches_close_to_node If true, ignore branches close to a
 * node.
 * @return std::pair<std::vector<PointWithID>, std::vector<PointWithID>>
 *     - The coordinates of neighbor nodes.
 *     - The coordinates of neighbor branches.
 */
std::pair<PointWithID, int> track_branch_neighbors(Tensor2DAcc<int> skeleton, PointWithID current, IntPoint shape,
                                                   const Tensor2DAcc<uint8_t>* labelMap = nullptr) {
    PointWithID nextBranchPoint = {current.y, current.x, -1};
    const uint8_t pLabel = labelMap ? (*labelMap)[current.y][current.x] : 0;

    for (const int& n_id : TRACK_NEXT_NEIGHBORS[current.id]) {
        const IntPoint n = NEIGHBORHOOD[n_id] + current;
        if (!n.is_inside(shape)) continue;
        if (labelMap && pLabel != (*labelMap)[n.y][n.x]) continue;

        int pixelRole = skeleton[n.y][n.x];
        if (is_node(pixelRole)) {
            return {{n.y, n.x, n_id}, pixelRole};
        } else if (nextBranchPoint.id == -1 && pixelRole == PixelRole::BRANCH) {
            nextBranchPoint = {n.y, n.x, n_id};
        }
    }
    if (nextBranchPoint.id == -1)
        return {nextBranchPoint, PixelRole::BACKGROUND};
    else
        return {nextBranchPoint, PixelRole::BRANCH};
}

/**
 * @brief Parse a skeleton image into a graph of branches and nodes.
 *
 * @param skeleton 2d image representing the skeleton with identified junctions
 * and branches.
 *
 * @return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
 * torch::Tensor>
 *     - The labeled map of branches and nodes
 *     - The coordinates of the nodes
 *     - The edge list. Each edge is composed of the id of the two nodes and the
 * id of the branch connecting them.
 */
std::tuple<EdgeList, std::vector<CurveYX>, std::vector<IntPoint>> parse_skeleton_to_graph(
    torch::Tensor& skeletonMap, const torch::Tensor& labelMap) {
    // Check if AV labels are provided
    const bool has_label = labelMap.numel() > 0;
    if (has_label) {
        TORCH_CHECK_VALUE(labelMap.dim() == 2 && labelMap.sizes() == skeletonMap.sizes(),
                          "skeletonLabelMap must have the same 2D shape as skeletonMap.");
        TORCH_CHECK_VALUE(labelMap.scalar_type() == torch::kUInt8, "skeletonLabelMap must be a uint8 tensor.");
    }
    // The skeletonMap will be modified with the labelled skeleton.
    auto const& skeleton = skeletonMap.clone();
    auto skel_acc = skeleton.accessor<int, 2>();
    auto branch_id_acc = skeletonMap.accessor<int, 2>();

    // Initialize the optional accessor for the skeletonLabelMap if it exists
    auto label_acc_opt =
        has_label ? std::optional<Tensor2DAcc<uint8_t>>(labelMap.accessor<uint8_t, 2>()) : std::nullopt;
    const Tensor2DAcc<uint8_t>* label_acc = label_acc_opt ? &(*label_acc_opt) : nullptr;

    IntPoint shape = {(int)skeletonMap.size(0), (int)skeletonMap.size(1)};
    std::vector<CurveYX> branches_curves;
    std::vector<PointWithID> nodes;
    int nNodes = 0;

// -- Search junctions and endpoints --
#pragma omp parallel for collapse(2) reduction(merge : nodes)
    for (int y = 0; y < shape.y - 0; y++) {
        for (int x = 0; x < shape.x - 0; x++) {
            const int pixelRole = skel_acc[y][x];
            // Erase skeleton from the skeletonMap for later annotations
            if (pixelRole == PixelRole::BACKGROUND) continue;
            if (pixelRole == PixelRole::BRANCH) {
                branch_id_acc[y][x] = 0;
                continue;
            }

            int node_id;
#pragma omp atomic capture
            {
                node_id = nNodes;
                nNodes++;
            }
            // Junctions
            nodes.push_back({y, x, node_id});
            branch_id_acc[y][x] = -node_id - 1;
        }
    }

    // -- Search branches --
    // int nBranches = 0;
    EdgeList edge_list;
    edge_list.reserve(nNodes);
    std::vector<IntPoint> nodes_coordinates(nNodes);

    for (const PointWithID& node : nodes) {
        // Save node coordinates
        nodes_coordinates[node.id] = node;

        // -- Find next nodes and branches --
        auto const& [next_nodes, next_branches] = get_node_neighbors(skel_acc, {node.y, node.x}, shape, label_acc);

        // Remember connection with nodes next to the current node
        for (const IntPoint& n : next_nodes) {
            int neighbor_node_id = -branch_id_acc[n.y][n.x] - 1;
            if (node.id < neighbor_node_id) {
                edge_list.push_back({node.id, neighbor_node_id, (int)edge_list.size()});
                branches_curves.push_back({{node.y, node.x}, {n.y, n.x}});
            }
        }

        // Track branches not yet labelled
        for (const PointWithID& n : next_branches) {
            if (branch_id_acc[n.y][n.x] == 0) {
                const int branch_id = edge_list.size();
                CurveYX branch_pixels;
                branch_pixels.reserve(64);
                branch_pixels.push_back({node.y, node.x});

                PointWithID tracker = n;
                int tracker_role = PixelRole::BRANCH;

                while (branch_id_acc[tracker.y][tracker.x] == 0) {
                    // Label the branch
                    branch_id_acc[tracker.y][tracker.x] = branch_id + 1;
                    branch_pixels.push_back(tracker);

                    // Track next nodes and branches
                    std::tie(tracker, tracker_role) = track_branch_neighbors(skel_acc, tracker, shape, label_acc);

                    if (tracker_role != PixelRole::BRANCH) break;  // If node is found stop the tracking
                }
                // Save the branch curve
                if (tracker_role != PixelRole::BACKGROUND) branch_pixels.push_back({tracker.y, tracker.x});

                int other_node_id;
                if (!is_node(tracker_role)) {
                    // Create a new node if none was found
                    //      (this means an error in the skeleton labeling)
                    other_node_id = nNodes++;
                    nodes.push_back({tracker.y, tracker.x, other_node_id});
                    nodes_coordinates.push_back({tracker.y, tracker.x});
                    skel_acc[tracker.y][tracker.x] = PixelRole::NODE;
                    branch_id_acc[tracker.y][tracker.x] = -other_node_id - 1;
                } else
                    other_node_id = -branch_id_acc[tracker.y][tracker.x] - 1;

                // Save connectivity
                edge_list.push_back({node.id, other_node_id, branch_id});
                branches_curves.push_back(branch_pixels);
            }
        }
    }

    return {edge_list, branches_curves, nodes_coordinates};
}