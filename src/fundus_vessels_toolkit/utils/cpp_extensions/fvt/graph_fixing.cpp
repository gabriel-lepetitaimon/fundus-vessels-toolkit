#include "graph.h"

void remove_branches(std::vector<Edge> branchesToRemove, std::vector<CurveYX>& branchCurves,
                     Tensor2DAcc<int>& branchesLabelMap, EdgeList& edge_list) {
    std::vector<uint8_t> empty_av;
    remove_branches(branchesToRemove, branchCurves, branchesLabelMap, edge_list, empty_av);
}
void remove_branches(std::vector<Edge> branchesToRemove, std::vector<CurveYX>& branchCurves,
                     Tensor2DAcc<int>& branchesLabelMap, EdgeList& edge_list, std::vector<uint8_t>& branches_av) {
    if (branchesToRemove.empty()) return;

    // Ensure branchesToRemove are sorted by branch ID in ascending order
    std::sort(branchesToRemove.begin(), branchesToRemove.end(),
              [](const Edge& a, const Edge& b) { return a.id < b.id; });

    const bool has_av = !branches_av.empty();
    std::size_t write_idx = branchesToRemove[0].id;
    std::size_t read_idx = write_idx;

    // Helper to shift a contiguous block of valid branches [start, end) to write_idx
    auto compact_block = [&](std::size_t start, std::size_t end) {
        const std::size_t len = end - start;
        if (len == 0) return;

        // 1. Block-shift vectors (std::move for curves, std::copy/memmove for POD types)
        std::move(branchCurves.begin() + start, branchCurves.begin() + end, branchCurves.begin() + write_idx);
        std::copy(edge_list.begin() + start, edge_list.begin() + end, edge_list.begin() + write_idx);
        if (has_av) std::copy(branches_av.begin() + start, branches_av.begin() + end, branches_av.begin() + write_idx);

        // 2. Update edge IDs and branch label map for the shifted block
        for (std::size_t k = 0; k < len; ++k) {
            const std::size_t new_id = write_idx + k;
            edge_list[new_id].id = static_cast<int>(new_id);
            for (const auto& p : branchCurves[new_id]) {
                branchesLabelMap[p.y][p.x] = static_cast<int>(new_id);
            }
        }
        write_idx += len;
    };

    for (const auto& edge : branchesToRemove) {
        const std::size_t id = static_cast<std::size_t>(edge.id);
        if (id < read_idx) continue;  // Skip potential duplicate IDs in branchesToRemove

        compact_block(read_idx, id);

        // Clear the removed branch from the label map
        for (const auto& p : branchCurves[id]) branchesLabelMap[p.y][p.x] = 0;

        read_idx = id + 1;
    }

    // Shift the remaining block after the last removed branch
    compact_block(read_idx, branchCurves.size());

    // Resize vectors to the new branch count
    branchCurves.resize(write_idx);
    edge_list.resize(write_idx);
    if (has_av) branches_av.resize(write_idx);
}

void remove_singleton_nodes(EdgeList& edge_list, std::vector<IntPoint>& nodeCoords, Tensor2DAcc<int>& labelMap) {
    auto const N = nodeCoords.size();
    std::set<std::size_t> presentNodesID;
    for (auto const& edge : edge_list) {
        presentNodesID.insert(edge.start);
        presentNodesID.insert(edge.end);
    }
    std::vector<std::size_t> missingNodesID;
    std::size_t i = 0;
    for (auto const& nodeID : presentNodesID) {
        while (i < nodeID) missingNodesID.push_back(i++);
        i++;
    }
    while (i < N) missingNodesID.push_back(i++);

    remove_nodes(missingNodesID, edge_list, nodeCoords, labelMap);
}

void remove_nodes(std::vector<std::size_t> nodesIdToRemove, EdgeList& edge_list, std::vector<IntPoint>& nodeCoords,
                  Tensor2DAcc<int>& labelMap) {
    // Ensure the nodesIdToRemove are sorted
    std::sort(nodesIdToRemove.begin(), nodesIdToRemove.end());

    auto itToRemove = nodesIdToRemove.begin();
    std::size_t nNodes = 0;
    std::vector<int> lookupTable;
    lookupTable.reserve(nodeCoords.size());

    for (std::size_t i = 0; i < nodeCoords.size(); i++) {
        if (itToRemove != nodesIdToRemove.end() && *itToRemove == i) {
            // If the node is to be removed:
            //  - Remove the node from the labelMap
            auto const& p = nodeCoords[i];
            labelMap[p.y][p.x] = 0;
            //  - Store -1 in the lookup table
            lookupTable.push_back(-1);
            //  - Increment the iterator to search for the next node to remove
            itToRemove++;
        } else {
            // If the branch is not to be removed:
            //  - Copy the corresponding coordinates to their new position
            nodeCoords[nNodes] = nodeCoords[i];
            //  - Update the node in the labelMap
            auto const& p = nodeCoords[nNodes];
            labelMap[p.y][p.x] = nNodes;
            //  - Store the new index in the lookup table
            lookupTable.push_back(nNodes);
            // - Increment the number of nodes
            nNodes++;
        }
    }

    // Update the node coordinates size
    nodeCoords.resize(nNodes);

    // Update the edge list
    for (auto& edge : edge_list) {
        if (lookupTable[edge.start] == -1 || lookupTable[edge.end] == -1) {
            edge.id = -1;
            continue;
        }
        edge.start = lookupTable[edge.start];
        edge.end = lookupTable[edge.end];
    }
}