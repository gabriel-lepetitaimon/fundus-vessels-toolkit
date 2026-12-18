#ifndef GRAPH_H
#define GRAPH_H

#include "common.h"

/**************************************************************************************
 *              === GRAPH_UTILS.CPP ===
 **************************************************************************************/
EdgeList terminal_edges(const EdgeList& edgeList, bool directed = false);
EdgeList terminal_edges(const GraphAdjList& adjList);
std::vector<std::array<int, 3>> terminal_nodes(const std::vector<IntPair>& edgeList, std::size_t N_nodes);
std::vector<int> nodes_rank(const EdgeList& edgeList, bool onlyIncoming = false);
std::vector<int> nodes_rank(const GraphAdjList& edgeList);
std::size_t nodesCount(const EdgeList& edgeList);

std::vector<std::list<int>> connected_components(const EdgeList& edgeList, int N = -1);
std::vector<std::list<int>> connected_components(const GraphAdjList& adjList);
std::vector<int> maximum_weighted_independent_set(std::vector<IntPair> edges, std::vector<float> weights);

torch::Tensor node_accessible_from_root(const torch::Tensor& edge_index, int N, uint32_t root = 0);

/**************************************************************************************
 *              === GRAPH_FIXING.CPP ===
 **************************************************************************************/
void remove_branches(std::vector<Edge> branchesToRemove, std::vector<CurveYX>& branchCurves,
                     Tensor2DAcc<int>& branchesLabelMap, EdgeList& edge_list);
void remove_branches(std::vector<Edge> branchesToRemove, std::vector<CurveYX>& branchCurves,
                     Tensor2DAcc<int>& branchesLabelMap, EdgeList& edge_list, std::vector<uint8_t>& branches_av);

void remove_nodes(std::vector<std::size_t> nodesIdToRemove, EdgeList& edge_list, std::vector<IntPoint>& nodeCoords,
                  Tensor2DAcc<int>& labelMap);

void remove_singleton_nodes(EdgeList& edge_list, std::vector<IntPoint>& nodeCoords, Tensor2DAcc<int>& labelMap);

#endif  // GRAPH_H