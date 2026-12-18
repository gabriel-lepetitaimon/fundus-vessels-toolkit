#ifndef SKELETON_H
#define SKELETON_H

#include "common.h"

torch::Tensor skeletonize(const torch::Tensor& segMap);
torch::Tensor skeletonize_av(const torch::Tensor& segMap);

void dilate_av_labels(torch::Tensor& segMap);

std::tuple<EdgeList, std::vector<CurveYX>, std::vector<IntPoint>> parse_skeleton_to_graph(
    torch::Tensor& skeletonMap, const torch::Tensor& labelMap = torch::empty({0, 0}, torch::kUInt8));

template <typename S>
torch::Tensor detect_skeleton_nodes(torch::Tensor skeleton, bool fix_hollow = true, bool remove_single_endpoints = true,
                                    bool return_skeleton_rank = false);

torch::Tensor detect_skeleton_nodes_debug(torch::Tensor skeleton);

#endif  // SKELETON_H
