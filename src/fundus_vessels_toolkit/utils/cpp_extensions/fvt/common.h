#ifndef COMMON_H
#define COMMON_H

#include <omp.h>
#include <torch/extension.h>

#include <algorithm>
#include <iostream>
#include <map>
#include <tuple>
#include <vector>

// Use (void) to silence unused warnings.
#define assertm(exp, msg) assert(((void)msg, exp))

template <typename S>
S get_if_exists(const std::map<std::string, S>& map, const std::string& key, const S& default_value) {
    const auto& it = map.find(key);
    if (it != map.end()) {
        return it->second;
    }
    return default_value;
}

/*******************************************************************************************************************
 *             === VECTORS AND ARRAYS ===
 *******************************************************************************************************************/
using IntPair = std::array<int, 2>;
using UIntPair = std::array<unsigned int, 2>;
using FloatPair = std::array<float, 2>;
using SizePair = std::array<std::size_t, 2>;
using Sizes = std::vector<std::size_t>;
using Scalars = std::vector<float>;

template <typename S>
class no_init {
    static_assert(std::is_fundamental<S>::value, "should be a fundamental type");

   public:
    // constructor without initialization
    no_init() noexcept {}
    // implicit conversion T → no_init<T>
    constexpr no_init(S value) noexcept : v_{value} {}
    // implicit conversion no_init<T> → T
    constexpr operator S() const noexcept { return v_; }

   private:
    S v_;
};

template <typename S>
using Tensor1DAcc = at::TensorAccessor<S, 1UL, at::DefaultPtrTraits, signed long>;

template <typename S>
using Tensor2DAcc = at::TensorAccessor<S, 2UL, at::DefaultPtrTraits, signed long>;

template <typename S>
using Tensor3DAcc = at::TensorAccessor<S, 3UL, at::DefaultPtrTraits, signed long>;

template <typename S>
using Tensor4DAcc = at::TensorAccessor<S, 4UL, at::DefaultPtrTraits, signed long>;

/*******************************************************************************************************************
 *             === MATH ===
 *******************************************************************************************************************/
// === MATRIX ===
template <typename S, unsigned int D1 = 2, unsigned int D2 = D1>
using Matrix2 = std::array<std::array<S, D2>, D1>;

// === Point ===
struct Point;

struct IntPoint {
    int y;
    int x;

    IntPoint(int y = 0, int x = 0);
    IntPoint(IntPair yx);
    IntPoint(const Tensor1DAcc<int>& yx);
    static IntPoint Invalid() { return IntPoint(INT_MIN, INT_MAX); }
    IntPoint& operator=(const IntPoint& p);

    IntPoint operator+(const IntPoint& p) const;
    Point operator+(const Point& p) const;
    IntPoint operator-(const IntPoint& p) const;
    Point operator-(const Point& p) const;
    IntPoint operator-() const;
    IntPoint operator*(int f) const;
    Point operator*(double f) const;
    Point operator/(double f) const;
    IntPoint& operator+=(const IntPoint& p);
    IntPoint& operator-=(const IntPoint& p);
    IntPoint& operator*=(const int& f);
    IntPoint& operator/=(const double& f);
    bool operator==(const IntPoint& p) const;
    bool operator!=(const IntPoint& p) const;
    bool operator<(const IntPoint& p) const;

    bool is_inside(int H, int W) const;
    bool is_inside(int y0, int x0, int y1, int x1) const;
    bool is_inside(const IntPoint& p) const;
    inline bool is_valid() const { return y != INT_MIN && x != INT_MAX; }
    bool is_adjacent(const IntPoint& p) const;
    bool is_null() const;

    IntPair toIntPair() const;
    int max() const;
    int min() const;
    IntPoint abs() const;
    IntPoint neighbor(Point direction) const;
    int squaredNorm() const;
    double norm() const;
    int cross(const IntPoint& p) const;
    int dot(const IntPoint& p) const;
    double dot(const Point& p) const;
    double cosSim(const IntPoint& p) const;
    double distance(const IntPoint& p) const;

    IntPoint clamp(IntPoint max) const;
    IntPoint clamp(IntPoint min, IntPoint max) const;

    std::array<IntPoint, 2> left_right_pair(const Point& direction, double distance, bool assume_unitary = false) const;

    Point normalize() const;

    friend std::ostream& operator<<(std::ostream& os, const IntPoint& p) {
        os << "(" << p.y << ", " << p.x << ")";
        return os;
    }
};

/// @brief Point structure with double coordinates.
/// The coordinates are stored as (row, column), i.e. (y, x). The geometric
/// operation assume a Cartesian coordinate system defined by a x (positive
/// right) and y (positive down) axis. Direct rotations are therefore clockwise.
struct Point {
    double y;
    double x;

    // default + parameterized constructor
    Point(double y = 0, double x = 0);

    Point(const IntPair& yx);
    Point(const FloatPair& yx);
    Point(const IntPoint& yx);
    Point(const Tensor1DAcc<float>& yx);
    Point(const Tensor1DAcc<double>& yx);

    // assignment operator modifies object, therefore non-const
    Point& operator=(const Point& p);
    Point& operator+=(const Point& p);
    Point& operator-=(const Point& p);
    Point& operator*=(const double& f);
    Point& operator/=(const double& p);
    Point operator+(const Point& p) const;
    Point operator+(const IntPoint& p) const;
    Point operator-(const Point& p) const;
    Point operator-(const IntPoint& p) const;
    Point operator-() const;
    Point operator*(double f) const;
    Point operator/(double f) const;
    bool operator==(const Point& p) const;
    bool operator==(const IntPoint& p) const;
    bool operator!=(const Point& p) const;
    bool operator!=(const IntPoint& p) const;

    Point normalize() const;
    double dot(const Point& p) const;
    double cosSim(const Point& p) const;
    double cross(const Point& p) const;
    double squaredNorm() const;
    double norm() const;
    Point abs() const;
    Point sqr() const;
    double max() const;
    double min() const;
    Point positiveCoordinates() const;
    Point rot90() const;
    Point rot270() const;
    double angle() const;
    double pos_angle() const;
    double angle(const Point& p) const;
    Point rotate(double angle) const;
    Point rotate(const Point& u) const;
    Point rotate_neg(const Point& u) const;
    Point transpose() const;

    bool is_inside(double H, double W) const;
    bool is_inside(double y0, double x0, double y1, double x1) const;
    bool is_inside(const Point& p) const;
    bool is_adjacent(const Point& p) const;
    bool is_null() const;
    inline bool is_valid() const { return isfinite(x) && isfinite(y); }

    friend std::ostream& operator<<(std::ostream& os, const Point& p) {
        os << "(" << p.y << ", " << p.x << ")";
        return os;
    }

    IntPoint toInt() const;
    IntPoint floor() const;
    IntPoint ceil() const;
    IntPair toIntPair() const;
    FloatPair toFloatPair() const;

    static Point inf();
    static Point nan();
};

std::array<double, 2> lines_intercept_coef(const Point& p1, const Point& t1, const Point& p2, const Point& t2);
Point lines_intercept(const Point& p1, const Point& t1, const Point& p2, const Point& t2, bool semiInfinite = false);

#pragma omp declare reduction(merge : std::vector<Point> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction(merge : std::list<Point> : omp_out.splice(omp_out.end(), omp_in))
#pragma omp declare reduction( \
        merge : std::vector<std::vector<Point>> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))

#pragma omp declare reduction( \
        merge : std::vector<IntPoint> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction(merge : std::list<IntPoint> : omp_out.splice(omp_out.end(), omp_in))
#pragma omp declare reduction( \
        merge : std::vector<std::vector<IntPoint>> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction(merge : std::vector<int> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction(merge : std::list<int> : omp_out.splice(omp_out.end(), omp_in))

using CurveYX = std::vector<IntPoint>;
using Vector = Point;
using PointList = std::vector<Point>;
using CurveTangents = std::vector<Point>;
using IntPointPair = std::array<IntPoint, 2>;
using IntPointPairs = std::vector<IntPointPair>;

struct PointWithID : IntPoint {
    int id;

    PointWithID(int y = 0, int x = 0, int id = 0);
    PointWithID(const IntPoint& p, int id = 0);
    PointWithID& operator=(const PointWithID& p);

    bool operator==(const PointWithID& p) const;
    bool operator!=(const PointWithID& p) const;
    bool isSamePoint(const IntPoint& p) const;

    IntPoint point() const;

    friend std::ostream& operator<<(std::ostream& os, const PointWithID& p) {
        os << "(" << p.y << ", " << p.x << ", id=" << p.id << ")";
        return os;
    }
};
#pragma omp declare reduction( \
        merge : std::vector<PointWithID> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))

float distance(const Point& p1, const Point& p2);
float distance(const IntPoint& p1, const IntPoint& p2);
float distanceSqr(const Point& p1, const Point& p2);
float distanceSqr(const IntPoint& p1, const IntPoint& p2);

float curveLength(const CurveYX& curve, std::size_t start = 0, std::size_t end = 0);

template <typename S>
S lerp(const S& v0, const S& v1, float t) {
    return v0 * (1.0f - t) + v1 * t;
}

template <typename S>
S clip(const S& val, const S& minVal, const S& maxVal) {
    return std::max(minVal, std::min(maxVal, val));
}

// === Gaussian ===
float gaussian(float x, float sigma = 1, float mu = 0);
std::vector<float> gaussianHalfKernel1D(float sigma = 1, int size = -1);
static const std::vector<float> GAUSSIAN_HALF_STD1 = gaussianHalfKernel1D(1, 4);
static const std::vector<float> GAUSSIAN_HALF_STD2 = gaussianHalfKernel1D(2, 7);
static const std::vector<float> GAUSSIAN_HALF_STD3 = gaussianHalfKernel1D(3, 10);

// === Average Filters ===
std::vector<float> movingAvg(const std::vector<float>& x, std::size_t size, const std::vector<int>& evaluateAtID = {});
std::vector<float> movingAvg(const std::vector<float>& x, const std::vector<float>& kernel);

template <typename S>
std::vector<S> medianFilter(const std::vector<S>& x, int halfSize = 1) {
    std::vector<S> y;
    y.reserve(x.size());
    for (auto it = x.begin(); it != x.begin() + halfSize; it++) {
        auto sortedX = std::vector<S>(x.begin(), it + halfSize + 1);
        std::sort(sortedX.begin(), sortedX.end());
        y.push_back(sortedX[sortedX.size() / 2]);
    }
    for (int i = halfSize; i < (int)(x.size() - halfSize); i++) {
        auto sortedX = std::vector<S>(x.begin() + i - halfSize, x.begin() + i + halfSize + 1);
        std::sort(sortedX.begin(), sortedX.end());
        y.push_back(sortedX[halfSize]);
    }
    for (auto it = x.end() - halfSize; it != x.end(); it++) {
        auto sortedX = std::vector<S>(it - halfSize, x.end());
        std::sort(sortedX.begin(), sortedX.end());
        y.push_back(sortedX[sortedX.size() / 2]);
    }
    return y;
}

// === Math utilities ===
inline int sign(int x) { return (x > 0) - (x < 0); }
inline float deg2rad(float deg) { return deg * M_PI / 180.0f; }
inline float rad2deg(float rad) { return rad * 180.0f / M_PI; }

std::vector<int> linspace_int(int start, int end, u_int n, bool endpoint = true);
inline int linspace_int(int i, int start, int end, int n, bool endpoint = true) {
    float step = (float)(end - start) / (endpoint ? (n - 1) : n);
    return (int)floor(start + i * step);
}
std::vector<double> linspace(double start, double end, u_int n, bool endpoint = true);
inline double linspace(int i, double start, double end, int n, bool endpoint = true) {
    double step = (end - start) / (endpoint ? (n - 1) : n);
    return start + i * step;
}

std::vector<std::size_t> arange(const std::size_t& start, const std::size_t& end, const std::size_t& step);

std::vector<int> quantize_triband(const std::vector<float>& x, float low, float high, std::size_t medianHalfSize = 3);

template <typename S>
S percentile(const std::vector<S>& x, float p) {
    assertm(p >= 0 && p <= 100, "Percentile must be between 0 and 100.");
    std::vector<S> sorted_x = x;
    std::sort(sorted_x.begin(), sorted_x.end());
    return sorted_x[(int)round(p / 100 * (sorted_x.size() - 1))];
}

template <typename S>
std::vector<S> diff(const std::vector<S>& x) {
    std::vector<S> y;
    y.reserve(x.size() - 1);
    for (std::size_t i = 1; i < x.size(); i++) y.push_back(x[i] - x[i - 1]);
    return y;
}

template <typename S>
std::vector<S> abs(const std::vector<S>& x) {
    std::vector<S> y;
    y.reserve(x.size());
    for (const auto& xi : x) y.push_back(std::abs(xi));
    return y;
}

static const float SQRT2 = sqrt(2);

/// @brief Compute the index of the lower triangular matrix.
/// The lower triangular matrix is stored in a 1D array. The index of the
/// element (i, j) is given by:
///     index = i * (i + 1) / 2 + j
///
/// Example:
///     For a 4x4 matrix:
///     | 0 - - - |
///     | 1 2 - - |
///     | 3 4 5 - |
///     | 6 7 8 9 |
/// @param row Index of the row. Must be > 0.
/// @param col Index of the column. col < row.
/// @return std::size_t Index of the element in the lower triangular matrix.
inline std::size_t lower_triangular_index(std::size_t row, std::size_t col) {
    if (row >= col)
        return row * (row + 1) / 2 + col;
    else
        return col * (col + 1) / 2 + row;
}

template <unsigned int N>
std::size_t matrix_index(const std::array<uint, N>& index, std::array<std::size_t, N> shape) {
    std::size_t idx = 0, stride = 1;
    for (int i = N - 1; i >= 0; i--) {
        idx += index[i] * stride;
        stride *= shape[i];
    }
    return idx;
}

// === Sort utilities ===
template <typename S, typename Callback,
          typename = std::enable_if_t<std::is_invocable_r_v<float, Callback, const S&, const S&>>>
void smooth_sort(std::vector<S>& x, Callback comp, std::size_t max_iter = 20) {
    const auto N = x.size();
    std::vector<std::vector<float>> comp_(N, std::vector<float>(N, 0));
    for (std::size_t i = 0; i < N; i++) {
        for (std::size_t j = 0; j < i; j++) {
            comp_[i][j] = comp(x[i], x[j]);
            comp_[j][i] = -comp_[i][j];
        }
    }

    std::vector<std::size_t> argsort_idx(N);
    std::iota(argsort_idx.begin(), argsort_idx.end(), 0);

    // Initial normal quick-sort
    std::sort(argsort_idx.begin(), argsort_idx.end(), [&](const S& a, const S& b) -> bool { return comp_[a][b] < 0; });

    for (int iter = 0; iter < max_iter; iter++) {
        bool changed = false;
        // Place the elements so that the difference between the sum of all comparisons with elements before it
        // and the sum of all of those after it is maximum.
        for (std::size_t i = 0; i < N; i++) {
            std::size_t i_argsort = 0;
            std::vector<float> cum_comp(N, 0);
            cum_comp[0] = -std::accumulate(comp_[i].begin(), comp_[i].end(), 0.0f);
            std::size_t c = 1;
            for (std::size_t j = 0; j < N; j++) {
                if (argsort_idx[j] == i) {
                    i_argsort = j;
                } else {
                    cum_comp[c] = cum_comp[c - 1] + 2 * comp_[i][argsort_idx[j]];
                    c++;
                }
            }

            std::size_t new_i_argsort = std::max_element(cum_comp.begin(), cum_comp.end()) - cum_comp.begin();
            if (cum_comp[i_argsort] != cum_comp[new_i_argsort]) {
                const auto it_i = argsort_idx.begin() + i_argsort, it_new_i = argsort_idx.begin() + new_i_argsort;
                if (it_i > it_new_i)
                    std::rotate(it_new_i, it_new_i + 1, it_i + 1);
                else
                    std::rotate(it_i, it_i + 1, it_new_i + 1);
                changed = true;
            }
        }
        if (!changed) break;
    }

    // Reorder x according to argsort
    std::vector<S> x_sorted(x.begin(), x.end());
    for (std::size_t i = 0; i < N; i++) x[i] = x_sorted[argsort_idx[i]];
}

/*******************************************************************************************************************
 *             === TORCH ===
 *******************************************************************************************************************/
template <typename S>
at::ScalarType dtype() {
    return at::typeMetaToScalarType(caffe2::TypeMeta::Make<S>());
}

template <typename S>
torch::Tensor vector_to_tensor(const std::vector<S>& vec, std::size_t first = 0, std::size_t last = 0) {
    if (last == 0) last = vec.size();
    torch::Tensor tensor = torch::empty({(long)(last - first)}, dtype<S>());
    auto accessor = tensor.accessor<S, 1>();
    for (auto i = first; i < last; i++) accessor[i - first] = vec[i];
    return tensor;
}

template <typename S, std::size_t N>
torch::Tensor vector_to_tensor(const std::vector<std::array<S, N>>& vec, std::size_t first = 0, std::size_t last = 0) {
    if (last == 0) last = vec.size();
    torch::Tensor tensor = torch::empty({(long)(last - first), (long)N}, dtype<S>());
    auto accessor = tensor.accessor<S, 2>();
    for (auto i = first; i < last; i++) {
        for (std::size_t j = 0; j < N; j++) accessor[i - first][j] = vec[i][j];
    }
    return tensor;
}

template <typename S>
torch::Tensor vector_to_tensor(const std::list<S>& vec) {
    torch::Tensor tensor = torch::empty({(long)vec.size()}, dtype<S>());
    auto accessor = tensor.accessor<S, 1>();
    std::size_t i = 0;
    for (const auto& v : vec) accessor[i++] = v;
    return tensor;
}

torch::Tensor vector_to_tensor(const std::vector<Point>& vec, std::size_t first = 0, std::size_t last = 0);
torch::Tensor vector_to_tensor(const std::vector<IntPoint>& vec, std::size_t first = 0, std::size_t last = 0);
torch::Tensor vector_to_tensor(const std::vector<std::vector<IntPair>>& vec, std::size_t first = 0,
                               std::size_t last = 0);
torch::Tensor vector_to_tensor(const IntPointPairs& vec, std::size_t first = 0, std::size_t last = 0);

torch::Tensor remove_rows(const torch::Tensor& tensor, std::vector<int> rows);

template <typename S>
std::vector<torch::Tensor> vectors_to_tensors(const std::vector<std::vector<S>>& vec) {
    std::vector<torch::Tensor> tensors;
    tensors.reserve(vec.size());
    for (const auto& v : vec) tensors.push_back(vector_to_tensor(v));
    return tensors;
}
template <typename S>
std::vector<torch::Tensor> vectors_to_tensors(const std::vector<std::list<S>>& vec) {
    std::vector<torch::Tensor> tensors;
    tensors.reserve(vec.size());
    for (const auto& v : vec) tensors.push_back(vector_to_tensor(v));
    return tensors;
}

template <typename S>
void tensor_to_vector(const torch::Tensor& tensor, std::vector<S>& vec) {
    TORCH_CHECK(tensor.dim() == 1, "Expected 1D tensors for conversion to vector.");
    auto accessor = tensor.accessor<S, 1>();
    vec.clear();
    vec.reserve(tensor.size(0));
    for (std::size_t i = 0; i < (std::size_t)tensor.size(0); i++) vec.push_back(accessor[i]);
}

template <>
void tensor_to_vector<Point>(const torch::Tensor& tensor, std::vector<Point>& vec);

template <>
void tensor_to_vector<IntPoint>(const torch::Tensor& tensor, std::vector<IntPoint>& vec);

template <typename S, std::size_t N>
void tensor_to_vector(const torch::Tensor& tensor, std::vector<std::array<S, N>>& vec) {
    TORCH_CHECK(tensor.dim() == 2, "Expected 2D tensors for conversion to vector of arrays.");
    TORCH_CHECK(tensor.size(1) == N, "Expected tensors with second dimension of size ", N);
    vec.clear();
    vec.reserve(tensor.size(0));
    auto acc = tensor.accessor<S, 2>();
    for (std::size_t i = 0; i < (std::size_t)tensor.size(0); i++) {
        std::array<S, N> v;
        for (std::size_t j = 0; j < N; j++) v[j] = acc[i][j];
        vec.push_back(v);
    }
}

template <typename S>
void tensors_to_vectors(const std::vector<torch::Tensor>& tensors, std::vector<std::vector<S>>& vec) {
    vec.clear();
    vec.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        std::vector<S> v;
        tensor_to_vector(tensor, v);
        vec.push_back(v);
    }
}

CurveYX tensor_to_curve(const torch::Tensor& tensor, bool reverse = false);
void tensor_to_curve(const torch::Tensor& tensor, CurveYX& curveYX, bool reverse = false);
void tensors_to_curves(const std::vector<torch::Tensor>& tensors, std::vector<CurveYX>& curves, bool reverse = false);
void tensor_to_vectorIntPair(const torch::Tensor& tensor, std::vector<IntPair>& vec);
void tensor_to_pointList(const torch::Tensor& tensor, PointList& vec);
void tensor_to_scalars(const torch::Tensor& tensor, Scalars& vec);

/*******************************************************************************************************************
 *             === GRAPH ===
 *******************************************************************************************************************/

struct Edge {
    int start;
    int end;
    int id;

    Edge(int start = 0, int end = 0, int id = -1);
    Edge& operator=(const Edge& e);
    int other(int node) const;

    bool operator==(const Edge& e) const;
    bool operator!=(const Edge& e) const;
    bool operator<(const Edge& e) const;
    bool is_first(int node) const;
};

struct HierarchyEdge {
    int id;
    int parent;
    int head_node;
    int tail_node;
    int rank;
    std::vector<int> children;
};

using EdgeList = std::vector<Edge>;
using GraphAdjList = std::vector<std::set<Edge>>;
using AdjList = std::vector<std::set<int>>;
using Hierarchy = std::vector<HierarchyEdge>;
#pragma omp declare reduction(merge : std::vector<Edge> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))

/**
 * @brief Convert an edge list to an adjacency list representation.
 *
 * @param edges The edge list to convert.
 * @param N The number of nodes in the graph (optional, inferred from edges if not provided).
 * @param directed Whether the graph is directed (default: false).
 * @param keep_orientation Whether to keep the original orientation of edges (default: true).
 * @return The adjacency list representation of the graph.
 */
GraphAdjList edge_list_to_adjlist(const std::vector<IntPair>& edges, int N = -1, bool directed = false,
                                  bool keep_orientation = true);
GraphAdjList edge_list_to_adjlist(const EdgeList& edges, int N = -1, bool directed = false,
                                  bool keep_orientation = true);
GraphAdjList edge_list_to_adjlist(const Tensor2DAcc<int>& edges, int N = -1, bool directed = false,
                                  bool keep_orientation = true);
std::tuple<Hierarchy, int> edge_list_to_hierarchy(const Tensor2DAcc<int>& edges, const Tensor1DAcc<int>& edges_parent,
                                                  const Tensor1DAcc<bool>& edge_dir);
AdjList graph_adjlist_to_edge_adjlist(const GraphAdjList& adjlist, int N = -1);

torch::Tensor edge_list_to_tensor(const EdgeList& vec);

std::list<std::vector<std::size_t>> solve_clusters(const std::list<SizePair>& edges_list,
                                                   std::size_t n_nodes = SIZE_MAX);

/*******************************************************************************************************************
 *             === NEIGHBORS ===
 *******************************************************************************************************************/
/**
 * @brief Structure representing neighborhood coordinates: (y, x) and the id of
 * the neighbor.
 *
 * The id of the neighbor is in the following order:
 *    0 1 2
 *    7 . 3
 *    6 5 4
 *
 */
static const std::array<PointWithID, 8> NEIGHBORHOOD = {
    {{-1, -1, 0}, {-1, 0, 1}, {-1, 1, 2}, {0, 1, 3}, {1, 1, 4}, {1, 0, 5}, {1, -1, 6}, {0, -1, 7}}};

/**
 * @brief Structure representing neighborhood coordinates: (y, x) and the id of
 * the neighbor. The close neighbors (horizontal and vertical) are listed first.
 *
 * The neighbors are listed in the following order:
 *    4 0 5
 *    3 . 1
 *    7 2 6
 *
 */
static const std::array<PointWithID, 8> CLOSE_NEIGHBORHOOD = {
    //{{-1, -1, 0}, {-1, 1, 2}, {1, 1, 4}, {1, -1, 6}, {-1, 0, 1}, {0, 1, 3}, {1, 0, 5}, {0, -1, 7}}
    {
        {-1, 0, 1},
        {0, 1, 3},
        {1, 0, 5},
        {0, -1, 7},
        {-1, -1, 0},
        {-1, 1, 2},
        {1, 1, 4},
        {1, -1, 6},
    }};

/**
 * @brief Array containing the possible next neighbors id given the previous
 * neighbor id in a tracking process.
 *
 * When tracking a branch the neighbor pixels (x) adjacent to the previous pixel
 * (p) are by construction not part of the branch. The most likely next pixels
 * are the ones in the opposite direction of the previous pixel (p). (The fourth
 * and fifth neighbors should theoretically never be the next pixel if the
 * skeleton is valid.) x 4 1
 *  ->  p c 0   (c is the current pixel and p is the previous pixel,
 *      x 5 2    in this example the neighbor id of c relative to p is 3.)
 */
static const std::array<std::array<int, 5>, 8> TRACK_NEXT_NEIGHBORS = {{
    {0, 1, 7, 2, 6},  // neighbor index of c relative to p is 0 (previous pixel
                      // is bottom-right)
    {1, 2, 0, 3, 7},  // neighbor index of c relative to p is 1 (previous pixel is bottom)
    {2, 3, 1, 4, 0},  // neighbor index of c relative to p is 2 (previous pixel
                      // is bottom-left)
    {3, 4, 2, 5, 1},  // neighbor index of c relative to p is 3 (previous pixel is left)
    {4, 5, 3, 6, 2},  // neighbor index of c relative to p is 4 (previous pixel is top-left)
    {5, 6, 4, 7, 3},  // neighbor index of c relative to p is 5 (previous pixel is top)
    {6, 7, 5, 0, 4},  // neighbor index of c relative to p is 6 (previous pixel
                      // is top-right)
    {7, 0, 6, 1, 5}   // neighbor index of c relative to p is 7 (previous pixel is right)
}};

/**
 * @brief Array containing the possible next neighbors id given the previous
 * neighbor id in a tracking process.
 *
 * When tracking a branch the neighbor pixels (x) adjacent to the previous pixel
 * (p) are by construction not part of the branch. The closest pixels (vertical
 * and horizontal) are listed first (The fourth and fifth neighbors should
 * theoretically never be the next pixel if the skeleton is valid.) x 1 3
 *  ->  p c 0   (c is the current pixel and p is the previous pixel,
 *      x 2 4    in this example the neighbor id of c relative to p is 3.)
 *
 *      p x 4
 *  ->  x c 1   (c is the current pixel and p is the previous pixel,
 *      5 2 3    in this example the neighbor id of c relative to p is 4.)
 */
static const std::array<std::array<int, 5>, 8> TRACK_CLOSE_NEIGHBORS = {{
    {7, 1, 0, 6, 2},  // neighbor index of c relative to p is 0 (previous pixel
                      // is bottom-right)
    {1, 7, 3, 0, 2},  // neighbor index of c relative to p is 1 (previous pixel is bottom)
    {1, 3, 2, 0, 4},  // neighbor index of c relative to p is 2 (previous pixel
                      // is bottom-left)
    {3, 1, 5, 2, 4},  // neighbor index of c relative to p is 3 (previous pixel is left)
    {3, 5, 4, 2, 6},  // neighbor index of c relative to p is 4 (previous pixel is top-left)
    {5, 3, 7, 4, 6},  // neighbor index of c relative to p is 5 (previous pixel is top)
    {5, 7, 6, 4, 0},  // neighbor index of c relative to p is 6 (previous pixel
                      // is top-right)
    {7, 5, 1, 6, 0}   // neighbor index of c relative to p is 7 (previous pixel is right)
}};

inline int opposite_neighbor_id(int n) { return n < 4 ? n + 4 : n - 4; }

inline int next_neighbor_id(int n) { return n < 7 ? n + 1 : 0; }

inline int prev_neighbor_id(int n) { return n > 0 ? n - 1 : 7; }

inline bool hit(uint8_t neighborhood, uint8_t positive_mask) { return (neighborhood & positive_mask) == positive_mask; }

inline bool miss(uint8_t neighborhood, uint8_t negative_mask) { return (neighborhood & negative_mask) == 0; }

constexpr inline bool hit_and_miss(uint8_t neighborhood, uint8_t positive_mask, uint8_t negative_mask) {
    return (neighborhood & positive_mask) == positive_mask && (neighborhood & negative_mask) == 0;
}

constexpr inline uint8_t count_neighbors(uint8_t neighborhood) { return __builtin_popcount(neighborhood); }

inline uint8_t roll_neighbors(uint8_t neighborhood, uint8_t n) {
    return (neighborhood << n) | (neighborhood >> (8 - n));
}

/**
 * @brief Read the value of the 8 neighbors of a pixel in a binary image.
 *
 * The neighbors are read in the following order:
 *  1 2 3    0x01 0x02 0x04
 *  8 . 4 -> 0x80  .   0x08
 *  7 6 5    0x40 0x20 0x10
 *
 * Assume that z contains a pixel at the position (y, x).
 * The neighbors outside the image are considered to be 0.
 *
 * @param z Binary image.
 * @param y Row of the pixel.
 * @param x Column of the pixel.
 * @return unsigned short Value of the 8 neighbors of the pixel. The top-left
 * neighbor is the most significant bit.
 */
template <typename S>
uint8_t get_neighborhood_safe(const Tensor2DAcc<S>& z, int y, int x) {
    uint8_t neighbors = 0;
    if (y > 0) {
        if (x > 0 && z[y - 1][x - 1] > 0) neighbors |= 0b10000000;
        if (z[y - 1][x] > 0) neighbors |= 0b01000000;
        if (x < z.size(1) - 1 && z[y - 1][x + 1] > 0) neighbors |= 0b00100000;
    }

    if (x < z.size(1) - 1 && z[y][x + 1] > 0) neighbors |= 0b00010000;

    if (y < z.size(0) - 1) {
        if (x < z.size(1) - 1 && z[y + 1][x + 1] > 0) neighbors |= 0b00010000;
        if (z[y + 1][x] > 0) neighbors |= 0b00001000;
        if (x > 0 && z[y + 1][x - 1] > 0) neighbors |= 0b00000010;
    }

    if (x > 0 && z[y][x - 1] > 0) neighbors |= 0b00000001;
    return neighbors;
}

/**
 * @brief Read the value of the 8 neighbors of a pixel in a binary image.
 *
 * The neighbors are read in the following order:
 *  1 2 3    0x01 0x02 0x04
 *  8 . 4 -> 0x80  .   0x08
 *  7 6 5    0x40 0x20 0x10
 *
 * Assume that z contains a pixel at the position (y, x) and that the pixel is
 * not at the border of the image.
 *
 * @param z Binary image.
 * @param y Row of the pixel.
 * @param x Column of the pixel.
 * @return unsigned short Value of the 8 neighbors of the pixel. The top-left
 * neighbor is the most significant bit.
 */
template <typename S>
uint8_t get_neighborhood(const Tensor2DAcc<S>& z, int y, int x) {
    uint8_t neighbors = 0;
    const S& p = z[y][x];
    if (p != 0) {
        if (z[y - 1][x - 1] & p) neighbors |= 0b10000000;
        if (z[y - 1][x] & p) neighbors |= 0b01000000;
        if (z[y - 1][x + 1] & p) neighbors |= 0b00100000;
        if (z[y][x + 1] & p) neighbors |= 0b00010000;
        if (z[y + 1][x + 1] & p) neighbors |= 0b00001000;
        if (z[y + 1][x] & p) neighbors |= 0b00000100;
        if (z[y + 1][x - 1] & p) neighbors |= 0b00000010;
        if (z[y][x - 1] & p) neighbors |= 0b00000001;
    } else {
        if (z[y - 1][x - 1] > 0) neighbors |= 0b10000000;
        if (z[y - 1][x] > 0) neighbors |= 0b01000000;
        if (z[y - 1][x + 1] > 0) neighbors |= 0b00100000;
        if (z[y][x + 1] > 0) neighbors |= 0b00010000;
        if (z[y + 1][x + 1] > 0) neighbors |= 0b00001000;
        if (z[y + 1][x] > 0) neighbors |= 0b00000100;
        if (z[y + 1][x - 1] > 0) neighbors |= 0b00000010;
        if (z[y][x - 1] > 0) neighbors |= 0b00000001;
    }
    return neighbors;
}

#endif  // COMMON_H