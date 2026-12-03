// For a Cartesian adjacency graph, every path from a to b crosses every
// intervening coordinate plane at least once in the required direction.
// Prefix sums of the smallest directed arc cost on each plane give an
// admissible, consistent lower bound even when some resources are occupied.
struct CutMetric {
  int size[3]{}, stride[3]{}, start[3]{};
  int entries = 0;
  int* minimum = nullptr;           // two directions, each of length entries
  Distance* prefix = nullptr;       // prefix at coordinate k sums planes < k
};

__host__ __device__ int coordinate(const CutMetric& m, int v, int axis)
{
  return (v / m.stride[axis]) % m.size[axis];
}

__host__ __device__ int plane_index(const CutMetric& m, int v, int u)
{
  const int delta = (u > v) ? u-v : v-u;
  for (int axis = 0; axis < 3; ++axis)
    if (delta == m.stride[axis]) {
      const int k = coordinate(m, u > v ? v : u, axis);
      return (u > v ? 0 : m.entries) + m.start[axis] + k;
    }
  return -1;
}

__device__ Distance remaining_cost(const CutMetric& m, int v, const int goal[3])
{
  Distance result = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const int k = coordinate(m, v, axis);
    const int end = goal[axis];
    const Distance* p = m.prefix + m.start[axis];
    if (k < end) result += p[end] - p[k];
    else if (k > end) result += p[m.entries + k] - p[m.entries + end];
  }
  return result;
}

__global__ void rebuild_prefix(CutMetric m)
{
  const int k = threadIdx.x;
  if (k >= 6) return;
  const int axis = k % 3;
  const int start = (k / 3) * m.entries + m.start[axis];
  Distance sum = 0;
  for (int i = 0; i < m.size[axis]; ++i) {
    m.prefix[start+i] = sum;
    // A plane with no arcs is disconnected. Zero remains a safe lower bound.
    const int cost = m.minimum[start+i];
    if (cost != INT_MAX) sum += static_cast<unsigned>(cost);
  }
}
