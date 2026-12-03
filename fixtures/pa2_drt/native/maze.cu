#include "maze_update.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <climits>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace {

using Distance = unsigned long long;
constexpr Distance infinity = ~Distance{0};
constexpr int threads = 256;

#include "maze_potential.inc"

struct Compact {
  int vertices = 0, shared_bytes = 0;
  bool all_shared = false;
  int *map = nullptr, *offset = nullptr, *next = nullptr, *origin = nullptr;
  int* incoming_offset = nullptr;
};

struct Graph {
  CutMetric metric;
  Compact compact;
  int vertices = 0, arcs = 0, resources = 0;
  int *offset = nullptr, *next = nullptr, *cost = nullptr, *resource = nullptr;
  int *incoming_offset = nullptr, *incoming_arc = nullptr, *origin = nullptr;
  int* cost_floor = nullptr;
  bool fast_paths = true;
};

struct Work {
  Distance* distance = nullptr;
  int *queue_a = nullptr, *queue_b = nullptr, *enqueued = nullptr;
  int *source = nullptr, *target = nullptr, *net = nullptr;
  int *status = nullptr, *length = nullptr, *path = nullptr;
  int slots = 0, stride = 0;
};

struct BlockState {
  int next_size;
  int conflict;
  int fast_result;
  Distance min_priority;
};

template <class T>
cudaError_t allocate(T*& p, size_t count)
{
  if (!count) return cudaSuccess;
  if (count > std::numeric_limits<size_t>::max() / sizeof(T))
    return cudaErrorMemoryAllocation;
  return cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(T));
}

template <class T>
cudaError_t upload(T* device, const T* host, size_t count)
{
  return count ? cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice)
               : cudaSuccess;
}

template <class T>
cudaError_t download(T* host, const T* device, size_t count)
{
  return count ? cudaMemcpy(host, device, count * sizeof(T), cudaMemcpyDeviceToHost)
               : cudaSuccess;
}

// Optional diagnostic spans on the routing stream. Each span includes driver
// submission gaps; the benchmark always times the complete host API as well.
struct RouteTiming {
  bool active = std::getenv("PA2_MAZE_TIMING") != nullptr;
  cudaEvent_t events[5]{};
  float sums[4]{};

  cudaError_t init()
  {
    if (active) for (auto& event : events) {
      const auto e = cudaEventCreate(&event);
      if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
  }
  cudaError_t mark(int i) { return active ? cudaEventRecord(events[i]) : cudaSuccess; }
  cudaError_t accumulate()
  {
    if (!active) return cudaSuccess;
    auto error = cudaEventSynchronize(events[4]);
    if (error != cudaSuccess) return error;
    for (int i = 0; i < 4; ++i) {
      float ms = 0;
      error = cudaEventElapsedTime(&ms, events[i], events[i+1]);
      if (error != cudaSuccess) return error;
      sums[i] += ms;
    }
    return cudaSuccess;
  }
  ~RouteTiming()
  {
    for (auto event : events) if (event) cudaEventDestroy(event);
  }
};

void release(Work& w)
{
  cudaFree(w.distance);
  cudaFree(w.queue_a);
  cudaFree(w.queue_b);
  cudaFree(w.enqueued);
  cudaFree(w.source);
  cudaFree(w.target);
  cudaFree(w.net);
  cudaFree(w.status);
  cudaFree(w.length);
  cudaFree(w.path);
  w = {};
}

#define CHECK_CUDA(expr) do {                                    \
    const cudaError_t error = (expr);                             \
    if (error != cudaSuccess) return static_cast<int>(error);     \
  } while (0)

__device__ bool available(int owner, int net)
{
  return owner == -1 || owner == net;
}

// One lane checks small-degree endpoint neighborhoods before allocating a
// frontier. If the best direct/two-arc cost is strictly below 3*cost_floor,
// any path with three or more arcs is more expensive. Resolve equal costs by
// the reverse CSR-arc order used by the general reconstruction.
__device__ bool short_path(Graph g, Work w, const int* owners, int q)
{
  const int src = w.source[q], dst = w.target[q], net = w.net[q];
  if (g.offset[src+1] - g.offset[src] > 12 ||
      g.incoming_offset[dst+1] - g.incoming_offset[dst] > 12) return false;
  int last = -1, prior = -1;
  Distance best = infinity;
  for (int a = g.offset[src]; a < g.offset[src+1]; ++a) {
    if (!available(owners[g.resource[a]], net)) continue;
    const int mid = g.next[a];
    if (mid == dst) {
      const Distance cost = static_cast<Distance>(g.cost[a]);
      if (cost < best || (cost == best && a < last)) {
        best = cost; last = a; prior = -1;
      }
      continue;
    }
    for (int i = g.incoming_offset[dst]; i < g.incoming_offset[dst+1]; ++i) {
      const int b = g.incoming_arc[i];
      if (g.origin[b] != mid || !available(owners[g.resource[b]], net)) continue;
      const Distance cost = static_cast<Distance>(g.cost[a]) + g.cost[b];
      if (cost < best || (cost == best && (b < last || (b == last && a < prior)))) {
        best = cost; last = b; prior = a;
      }
    }
  }
  if (best >= 3ULL * static_cast<Distance>(*g.cost_floor)) return false;
  const int n = (prior < 0) ? 1 : 2;
  if (n > w.stride) {
    w.status[q] = GPU_MAZE_PATH_CAPACITY;
  } else {
    int* path = w.path + static_cast<size_t>(q) * w.stride;
    if (prior >= 0) path[0] = prior;
    path[n-1] = last;
    w.length[q] = n;
  }
  return true;
}

// One CTA owns one query. Relax only the active frontier, with a deduplicated
// next frontier. A positive integer weight permits pruning at the best known
// distance to target. All rounds and convergence checks stay on device.
__device__ void search(Graph g, Work w, const int* owners, int q, BlockState& block,
                       Distance* local = nullptr)
{
  int source = w.source[q], target = w.target[q];
  const int net = w.net[q];
  if (threadIdx.x == 0) {
    w.status[q] = GPU_MAZE_ROUTED;
    w.length[q] = 0;
  }
  if (source == target) {
    __syncthreads();
    return;
  }

  if (g.fast_paths) {
    if (threadIdx.x == 0) block.fast_result = short_path(g, w, owners, q);
    __syncthreads();
    if (block.fast_result) return;
  }

  const size_t base = static_cast<size_t>(q) * g.vertices;
  if (local) {
    const auto& c = g.compact;
    source = c.map[source];
    target = c.map[target];
    if (source < 0 || target < 0) {
      if (threadIdx.x == 0) w.status[q] = GPU_MAZE_UNREACHABLE;
      __syncthreads();
      return;
    }
    g.vertices = c.vertices;
    g.offset = c.offset;
    g.next = c.next;
    g.origin = c.origin;
    g.incoming_offset = c.incoming_offset;
    g.metric.entries = 0;  // compact indices no longer encode coordinates
  }
  Distance* dist = local ? local : w.distance + base;
  int* current = w.queue_a + base;
  int* following = w.queue_b + base;
  int* enqueued = w.enqueued + base;
  if (local && g.compact.all_shared) {
    current = reinterpret_cast<int*>(local + g.vertices);
    following = current + g.vertices;
    enqueued = following + g.vertices;
  }
  for (size_t i = threadIdx.x; i < static_cast<size_t>(g.vertices); i += blockDim.x) {
    dist[i] = (i == static_cast<size_t>(source)) ? 0 : infinity;
    enqueued[i] = -1;
  }
  if (threadIdx.x == 0) current[0] = source;
  __syncthreads();

  const bool guided = g.metric.entries != 0;
  int goal[3]{};
  Distance band = 0, threshold = infinity;
  if (guided) {
    int steps = 0;
    for (int axis = 0; axis < 3; ++axis) {
      goal[axis] = coordinate(g.metric, target, axis);
      const int start = coordinate(g.metric, source, axis);
      steps += (start < goal[axis]) ? goal[axis] - start : start - goal[axis];
    }
    const Distance lower = remaining_cost(g.metric, source, goal);
    // Four average coordinate steps per band trades GPU parallelism against
    // unnecessary expansions. The band controls scheduling only.
    band = 4 * (lower / (steps ? steps : 1) + 1);
    threshold = lower + band;
  }

  int frontier = 1;
  for (int round = 0; frontier; ++round) {
    if (threadIdx.x == 0) {
      block.next_size = 0;
      block.min_priority = infinity;
    }
    __syncthreads();
    for (size_t i = threadIdx.x; i < static_cast<size_t>(frontier); i += blockDim.x) {
      const int u = current[i];
      const Distance from = atomicAdd(dist + u, 0ULL);
      const Distance best = atomicAdd(dist + target, 0ULL);
      if (from >= best) continue;
      if (guided) {
        const Distance priority = from + remaining_cost(g.metric, u, goal);
        if (priority > best) continue;
        if (priority > threshold) {
          if (atomicExch(enqueued + u, round) != round)
            following[atomicAdd(&block.next_size, 1)] = u;
          atomicMin(&block.min_priority, priority);
          continue;
        }
      }
      for (int a = g.offset[u]; a < g.offset[u + 1]; ++a) {
        if (!available(owners[g.resource[a]], net)) continue;
        const int v = g.next[a];
        const Distance candidate = from + static_cast<Distance>(g.cost[a]);
        if (candidate < atomicMin(dist + v, candidate) && v != target) {
          const Distance priority = guided ? candidate + remaining_cost(g.metric, v, goal) : candidate;
          if (priority > best) continue;
          if (atomicExch(enqueued + v, round) != round)
            following[atomicAdd(&block.next_size, 1)] = v;
          if (guided) atomicMin(&block.min_priority, priority);
        }
      }
    }
    __syncthreads();
    frontier = block.next_size;
    if (guided && frontier) threshold = block.min_priority + band;
    int* old = current;
    current = following;
    following = old;
    __syncthreads();
  }

  // Positive arc costs force this predecessor walk to decrease strictly.
  // Incoming arcs are ordered by CSR arc ID for reproducible ties.
  if (threadIdx.x == 0) {
    if (dist[target] == infinity) {
      w.status[q] = GPU_MAZE_UNREACHABLE;
    } else {
      int v = target, length = 0;
      int* path = w.stride ? w.path + static_cast<size_t>(q) * w.stride : nullptr;
      while (v != source) {
        if (length == w.stride) {
          w.status[q] = GPU_MAZE_PATH_CAPACITY;
          break;
        }
        int prev_arc = -1;
        for (int p = g.incoming_offset[v]; p < g.incoming_offset[v + 1]; ++p) {
          const int arc = g.incoming_arc[p], u = g.origin[arc];
          if (available(owners[g.resource[arc]], net) && dist[u] != infinity &&
              dist[u] + static_cast<Distance>(g.cost[arc]) == dist[v]) {
            prev_arc = arc;
            break;
          }
        }
        if (prev_arc < 0) {
          // No predecessor is possible only if a graph invariant was violated.
          w.status[q] = GPU_MAZE_UNREACHABLE;
          break;
        }
        path[length++] = prev_arc;
        v = g.origin[prev_arc];
      }
      if (w.status[q] == GPU_MAZE_ROUTED) {
        for (int i = 0; i < length / 2; ++i) {
          const int temp = path[i];
          path[i] = path[length - 1 - i];
          path[length - 1 - i] = temp;
        }
        w.length[q] = length;
      }
    }
  }
  __syncthreads();
}

__global__ void batch_search(Graph g, Work w, const int* owners)
{
  __shared__ BlockState block;
  extern __shared__ Distance dynamic[];
  search(g, w, owners, blockIdx.x, block, g.compact.shared_bytes ? dynamic : nullptr);
}

// A single CTA commits each query atomically as a set. Any collision retries
// on the updated graph before later requests can reserve resources.
__device__ void commit_in_order(Graph g, Work w, int* owners, int count, BlockState& block,
                                Distance* local = nullptr)
{
  for (int q = 0; q < count; ++q) {
    if (w.status[q] != GPU_MAZE_ROUTED || w.length[q] == 0) continue;
    if (threadIdx.x == 0) block.conflict = 0;
    __syncthreads();
    const int* path = w.path + static_cast<size_t>(q) * w.stride;
    const int net = w.net[q];
    for (int i = threadIdx.x; i < w.length[q]; i += blockDim.x) {
      if (!available(owners[g.resource[path[i]]], net))
        atomicExch(&block.conflict, 1);
    }
    __syncthreads();
    if (block.conflict) {
      search(g, w, owners, q, block, local);
      if (threadIdx.x == 0 && w.status[q] == GPU_MAZE_UNREACHABLE)
        w.status[q] = GPU_MAZE_CONFLICT;
      __syncthreads();
    }
    for (int i = threadIdx.x; i < w.length[q]; i += blockDim.x)
      atomicExch(owners + g.resource[path[i]], net);
    __syncthreads();
  }
}

__global__ void commit(Graph g, Work w, int* owners, int count)
{
  __shared__ BlockState block;
  extern __shared__ Distance dynamic[];
  commit_in_order(g, w, owners, count, block, g.compact.shared_bytes ? dynamic : nullptr);
}

}  // namespace

struct GpuMaze {
  Graph graph;
  Work work;
  int *owners = nullptr, *trial = nullptr;
  unsigned long long *arc_winner = nullptr, *owner_winner = nullptr;
  int* invalid = nullptr;
  unsigned epoch = 0;
  bool trial_stale = true;
  int batch_limit = 256;
  std::vector<GpuMazeUpdate> transfer_host;
  GpuMazeUpdate* transfer_device = nullptr;
  size_t transfer_capacity = 0;
};

extern "C" void gpu_maze_destroy(GpuMaze* m)
{
  if (!m) return;
  release(m->work);
  Graph& g = m->graph;
  cudaFree(g.offset);
  cudaFree(g.next);
  cudaFree(g.cost);
  cudaFree(g.resource);
  cudaFree(g.incoming_offset);
  cudaFree(g.incoming_arc);
  cudaFree(g.origin);
  cudaFree(g.cost_floor);
  cudaFree(g.metric.minimum);
  cudaFree(g.metric.prefix);
  cudaFree(g.compact.map);
  cudaFree(g.compact.offset);
  cudaFree(g.compact.next);
  cudaFree(g.compact.origin);
  cudaFree(g.compact.incoming_offset);
  cudaFree(m->arc_winner);
  cudaFree(m->owner_winner);
  cudaFree(m->invalid);
  cudaFree(m->transfer_device);
  cudaFree(m->owners);
  cudaFree(m->trial);
  delete m;
}

namespace {

int setup_metric(Graph& g, const int* offsets, const int* neighbors, const int* costs)
{
  if (!std::getenv("PA2_MAZE_HEURISTIC") || std::getenv("PA2_MAZE_DISABLE_HEURISTIC")) return 0;
  // Distinct stride values identify X/Y/Z neighbors. Check every individual
  // arc for coordinate wrap before trusting this description.
  std::vector<int> strides;
  for (int v = 0; v < g.vertices; ++v)
    for (int a = offsets[v]; a < offsets[v+1]; ++a) {
      const int step = std::abs(neighbors[a] - v);
      if (std::find(strides.begin(), strides.end(), step) == strides.end()) {
        strides.push_back(step);
        if (strides.size() > 3) return 0;
      }
    }
  if (strides.size() != 3) return 0;
  std::sort(strides.begin(), strides.end());
  if (strides[0] != 1 || strides[2] % strides[1] || g.vertices % strides[2]) return 0;
  CutMetric m;
  for (int axis = 0; axis < 3; ++axis) {
    m.stride[axis] = strides[axis];
    m.size[axis] = (axis < 2 ? strides[axis+1] : g.vertices) / strides[axis];
    m.start[axis] = m.entries;
    // Very long 1-D chains are better served by the general CSR path.
    if (m.size[axis] > 4096) return 0;
    m.entries += m.size[axis];
  }
  std::vector<int> min_cost(2 * m.entries, INT_MAX);
  for (int v = 0; v < g.vertices; ++v) {
    for (int a = offsets[v]; a < offsets[v+1]; ++a) {
      const int u = neighbors[a];
      int distance = 0;
      for (int axis = 0; axis < 3; ++axis)
        distance += std::abs(coordinate(m, v, axis) - coordinate(m, u, axis));
      if (distance != 1) return 0;
      const int plane = plane_index(m, v, u);
      min_cost[plane] = std::min(min_cost[plane], costs[a]);
    }
  }
  g.metric = m;
  CHECK_CUDA(allocate(g.metric.minimum, min_cost.size()));
  CHECK_CUDA(allocate(g.metric.prefix, min_cost.size()));
  CHECK_CUDA(upload(g.metric.minimum, min_cost.data(), min_cost.size()));
  rebuild_prefix<<<1,32>>>(g.metric);
  CHECK_CUDA(cudaGetLastError());
  return 0;
}

int setup_compact(Graph& g, const int* off, const int* dest,
                  const std::vector<int>& incoming, const std::vector<int>& origin)
{
  if (!std::getenv("PA2_MAZE_SHARED") || !g.arcs) return 0;
  Compact& c = g.compact;
  std::vector<int> map(g.vertices,-1), offsets, in_offsets;
  for (int v = 0; v < g.vertices; ++v) {
    if (off[v] == off[v+1] && incoming[v] == incoming[v+1]) continue;
    map[v] = c.vertices++;
    offsets.push_back(off[v]);
    in_offsets.push_back(incoming[v]);
  }
  offsets.push_back(g.arcs);
  in_offsets.push_back(g.arcs);
  int device, limit;
  CHECK_CUDA(cudaGetDevice(&device));
  CHECK_CUDA(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
  // Each kernel also uses a small statically allocated BlockState.
  limit = std::max(0, limit - 512);
  const size_t distance_bytes = static_cast<size_t>(c.vertices) * sizeof(Distance);
  const size_t full_bytes = static_cast<size_t>(c.vertices) * (sizeof(Distance)+3*sizeof(int));
  if (distance_bytes > static_cast<size_t>(limit)) return 0;
  c.all_shared = full_bytes <= static_cast<size_t>(limit);
  c.shared_bytes = static_cast<int>(c.all_shared ? full_bytes : distance_bytes);
  CHECK_CUDA(cudaFuncSetAttribute(batch_search,cudaFuncAttributeMaxDynamicSharedMemorySize,limit));
  CHECK_CUDA(cudaFuncSetAttribute(commit,cudaFuncAttributeMaxDynamicSharedMemorySize,limit));
  std::vector<int> compact_next(g.arcs), compact_origin(g.arcs);
  for (int a = 0; a < g.arcs; ++a) {
    compact_next[a] = map[dest[a]];
    compact_origin[a] = map[origin[a]];
  }
  CHECK_CUDA(allocate(c.map,map.size()));
  CHECK_CUDA(allocate(c.offset,offsets.size()));
  CHECK_CUDA(allocate(c.incoming_offset,in_offsets.size()));
  CHECK_CUDA(allocate(c.next,g.arcs));
  CHECK_CUDA(allocate(c.origin,g.arcs));
  CHECK_CUDA(upload(c.map,map.data(),map.size()));
  CHECK_CUDA(upload(c.offset,offsets.data(),offsets.size()));
  CHECK_CUDA(upload(c.incoming_offset,in_offsets.data(),in_offsets.size()));
  CHECK_CUDA(upload(c.next,compact_next.data(),compact_next.size()));
  CHECK_CUDA(upload(c.origin,compact_origin.data(),compact_origin.size()));
  return 0;
}

int load_graph(GpuMaze& m, int vertices, int arcs, const int* off,
               const int* neighbors, const int* costs, const int* resources,
               int nr)
{
  Graph& g = m.graph;
  g.vertices = vertices;
  g.arcs = arcs;
  g.resources = nr;
  int metric_error = setup_metric(g, off, neighbors, costs);
  if (metric_error) return metric_error;
  g.fast_paths = !std::getenv("PA2_MAZE_DISABLE_FAST_PATH");
  if (const char* batch = std::getenv("PA2_MAZE_BATCH")) {
    const long n = std::strtol(batch, nullptr, 10);
    if (n > 0 && n <= 1024) m.batch_limit = static_cast<int>(n);
  }
  const int floor = arcs ? *std::min_element(costs, costs + arcs) : 1;
  std::vector<int> incoming(static_cast<size_t>(vertices) + 1, 0);
  for (int a = 0; a < arcs; ++a) ++incoming[neighbors[a] + 1];
  for (int v = 0; v < vertices; ++v) incoming[v + 1] += incoming[v];
  std::vector<int> cursor = incoming;
  std::vector<int> origin(arcs), incoming_arc(arcs);
  for (int v = 0; v < vertices; ++v) {
    for (int a = off[v]; a < off[v + 1]; ++a) {
      origin[a] = v;
      incoming_arc[cursor[neighbors[a]]++] = a;
    }
  }

  const int compact_error = setup_compact(g,off,neighbors,incoming,origin);
  if (compact_error) return compact_error;
  CHECK_CUDA(allocate(g.cost_floor, 1));
  CHECK_CUDA(upload(g.cost_floor, &floor, 1));
  CHECK_CUDA(allocate(g.offset, incoming.size()));
  CHECK_CUDA(allocate(g.incoming_offset, incoming.size()));
  CHECK_CUDA(allocate(g.next, arcs));
  CHECK_CUDA(allocate(g.cost, arcs));
  CHECK_CUDA(allocate(g.resource, arcs));
  CHECK_CUDA(allocate(g.incoming_arc, arcs));
  CHECK_CUDA(allocate(g.origin, arcs));
  CHECK_CUDA(allocate(m.owners, nr));
  CHECK_CUDA(allocate(m.trial, nr));
  CHECK_CUDA(upload(g.offset, off, incoming.size()));
  CHECK_CUDA(upload(g.incoming_offset, incoming.data(), incoming.size()));
  CHECK_CUDA(upload(g.next, neighbors, arcs));
  CHECK_CUDA(upload(g.cost, costs, arcs));
  CHECK_CUDA(upload(g.resource, resources, arcs));
  CHECK_CUDA(upload(g.incoming_arc, incoming_arc.data(), arcs));
  CHECK_CUDA(upload(g.origin, origin.data(), arcs));
  if (nr) CHECK_CUDA(cudaMemset(m.owners, 0xff, nr * sizeof(int)));
  CHECK_CUDA(cudaStreamSynchronize(nullptr));
  return 0;
}

int reserve_workspace(GpuMaze& m, int count, int stride)
{
  Work& w = m.work;
  if (w.slots > 0 && w.stride == stride && w.slots >= std::min(count, m.batch_limit))
    return 0;
  release(w);
  size_t free_bytes, total_bytes;
  CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
  const size_t per_query = static_cast<size_t>(m.graph.vertices)
      * (sizeof(Distance) + 3 * sizeof(int)) + (static_cast<size_t>(stride) + 5) * sizeof(int);
  const size_t budget = std::min(free_bytes / 2, size_t{512} << 20);
  const size_t slots_available = std::max<size_t>(1, budget / per_query);
  const int slots = static_cast<int>(std::min<size_t>(std::min(count, m.batch_limit), slots_available));
  const size_t entries = static_cast<size_t>(slots) * m.graph.vertices;
  CHECK_CUDA(allocate(w.distance, entries));
  CHECK_CUDA(allocate(w.queue_a, entries));
  CHECK_CUDA(allocate(w.queue_b, entries));
  CHECK_CUDA(allocate(w.enqueued, entries));
  CHECK_CUDA(allocate(w.source, slots));
  CHECK_CUDA(allocate(w.target, slots));
  CHECK_CUDA(allocate(w.net, slots));
  CHECK_CUDA(allocate(w.status, slots));
  CHECK_CUDA(allocate(w.length, slots));
  CHECK_CUDA(allocate(w.path, static_cast<size_t>(slots) * stride));
  w.slots = slots;
  w.stride = stride;
  return 0;
}

}  // namespace

extern "C" int gpu_maze_create(int vertices, int arcs, const int* off,
                               const int* neighbors, const int* costs,
                               const int* resources, int nr, GpuMaze** out)
{
  if (!out) return -1;
  *out = nullptr;
  if (vertices <= 0 || arcs < 0 || nr < 0 || !off ||
      (arcs && (!neighbors || !costs || !resources))) return -1;
  if (off[0] != 0 || off[vertices] != arcs) return -1;
  for (int v = 0; v < vertices; ++v)
    if (off[v] > off[v + 1]) return -1;
  for (int a = 0; a < arcs; ++a)
    if (neighbors[a] < 0 || neighbors[a] >= vertices || costs[a] <= 0 ||
        resources[a] < 0 || resources[a] >= nr) return -1;

  GpuMaze* m = new (std::nothrow) GpuMaze{};
  if (!m) return -2;
  int error;
  try {
    error = load_graph(*m, vertices, arcs, off, neighbors, costs, resources, nr);
  } catch (const std::bad_alloc&) {
    error = -2;
  }
  if (error) gpu_maze_destroy(m);
  else *out = m;
  return error;
}

extern "C" int gpu_maze_set_owners(GpuMaze* m, const int* owners)
{
  if (!m || (m->graph.resources && !owners)) return -1;
  for (int r = 0; r < m->graph.resources; ++r)
    if (owners[r] < -2) return -1;
  m->trial_stale = true;
  CHECK_CUDA(upload(m->trial, owners, m->graph.resources));
  // A following epoch can run on a nonblocking stream. Pageable-host H2D
  // calls can return once staged, before the DMA is visible on that stream.
  CHECK_CUDA(cudaStreamSynchronize(nullptr));
  std::swap(m->owners, m->trial);
  return 0;
}

extern "C" int gpu_maze_refresh_host(GpuMaze* m, int arc_count, const int* arc_ids,
                                     const int* costs, int release_count,
                                     const int* released)
{
  if (!m || arc_count < 0 || release_count < 0 ||
      (arc_count && (!arc_ids || !costs)) || (release_count && !released)) return -1;
  const size_t n = static_cast<size_t>(arc_count) + release_count;
  if (!n) return 0;
  for (int i = 0; i < arc_count; ++i)
    if (arc_ids[i] < 0 || arc_ids[i] >= m->graph.arcs || costs[i] <= 0) return -1;
  for (int i = 0; i < release_count; ++i)
    if (released[i] < 0 || released[i] >= m->graph.resources) return -1;
  try {
    m->transfer_host.resize(n);
  } catch (const std::bad_alloc&) {
    return -2;
  }
  for (int i = 0; i < arc_count; ++i)
    m->transfer_host[i] = {arc_ids[i], costs[i]};
  for (int i = 0; i < release_count; ++i)
    m->transfer_host[static_cast<size_t>(arc_count) + i] = {released[i], -1};
  if (n > m->transfer_capacity) {
    GpuMazeUpdate* next = nullptr;
    const size_t capacity = std::max(n, m->transfer_capacity * 2);
    CHECK_CUDA(allocate(next, capacity));
    cudaFree(m->transfer_device);
    m->transfer_device = next;
    m->transfer_capacity = capacity;
  }
  CHECK_CUDA(upload(m->transfer_device, m->transfer_host.data(), n));
  return gpu_maze_update_device(m, m->transfer_device, arc_count, nullptr,
                                m->transfer_device + arc_count, release_count, nullptr,
                                nullptr, nullptr);
}

extern "C" int gpu_maze_route(GpuMaze* m, int count, const int* sources,
                              const int* targets, const int* nets, int stride,
                              int* status, int* lengths, int* paths)
{
  if (!m || count < 0 || stride < 0) return -1;
  if (!count) return 0;
  if (!sources || !targets || !nets || !status || !lengths || (stride && !paths))
    return -1;
  for (int q = 0; q < count; ++q)
    if (sources[q] < 0 || sources[q] >= m->graph.vertices || targets[q] < 0 ||
        targets[q] >= m->graph.vertices || nets[q] < 0) return -1;

  const int error = reserve_workspace(*m, count, stride);
  if (error) return error;
  const Graph g = m->graph;
  const Work w = m->work;
  if (m->trial_stale && g.resources)
    CHECK_CUDA(cudaMemcpy(m->trial, m->owners, g.resources * sizeof(int), cudaMemcpyDeviceToDevice));
  m->trial_stale = true;
  RouteTiming timing;
  CHECK_CUDA(timing.init());
  for (int first = 0; first < count;) {
    CHECK_CUDA(timing.mark(0));
    const int n = std::min(count - first, w.slots);
    CHECK_CUDA(upload(w.source, sources + first, n));
    CHECK_CUDA(upload(w.target, targets + first, n));
    CHECK_CUDA(upload(w.net, nets + first, n));
    CHECK_CUDA(timing.mark(1));
    batch_search<<<n, threads, g.compact.shared_bytes>>>(g, w, m->trial);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(timing.mark(2));
    commit<<<1, threads, g.compact.shared_bytes>>>(g, w, m->trial, n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(timing.mark(3));
    CHECK_CUDA(download(status + first, w.status, n));
    CHECK_CUDA(download(lengths + first, w.length, n));
    if (stride)
      CHECK_CUDA(download(paths + static_cast<size_t>(first) * stride, w.path,
                          static_cast<size_t>(n) * stride));
    CHECK_CUDA(timing.mark(4));
    CHECK_CUDA(timing.accumulate());
    first += n;
  }
  if (timing.active) {
    std::fprintf(stderr, "[maze] queries=%d slots=%d stream_ms upload=%.4f "
                 "search=%.4f commit=%.4f download=%.4f\n", count, w.slots,
                 timing.sums[0], timing.sums[1], timing.sums[2], timing.sums[3]);
  }
  std::swap(m->owners, m->trial);
  return 0;
}

namespace {

struct UpdateFence {
  cudaStream_t stream;
  bool pending = true;
  ~UpdateFence() { if (pending) cudaStreamSynchronize(stream); }
};

struct DeviceUpdates {
  const GpuMazeUpdate* entries;
  const unsigned long long* size;
  int capacity;
  int id_limit;
  int min_value;
  unsigned long long* winner;
};

__device__ void choose_winners(DeviceUpdates list, unsigned long long epoch, int* invalid)
{
  const unsigned long long n = list.size ? *list.size : list.capacity;
  if (n > static_cast<unsigned>(list.capacity)) {
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicExch(invalid, 1);
    return;
  }
  const unsigned step = blockDim.x * gridDim.x;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
    const auto u = list.entries[i];
    if (u.id < 0 || u.id >= list.id_limit || u.value < list.min_value) {
      atomicExch(invalid, 1);
    } else {
      atomicMax(list.winner + u.id, epoch | i);
    }
  }
}

__global__ void validate_updates(DeviceUpdates arcs, DeviceUpdates owners,
                                 unsigned long long epoch, int* invalid)
{
  choose_winners(arcs, epoch, invalid);
  choose_winners(owners, epoch, invalid);
}

__device__ void apply_winners(DeviceUpdates list, unsigned long long epoch,
                              int* storage, int* mirror, int* cost_floor, const Graph& g)
{
  const unsigned long long n = list.size ? *list.size : list.capacity;
  const unsigned step = blockDim.x * gridDim.x;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
    const auto u = list.entries[i];
    if (list.winner[u.id] != (epoch | i)) continue;
    storage[u.id] = u.value;
    if (mirror) mirror[u.id] = u.value;
    // A conservative lower bound is enough for the short-path proof. Decreases
    // become visible immediately, while an increase can safely retain an old bound.
    if (cost_floor) {
      atomicMin(cost_floor, u.value);
      if (g.metric.entries) {
        const int plane = plane_index(g.metric, g.origin[u.id], g.next[u.id]);
        atomicMin(g.metric.minimum + plane, u.value);
      }
    }
  }
}

__global__ void apply_updates(DeviceUpdates arcs, DeviceUpdates owner_updates,
                              unsigned long long epoch, const int* invalid,
                              Graph g, int* owners, int* trial)
{
  if (*invalid) return;
  apply_winners(arcs, epoch, g.cost, nullptr, g.cost_floor, g);
  apply_winners(owner_updates, epoch, owners, trial, nullptr, g);
}

}  // namespace

extern "C" int gpu_maze_update_device(GpuMaze* m,
                                      const GpuMazeUpdate* arc_updates, int arc_capacity,
                                      const unsigned long long* arc_count_d,
                                      const GpuMazeUpdate* owner_updates, int owner_capacity,
                                      const unsigned long long* owner_count_d,
                                      cudaStream_t stream, cudaEvent_t producer_ready)
{
  if (!m || arc_capacity < 0 || owner_capacity < 0 ||
      (arc_capacity && !arc_updates) || (owner_capacity && !owner_updates)) return -1;
  UpdateFence fence{stream};
  if (producer_ready) CHECK_CUDA(cudaStreamWaitEvent(stream, producer_ready, 0));
  const Graph& g = m->graph;
  if (!m->invalid) CHECK_CUDA(allocate(m->invalid, 1));
  if (!m->arc_winner) CHECK_CUDA(allocate(m->arc_winner, g.arcs));
  if (!m->owner_winner) CHECK_CUDA(allocate(m->owner_winner, g.resources));
  // Reinitialize rank arrays on the first update and at the 32-bit epoch wrap.
  if (m->epoch == 0 || m->epoch == std::numeric_limits<unsigned>::max()) {
    if (g.arcs)
      CHECK_CUDA(cudaMemsetAsync(m->arc_winner, 0, g.arcs * sizeof(*m->arc_winner), stream));
    if (g.resources)
      CHECK_CUDA(cudaMemsetAsync(m->owner_winner, 0, g.resources * sizeof(*m->owner_winner), stream));
    m->epoch = 0;
  }
  const unsigned long long epoch = static_cast<unsigned long long>(++m->epoch) << 32;
  const DeviceUpdates arcs{arc_updates, arc_count_d, arc_capacity, g.arcs, 1, m->arc_winner};
  const DeviceUpdates owners{owner_updates, owner_count_d, owner_capacity,
                            g.resources, -2, m->owner_winner};
  const unsigned count = std::max(arc_capacity, owner_capacity);
  const int blocks = static_cast<int>(std::min(4096U, std::max(1U, (count + threads-1)/threads)));
  CHECK_CUDA(cudaMemsetAsync(m->invalid, 0, sizeof(int), stream));
  validate_updates<<<blocks, threads, 0, stream>>>(arcs, owners, epoch, m->invalid);
  CHECK_CUDA(cudaGetLastError());
  // A prior route swaps a transactional reservation buffer into place. Restore
  // the shadow from its authoritative counterpart once before a sparse epoch.
  if (m->trial_stale && g.resources)
    CHECK_CUDA(cudaMemcpyAsync(m->trial, m->owners, g.resources * sizeof(int),
                               cudaMemcpyDeviceToDevice, stream));
  apply_updates<<<blocks, threads, 0, stream>>>(arcs, owners, epoch, m->invalid,
                                                g, m->owners, m->trial);
  CHECK_CUDA(cudaGetLastError());
  if (arc_capacity && g.metric.entries) {
    rebuild_prefix<<<1,32,0,stream>>>(g.metric);
    CHECK_CUDA(cudaGetLastError());
  }
  int invalid = 0;
  CHECK_CUDA(cudaMemcpyAsync(&invalid, m->invalid, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  fence.pending = false;
  m->trial_stale = false;
  return invalid ? -1 : 0;
}

#include "packed_tiles.inc"
