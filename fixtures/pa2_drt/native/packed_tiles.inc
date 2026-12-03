// Compiled in maze.cu to use the identical search and resource-commit kernels.
#include <cstring>
#include <set>

#include "packed_tiles.h"

namespace {
struct TileLaunch
{
  Graph graph;
  Work work;
  const int* published;
  int* pending;
  int count;
  bool copy_owners;
};
struct TileJob
{
  int tile, query;
};
__global__ void prepare_tile_owners(const TileLaunch* tiles)
{
  const auto t = tiles[blockIdx.x];
  if (t.copy_owners)
    for (int r = threadIdx.x; r < t.graph.resources; r += blockDim.x)
      t.pending[r] = t.published[r];
}
__global__ void search_tiles(const TileLaunch* tiles, const TileJob* jobs)
{
  __shared__ BlockState state;
  const TileJob job = jobs[blockIdx.x];
  const auto tile = tiles[job.tile];
  search(tile.graph, tile.work, tile.pending, job.query, state);
}
__global__ void commit_tiles(const TileLaunch* tiles)
{
  __shared__ BlockState state;
  const auto t = tiles[blockIdx.x];
  commit_in_order(t.graph, t.work, t.pending, t.count, state);
}
}  // namespace
struct GpuMazeBundle
{
  std::vector<GpuMaze*> tiles;
  std::vector<int> starts;
  int count = 0, stride = 0;
  TileLaunch *host_tiles = nullptr, *device_tiles = nullptr;
  TileJob* jobs = nullptr;
  int *input = nullptr, *output = nullptr, *host_input = nullptr,
      *host_output = nullptr;
  cudaStream_t stream = nullptr;
};
extern "C" void gpu_maze_bundle_destroy(GpuMazeBundle* b)
{
  if (!b)
    return;
  if (b->stream)
    cudaStreamSynchronize(b->stream);
  cudaFree(b->device_tiles);
  cudaFree(b->jobs);
  cudaFree(b->input);
  cudaFree(b->output);
  cudaFreeHost(b->host_tiles);
  cudaFreeHost(b->host_input);
  cudaFreeHost(b->host_output);
  if (b->stream)
    cudaStreamDestroy(b->stream);
  delete b;
}
namespace {
int initialize_bundle(GpuMazeBundle& b,
                      int nt,
                      GpuMaze* const* tiles,
                      const int* counts,
                      int stride)
{
  std::set<GpuMaze*> unique;
  std::vector<TileJob> jobs;
  for (int i = 0; i < nt; ++i) {
    if (!tiles[i] || !unique.insert(tiles[i]).second || counts[i] <= 0
        || counts[i] > tiles[i]->batch_limit
        || counts[i] > std::numeric_limits<int>::max() - b.count)
      return -1;
    b.starts.push_back(b.count);
    b.count += counts[i];
    b.tiles.push_back(tiles[i]);
    if (int e = reserve_workspace(*tiles[i], counts[i], stride))
      return e;
    if (tiles[i]->work.slots < counts[i])
      return -1;
    for (int q = 0; q < counts[i]; ++q)
      jobs.push_back({i, q});
  }
  b.starts.push_back(b.count);
  b.stride = stride;
  size_t ni = size_t(b.count) * 3, no = size_t(b.count) * (size_t(stride) + 2);
  if (no > std::numeric_limits<size_t>::max() / sizeof(int))
    return -1;
  CHECK_CUDA(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
  CHECK_CUDA(allocate(b.jobs, jobs.size()));
  CHECK_CUDA(allocate(b.device_tiles, nt));
  CHECK_CUDA(allocate(b.input, ni));
  CHECK_CUDA(allocate(b.output, no));
  CHECK_CUDA(cudaMallocHost(&b.host_input, ni * sizeof(int)));
  CHECK_CUDA(cudaMallocHost(&b.host_output, no * sizeof(int)));
  CHECK_CUDA(cudaMallocHost(&b.host_tiles, size_t(nt) * sizeof(TileLaunch)));
  CHECK_CUDA(upload(b.jobs, jobs.data(), jobs.size()));
  CHECK_CUDA(cudaStreamSynchronize(nullptr));
  return 0;
}
}  // namespace
extern "C" int gpu_maze_bundle_create(int n,
                                      GpuMaze* const* tiles,
                                      const int* counts,
                                      int stride,
                                      GpuMazeBundle** out)
{
  if (!out)
    return -1;
  *out = nullptr;
  if (n < 1 || !tiles || !counts || stride <= 0)
    return -1;
  auto b = new (std::nothrow) GpuMazeBundle{};
  if (!b)
    return -2;
  int error = 0;
  try {
    error = initialize_bundle(*b, n, tiles, counts, stride);
  } catch (const std::bad_alloc&) {
    error = -2;
  }
  if (error)
    gpu_maze_bundle_destroy(b);
  else
    *out = b;
  return error;
}
extern "C" int gpu_maze_bundle_route(GpuMazeBundle* b,
                                     const int* sources,
                                     const int* targets,
                                     const int* nets,
                                     int* status,
                                     int* lengths,
                                     int* arcs)
{
  if (!b || !sources || !targets || !nets || !status || !lengths || !arcs)
    return -1;
  int n = b->count, nt = int(b->tiles.size());
  for (int t = 0; t < nt; ++t) {
    const auto* g = b->tiles[t];
    if (g->work.slots < b->starts[t + 1] - b->starts[t]
        || g->work.stride != b->stride)
      return -1;
    for (int q = b->starts[t]; q < b->starts[t + 1]; ++q)
      if (sources[q] < 0 || sources[q] >= g->graph.vertices || targets[q] < 0
          || targets[q] >= g->graph.vertices || nets[q] < 0)
        return -1;
  }
  for (int t = 0; t < nt; ++t) {
    GpuMaze* g = b->tiles[t];
    int offset = b->starts[t], count = b->starts[t + 1] - offset;
    Work w = g->work;
    w.source = b->input + offset;
    w.target = b->input + n + offset;
    w.net = b->input + size_t(n) * 2 + offset;
    w.status = b->output + offset;
    w.length = b->output + n + offset;
    w.path = b->output + size_t(n) * 2 + size_t(offset) * b->stride;
    b->host_tiles[t]
        = {g->graph, w, g->owners, g->trial, count, g->trial_stale};
    g->trial_stale = true;
  }
  const size_t bytes = size_t(n) * sizeof(int);
  std::memcpy(b->host_input, sources, bytes);
  std::memcpy(b->host_input + n, targets, bytes);
  std::memcpy(b->host_input + size_t(n) * 2, nets, bytes);
  auto st = b->stream;
  cudaError_t e = cudaMemcpyAsync(b->device_tiles,
                                  b->host_tiles,
                                  size_t(nt) * sizeof(TileLaunch),
                                  cudaMemcpyHostToDevice,
                                  st);
  if (!e)
    e = cudaMemcpyAsync(
        b->input, b->host_input, 3 * bytes, cudaMemcpyHostToDevice, st);
  if (!e) {
    prepare_tile_owners<<<nt, threads, 0, st>>>(b->device_tiles);
    e = cudaGetLastError();
  }
  if (!e) {
    search_tiles<<<n, threads, 0, st>>>(b->device_tiles, b->jobs);
    e = cudaGetLastError();
  }
  if (!e) {
    commit_tiles<<<nt, threads, 0, st>>>(b->device_tiles);
    e = cudaGetLastError();
  }
  if (!e)
    e = cudaMemcpyAsync(b->host_output,
                        b->output,
                        bytes * (size_t(b->stride) + 2),
                        cudaMemcpyDeviceToHost,
                        st);
  auto end = cudaStreamSynchronize(st);
  if (e || end)
    return int(e ? e : end);
  std::memcpy(status, b->host_output, bytes);
  std::memcpy(lengths, b->host_output + n, bytes);
  std::memcpy(arcs, b->host_output + size_t(n) * 2, bytes * b->stride);
  for (auto g : b->tiles)
    std::swap(g->owners, g->trial);
  return 0;
}
