#ifndef PA2_GPU_MAZE_H
#define PA2_GPU_MAZE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GpuMaze GpuMaze;

enum GpuMazeStatus {
  GPU_MAZE_ROUTED = 0,
  GPU_MAZE_UNREACHABLE = 1,
  GPU_MAZE_PATH_CAPACITY = 2,
  GPU_MAZE_CONFLICT = 3
};

// Arrays are host-accessible. Each directed CSR arc carries a positive cost
// and a physical resource ID. Reverse arcs can share the same resource.
// A handle belongs to the CUDA device current at creation. Use sequentially.
// API returns 0 for success, -1 for invalid arguments, -2 for a host
// allocation failure, or a positive CUDA runtime error code.
int gpu_maze_create(int vertex_count, int arc_count, const int* offsets,
                    const int* neighbors, const int* costs,
                    const int* resource_ids, int resource_count, GpuMaze** out);

// Initial owners default to -1 (free). Set an owner to -2 to block a resource,
// or to a nonnegative net ID to reserve it for that net.
int gpu_maze_set_owners(GpuMaze* maze, const int* owners);

// Refresh a retained worker graph from host arrays. Arc costs are absolute and
// must be positive. The last occurrence of an arc ID wins. Release IDs clear
// previous reservations to -1. Invalid data rejects both sets of changes.
int gpu_maze_refresh_host(GpuMaze* maze, int arc_count, const int* arc_ids,
                          const int* costs, int release_count,
                          const int* released_resource_ids);

// Each source/target/net triple is one two-pin request. Commits run in input
// order within the initial batch and subsequent batches. A conflicting search
// retries once with the latest owners. Conflicts with no available detour
// report GPU_MAZE_CONFLICT. Successful paths reserve resources across calls.
// On API error no new reservations are published. Discard outputs on error.
// path_arc_ids[q * max_path_edges ...] lists CSR arc IDs from source to target.
// Failed and empty paths both have length 0; check status to distinguish.
// Output padding is unspecified. All queries in one API call share a graph.
int gpu_maze_route(GpuMaze* maze, int query_count, const int* sources,
                   const int* targets, const int* net_ids, int max_path_edges,
                   int* status, int* path_edge_counts, int* path_arc_ids);

void gpu_maze_destroy(GpuMaze* maze);

#ifdef __cplusplus
}
#endif
#endif
