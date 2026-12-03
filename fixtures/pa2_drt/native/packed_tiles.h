#pragma once
#include "maze.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct GpuMazeBundle GpuMazeBundle;
// Distinct tile handles must have physically independent write sets including
// halos. A bundle borrows the handles and fixes query counts and output stride.
// No concurrent host operation on those handles while this API is in progress.
int gpu_maze_bundle_create(int tile_count,
                           GpuMaze* const* tiles,
                           const int* counts,
                           int path_stride,
                           GpuMazeBundle** out);
// Host arrays concatenate each tile's requests in input order. A route only
// modifies that tile's resources. Only successful API calls publish all tiles.
int gpu_maze_bundle_route(GpuMazeBundle* bundle,
                          const int* sources,
                          const int* targets,
                          const int* nets,
                          int* status,
                          int* lengths,
                          int* arcs);
void gpu_maze_bundle_destroy(GpuMazeBundle* bundle);
#ifdef __cplusplus
}
#endif
