#ifndef PA2_GPU_MAZE_UPDATE_H
#define PA2_GPU_MAZE_UPDATE_H

#include "maze.h"
#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GpuMazeUpdate {
  int id;
  int value;
} GpuMazeUpdate;

// Device-resident sparse updates. Arc values replace costs (>0). Owner values
// replace reservations (-2 blocked, -1 free, >=0 net ID). Optional device
// counts select a prefix of each array, bounded by capacity. A null count
// selects the entire array. The last array index for a repeated ID wins.
// Make the producer order deterministic when repeated IDs carry different values.
// An invalid count or entry rejects both arrays atomically and returns -1.
// The stream waits for producer_ready when supplied. This function synchronizes
// the supplied stream before returning, so subsequent serialized API calls can
// use the result on another stream. Device inputs may then be reused or freed.
int gpu_maze_update_device(GpuMaze* maze,
                           const GpuMazeUpdate* arc_updates, int arc_capacity,
                           const unsigned long long* arc_count_d,
                           const GpuMazeUpdate* owner_updates, int owner_capacity,
                           const unsigned long long* owner_count_d,
                           cudaStream_t stream, cudaEvent_t producer_ready);
#ifdef __cplusplus
}
#endif
#endif
