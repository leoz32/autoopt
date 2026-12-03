#pragma once

// The runner specializes a translation unit with TASK, KERNEL, THREADS and
// UNROLL. All pointers address the full tensors. Only [lo,lo+count) of the
// first dimension belongs to this stream. Shared operands are ready at launch.
namespace suite_kernels {
static_assert(THREADS == 64 || THREADS == 128 || THREADS == 256);
static_assert(UNROLL == 1 || UNROLL == 2 || UNROLL == 4);
static_assert(TASK >= 0 && TASK < 6 && KERNEL >= 0 && KERNEL < 4);
constexpr int unroll_count = UNROLL;
constexpr unsigned mask = 0xffffffffu;

__device__ inline float warp_sum(float x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(mask, x, d);
    return x;
}

#if TASK == 0
// One head, width 32. Online state is a running maximum, a denominator
// and an unnormalized output vector in the same exponential scale.
constexpr int head = 32;

__global__ void scalar_attention(int lo, int count, int n, const float* q,
                                 const float* key, const float* value, float* out) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count * n) return;
    int base = (lo + row / n) * n * head;
    int qi = base + (row % n) * head;
    float acc[head] = {};
    float hi = -INFINITY, mass = 0;
    #pragma unroll unroll_count
    for (int j = 0; j < n; ++j) {
        int offset = base + j * head;
        float dot = 0;
        #pragma unroll
        for (int d = 0; d < head; ++d)
            dot += q[qi+d] * key[offset+d];
        float score = dot * rsqrtf(float(head));
        float next = fmaxf(hi, score);
        float prior = expf(hi-next), weight = expf(score-next);
        #pragma unroll
        for (int d = 0; d < head; ++d)
            acc[d] = prior * acc[d] + weight * value[offset+d];
        mass = prior * mass + weight;
        hi = next;
    }
    #pragma unroll
    for (int d = 0; d < head; ++d) out[qi+d] = acc[d] / mass;
}

__global__ void warp_attention(int lo, int count, int n, const float* q,
                               const float* key, const float* value, float* out) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= count * n) return;
    int base = (lo + row / n) * n * head + (threadIdx.x & 31);
    int qi = base + (row % n) * head;
    float query = q[qi], hi = -INFINITY, mass = 0, acc = 0;
    #pragma unroll unroll_count
    for (int j = 0; j < n; ++j) {
        int at = base + j * head;
        float score = warp_sum(query * key[at]) * rsqrtf(float(head));
        float next = fmaxf(hi, score);
        float prior = expf(hi-next), weight = expf(score-next);
        acc = prior * acc + weight * value[at];
        mass = prior * mass + weight;
        hi = next;
    }
    out[qi] = acc / mass;
}

template<int Tile, bool TileMax>
__global__ void tiled_attention(int lo, int n, const float* q, const float* key,
                                const float* value, float* out) {
    constexpr int queries = THREADS / 32;
    __shared__ float keys[Tile][head], values[Tile][head];
    int groups = (n + queries - 1) / queries;
    int base = (lo + blockIdx.x / groups) * n * head;
    int row = (blockIdx.x % groups) * queries + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int qi = base + row * head + lane;
    float query = row < n ? q[qi] : 0;
    float hi = -INFINITY, mass = 0, acc = 0;
    for (int j = 0; j < n; j += Tile) {
        int size = n-j < Tile ? n-j : Tile;
        for (int i = threadIdx.x; i < size * head; i += THREADS) {
            keys[i/head][i%head] = key[base+j*head+i];
            values[i/head][i%head] = value[base+j*head+i];
        }
        __syncthreads();
        if (row < n) {
            if constexpr (TileMax) {
                float score[Tile];
                float next = hi;
                #pragma unroll unroll_count
                for (int i = 0; i < size; ++i) {
                    score[i] = warp_sum(query * keys[i][lane]) * rsqrtf(float(head));
                    next = fmaxf(next, score[i]);
                }
                float prior = expf(hi-next);
                acc *= prior;
                mass *= prior;
                hi = next;
                #pragma unroll unroll_count
                for (int i = 0; i < size; ++i) {
                    float weight = expf(score[i]-hi);
                    acc += weight * values[i][lane];
                    mass += weight;
                }
            } else {
                #pragma unroll unroll_count
                for (int i = 0; i < size; ++i) {
                    float score = warp_sum(query * keys[i][lane]) * rsqrtf(float(head));
                    float next = fmaxf(hi, score);
                    float prior = expf(hi-next), weight = expf(score-next);
                    acc = prior * acc + weight * values[i][lane];
                    mass = prior * mass + weight;
                    hi = next;
                }
            }
        }
        __syncthreads();
    }
    if (row < n) out[qi] = acc / mass;
}

#elif TASK == 1
__device__ inline float silu(float x) { return x / (1.f + expf(-x)); }

__global__ void scalar_gemm(int lo, int count, int n, int k, const float* a,
                            const float* b, const float* bias, float* out) {
    int i = blockIdx.y * 16 + threadIdx.y, j = blockIdx.x * 16 + threadIdx.x;
    if (i >= count || j >= n) return;
    float sum = 0;
    #pragma unroll unroll_count
    for (int t = 0; t < k; ++t) sum += a[(lo+i)*k+t] * b[t*n+j];
    out[(lo+i)*n+j] = silu(sum + bias[j]);
}

// A 16x16 CTA produces 16x16, 32x16 or 32x32 outputs. Threads cooperate
// on both loads, and padded lanes still participate in both barriers.
template<int Rows, int Cols, int Pad>
__global__ void tiled_gemm(int lo, int count, int n, int k, const float* a,
                           const float* b, const float* bias, float* out) {
    __shared__ float lhs[16*Rows][16+Pad], rhs[16][16*Cols+Pad];
    int x = threadIdx.x, y = threadIdx.y;
    int i = blockIdx.y * 16 * Rows + y, j = blockIdx.x * 16 * Cols + x;
    float sum[Rows][Cols] = {};
    for (int t = 0; t < k; t += 16) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            int row = i + 16*r;
            lhs[y+16*r][x] = row < count && t+x < k ? a[(lo+row)*k+t+x] : 0;
        }
        #pragma unroll
        for (int c = 0; c < Cols; ++c) {
            int col = j + 16*c;
            rhs[y][x+16*c] = t+y < k && col < n ? b[(t+y)*n+col] : 0;
        }
        __syncthreads();
        #pragma unroll unroll_count
        for (int d = 0; d < 16; ++d) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r)
                #pragma unroll
                for (int c = 0; c < Cols; ++c)
                    sum[r][c] += lhs[y+16*r][d] * rhs[d][x+16*c];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int c = 0; c < Cols; ++c) {
            int row = i + 16*r, col = j + 16*c;
            if (row < count && col < n)
                out[(lo+row)*n+col] = silu(sum[r][c] + bias[col]);
        }
    }
}

#elif TASK == 2 || TASK == 3
// All vector loads start on a 16-byte boundary even when the row width
// is odd. Scalar work covers the short prefix and the final 0..3 elements.
__device__ inline int prefix(int offset, int width) {
    int n = (4 - (offset & 3)) & 3;
    return n < width ? n : width;
}

template<bool Maximum>
__device__ inline float block_reduce(float x) {
    __shared__ float partial[THREADS];
    partial[threadIdx.x] = x;
    __syncthreads();
    for (int stride = THREADS/2; stride; stride >>= 1) {
        if (threadIdx.x < stride) {
            float other = partial[threadIdx.x+stride];
            float first = partial[threadIdx.x];
            partial[threadIdx.x] = Maximum ? fmaxf(first, other) : first + other;
        }
        __syncthreads();
    }
    return partial[0];
}

#if TASK == 2
__device__ inline float warp_block_sum(float x) {
    __shared__ float partial[THREADS/32];
    float value = warp_sum(x);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x/32] = value;
    __syncthreads();
    return warp_sum((threadIdx.x & 31) < THREADS/32 ? partial[threadIdx.x & 31] : 0.f);
}

__global__ void residual(int lo, int count, int k, const float* x, const float* y,
                         const float* weight, float* out) {
    int local = KERNEL == 0 ? blockIdx.x * blockDim.x + threadIdx.x : blockIdx.x;
    if (local >= count) return;
    int base = (lo + local) * k;
    int first = KERNEL == 0 ? 0 : threadIdx.x;
    int stride = KERNEL == 0 ? 1 : THREADS;
    float sum = 0;
    if constexpr (KERNEL == 3) {
        int p = prefix(base,k), stop = p + ((k-p)/4)*4;
        if (first < p) {
            float v = x[base+first] + y[base+first];
            sum += v*v;
        }
        #pragma unroll unroll_count
        for (int i = p+4*first; i < stop; i += 4*stride) {
            float4 a = *reinterpret_cast<const float4*>(x+base+i);
            float4 b = *reinterpret_cast<const float4*>(y+base+i);
            float u = a.x+b.x, v = a.y+b.y, t = a.z+b.z, z = a.w+b.w;
            sum += u*u + v*v + t*t + z*z;
        }
        if (stop+first < k) {
            float v = x[base+stop+first] + y[base+stop+first];
            sum += v*v;
        }
    } else {
        #pragma unroll unroll_count
        for (int i = first; i < k; i += stride) {
            float v = x[base+i] + y[base+i];
            sum += v*v;
        }
    }
    if constexpr (KERNEL == 1) sum = block_reduce<false>(sum);
    if constexpr (KERNEL >= 2) sum = warp_block_sum(sum);
    float scale = rsqrtf(sum / k + 1e-5f);
    #pragma unroll unroll_count
    for (int i = first; i < k; i += stride)
        out[base+i] = (x[base+i]+y[base+i]) * scale * weight[i];
}

#else
struct LogSum { float hi, mass; };

__device__ inline LogSum combine(LogSum a, LogSum b) {
    if (b.mass == 0) return a;
    if (a.mass == 0) return b;
    if (a.hi >= b.hi) return {a.hi, a.mass + b.mass * expf(b.hi-a.hi)};
    return {b.hi, b.mass + a.mass * expf(a.hi-b.hi)};
}

__device__ inline LogSum warp_merge(LogSum x) {
    for (int d = 16; d; d >>= 1) {
        LogSum other = {__shfl_xor_sync(mask, x.hi, d),
                        __shfl_xor_sync(mask, x.mass, d)};
        x = combine(x,other);
    }
    return x;
}

__global__ void xent(int lo, int count, int k, const float* x, const int* label,
                     float* out) {
    int local = KERNEL == 0 ? blockIdx.x * blockDim.x + threadIdx.x : blockIdx.x;
    if (local >= count) return;
    int row = lo+local, base = row*k;
    int first = KERNEL == 0 ? 0 : threadIdx.x;
    int stride = KERNEL == 0 ? 1 : THREADS;
    LogSum state = {-INFINITY,0};
    if constexpr (KERNEL < 2) {
        #pragma unroll unroll_count
        for (int i = first; i < k; i += stride) state.hi = fmaxf(state.hi,x[base+i]);
        if constexpr (KERNEL == 1) state.hi = block_reduce<true>(state.hi);
        #pragma unroll unroll_count
        for (int i = first; i < k; i += stride) state.mass += expf(x[base+i]-state.hi);
        if constexpr (KERNEL == 1) state.mass = block_reduce<false>(state.mass);
    } else {
        if constexpr (KERNEL == 3) {
            int p = prefix(base,k), stop = p + ((k-p)/4)*4;
            if (first < p) state = {x[base+first],1};
            #pragma unroll unroll_count
            for (int i = p+4*first; i < stop; i += 4*stride) {
                float4 v = *reinterpret_cast<const float4*>(x+base+i);
                state = combine(state,{v.x,1});
                state = combine(state,{v.y,1});
                state = combine(state,{v.z,1});
                state = combine(state,{v.w,1});
            }
            if (stop+first < k) state = combine(state,{x[base+stop+first],1});
        } else {
            #pragma unroll unroll_count
            for (int i = first; i < k; i += stride) state = combine(state,{x[base+i],1});
        }
        __shared__ LogSum partial[THREADS/32];
        state = warp_merge(state);
        if ((first & 31) == 0) partial[first/32] = state;
        __syncthreads();
        if (first < 32) {
            state = first < THREADS/32 ? partial[first] : LogSum{-INFINITY,0};
            state = warp_merge(state);
        }
    }
    if (first == 0) out[row] = (state.hi - x[base+label[row]]) + logf(state.mass);
}
#endif

#elif TASK == 4
// Group width 8 lets a warp process four short rows. Even the last warp's
// empty groups reach every shuffle with a zero partial sum.
template<int Width, bool ReadOnly>
__global__ void csr(int lo, int count, const float* values, const float* vector,
                    const int* ptr, const int* idx, float* out) {
    int local = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
    int row = lo + local, lane = threadIdx.x % Width;
    float sum = 0;
    if (local < count) {
        #pragma unroll unroll_count
        for (int p = ptr[row]+lane; p < ptr[row+1]; p += Width) {
            if constexpr (ReadOnly)
                sum += __ldg(values+p) * __ldg(vector+__ldg(idx+p));
            else
                sum += values[p] * vector[idx[p]];
        }
    }
    for (int d = Width/2; d; d >>= 1)
        sum += __shfl_down_sync(mask,sum,d,Width);
    if (!lane && local < count) out[row] = sum;
}

#elif TASK == 5
__device__ inline float pixel(const float* x, int i, int j, int h, int w) {
    return i >= 0 && i < h && j >= 0 && j < w ? x[i*w+j] : 0.f;
}

template<bool Interior>
__global__ void direct_conv(int lo, int count, int h, int w, const float* x,
                            const float* filter, float* out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count*h*w) return;
    int i = (t/w)%h, j = t%w, base = (lo + t/(h*w))*h*w;
    float sum = 0;
    if (Interior && i > 0 && i+1 < h && j > 0 && j+1 < w) {
        int at = base + (i-1)*w + j-1;
        #pragma unroll
        for (int u = 0; u < 3; ++u)
            #pragma unroll
            for (int v = 0; v < 3; ++v)
                sum += x[at+u*w+v] * filter[3*u+v];
    } else {
        #pragma unroll unroll_count
        for (int d = 0; d < 9; ++d)
            sum += pixel(x+base,i+d/3-1,j+d%3-1,h,w) * filter[d];
    }
    out[lo*h*w+t] = sum;
}

template<int Outputs>
__global__ void halo_conv(int lo, int h, int w, const float* x, const float* filter, float* out) {
    constexpr int width = 16*Outputs, height = THREADS/16;
    __shared__ float tile[height+2][width+2];
    int nx = (w+width-1)/width, ny = (h+height-1)/height;
    int base = (lo + blockIdx.x/(nx*ny))*h*w;
    int top = ((blockIdx.x/nx)%ny)*height, left = (blockIdx.x%nx)*width;
    for (int t = threadIdx.x; t < (height+2)*(width+2); t += THREADS) {
        int u = t/(width+2), v = t%(width+2);
        tile[u][v] = pixel(x+base,top+u-1,left+v-1,h,w);
    }
    __syncthreads();
    int i = threadIdx.x/16;
    #pragma unroll
    for (int q = 0; q < Outputs; ++q) {
        int j = (threadIdx.x%16) + q*16;
        if (top+i >= h || left+j >= w) continue;
        float sum = 0;
        #pragma unroll unroll_count
        for (int d = 0; d < 9; ++d) sum += tile[i+d/3][j+d%3] * filter[d];
        out[base+(top+i)*w+left+j] = sum;
    }
}
#endif

inline int blocks(int n, int width) { return (n + width - 1) / width; }
} // namespace suite_kernels

static void launch(cudaStream_t s, int lo, int count, int m, int n, int k,
                   const float* x, const float* y, const float* w,
                   const int* ptr, const int* idx, float* out) {
    using namespace suite_kernels;
    if (!count) return;
#if TASK == 0
    static_assert(head == 32);
    if constexpr (KERNEL == 0)
        scalar_attention<<<blocks(count*n,THREADS),THREADS,0,s>>>(lo,count,n,x,y,w,out);
    else if constexpr (KERNEL == 1)
        warp_attention<<<blocks(count*n,THREADS/32),THREADS,0,s>>>(lo,count,n,x,y,w,out);
    else {
        int grid = count * blocks(n,THREADS/32);
        tiled_attention<KERNEL == 2 ? 8 : 16, KERNEL == 3><<<grid,THREADS,0,s>>>(lo,n,x,y,w,out);
    }
#elif TASK == 1
    constexpr int rows = KERNEL >= 2 ? 2 : 1, cols = KERNEL == 3 ? 2 : 1;
    dim3 grid(blocks(n,16*cols),blocks(count,16*rows)), block(16,16);
    if constexpr (KERNEL == 0)
        scalar_gemm<<<grid,block,0,s>>>(lo,count,n,k,x,y,w,out);
    else
        tiled_gemm<rows,cols,KERNEL == 3 ? 1 : 0><<<grid,block,0,s>>>(lo,count,n,k,x,y,w,out);
#elif TASK == 2
    int grid = KERNEL == 0 ? blocks(count,THREADS) : count;
    residual<<<grid,THREADS,0,s>>>(lo,count,k,x,y,w,out);
#elif TASK == 3
    int grid = KERNEL == 0 ? blocks(count,THREADS) : count;
    xent<<<grid,THREADS,0,s>>>(lo,count,k,x,idx,out);
#elif TASK == 4
    constexpr int width = KERNEL == 0 ? 1 : KERNEL == 3 ? 8 : 32;
    csr<width,KERNEL >= 2><<<blocks(count,THREADS/width),THREADS,0,s>>>(lo,count,x,y,ptr,idx,out);
#elif TASK == 5
    if constexpr (KERNEL == 0 || KERNEL == 3) {
        int grid = blocks(count*k*n,THREADS);
        direct_conv<KERNEL == 3><<<grid,THREADS,0,s>>>(lo,count,k,n,x,y,out);
    } else {
        constexpr int outputs = KERNEL;
        int grid = count * blocks(n,16*outputs) * blocks(k,THREADS/16);
        halo_conv<outputs><<<grid,THREADS,0,s>>>(lo,k,n,x,y,out);
    }
#endif
}
