#include "common.h"
#include <cuda_runtime.h>
#include <stdexcept>

// One block computes one query/head. Threads cooperatively cache one physical
// key and value tile, then compute all dot products and a blockwise online softmax.
__global__ void gpu_attention(const float* q, const float* k, const float* v, const int* index,
                              float* out,int rows,int cols,int d,int tile) {
    extern __shared__ float scratch[];
    float* sk=scratch; float* sv=sk+tile*d; float* scores=sv+tile*d;
    __shared__ float correction, denom, maximum;
    const int lane=threadIdx.x, h=blockIdx.y, row=blockIdx.x, pages=(cols+3)/4;
    float acc=0.0f;
    if(lane==0) {maximum=-INFINITY;denom=0.0f;}
    __syncthreads();
    // AUTOOPT BEGIN cuda_attention
    for(int first=0;first<cols;first+=tile) {
        int count=min(tile,cols-first);
        for(int pos=lane;pos<count*d;pos+=blockDim.x) {
            int key=first+pos/d, i=pos%d;
            int off=((h*pages+index[h*pages+key/4])*4+key%4)*d+i;
            sk[pos]=k[off];sv[pos]=v[off];
        }
        __syncthreads();
        for(int c=lane;c<count;c+=blockDim.x) {
            float dot=0;for(int i=0;i<d;++i)dot+=q[(h*rows+row)*d+i]*sk[c*d+i];
            scores[c]=dot*rsqrtf(float(d));
        }
        __syncthreads();
        if(lane==0) {
            float peak=maximum;
            for(int c=0;c<count;++c)peak=fmaxf(peak,scores[c]);
            correction=expf(maximum-peak);denom*=correction;
            for(int c=0;c<count;++c){scores[c]=expf(scores[c]-peak);denom+=scores[c];}
            maximum=peak;
        }
        __syncthreads();
        if(lane<d){acc*=correction;for(int c=0;c<count;++c)acc+=scores[c]*sv[c*d+lane];}
        __syncthreads();
    }
    // AUTOOPT END cuda_attention
    if(lane<d)out[(h*rows+row)*d+lane]=acc/denom;
}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Buffer {
    void* p=nullptr;
    explicit Buffer(size_t n){ck(cudaMalloc(&p,n));}
    ~Buffer(){cudaFree(p);}
};
void attention(const float* q,const float* k,const float* v,const int* index,float* out,
               int h,int rows,int cols,int d,int tile) {
    int pages=(cols+3)/4;size_t nq=size_t(h)*rows*d*sizeof(float),nk=size_t(h)*pages*4*d*sizeof(float),ni=h*pages*sizeof(int);
    Buffer dq(nq),dk(nk),dv(nk),di(ni),resident(nq);
    ck(cudaMemcpy(dq.p,q,nq,cudaMemcpyHostToDevice));ck(cudaMemcpy(dk.p,k,nk,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv.p,v,nk,cudaMemcpyHostToDevice));ck(cudaMemcpy(di.p,index,ni,cudaMemcpyHostToDevice));
    gpu_attention<<<dim3(rows,h),128,(2*tile*d+tile)*sizeof(float)>>>(static_cast<float*>(dq.p),
       static_cast<float*>(dk.p),static_cast<float*>(dv.p),static_cast<int*>(di.p),static_cast<float*>(resident.p),rows,cols,d,tile);
    ck(cudaGetLastError());ck(cudaMemcpy(out,resident.p,nq,cudaMemcpyDeviceToHost));
}
