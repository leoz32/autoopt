// Candidate kernels may change this function body or supply launch geometry.
__global__ void affine_rms(const float* in, float* out, int rows, int width) {
    int row=blockIdx.x, lane=threadIdx.x;
    if(row>=rows) return;
    extern __shared__ float sums[];
    float acc=0;
    for(int col=lane;col<width;col+=blockDim.x){
        float x=in[row*width+col];
        acc+=x*x;
    }
    sums[lane]=acc;
    __syncthreads();
    for(int step=blockDim.x/2;step;step/=2){
        if(lane<step)sums[lane]+=sums[lane+step];
        __syncthreads();
    }
    float inv=rsqrtf(sums[0]/width+1e-5f);
    for(int col=lane;col<width;col+=blockDim.x)
        out[row*width+col]=in[row*width+col]*inv*(1.f+float(col%7)*.01f)+.125f;
}

