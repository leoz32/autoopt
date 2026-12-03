// Fixed H20 request boundary. Benchmark flags select memory mode and stream count.
#ifndef AUTOOPT_HOST_ORACLE_SMOKE
#include <cuda_runtime.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

static float sample(int i,unsigned seed){
    unsigned v=unsigned(i)*1664525u+1013904223u+seed*2654435761u;
    return (int(v>>16)-32768)*(1.0f/16384.f);
}
// Compare every device result with the independent double-precision host oracle.
static bool check_outputs(const float* y,int rows,int width,unsigned seed,double& worst){
    for(int row=0;row<rows;row++){
        double acc=0;
        for(int k=0;k<width;k++){double a=sample(row*width+k,seed);acc+=a*a;}
        double inv=1/std::sqrt(acc/width+1e-5);
        for(int k=0;k<width;k++){
            const float actual=y[row*width+k];
            double ref=sample(row*width+k,seed)*inv*(1+double(k%7)*.01)+.125;
            double diff=std::abs(actual-ref);
            if(!std::isfinite(actual)||diff>1e-4*(1+std::abs(ref)))return false;
            worst=std::max(worst,diff);
        }
    }
    return true;
}
#ifdef AUTOOPT_HOST_ORACLE_SMOKE
int main(){
    int checked=0;double worst=0;
    for(int width:{1,65,513,769,1025}){
        const int rows=3,threads=128;const unsigned seed=71;
        std::vector<float> out(rows*width);
        for(int r=0;r<rows;r++){
            float sums[threads]={};
            for(int lane=0;lane<threads;lane++)for(int k=lane;k<width;k+=threads){
                float v=sample(r*width+k,seed);sums[lane]+=v*v;
            }
            for(int step=threads/2;step;step/=2)for(int lane=0;lane<step;lane++)sums[lane]+=sums[lane+step];
            float inv=1.f/std::sqrt(sums[0]/width+1e-5f);
            for(int k=0;k<width;k++)out[r*width+k]=sample(r*width+k,seed)*inv*(1.f+float(k%7)*.01f)+.125f;
        }
        if(!check_outputs(out.data(),rows,width,seed,worst))return 2;
        out.back()+=1.f;
        if(check_outputs(out.data(),rows,width,seed,worst))return 3;
        checked+=rows*width;
    }
    std::printf("{\"scope\":\"CPU oracle smoke\",\"elements_checked\":%d,\"corruption_controls\":5,\"max_abs_error\":%.9g,\"gpu_metric\":null}\n",checked,worst);
}
#else
#include "rmsnorm_candidate.cuh"
static void ok(cudaError_t e){if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(2);}}
int main(int argc,char** argv){
    if(argc!=8)return 2;
    cudaDeviceProp device{};ok(cudaGetDeviceProperties(&device,0));
    if(!std::strstr(device.name,"H20"))return 6;
    int rows=std::atoi(argv[1]), width=std::atoi(argv[2]),streams=std::atoi(argv[3]),threads=std::atoi(argv[4]);
    bool pinned=std::atoi(argv[5]);int seed=std::atoi(argv[6]),reps=std::atoi(argv[7]);
    if(rows<=0||width<=0||streams<1||streams>8||threads<32||threads>512||(threads&(threads-1))||reps<=0)return 3;
    size_t n=size_t(rows)*width, bytes=n*sizeof(float);
    float *x,*y,*dx,*dy;
    if(pinned){ok(cudaMallocHost(&x,bytes));ok(cudaMallocHost(&y,bytes));}
    else{x=(float*)std::malloc(bytes);y=(float*)std::malloc(bytes);if(!x||!y)return 4;}
    ok(cudaMalloc(&dx,bytes));ok(cudaMalloc(&dy,bytes));
    std::vector<cudaStream_t> s(streams);
    std::vector<cudaEvent_t> begin(streams),end(streams);
    for(int j=0;j<streams;j++){ok(cudaStreamCreateWithFlags(&s[j],cudaStreamNonBlocking));ok(cudaEventCreate(&begin[j]));ok(cudaEventCreate(&end[j]));}
    double worst=0;
    for(int r=-1;r<reps;r++){
        ok(cudaMemset(dy,0xff,bytes));ok(cudaDeviceSynchronize());
        auto start=std::chrono::steady_clock::now();
        for(size_t i=0;i<n;i++)x[i]=sample(int(i),seed+r+1);
        for(int j=0;j<streams;j++){
            int lo=j*rows/streams,h=(j+1)*rows/streams-lo;
            size_t off=size_t(lo)*width,len=size_t(h)*width*sizeof(float);
            ok(cudaMemcpyAsync(dx+off,x+off,len,cudaMemcpyHostToDevice,s[j]));
            ok(cudaEventRecord(begin[j],s[j]));
            affine_rms<<<h,threads,threads*sizeof(float),s[j]>>>(dx+off,dy+off,h,width);
            ok(cudaGetLastError());ok(cudaEventRecord(end[j],s[j]));
            ok(cudaMemcpyAsync(y+off,dy+off,len,cudaMemcpyDeviceToHost,s[j]));
        }
        for(auto stream:s)ok(cudaStreamSynchronize(stream));
        double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        double span=0;for(int j=0;j<streams;j++){float ms;ok(cudaEventElapsedTime(&ms,begin[j],end[j]));span+=ms;}
        if(!check_outputs(y,rows,width,seed+r+1,worst))return 5;
        if(r>=0)std::printf("{\"request_ms\":%.8f,\"sum_kernel_event_ms\":%.8f,\"max_abs_error\":%.9g,\"elements_checked\":%zu,\"gpu\":\"%s\"}\n",wall,span,worst,n,device.name);
    }
    for(int j=0;j<streams;j++){ok(cudaEventDestroy(begin[j]));ok(cudaEventDestroy(end[j]));ok(cudaStreamDestroy(s[j]));}
    ok(cudaFree(dx));ok(cudaFree(dy));if(pinned){ok(cudaFreeHost(x));ok(cudaFreeHost(y));}else{std::free(x);std::free(y);}
    return 0;
}


#endif
