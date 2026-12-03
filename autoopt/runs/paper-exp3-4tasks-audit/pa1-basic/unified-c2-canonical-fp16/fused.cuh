#pragma once
// Single fused persistent kernel for the Conv5-Pool-Conv3-Conv3-Pool-FC-FC-FC family
// (2026-10-11, docs/experiments/2026-10-11-speed-accuracy.md). No NVIDIA libraries.
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cmath>

__host__ __device__ constexpr int ob(int c, int cap){ for(int o=cap;o>1;--o) if(c%o==0) return o; return 1; }

struct NetOffsets { int w1,b1,w2,b2,w3,b3,f1,fb1,f2,fb2,f3,fb3,total; };
inline NetOffsets net_offsets(int C1,int C2,int C3,int F1,int F2){ NetOffsets o; int p=0; o.w1=p; p+=C1*25; o.b1=p; p+=C1; o.w2=p; p+=C2*C1*9; o.b2=p; p+=C2;
  o.w3=p; p+=C3*C2*9; o.b3=p; p+=C3; o.f1=p; p+=F1*C3*16; o.fb1=p; p+=F1; o.f2=p; p+=F2*F1; o.fb2=p; p+=F2; o.f3=p; p+=10*F2; o.fb3=p; p+=10; o.total=p; return o; }
// Device weight pack: conv weights as-is (OIHW), fc1 transposed to [in][out] (host-side layout change
// at load time; numerically identical), fc2/fc3 transposed too.
template<int C1,int C2,int C3,int F1,int F2,int IMG,int NT>
__global__ void __launch_bounds__(NT) fused(const float* __restrict__ X, const float* __restrict__ P, unsigned char* __restrict__ pred, float* __restrict__ logits, int n){
  constexpr int NW1=C1*25+C1, NW2=C2*C1*9+C2, NW3=C3*C2*9+C3, NWC0=NW1+NW2+NW3, NWC=(NWC0+3)&~3; // pad so float4 activation stores stay 16B aligned
  constexpr int K1=C3*16;
  extern __shared__ float sm[];
  float* w1=sm; float* b1=w1+C1*25; float* w2=w1+NW1; float* b2=w2+C2*C1*9; float* w3=w2+NW2; float* b3=w3+C3*C2*9;
  // Aliased activations: region A = {in, r2, fc1 scratch}, region B = {p1, p3/h1/h2} (lifetimes disjoint).
  constexpr int RA = (784 > C2*100 ? 784 : C2*100);
  float* in=sm+NWC;                // IMG*784
  float* r2=in;                    // IMG*C2*100
  float* p1=in+IMG*RA;             // IMG*C1*144
  float* p3=p1;                    // IMG*K1
  float* h1=p3+IMG*K1;             // IMG*F1
  float* h2=h1+IMG*F1;             // IMG*F2
  const float* f1t=P+NWC0; const float* fb1=f1t+K1*F1; const float* f2t=fb1+F1; const float* fb2=f2t+F1*F2; const float* f3t=fb2+F2; const float* fb3=f3t+F2*10;
  for(int i=threadIdx.x;i<NWC0;i+=NT) sm[i]=P[i];
  constexpr int O1=ob(C1,4), O2=ob(C2,8), O3=ob(C3,8);
  for(int base=blockIdx.x*IMG; base<n; base+=gridDim.x*IMG){
    int cnt=min(IMG,n-base);
    __syncthreads();
    { const float4* src=reinterpret_cast<const float4*>(X+(size_t)base*784); float4* dst=reinterpret_cast<float4*>(in);
      for(int i=threadIdx.x;i<IMG*196;i+=NT) dst[i]= (i<cnt*196)? src[i] : make_float4(0,0,0,0); }
    __syncthreads();
    // conv1+relu+pool: task = (img, ocgroup, pooled pos)
    for(int t=threadIdx.x;t<IMG*(C1/O1)*144;t+=NT){
      int pos=t%144, g=(t/144)%(C1/O1), im=t/(144*(C1/O1)); int y=pos/12, x=pos%12;
      const float* I=in+im*784+(2*y)*28+2*x;
      float a[O1][4];
      #pragma unroll
      for(int c=0;c<O1;++c){ float b=b1[g*O1+c]; a[c][0]=a[c][1]=a[c][2]=a[c][3]=b; }
      #pragma unroll
      for(int ky=0;ky<6;++ky){ float r[6];
        #pragma unroll
        for(int kx=0;kx<6;++kx) r[kx]=I[ky*28+kx];
        #pragma unroll
        for(int c=0;c<O1;++c){
          #pragma unroll
          for(int kx=0;kx<5;++kx){
            if(ky<5){ float wv=w1[(g*O1+c)*25+ky*5+kx]; a[c][0]=fmaf(r[kx],wv,a[c][0]); a[c][1]=fmaf(r[kx+1],wv,a[c][1]); }
            if(ky>0){ float wv=w1[(g*O1+c)*25+(ky-1)*5+kx]; a[c][2]=fmaf(r[kx],wv,a[c][2]); a[c][3]=fmaf(r[kx+1],wv,a[c][3]); }
          } } }
      #pragma unroll
      for(int c=0;c<O1;++c) p1[(im*C1+g*O1+c)*144+pos]=fmaxf(fmaxf(fmaxf(a[c][0],a[c][1]),fmaxf(a[c][2],a[c][3])),0.f);
    }
    __syncthreads();
    // conv2+relu: task=(img, ocgroup, row, colpair) -> O2 ch x 2 cols
    for(int t=threadIdx.x;t<IMG*(C2/O2)*50;t+=NT){
      int q=t%50, g=(t/50)%(C2/O2), im=t/(50*(C2/O2)); int y=q/5, x=(q%5)*2;
      float a[O2][2];
      #pragma unroll
      for(int c=0;c<O2;++c){ a[c][0]=a[c][1]=b2[g*O2+c]; }
      for(int i=0;i<C1;++i){ const float* I=p1+(im*C1+i)*144+y*12+x;
        #pragma unroll
        for(int ky=0;ky<3;++ky){ float r0=I[ky*12],r1=I[ky*12+1],r2v=I[ky*12+2],r3=I[ky*12+3];
          #pragma unroll
          for(int c=0;c<O2;++c){ const float* w=w2+((g*O2+c)*C1+i)*9+ky*3; float w0=w[0],wa=w[1],wb=w[2];
            a[c][0]=fmaf(r0,w0,fmaf(r1,wa,fmaf(r2v,wb,a[c][0]))); a[c][1]=fmaf(r1,w0,fmaf(r2v,wa,fmaf(r3,wb,a[c][1]))); } } }
      #pragma unroll
      for(int c=0;c<O2;++c){ float* o=r2+(im*C2+g*O2+c)*100+y*10+x; o[0]=fmaxf(a[c][0],0.f); o[1]=fmaxf(a[c][1],0.f); }
    }
    __syncthreads();
    // conv3+relu+pool: task=(img, ocgroup, pooled pos) -> O3 ch x 2x2
    for(int t=threadIdx.x;t<IMG*(C3/O3)*16;t+=NT){
      int pos=t%16, g=(t/16)%(C3/O3), im=t/(16*(C3/O3)); int y=pos/4, x=pos%4;
      float a[O3][4];
      #pragma unroll
      for(int c=0;c<O3;++c){ float b=b3[g*O3+c]; a[c][0]=a[c][1]=a[c][2]=a[c][3]=b; }
      for(int i=0;i<C2;++i){ const float* I=r2+(im*C2+i)*100+(2*y)*10+2*x;
        #pragma unroll
        for(int ky=0;ky<4;++ky){ float r[4];
          #pragma unroll
          for(int kx=0;kx<4;++kx) r[kx]=I[ky*10+kx];
          #pragma unroll
          for(int c=0;c<O3;++c){ const float* w=w3+((g*O3+c)*C2+i)*9;
            #pragma unroll
            for(int kx=0;kx<3;++kx){
              if(ky<3){ float wv=w[ky*3+kx]; a[c][0]=fmaf(r[kx],wv,a[c][0]); a[c][1]=fmaf(r[kx+1],wv,a[c][1]); }
              if(ky>0){ float wv=w[(ky-1)*3+kx]; a[c][2]=fmaf(r[kx],wv,a[c][2]); a[c][3]=fmaf(r[kx+1],wv,a[c][3]); }
            } } } }
      #pragma unroll
      for(int c=0;c<O3;++c) p3[im*K1+(g*O3+c)*16+pos]=fmaxf(fmaxf(fmaxf(a[c][0],a[c][1]),fmaxf(a[c][2],a[c][3])),0.f);
    }
    __syncthreads();
    // fc1: thread per output j (coalesced transposed weights), IMG images share each weight load; split K across thread groups
    { constexpr int KS = (NT/F1)>=1 ? (NT/F1) : 1; // k-split factor
      for(int t=threadIdx.x;t<F1*KS;t+=NT){ int j=t%F1, ks=t/F1; float a[IMG];
        #pragma unroll
        for(int im=0;im<IMG;++im) a[im]=0.f;
        for(int k=ks;k<K1;k+=KS){ float wv=__ldg(f1t+k*F1+j);
          #pragma unroll
          for(int im=0;im<IMG;++im) a[im]=fmaf(p3[im*K1+k],wv,a[im]); }
        // reuse r2 region as scratch for partial sums
        #pragma unroll
        for(int im=0;im<IMG;++im) r2[(ks*IMG+im)*F1+j]=a[im];
      }
      __syncthreads();
      for(int t=threadIdx.x;t<IMG*F1;t+=NT){ int j=t%F1, im=t/F1; float s=fb1[j];
        for(int ks=0;ks<KS;++ks) s+=r2[(ks*IMG+im)*F1+j]; h1[im*F1+j]=fmaxf(s,0.f); }
    }
    __syncthreads();
    for(int t=threadIdx.x;t<IMG*F2;t+=NT){ int j=t%F2, im=t/F2; float s=__ldg(fb2+j);
      for(int k=0;k<F1;++k) s=fmaf(h1[im*F1+k],__ldg(f2t+k*F2+j),s); h2[im*F2+j]=fmaxf(s,0.f); }
    __syncthreads();
    if(threadIdx.x<((IMG*16+31)/32)*32){ int im=threadIdx.x/16, j=threadIdx.x%16; float s=-INFINITY;
      if(j<10 && im<IMG){ s=__ldg(fb3+j); for(int k=0;k<F2;++k) s=fmaf(h2[im*F2+k],__ldg(f3t+k*10+j),s); }
      if(im<cnt && j<10 && logits) logits[(size_t)(base+im)*10+j]=s;
      int bi=j; float bv=s;
      #pragma unroll
      for(int d=8;d;d>>=1){ float ov=__shfl_down_sync(0xffffffff,bv,d,16); int oi=__shfl_down_sync(0xffffffff,bi,d,16); if(ov>bv||(ov==bv&&oi<bi)){bv=ov;bi=oi;} }
      if(j==0 && im<cnt) pred[base+im]=(unsigned char)bi;
    }
  }
}

template<int C1,int C2,int C3,int F1,int F2,int IMG,int NT>
size_t smem_bytes(){ constexpr int RA=(784>C2*100?784:C2*100), RB0=C3*16+F1+F2, RB=(C1*144>RB0? C1*144:RB0);
  // p3/h1/h2 laid out after p1 base as p3[IMG*K1],h1[IMG*F1],h2[IMG*F2]
  constexpr int W0=C1*26 + C2*(C1*9+1) + C3*(C2*9+1); return sizeof(float)*(size_t)(((W0+3)&~3) + IMG*RA + IMG*RB); }

std::vector<float> pack(const std::vector<float>& W, const NetOffsets& o, int C1,int C2,int C3,int F1,int F2){
  std::vector<float> P(W.begin(), W.begin()+o.f1); int K1=C3*16;
  for(int k=0;k<K1;++k) for(int j=0;j<F1;++j) P.push_back(W[o.f1+j*K1+k]);
  for(int j=0;j<F1;++j) P.push_back(W[o.fb1+j]);
  for(int k=0;k<F1;++k) for(int j=0;j<F2;++j) P.push_back(W[o.f2+j*F1+k]);
  for(int j=0;j<F2;++j) P.push_back(W[o.fb2+j]);
  for(int k=0;k<F2;++k) for(int j=0;j<10;++j) P.push_back(W[o.f3+j*F2+k]);
  for(int j=0;j<10;++j) P.push_back(W[o.fb3+j]);
  return P;
}


// Host helper: owns packed weights, configures smem/grid once, launches per batch.
template<int C1,int C2,int C3,int F1,int F2,int IMG,int NT>
struct FusedNet {
  float* packed=nullptr; size_t smem=0; int grid_cap=1;
  explicit FusedNet(const std::vector<float>& W){
    NetOffsets o=net_offsets(C1,C2,C3,F1,F2);
    if((int)W.size()!=o.total) throw std::runtime_error("fused: weight count mismatch");
    auto P=pack(W,o,C1,C2,C3,F1,F2);
    if(cudaMalloc(&packed,P.size()*4)!=cudaSuccess || cudaMemcpy(packed,P.data(),P.size()*4,cudaMemcpyHostToDevice)!=cudaSuccess)
      throw std::runtime_error("fused: weight upload failed");
    constexpr int KS=(NT/F1)>=1?(NT/F1):1; static_assert(KS*F1<=C2*100,"fc1 scratch too small");
    smem=smem_bytes<C1,C2,C3,F1,F2,IMG,NT>();
    auto K=fused<C1,C2,C3,F1,F2,IMG,NT>;
    if(cudaFuncSetAttribute(K,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem)!=cudaSuccess) throw std::runtime_error("fused: smem attribute");
    int per=0,sms=0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,K,NT,smem); cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
    grid_cap=std::max(1,per*sms);
  }
  ~FusedNet(){ cudaFree(packed); }
  FusedNet(const FusedNet&)=delete; FusedNet& operator=(const FusedNet&)=delete;
  void launch(const float* x, unsigned char* pred, float* logits, int n) const {
    int grid=std::max(1,std::min(grid_cap,(n+IMG-1)/IMG));
    fused<C1,C2,C3,F1,F2,IMG,NT><<<grid,NT,smem>>>(x,packed,pred,logits,n);
  }
};
