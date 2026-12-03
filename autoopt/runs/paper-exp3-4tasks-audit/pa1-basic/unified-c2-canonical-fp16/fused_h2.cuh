#pragma once
// Part 1 FINAL (promoted 2026-10-12, experiment pa1/part2_nutshellgpu/docs/experiments/2026-10-12-10-c2-opt2.md):
// fp16x2 fused kernel = src/fused.cuh fused<> line by line with every activation/weight as __half2 =
// (image 2s, image 2s+1): two images per instruction (__hfma2/__hmax2), fp16 accumulation. Input stays fp32 in
// global memory and is converted in-kernel; weights converted to fp16 once at load time. All layers on device,
// no NVIDIA libraries. Verified by accuracy (98.05% on the 10k test set), NOT by the fp32 prediction SHA:
// 1 prediction differs from the fp32/CPU reference (#5159, label 4: reference 9, fp16 4; reference top-2 margin 0.004).
// Kernel body copied verbatim from tests/lowp_bench.cu (the code measured on H20).
#include "fused.cuh"
#include <cuda_fp16.h>
typedef __half2 H;
template<int C1,int C2,int C3,int F1,int F2,int IMG,int NT>   // IMG = slots per CTA iteration; images = 2*IMG
__global__ void __launch_bounds__(NT) fused_h2(const float* __restrict__ X, const H* __restrict__ P, unsigned char* __restrict__ pred, float* __restrict__ logits, int n){
  constexpr int NW1=C1*25+C1, NW2=C2*C1*9+C2, NW3=C3*C2*9+C3, NWC0=NW1+NW2+NW3, NWC=(NWC0+3)&~3;
  constexpr int K1=C3*16;
  extern __shared__ H smh[];
  H* w1=smh; H* b1=w1+C1*25; H* w2=w1+NW1; H* b2=w2+C2*C1*9; H* w3=w2+NW2; H* b3=w3+C3*C2*9;
  constexpr int RA = (784 > C2*100 ? 784 : C2*100);
  H* in=smh+NWC; H* r2=in; H* p1=in+IMG*RA; H* p3=p1; H* h1=p3+IMG*K1; H* h2=h1+IMG*F1;
  const H* f1t=P+NWC0; const H* fb1=f1t+K1*F1; const H* f2t=fb1+F1; const H* fb2=f2t+F1*F2; const H* f3t=fb2+F2; const H* fb3=f3t+F2*10;
  const H Z=__float2half2_rn(0.f);
  for(int i=threadIdx.x;i<NWC0;i+=NT) smh[i]=P[i];
  constexpr int O1=ob(C1,4), O2=ob(C2,8), O3=ob(C3,8);
  for(int base=blockIdx.x*IMG*2; base<n; base+=gridDim.x*IMG*2){
    int cnt=min(IMG*2,n-base);
    __syncthreads();
    for(int i=threadIdx.x;i<IMG*784;i+=NT){ int s=i/784, p=i-s*784; int ia=2*s, ib=2*s+1;
      float fa= ia<cnt ? X[(size_t)(base+ia)*784+p] : 0.f; float fb= ib<cnt ? X[(size_t)(base+ib)*784+p] : 0.f;
      in[i]=__floats2half2_rn(fa,fb); }
    __syncthreads();
    for(int t=threadIdx.x;t<IMG*(C1/O1)*144;t+=NT){
      int pos=t%144, g=(t/144)%(C1/O1), im=t/(144*(C1/O1)); int y=pos/12, x=pos%12;
      const H* I=in+im*784+(2*y)*28+2*x; H a[O1][4];
      #pragma unroll
      for(int c=0;c<O1;++c){ H b=b1[g*O1+c]; a[c][0]=a[c][1]=a[c][2]=a[c][3]=b; }
      #pragma unroll
      for(int ky=0;ky<6;++ky){ H r[6];
        #pragma unroll
        for(int kx=0;kx<6;++kx) r[kx]=I[ky*28+kx];
        #pragma unroll
        for(int c=0;c<O1;++c){
          #pragma unroll
          for(int kx=0;kx<5;++kx){
            if(ky<5){ H wv=w1[(g*O1+c)*25+ky*5+kx]; a[c][0]=__hfma2(r[kx],wv,a[c][0]); a[c][1]=__hfma2(r[kx+1],wv,a[c][1]); }
            if(ky>0){ H wv=w1[(g*O1+c)*25+(ky-1)*5+kx]; a[c][2]=__hfma2(r[kx],wv,a[c][2]); a[c][3]=__hfma2(r[kx+1],wv,a[c][3]); }
          } } }
      #pragma unroll
      for(int c=0;c<O1;++c) p1[(im*C1+g*O1+c)*144+pos]=__hmax2(__hmax2(__hmax2(a[c][0],a[c][1]),__hmax2(a[c][2],a[c][3])),Z);
    }
    __syncthreads();
    for(int t=threadIdx.x;t<IMG*(C2/O2)*50;t+=NT){
      int q=t%50, g=(t/50)%(C2/O2), im=t/(50*(C2/O2)); int y=q/5, x=(q%5)*2; H a[O2][2];
      #pragma unroll
      for(int c=0;c<O2;++c){ a[c][0]=a[c][1]=b2[g*O2+c]; }
      for(int i=0;i<C1;++i){ const H* I=p1+(im*C1+i)*144+y*12+x;
        #pragma unroll
        for(int ky=0;ky<3;++ky){ H r0=I[ky*12],r1=I[ky*12+1],r2v=I[ky*12+2],r3=I[ky*12+3];
          #pragma unroll
          for(int c=0;c<O2;++c){ const H* w=w2+((g*O2+c)*C1+i)*9+ky*3; H w0=w[0],wa=w[1],wb=w[2];
            a[c][0]=__hfma2(r0,w0,__hfma2(r1,wa,__hfma2(r2v,wb,a[c][0]))); a[c][1]=__hfma2(r1,w0,__hfma2(r2v,wa,__hfma2(r3,wb,a[c][1]))); } } }
      #pragma unroll
      for(int c=0;c<O2;++c){ H* o=r2+(im*C2+g*O2+c)*100+y*10+x; o[0]=__hmax2(a[c][0],Z); o[1]=__hmax2(a[c][1],Z); }
    }
    __syncthreads();
    for(int t=threadIdx.x;t<IMG*(C3/O3)*16;t+=NT){
      int pos=t%16, g=(t/16)%(C3/O3), im=t/(16*(C3/O3)); int y=pos/4, x=pos%4; H a[O3][4];
      #pragma unroll
      for(int c=0;c<O3;++c){ H b=b3[g*O3+c]; a[c][0]=a[c][1]=a[c][2]=a[c][3]=b; }
      for(int i=0;i<C2;++i){ const H* I=r2+(im*C2+i)*100+(2*y)*10+2*x;
        #pragma unroll
        for(int ky=0;ky<4;++ky){ H r[4];
          #pragma unroll
          for(int kx=0;kx<4;++kx) r[kx]=I[ky*10+kx];
          #pragma unroll
          for(int c=0;c<O3;++c){ const H* w=w3+((g*O3+c)*C2+i)*9;
            #pragma unroll
            for(int kx=0;kx<3;++kx){
              if(ky<3){ H wv=w[ky*3+kx]; a[c][0]=__hfma2(r[kx],wv,a[c][0]); a[c][1]=__hfma2(r[kx+1],wv,a[c][1]); }
              if(ky>0){ H wv=w[(ky-1)*3+kx]; a[c][2]=__hfma2(r[kx],wv,a[c][2]); a[c][3]=__hfma2(r[kx+1],wv,a[c][3]); }
            } } } }
      #pragma unroll
      for(int c=0;c<O3;++c) p3[im*K1+(g*O3+c)*16+pos]=__hmax2(__hmax2(__hmax2(a[c][0],a[c][1]),__hmax2(a[c][2],a[c][3])),Z);
    }
    __syncthreads();
    { constexpr int KS = (NT/F1)>=1 ? (NT/F1) : 1;
      for(int t=threadIdx.x;t<F1*KS;t+=NT){ int j=t%F1, ks=t/F1; H a[IMG];
        #pragma unroll
        for(int im=0;im<IMG;++im) a[im]=Z;
        for(int k=ks;k<K1;k+=KS){ H wv=f1t[k*F1+j];
          #pragma unroll
          for(int im=0;im<IMG;++im) a[im]=__hfma2(p3[im*K1+k],wv,a[im]); }
        #pragma unroll
        for(int im=0;im<IMG;++im) r2[(ks*IMG+im)*F1+j]=a[im];
      }
      __syncthreads();
      for(int t=threadIdx.x;t<IMG*F1;t+=NT){ int j=t%F1, im=t/F1; H s=fb1[j];
        for(int ks=0;ks<KS;++ks) s=__hadd2(s,r2[(ks*IMG+im)*F1+j]); h1[im*F1+j]=__hmax2(s,Z); }
    }
    __syncthreads();
    for(int t=threadIdx.x;t<IMG*F2;t+=NT){ int j=t%F2, im=t/F2; H s=fb2[j];
      for(int k=0;k<F1;++k) s=__hfma2(h1[im*F1+k],f2t[k*F2+j],s); h2[im*F2+j]=__hmax2(s,Z); }
    __syncthreads();
    if(threadIdx.x<((IMG*16+31)/32)*32){ int im=threadIdx.x/16, j=threadIdx.x%16; H s=Z;
      if(j<10 && im<IMG){ s=fb3[j]; for(int k=0;k<F2;++k) s=__hfma2(h2[im*F2+k],f3t[k*10+j],s); }
      #pragma unroll
      for(int l=0;l<2;++l){ int img=2*im+l; float v = (j<10 && im<IMG) ? (l? __high2float(s) : __low2float(s)) : -INFINITY;
        if(img<cnt && j<10 && logits) logits[(size_t)(base+img)*10+j]=v;
        int bi=j; float bv=v;
        #pragma unroll
        for(int d=8;d;d>>=1){ float ov=__shfl_down_sync(0xffffffff,bv,d,16); int oi=__shfl_down_sync(0xffffffff,bi,d,16); if(ov>bv||(ov==bv&&oi<bi)){bv=ov;bi=oi;} }
        if(j==0 && img<cnt) pred[base+img]=(unsigned char)bi; }
    }
  }
}


// Host helper (mirrors FusedNet): IMG = half2 slots per CTA iteration -> 2*IMG images. Final config <2,4,8,16,16,8,128>
// = lowp_bench variant h2_i16t128 (16 images / 128 threads).
template<int C1,int C2,int C3,int F1,int F2,int IMG,int NT>
struct FusedNetH2 {
  H* packed=nullptr; size_t smem=0; int grid_cap=1;
  explicit FusedNetH2(const std::vector<float>& W){
    NetOffsets o=net_offsets(C1,C2,C3,F1,F2);
    if((int)W.size()!=o.total) throw std::runtime_error("fused_h2: weight count mismatch");
    auto Pf=pack(W,o,C1,C2,C3,F1,F2); std::vector<H> P(Pf.size());
    for(size_t i=0;i<Pf.size();++i) P[i]=__floats2half2_rn(Pf[i],Pf[i]);
    if(cudaMalloc(&packed,P.size()*sizeof(H))!=cudaSuccess || cudaMemcpy(packed,P.data(),P.size()*sizeof(H),cudaMemcpyHostToDevice)!=cudaSuccess)
      throw std::runtime_error("fused_h2: weight upload failed");
    constexpr int KS=(NT/F1)>=1?(NT/F1):1; static_assert(KS*F1<=C2*100,"fc1 scratch too small");
    static_assert(sizeof(H)==sizeof(float),"smem layout shared with fused<>");
    smem=smem_bytes<C1,C2,C3,F1,F2,IMG,NT>();
    auto K=fused_h2<C1,C2,C3,F1,F2,IMG,NT>;
    if(cudaFuncSetAttribute(K,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem)!=cudaSuccess) throw std::runtime_error("fused_h2: smem attribute");
    int per=0,sms=0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,K,NT,smem); cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
    grid_cap=std::max(1,per*sms);
  }
  ~FusedNetH2(){ cudaFree(packed); }
  FusedNetH2(const FusedNetH2&)=delete; FusedNetH2& operator=(const FusedNetH2&)=delete;
  void launch(const float* x, unsigned char* pred, float* logits, int n) const {
    int grid=std::max(1,std::min(grid_cap,(n+2*IMG-1)/(2*IMG)));
    fused_h2<C1,C2,C3,F1,F2,IMG,NT><<<grid,NT,smem>>>(x,packed,pred,logits,n);
  }
};
