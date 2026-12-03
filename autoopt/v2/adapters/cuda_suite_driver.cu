// TU is specialized by cuda_suite.py. Only the CUDA header and launch knobs
// are intervention surfaces. Every request consumes immutable logical input.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <cstdint>
#ifndef HOST_ONLY
#include <cuda_runtime.h>
#include <unistd.h>
#include "cuda_suite_kernels.cuh"
#endif

using std::vector;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
static void require(bool condition, const char* why) {
    if (!condition) throw std::runtime_error(why);
}

struct Shape { int m,n,k; };
struct Input {
    vector<float> x,y,w;
    vector<int> ptr,idx;
};
static unsigned mix(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
static void values(vector<float>& a, int count, unsigned seed) {
    a.resize(count);
    for (int i=0;i<count;i++) a[i] = (int(mix(i+seed)%4093)-2046)/4096.f;
}
static int output_width(Shape s) {
    if (TASK==0 || TASK==5) return s.n*s.k;
    if (TASK==1) return s.n;
    if (TASK==2) return s.k;
    return 1;
}
static Input generate(Shape s,unsigned seed) {
    Input a;
    auto [m,n,k]=s;
    if (TASK==0) {
        require(k==32,"unsupported head width");
        values(a.x,m*n*k,seed);
        values(a.y,m*n*k,seed+67123);
        values(a.w,m*n*k,seed+23113);
    } else if (TASK==1) {
        values(a.x,m*k,seed); values(a.y,k*n,seed+17101); values(a.w,n,seed+37123);
    } else if (TASK==2) {
        values(a.x,m*k,seed); values(a.y,m*k,seed+53101); values(a.w,k,seed+343);
        std::fill_n(a.x.begin(),k,0.f); std::fill_n(a.y.begin(),k,0.f);
    } else if (TASK==3) {
        values(a.x,m*k,seed);
        for (float& v:a.x) v*=28.f;
        // Adversarial common offsets exercise stable log-sum-exp implementations.
        for (int j=0;j<k;j++) a.x[j]+=96.f;
        for (int i=0;i<m;i++) a.idx.push_back(int(mix(seed+i)%k));
    } else if (TASK==4) {
        // Truncated Pareto degrees with deterministic structural empty rows.
        a.ptr.push_back(0);
        for (int i=0;i<m;i++) {
            double u=(1.+mix(i+seed))/(1.+4294967296.);
            int len=i%61==0 ? 0 : std::min({k,2048,int(std::min(2048.,5.*std::pow(u,-.87)))});
            for (int j=0;j<len;j++) a.idx.push_back((mix(seed+i)%k + j*37)%k);
            a.ptr.push_back(int(a.idx.size()));
        }
        values(a.x,int(a.idx.size()),seed+2193); values(a.y,k,seed+212213);
    } else {
        values(a.x,m*k*n,seed); values(a.y,9,seed+109);
    }
    return a;
}

// The oracle consumes canonical, unsorted logical input. It uses a two-pass
// softmax and double accumulation, irrespective of the requested kernel.
template<class T>
static vector<T> math_reference(Shape s,const Input& a,bool reverse) {
    auto [m,n,k]=s;
    vector<T> out(m*output_width(s));
    for (int row=0;row<m;row++) {
        if (TASK==0) {
            vector<T> score(n);
            int base=row*n*k;
            for (int i=0;i<n;i++) {
                for (int j=0;j<n;j++) {
                    T dot=0;
                    for (int p=0;p<k;p++) {
                        int d=reverse?k-1-p:p;
                        dot+=T(a.x[base+i*k+d])*T(a.y[base+j*k+d]);
                    }
                    score[j]=dot/std::sqrt(T(k));
                }
                T high=*std::max_element(score.begin(),score.end()),sum=0;
                for (auto& z:score) { z=std::exp(z-high); sum+=z; }
                for (int p=0;p<n;p++) {
                    int j=reverse?n-1-p:p;
                    for (int d=0;d<k;d++) out[base+i*k+d]+=score[j]*a.w[base+j*k+d]/sum;
                }
            }
        } else if (TASK==1) {
            vector<T> sums(n);
            for (int p=0;p<k;p++) {
                int d=reverse?k-1-p:p;
                for (int j=0;j<n;j++) sums[j]+=T(a.x[row*k+d])*T(a.y[d*n+j]);
            }
            for (int j=0;j<n;j++) {
                T u=sums[j]+a.w[j];
                out[row*n+j]=u/(T(1)+std::exp(-u));
            }
        } else if (TASK==2) {
            T sq=0;
            for (int p=0;p<k;p++) {
                int i=row*k+(reverse?k-1-p:p);
                T v=T(a.x[i])+a.y[i]; sq+=v*v;
            }
            T scale=T(1)/std::sqrt(sq/k+T(1e-5));
            for (int j=0;j<k;j++) {
                int i=row*k+j;
                out[i]=(T(a.x[i])+a.y[i])*scale*a.w[j];
            }
        } else if (TASK==3) {
            auto begin=a.x.begin()+row*k;
            T high=*std::max_element(begin,begin+k),sum=0;
            for (int p=0;p<k;p++) sum+=std::exp(T(begin[reverse?k-1-p:p])-high);
            out[row]=high-T(begin[a.idx[row]])+std::log(sum);
        } else if (TASK==4) {
            int lo=a.ptr[row],hi=a.ptr[row+1];
            for (int p=lo;p<hi;p++) {
                int j=reverse?hi-1-(p-lo):p;
                out[row]+=T(a.x[j])*T(a.y[a.idx[j]]);
            }
        } else {
            for (int y=0;y<k;y++) for (int x=0;x<n;x++) {
                T z=0;
                for (int p=0;p<9;p++) {
                    int d=reverse?8-p:p, yy=y+d/3-1, xx=x+d%3-1;
                    if (yy>=0 && yy<k && xx>=0 && xx<n)
                        z+=T(a.x[(row*k+yy)*n+xx])*T(a.y[d]);
                }
                out[(row*k+y)*n+x]=z;
            }
        }
    }
    return out;
}

struct Pages {
    vector<vector<float>> keys,values;
    vector<int> mapping;
    static constexpr int page=16;
    Pages(Shape s,const Input& a) {
        if (TASK!=0) return;
        int per=(s.n+page-1)/page;
        for (int logical=s.m*per-1;logical>=0;logical--) {
            int start=(logical/per*s.n+(logical%per)*page)*s.k;
            int n=std::min(page,s.n-(logical%per)*page)*s.k;
            keys.emplace_back(a.y.begin()+start,a.y.begin()+start+n);
            values.emplace_back(a.w.begin()+start,a.w.begin()+start+n);
        }
        for (int i=0;i<s.m*per;i++) mapping.push_back(s.m*per-1-i);
    }
};

static void prepare(const Input& input,const Pages& pages,Input& staged,vector<int>& order,bool sort) {
    std::iota(order.begin(),order.end(),0);
    if (sort) {
        std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
            return input.ptr[a+1]-input.ptr[a]>input.ptr[b+1]-input.ptr[b];
        });
        staged.ptr[0]=0;
        for (int i=0;i<int(order.size());i++) {
            int row=order[i],lo=input.ptr[row],len=input.ptr[row+1]-lo;
            int start=staged.ptr[i];
            std::copy_n(input.x.begin()+lo,len,staged.x.begin()+start);
            std::copy_n(input.idx.begin()+lo,len,staged.idx.begin()+start);
            staged.ptr[i+1]=start+len;
        }
        std::copy(input.y.begin(),input.y.end(),staged.y.begin());
    } else {
        std::copy(input.x.begin(),input.x.end(),staged.x.begin());
        std::copy(input.idx.begin(),input.idx.end(),staged.idx.begin());
        std::copy(input.ptr.begin(),input.ptr.end(),staged.ptr.begin());
        if (TASK==0) {
            int offset=0;
            for (int id:pages.mapping) {
                const auto& a=pages.keys[id];const auto& b=pages.values[id];
                std::copy(a.begin(),a.end(),staged.y.begin()+offset);
                std::copy(b.begin(),b.end(),staged.w.begin()+offset);
                offset+=int(a.size());
            }
        } else {
            std::copy(input.y.begin(),input.y.end(),staged.y.begin());
            std::copy(input.w.begin(),input.w.end(),staged.w.begin());
        }
    }
}

static double verify(const vector<double>& ref,const vector<float>& result) {
    if (ref.size()!=result.size()) return -1;
    double worst=0;
    for (size_t i=0;i<ref.size();++i) {
        double delta=std::abs(ref[i]-double(result[i]));
        if (!std::isfinite(delta) || delta>1e-4+1e-4*std::abs(ref[i])) return -1;
        worst=std::max(worst,delta);
    }
    return worst;
}

#ifndef HOST_ONLY
static void ok(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
// Several small std::vectors can share a virtual page. Register each page
// once, coalescing overlaps, so small bias or label buffers remain legal.
struct Pins {
    vector<std::pair<uintptr_t,uintptr_t>> spans;
    vector<void*> registered;
    template<class T> void add(vector<T>& v) {
        if (v.empty()) return;
        uintptr_t page=uintptr_t(sysconf(_SC_PAGESIZE));
        uintptr_t lo=reinterpret_cast<uintptr_t>(v.data()),hi=lo+v.size()*sizeof(T);
        spans.emplace_back(lo/page*page,(hi+page-1)/page*page);
    }
    void pin() {
        std::sort(spans.begin(),spans.end());
        for (size_t i=0;i<spans.size();) {
            auto [lo,hi]=spans[i++];
            while (i<spans.size() && spans[i].first<=hi) {
                hi=std::max(hi,spans[i].second);
                i++;
            }
            void* ptr=reinterpret_cast<void*>(lo);
            ok(cudaHostRegister(ptr,hi-lo,cudaHostRegisterDefault));
            registered.push_back(ptr);
        }
    }
    ~Pins() {for (void* ptr:registered) cudaHostUnregister(ptr);}
};
template<class T> struct Buffer {
    vector<T>& host;
    T* gpu=nullptr;
    explicit Buffer(vector<T>& input):host(input) {
        if (input.empty()) return;
        ok(cudaMalloc(&gpu,host.size()*sizeof(T)));
    }
    ~Buffer() {
        if (gpu) cudaFree(gpu);
    }
    void send(cudaStream_t s,int lo,int hi) {
        if (lo<hi) ok(cudaMemcpyAsync(gpu+lo,host.data()+lo,(hi-lo)*sizeof(T),cudaMemcpyHostToDevice,s));
    }
};
struct Lane {
    cudaStream_t stream;
    cudaEvent_t entry,begin,end,exit;
    Lane() {
        ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        for (auto event:{&entry,&begin,&end,&exit}) ok(cudaEventCreate(event));
    }
    ~Lane() {
        for (auto event:{entry,begin,end,exit}) cudaEventDestroy(event);
        cudaStreamDestroy(stream);
    }
};
static double elapsed(cudaEvent_t a,cudaEvent_t b) {
    float t;ok(cudaEventElapsedTime(&t,a,b));return t;
}
#endif

static int run(int argc,char** argv) {
    require(argc==9,"shape seed streams pinned sort repetitions");
    Shape shape={std::atoi(argv[1]),std::atoi(argv[2]),std::atoi(argv[3])};
    auto [m,n,k]=shape;
    int seed=std::atoi(argv[4]),streams=std::atoi(argv[5]),reps=std::atoi(argv[8]);
    bool pinned=std::atoi(argv[6]),sort=std::atoi(argv[7]);
    require(m>=streams && streams>0 && k>0 && n>0 && reps>0 && (!sort || TASK==4),"invalid workload");
    const auto input=generate(shape,seed);
    const Pages pages(shape,input);
    const auto reference=math_reference<double>(shape,input,false);
    Input staged=input;
    vector<int> order(m);
    vector<float> output(reference.size()),restored(reference.size());
    int width=output_width(shape);
#ifdef HOST_ONLY
    prepare(input,pages,staged,order,sort);
    output=math_reference<float>(shape,staged,true);
    if (sort) for (int i=0;i<m;i++) restored[order[i]]=output[i];
    auto& logical=sort?restored:output;
    double worst=verify(reference,logical);
    require(worst>=0,"CPU precision or host layout mismatch");
    logical.back()+=1.f;
    require(verify(reference,logical)<0,"wrong-value control escaped");
    logical.back()=std::numeric_limits<float>::quiet_NaN();
    require(verify(reference,logical)<0,"nonfinite control escaped");
    std::printf("{\"host_only\":true,\"elements_checked\":%zu,\"max_abs_error\":%.12g,\"corruptions_rejected\":2}\n",output.size(),worst);
#else
    Pins pins;
    if (pinned) {
        pins.add(staged.x); pins.add(staged.y); pins.add(staged.w);
        pins.add(staged.ptr); pins.add(staged.idx); pins.add(output);
        pins.pin();
    }
    Buffer<float> x(staged.x),y(staged.y),w(staged.w),out(output);
    Buffer<int> ptr(staged.ptr),idx(staged.idx);
    vector<Lane> lanes(streams);
    cudaEvent_t shared_start,shared_end;
    ok(cudaEventCreate(&shared_start));ok(cudaEventCreate(&shared_end));
    for (int rep=-1;rep<reps;rep++) {
        ok(cudaMemset(out.gpu,255,output.size()*sizeof(float)));
        ok(cudaDeviceSynchronize());
        auto start=Clock::now();
        prepare(input,pages,staged,order,sort);
        double prep_ms=ms(start);
        auto first=lanes[0].stream;
        ok(cudaEventRecord(shared_start,first));
        if (TASK==1 || TASK==4 || TASK==5) y.send(first,0,int(staged.y.size()));
        if (TASK==1 || TASK==2) w.send(first,0,int(staged.w.size()));
        if (TASK==4) ptr.send(first,0,m+1);
        ok(cudaEventRecord(shared_end,first));
        for (int p=0;p<streams;p++) {
            auto& lane=lanes[p];
            int lo=m*p/streams,hi=m*(p+1)/streams;
            auto stream=lane.stream;
            if (p) ok(cudaStreamWaitEvent(stream,shared_end,0));
            ok(cudaEventRecord(lane.entry,stream));
            if (TASK==4) {
                x.send(stream,staged.ptr[lo],staged.ptr[hi]);
                idx.send(stream,staged.ptr[lo],staged.ptr[hi]);
            } else {
                int stride=int(staged.x.size())/m;
                x.send(stream,lo*stride,hi*stride);
                if (TASK==0 || TASK==2) y.send(stream,lo*stride,hi*stride);
                if (TASK==0) w.send(stream,lo*stride,hi*stride);
                if (TASK==3) idx.send(stream,lo,hi);
            }
            ok(cudaEventRecord(lane.begin,stream));
            launch(stream,lo,hi-lo,m,n,k,x.gpu,y.gpu,w.gpu,ptr.gpu,idx.gpu,out.gpu);
            ok(cudaGetLastError());
            ok(cudaEventRecord(lane.end,stream));
            ok(cudaMemcpyAsync(output.data()+lo*width,out.gpu+lo*width,
                               (hi-lo)*width*sizeof(float),cudaMemcpyDeviceToHost,stream));
            ok(cudaEventRecord(lane.exit,stream));
        }
        for (auto& lane:lanes) ok(cudaStreamSynchronize(lane.stream));
        auto restore=Clock::now();
        if (sort) for (int i=0;i<m;i++) restored[order[i]]=output[i];
        double restore_ms=ms(restore),request_ms=ms(start);
        double h2d=(TASK==0 || TASK==3) ? 0. : elapsed(shared_start,shared_end);
        double d2h=0, kernel=0;
        for (auto& lane:lanes) {
            h2d+=elapsed(lane.entry,lane.begin);
            d2h+=elapsed(lane.end,lane.exit);
            kernel+=elapsed(lane.begin,lane.end);
        }
        double worst=verify(reference,sort?restored:output);
        require(worst>=0,"GPU output failed full independent double oracle");
        if (rep>=0)
            std::printf("{\"request_ms\":%.10g,\"prep_ms\":%.10g,\"restore_ms\":%.10g,"
                        "\"kernel_event_ms\":%.10g,\"transfer_event_ms\":%.10g,"
                        "\"h2d_event_ms\":%.10g,\"d2h_event_ms\":%.10g,"
                        "\"max_abs_error\":%.10g,\"elements_checked\":%zu}\n",
                        request_ms,prep_ms,restore_ms,kernel,h2d+d2h,h2d,d2h,worst,output.size());
    }
    ok(cudaEventDestroy(shared_start));ok(cudaEventDestroy(shared_end));
#endif
    return 0;
}
int main(int argc,char** argv) {
    try { return run(argc,argv); }
    catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what());return 2; }
}
