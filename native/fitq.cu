// FITQ 2.0 execution for DeepSeek V4.1. The packed banks stay resident;
// the selected expert ID indexes offsets on-device, including mixed bit widths.
#include "fitq_decode.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace fitq {
struct Entry {
    uint32_t data, scale, input_sign, output_sign, words;
    float unit, centre;
};
static_assert(sizeof(Entry)==28);
struct Bank {
    const uint32_t* weights;
    const Entry* entries;
    int k, n, first, stride;
};
struct A8 {int8_t q[128]; float scale; int sum;};
static_assert(sizeof(A8)==136);

__device__ __forceinline__ float sign(const uint32_t* p, int i, float x) {
    return ((p[i/32]>>(i%32))&1) ? -x : x;
}
__device__ __forceinline__ float had128(float x, float* buf) {
    int t=threadIdx.x;
    #pragma unroll
    for (int d=1;d<32;d*=2) {
        float y=__shfl_xor_sync(0xffffffffu,x,d);
        x=(t&d)?y-x:x+y;
    }
    #pragma unroll
    for (int d=32;d<128;d*=2) {
        buf[t]=x;
        __syncthreads();
        float y=buf[t^d];
        __syncthreads();
        x=(t&d)?y-x:x+y;
    }
    return x*0.08838834764831845f;
}
template<bool FromFloat, bool Bfloat=false>
__global__ void prepare(Bank bank, const int* ids, const void* input, A8* output, int repeat) {
    const int t=threadIdx.x, row=blockIdx.y, i=blockIdx.x*128+t;
    const Entry m=bank.entries[ids?ids[row]:0];
    const size_t src=size_t(row/repeat)*bank.k+i;
    float x;
    if constexpr(FromFloat) x=static_cast<const float*>(input)[src];
    else if constexpr(Bfloat) x=__bfloat162float(static_cast<const __nv_bfloat16*>(input)[src]);
    else x=__half2float(static_cast<const half*>(input)[src]);
    __shared__ float buf[128];
    x=had128(sign(bank.weights+m.input_sign,i,x),buf);
    float peak=fabsf(x);
    for (int d=16;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    if (!(t%32)) buf[t/32]=peak;
    __syncthreads();
    peak=fmaxf(1e-8f,fmaxf(fmaxf(buf[0],buf[1]),fmaxf(buf[2],buf[3])));
    int q=max(-127,min(127,__float2int_rn(x*__fdiv_rn(127.f,peak))));
    A8& a=output[size_t(row)*gridDim.x+blockIdx.x];
    a.q[t]=int8_t(q);
    __syncthreads();
    for (int d=16;d;d>>=1) q+=__shfl_xor_sync(0xffffffff,q,d);
    if (!(t%32)) buf[t/32]=float(q);
    __syncthreads();
    if (!t) {a.scale=__fdiv_rn(peak,127.f);a.sum=int(buf[0]+buf[1]+buf[2]+buf[3]);}
}

// Eight lanes cooperate on the eight 16-column tiles in one activation block.
// The centre correction is applied to the integer block sum before scaling.
template<int Rows>
__global__ void project_tile(Bank bank, const int* ids, const A8* act, float* out, int rows, int groups) {
    const int lane=threadIdx.x%8, local=blockIdx.x*16+threadIdx.x/8;
    const int row=blockIdx.y*Rows, n=bank.first+local;
    const int group=groups==1 ? 0 : local/(bank.n/groups);
    const Entry e=bank.entries[ids?ids[row]:0];
    const uint32_t* w=bank.weights+e.data;
    const bool high=e.words==0 || e.words>=40;
    const float centre=e.centre-(high?128.f:0.f);
    float acc[Rows]={};
    for (int j=0;j<bank.k/128;j++) {
        const int kt=j*8+lane;
        const uint32_t* tile=e.words ? w+(size_t(kt)*(bank.stride/16)+n/16)*e.words :
            w+size_t(n)*(bank.k/4)+kt*4;
        // All dense rows in this block use the same decoded weights.
        int v[4];
        #pragma unroll
        for (int q=0;q<4;q++) {
            uint32_t u=e.words?quad(tile,e.words,(n%16)*4+q):tile[q];
            v[q]=int(high?u^0x80808080u:u);
        }
        #pragma unroll
        for (int r=0;r<Rows;r++) {
            if (row+r>=rows) break;
            const A8& a=act[(size_t(row+r)*groups+group)*(bank.k/128)+j];
            const int* x=reinterpret_cast<const int*>(a.q)+lane*4;
            int dot=0;
            #pragma unroll
            for (int q=0;q<4;q++) dot=__dp4a(v[q],x[q],dot);
            #pragma unroll
            for (int d=4;d;d>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,d,8);
            acc[r]=fmaf(float(dot)-centre*a.sum,a.scale,acc[r]);
        }
    }
    if (!lane) {
        float scale=reinterpret_cast<const float*>(bank.weights+e.scale)[n];
        #pragma unroll
        for (int r=0;r<Rows;r++) if (row+r<rows) out[size_t(row+r)*bank.n+local]=acc[r]*e.unit*scale;
    }
}

#include "fitq_mma.cuh"

void project(cudaStream_t stream,Bank bank,const int* ids,const A8* act,float* out,int rows,int groups=1,
             const int* total=nullptr, const Routes* routes=nullptr) {
    // Split short projections across K when a warp per 16 channels leaves
    // SMs idle. Each 128-wide block needs 128 integer results in shared memory.
    if (bank.k<=8192 && bank.n<65536) {
        const size_t smem=size_t(bank.k)*sizeof(int);
        if (routes && rows<=48) {
            project_split<true><<<dim3(bank.n/16,rows),128,smem,stream>>>(
                bank,act,out,rows,1,total,routes);
            return;
        }
        if (!ids && rows<=8) {
            const int threads=bank.k==8192 || (bank.k==5120 && bank.n<=2304) ? 256 : 128;
            project_split<false><<<dim3(bank.n/16,1),threads,smem,stream>>>(
                bank,act,out,rows,groups,nullptr,nullptr);
            return;
        }
    }
    if (routes) {
        project_mma<1,true><<<dim3(bank.n/16,min(rows,1024+(rows+7)/8)),32,0,stream>>>(
            bank,act,out,rows,1,total,routes);
        return;
    }
    if (!ids && rows>=17) {
        project_mma<4,false><<<dim3(bank.n/64,(rows+31)/32),128,0,stream>>>(
            bank,act,out,rows,groups,nullptr,nullptr);
        return;
    }
    if (!ids && (rows>=2 || (bank.n<65536 && groups==1))) {
        project_mma<1,false><<<dim3(bank.n/64,(rows+7)/8),128,0,stream>>>(
            bank,act,out,rows,groups,nullptr,nullptr);
    } else {
        project_tile<1><<<dim3(bank.n/16,rows),128,0,stream>>>(bank,ids,act,out,rows,groups);
    }
}

template<bool Half, bool Bfloat=false>
__global__ void finish(Bank bank,const int* ids,const float* tmp,void* out) {
    int row=blockIdx.y, i=blockIdx.x*128+threadIdx.x;
    size_t j=size_t(row)*bank.n+i;
    const Entry e=bank.entries[ids?ids[row]:0];
    float v=tmp[j];
    __shared__ float buf[128];
    if (e.output_sign!=0xffffffffu) v=sign(bank.weights+e.output_sign,i+bank.first,had128(v,buf));
    if constexpr(Bfloat) static_cast<__nv_bfloat16*>(out)[j]=__float2bfloat16_rn(v);
    else if constexpr(Half) static_cast<half*>(out)[j]=__float2half_rn(v);
    else static_cast<float*>(out)[j]=v;
}
__global__ void activate(const float* gu,float* x,int width,float limit) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float* base=gu+size_t(blockIdx.y)*2*width;
    float g=fminf(base[i],limit), u=fminf(limit,fmaxf(-limit,base[width+i]));
    x[size_t(blockIdx.y)*width+i]=u*(g/(1.f+expf(-g)));
}
__global__ void combine(const float* partial,const float* gains,float* out,int h,int top){
    const int i=blockIdx.x*blockDim.x+threadIdx.x, row=blockIdx.y;
    float y=out[size_t(row)*h+i];
    for (int j=row*top;j<(row+1)*top;j++) y=fmaf(gains[j],partial[size_t(j)*h+i],y);
    out[size_t(row)*h+i]=y;
}
} // namespace fitq
using namespace fitq;

// wo_a is block diagonal: each block has its own activation, but the
// input signs, tile stride and stored output rotations belong to one bank.
extern "C" int ampweave_fitq_groups(cudaStream_t stream,const Bank* b,const void* x,void* y,
    int rows,int groups,void* scratch,size_t bytes) {
    const Bank bank=*b;
    if (groups<=0 || rows<=0 || rows>65535/groups || bank.n%(groups*128)) return cudaErrorInvalidValue;
    const size_t blocks=size_t(rows)*groups*(bank.k/128);
    if (bytes<blocks*sizeof(A8)+size_t(rows)*bank.n*sizeof(float)) return cudaErrorInvalidValue;
    auto* act=static_cast<A8*>(scratch);
    auto* tmp=reinterpret_cast<float*>(act+blocks);
    prepare<false,true><<<dim3(bank.k/128,rows*groups),128,0,stream>>>(bank,nullptr,x,act,1);
    project(stream,bank,nullptr,act,tmp,rows,groups);
    finish<false,true><<<dim3(bank.n/128,rows),128,0,stream>>>(bank,nullptr,tmp,y);
    return cudaGetLastError();
}

extern "C" int ampweave_fitq_linear(cudaStream_t stream,const Bank* b,const half* x,void* y,
    int rows,int half_out,void* scratch,size_t bytes) {
    const Bank bank=*b;
    const size_t blocks=size_t(rows)*(bank.k/128);
    if (bytes<blocks*sizeof(A8)+size_t(rows)*bank.n*sizeof(float)) return cudaErrorInvalidValue;
    auto* act=static_cast<A8*>(scratch);
    auto* tmp=reinterpret_cast<float*>(act+blocks);
    prepare<false><<<dim3(bank.k/128,rows),128,0,stream>>>(bank,nullptr,x,act,1);
    project(stream,bank,nullptr,act,tmp,rows);
    if (half_out) finish<true><<<dim3(bank.n/128,rows),128,0,stream>>>(bank,nullptr,tmp,y);
    else finish<false><<<dim3(bank.n/128,rows),128,0,stream>>>(bank,nullptr,tmp,y);
    return cudaGetLastError();
}

extern "C" int ampweave_fitq_experts(cudaStream_t stream,const Bank* banks,const half* x,
    const int* ids,const float* weights,float* y,int rows,int top,float limit,void* scratch,size_t bytes) {
    const Bank gu=banks[0],down=banks[1];
    const int pairs=rows*top,h=gu.k,i=down.k;
    const size_t blocks=size_t(pairs)*(max(h,i)/128);
    const size_t width=max(h,2*i);
    if (bytes<blocks*sizeof(A8)+size_t(pairs)*width*2*sizeof(float)) return cudaErrorInvalidValue;
    auto* act=static_cast<A8*>(scratch);
    auto* a=reinterpret_cast<float*>(act+blocks);
    auto* b=a+size_t(pairs)*width;
    int* total=nullptr;
    Routes* routes=nullptr;
    if (bytes>=blocks*sizeof(A8)+size_t(pairs)*(width*2*sizeof(float)+sizeof(Routes))+sizeof(int)) {
        total=reinterpret_cast<int*>(b+size_t(pairs)*width);
        routes=reinterpret_cast<Routes*>(total+1);
        group_routes<<<1,256,0,stream>>>(ids,pairs,total,routes);
    }
    prepare<false><<<dim3(h/128,pairs),128,0,stream>>>(gu,ids,x,act,top);
    project(stream,gu,ids,act,a,pairs,1,total,routes);
    finish<false><<<dim3(gu.n/128,pairs),128,0,stream>>>(gu,ids,a,b);
    activate<<<dim3(i/128,pairs),128,0,stream>>>(b,a,i,limit);
    prepare<true><<<dim3(i/128,pairs),128,0,stream>>>(down,ids,a,act,1);
    project(stream,down,ids,act,a,pairs,1,total,routes);
    finish<false><<<dim3(h/128,pairs),128,0,stream>>>(down,ids,a,b);
    combine<<<dim3(h/128,rows),128,0,stream>>>(b,weights,y,h,top);
    return cudaGetLastError();
}
