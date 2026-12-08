#include "inkling.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
using Bf = __nv_bfloat16;
constexpr int Block = 128, Head = 64;

__device__ float get(const void *p, int index, int f32) {
    return f32 ? static_cast<const float *>(p)[index] : __bfloat162float(static_cast<const Bf *>(p)[index]);
}

__global__ void embed_pos(const Bf *patches, const Bf *pos, const Bf *cls, const Bf *cp,
                          const int32_t *coords, Bf *out, int hidden, int rows, int cols, int grid) {
    int d = blockIdx.x * Block + threadIdx.x;
    if (d >= hidden) return;
    int r = blockIdx.y;
    if (r == 0) {
        out[d] = __float2bfloat16_rn(__bfloat162float(cls[d])+__bfloat162float(cp[d]));
        return;
    }
    float y = fminf(grid-1.f,fmaxf(0.f,(float(coords[2*r])+0.5f)*grid/rows-0.5f));
    float x = fminf(grid-1.f,fmaxf(0.f,(float(coords[2*r+1])+0.5f)*grid/cols-0.5f));
    int y0 = int(y), x0 = int(x), y1 = min(y0+1,grid-1), x1 = min(x0+1,grid-1);
    float yf = y-y0, xf = x-x0;
    float a = (1-xf)*__bfloat162float(pos[(y0*grid+x0)*hidden+d]) + xf*__bfloat162float(pos[(y0*grid+x1)*hidden+d]);
    float b = (1-xf)*__bfloat162float(pos[(y1*grid+x0)*hidden+d]) + xf*__bfloat162float(pos[(y1*grid+x1)*hidden+d]);
    float p = __bfloat162float(__float2bfloat16_rn((1-yf)*a+yf*b));
    out[size_t(r)*hidden+d] = __float2bfloat16_rn(p + __bfloat162float(patches[size_t(r-1)*hidden+d]));
}

__global__ void layer_norm(const Bf *x, const Bf *w, const Bf *b, Bf *out, int width, float eps) {
    int t = threadIdx.x, start = blockIdx.x * width;
    __shared__ float a[Block], z[Block];
    float s = 0.f, sq = 0.f;
    for (int d = t; d < width; d += Block) {
        float v = __bfloat162float(x[start+d]);
        s += v;
        sq = fmaf(v,v,sq);
    }
    a[t]=s; z[t]=sq;
    __syncthreads();
    for (int e=Block/2; e; e/=2) {
        if (t<e) { a[t]+=a[t+e]; z[t]+=z[t+e]; }
        __syncthreads();
    }
    float avg=a[0]/width, inv=rsqrtf(fmaxf(0.f,z[0]/width-avg*avg)+eps);
    for (int d=t; d<width; d+=Block) {
        float v = (__bfloat162float(x[start+d])-avg)*inv;
        out[start+d]=__float2bfloat16_rn(fmaf(v,__bfloat162float(w[d]),__bfloat162float(b[d])));
    }
}

__global__ void affine(const void *x, const Bf *y, const Bf *w, Bf *out, int len, int width, int mode) {
    int i = blockIdx.x*Block + threadIdx.x;
    if (i>=len) return;
    float v=get(x,i,mode==0);
    if (mode==0) v+=__bfloat162float(w[i%width]);
    else if (mode==1) v=0.5f*v*(1.f+erff(v*0.7071067811865475f));
    else {
        float q = __bfloat162float(__float2bfloat16_rn(v*__bfloat162float(w[i%width])));
        v=q+__bfloat162float(y[i]);
    }
    out[i]=__float2bfloat16_rn(v);
}

__global__ void rotary(const Bf *q, const Bf *k, const int *pos, Bf *qr, Bf *kr, int rows, int h, float theta) {
    int i = blockIdx.x*Block + threadIdx.x;
    if (i>=rows*h) return;
    int row = i / h, d = i % Head;
    int xy = row ? pos[2*row + (d < Head/2 ? 1 : 0)] + 1 : 0;
    float angle = float(xy) / powf(theta,float((d%(Head/2))/2)*4.f/Head);
    float sin_a, cos_a;
    sincosf(angle,&sin_a,&cos_a);
    float sign = d%2 ? 1.f : -1.f;
    qr[i] = __float2bfloat16_rn(__bfloat162float(q[i])*cos_a+sign*__bfloat162float(q[i^1])*sin_a);
    kr[i] = __float2bfloat16_rn(__bfloat162float(k[i])*cos_a+sign*__bfloat162float(k[i^1])*sin_a);
}

__global__ void attend(const Bf *q,const Bf *k,const Bf *v,Bf *out,int rows,int hidden) {
    int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    int lane = t % 32, warp = t / 32;
    extern __shared__ float probs[];
    __shared__ float values[Block];
    size_t at = size_t(r)*hidden + h*Head;
    float a=__bfloat162float(q[at+lane]), b=__bfloat162float(q[at+lane+32]);
    float best=-INFINITY;
    for(int j=warp;j<rows;j+=Block/32) {
        size_t base=size_t(j)*hidden+h*Head+lane;
        float sum=a*__bfloat162float(k[base])+b*__bfloat162float(k[base+32]);
        for (int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
        if (!lane) {
            float score = __bfloat162float(__float2bfloat16_rn(sum*0.125f));
            probs[j]=score;
            best=fmaxf(best,score);
        }
    }
    values[t]=best; __syncthreads();
    for(int n=Block/2;n;n/=2) { if(t<n) values[t]=fmaxf(values[t],values[t+n]); __syncthreads(); }
    best=values[0]; __syncthreads();
    float mass=0;
    for(int j=t;j<rows;j+=Block) { probs[j]=expf(probs[j]-best); mass+=probs[j]; }
    values[t]=mass; __syncthreads();
    for(int n=Block/2;n;n/=2) { if(t<n) values[t]+=values[t+n]; __syncthreads(); }
    if(t<Head) {
        float sum=0.f;
        for(int j=0;j<rows;++j) {
            float p=__bfloat162float(__float2bfloat16_rn(probs[j]/values[0]));
            sum=fmaf(p,__bfloat162float(v[size_t(j)*hidden+h*Head+t]),sum);
        }
        out[at+t]=__float2bfloat16_rn(sum);
    }
}
}

extern "C" int ampweave_inkling_vision_embed(void *s,const void *x,const void *pos,const void *cls,const void *cp,
    const int32_t *coords,void *out,int h,int y,int w,int grid) {
    embed_pos<<<dim3((h+Block-1)/Block,y*w+1),Block,0,static_cast<cudaStream_t>(s)>>>(static_cast<const Bf *>(x),
        static_cast<const Bf *>(pos),static_cast<const Bf *>(cls),static_cast<const Bf *>(cp),coords,static_cast<Bf *>(out),h,y,w,grid);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_vision_norm(void *s,const void *x,const void *w,const void *b,void *out,int rows,int width,float eps) {
    layer_norm<<<rows,Block,0,static_cast<cudaStream_t>(s)>>>(static_cast<const Bf *>(x),
        static_cast<const Bf *>(w),static_cast<const Bf *>(b),static_cast<Bf *>(out),width,eps);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_vision_affine(void *s,const void *x,const void *y,const void *w,void *out,int len,int width,int mode) {
    affine<<<(len+Block-1)/Block,Block,0,static_cast<cudaStream_t>(s)>>>(x,static_cast<const Bf *>(y),
        static_cast<const Bf *>(w),static_cast<Bf *>(out),len,width,mode);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_vision_attention(void *s,const void *q,const void *k,const void *v,const int32_t *pos,
    void *qr,void *kr,void *out,int rows,int h,float theta) {
    auto stream=static_cast<cudaStream_t>(s);
    auto *qout=static_cast<Bf *>(qr), *kout=static_cast<Bf *>(kr);
    rotary<<<(rows*h+Block-1)/Block,Block,0,stream>>>(static_cast<const Bf *>(q),static_cast<const Bf *>(k),
        pos,qout,kout,rows,h,theta);
    auto status = cudaGetLastError();
    if(status != cudaSuccess) return status;
    attend<<<dim3(rows,h/Head),Block,rows*sizeof(float),stream>>>(qout,kout,static_cast<const Bf *>(v),static_cast<Bf *>(out),rows,h);
    return cudaGetLastError();
}
