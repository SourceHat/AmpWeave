// Optional SM80 conformance probe for compare_fitq.py. Includes the production
// kernels so the Float32 activation fixture can run before FP16 model inputs.
#include "../native/fitq.cu"
#include <cstdio>

namespace {
template<class T>
struct Buffer {
    T *p=nullptr;
    ~Buffer() { if (p) cudaFree(p); }
    cudaError_t allocate(size_t n) { return cudaMalloc(&p,n*sizeof(T)); }
    cudaError_t load(const T* data,size_t n) {
        auto rc=allocate(n);
        if (rc!=cudaSuccess) return rc;
        return cudaMemcpy(p,data,n*sizeof(T),cudaMemcpyHostToDevice);
    }
};
#define TRY(call) do { auto rc=(call); if(rc!=cudaSuccess) { \
    fprintf(stderr,"FITQ probe line %d: %s\n",__LINE__,cudaGetErrorString(cudaError_t(rc))); \
    return int(rc); } } while(0)
}

extern "C" int fitq_probe(const uint32_t* data, size_t words, const Entry* e,
                          const float* x, int rows, int first, int n,
                          A8* q, float* rotated, float* y) {
    constexpr int K=512, N=256;
    if (rows<1 || rows>32 || (first!=0 && first!=128) || (n!=128 && n!=N)
        || n+first>N || words>200000) return cudaErrorInvalidValue;
    Buffer<uint32_t> d;
    Buffer<Entry> entry;
    Buffer<float> input, mid, out;
    Buffer<A8> act;
    TRY(d.load(data,words));
    TRY(entry.load(e,1));
    TRY(input.load(x,rows*K));
    TRY(mid.allocate(rows*n));
    // An unwritten MMA column must fail even if the allocator reuses
    // a buffer containing the previous test's valid results.
    TRY(cudaMemset(mid.p, 0xff, rows*n*sizeof(float)));
    TRY(out.allocate(rows*n));
    TRY(act.allocate(rows*K/128));
    Bank bank{d.p,entry.p,K,n,first,N};
    prepare<true><<<dim3(K/128,rows),128>>>(bank,nullptr,input.p,act.p,1);
    TRY(cudaGetLastError());
    project(nullptr,bank,nullptr,act.p,mid.p,rows);
    TRY(cudaGetLastError());
    finish<false><<<dim3(n/128,rows),128>>>(bank,nullptr,mid.p,out.p);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(q,act.p,rows*K/128*sizeof(A8),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(rotated,mid.p,rows*n*sizeof(float),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(y,out.p,rows*n*sizeof(float),cudaMemcpyDeviceToHost));
    return 0;
}

// Give each group a distinct input row. Verify the fused BF16 path against
// two separate views of the same weight bank, including the last partial tile.
extern "C" int fitq_groups_probe(const uint32_t* data,size_t words,const Entry* e,
                                 const uint16_t* x, uint16_t* out) {
    constexpr int rows=5, groups=2, k=512, n=256;
    Buffer<uint32_t> d;
    Buffer<Entry> entry;
    Buffer<uint16_t> input, output;
    Buffer<uint8_t> tmp;
    const size_t bytes=rows*(groups*k/128*sizeof(A8)+n*sizeof(float));
    TRY(d.load(data,words));
    TRY(entry.load(e,1));
    TRY(input.load(x,rows*groups*k));
    TRY(output.allocate(rows*n));
    TRY(tmp.allocate(bytes));
    Bank bank{d.p,entry.p,k,n,0,n};
    TRY(ampweave_fitq_groups(nullptr,&bank,input.p,output.p,rows,groups,tmp.p,bytes));
    TRY(cudaMemcpy(out,output.p,rows*n*sizeof(uint16_t),cudaMemcpyDeviceToHost));
    return 0;
}

// Two experts, distinct gate/up and down codes, alternating route order.
extern "C" int fitq_moe_probe(const uint32_t* data,size_t words,const Entry* e,
                               const half* x,const int* ids,const float* weights,float* out,int rows) {
    constexpr int top=2, h=512, i=128;
    if (rows<1 || rows>256) return cudaErrorInvalidValue;
    const size_t bytes=rows*top*((h/128)*sizeof(A8)+2*h*sizeof(float)+sizeof(Routes))+sizeof(int);
    Buffer<uint32_t> d;
    Buffer<Entry> entry;
    Buffer<half> input;
    Buffer<float> output, gains;
    Buffer<int> routes;
    Buffer<uint8_t> tmp;
    TRY(d.load(data,words));
    TRY(entry.load(e,4));
    TRY(input.load(x,rows*h));
    TRY(output.load(out,rows*h));
    TRY(gains.load(weights,rows*top));
    TRY(routes.load(ids,rows*top));
    TRY(tmp.allocate(bytes));
    Bank banks[]={{d.p,entry.p,h,2*i,0,2*i},{d.p,entry.p+2,i,h,0,h}};
    TRY(ampweave_fitq_experts(nullptr,banks,input.p,routes.p,gains.p,output.p,rows,top,
                              10.0f,tmp.p,bytes));
    TRY(cudaMemcpy(out,output.p,rows*h*sizeof(float),cudaMemcpyDeviceToHost));
    return 0;
}
