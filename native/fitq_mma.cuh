// Included inside namespace fitq. A warp computes 16 output channels by
// eight tokens. One 128-wide integer dot is four SM80 MMA instructions.
struct Routes {
    int expert;
    int count;
    int row[8];
};

// Make compact groups in device memory. Only the order of the independent
// projections changes: each result is scattered to its original pair index.
__global__ void group_routes(const int* ids, int pairs, int* total, Routes* groups) {
    __shared__ int count[1024], first[1024], next;
    int t=threadIdx.x;
    if (!t) next=0;
    for (int i=t;i<1024;i+=blockDim.x) count[i]=0;
    __syncthreads();
    for (int i=t;i<pairs;i+=blockDim.x) atomicAdd(&count[ids[i]],1);
    __syncthreads();
    for (int i=t;i<1024;i+=blockDim.x) {
        int n=count[i];
        if (!n) continue;
        int p=atomicAdd(&next,(n+7)/8);
        first[i]=p;
        for (int j=0;j<n;j+=8) {
            groups[p+j/8].expert=i;
            groups[p+j/8].count=min(n-j,8);
        }
        count[i]=0;
    }
    __syncthreads();
    if (!t) *total=next;
    for (int i=t;i<pairs;i+=blockDim.x) {
        int id=ids[i], j=atomicAdd(&count[id],1);
        groups[first[id]+j/8].row[j%8]=i;
    }
}

__device__ __forceinline__ void mma_i8(int (&d)[4],uint32_t w0,uint32_t w1,
    uint32_t w2,uint32_t w3,uint32_t x0,uint32_t x1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
        : "r"(w0),"r"(w1),"r"(w2),"r"(w3),"r"(x0),"r"(x1));
}

template<int W>
__device__ __forceinline__ uint32_t fragment(const uint32_t* base, int stride,
                                            int kt, int n, int k, int lane) {
    if constexpr(W==0) return base[size_t(n)*(k/4)+kt*4+(lane&3)]^0x80808080u;
    const uint32_t* tile=base+(size_t(kt)*(stride/16)+n/16)*W;
    // Each warp starts at a 16-channel boundary; the upper half is +32 quads.
    return quad(tile,W,(n&8)*4+lane) ^ (W>=40?0x80808080u:0u);
}

template<int W,int Panels,bool Routed>
__device__ __forceinline__ void multiply(Bank bank, const Entry& e, const A8* act, float* out,
    int rows, int groups, const Routes* route, int col, int start) {
    const int lane=threadIdx.x%32, pair=lane%4, r=lane/4;
    const int n=col+bank.first+r, blocks=bank.k/128;
    const int g=Routed?0:col/(bank.n/groups);
    const float centre=e.centre-((W==0 || W>=40)?128.f:0.f);
    const auto* weights=bank.weights+e.data;
    const auto* scales=reinterpret_cast<const float*>(bank.weights+e.scale);
    const auto row_id=[&](int i) {
        if constexpr(Routed) return i<route->count?route->row[i]:-1;
        return start+i<rows?start+i:-1;
    };
    float accum[Panels][4]={};
    int src[Panels],dest[Panels][2];
    #pragma unroll
    for (int p=0;p<Panels;p++) {
        src[p]=row_id(p*8+r);
        dest[p][0]=row_id(p*8+pair*2);
        dest[p][1]=row_id(p*8+pair*2+1);
    }
    for (int j=0;j<blocks;j++) {
        int dot[Panels][4]={};
        #pragma unroll (Panels==4 && W>=40 ? 1 : 2)
        for (int tile=0;tile<8;tile+=2) {
            const int kt=j*8+tile;
            const uint32_t w0=fragment<W>(weights,bank.stride,kt,n,bank.k,lane);
            const uint32_t w1=fragment<W>(weights,bank.stride,kt,n+8,bank.k,lane);
            const uint32_t w2=fragment<W>(weights,bank.stride,kt+1,n,bank.k,lane);
            const uint32_t w3=fragment<W>(weights,bank.stride,kt+1,n+8,bank.k,lane);
            #pragma unroll
            for (int p=0;p<Panels;p++) {
                const auto& a=act[(size_t(max(src[p],0))*groups+g)*blocks+j];
                const uint32_t* x=reinterpret_cast<const uint32_t*>(a.q)+tile*4+pair;
                mma_i8(dot[p],w0,w1,w2,w3,x[0],x[4]);
            }
        }
        #pragma unroll
        for (int p=0;p<Panels;p++) {
            #pragma unroll
            for (int i=0;i<2;i++) {
                const auto& a=act[(size_t(max(dest[p][i],0))*groups+g)*blocks+j];
                float correction=centre*a.sum;
                accum[p][i]=fmaf(float(dot[p][i])-correction,a.scale,accum[p][i]);
                accum[p][i+2]=fmaf(float(dot[p][i+2])-correction,a.scale,accum[p][i+2]);
            }
        }
    }
    #pragma unroll
    for (int p=0;p<Panels;p++) {
        #pragma unroll
        for (int i=0;i<2;i++) if (dest[p][i]>=0) {
            float* dst=out+size_t(dest[p][i])*bank.n+col+r;
            dst[0]=accum[p][i]*e.unit*scales[n];
            dst[8]=accum[p][i+2]*e.unit*scales[n+8];
        }
    }
}

template<int Panels,bool Routed>
__global__ void project_mma(Bank bank, const A8* act, float* out, int rows,
                            int groups, const int* total, const Routes* routes) {
    int col;
    if constexpr (Routed) {
        // Each warp covers a distinct 16-column slice of the route tile.
        // Packing four slices into one CTA improves occupancy without
        // changing the route grouping or FP32 reduction order.
        col=blockIdx.x*16;
    } else {
        col=(blockIdx.x*2+threadIdx.x/32)*16;
    }
    int tile=blockIdx.y;
    if (col>=bank.n || (Routed && tile>=*total)) return;
    const Routes* route=Routed?routes+tile:nullptr;
    const Entry e=bank.entries[Routed?route->expert:0];
    #define AW_CASE(W) case W: multiply<W,Panels,Routed>(bank,e,act,out,rows,groups,route,col,tile*Panels*8); break
    switch(e.words) {
        AW_CASE(0); AW_CASE(4); AW_CASE(6); AW_CASE(8); AW_CASE(10); AW_CASE(12);
        AW_CASE(14); AW_CASE(16); AW_CASE(20); AW_CASE(24); AW_CASE(28); AW_CASE(32);
        AW_CASE(36); AW_CASE(40); AW_CASE(44); AW_CASE(48);
    }
    #undef AW_CASE
}

// One CTA owns 16 columns. Split the integer work across K, then replay
// each channel's FP32 scale-and-add in the original ascending block order.
template<int W>
__device__ __forceinline__ void split_dots(Bank bank, Entry e, const A8* act,
                                            int col, int src, int* partial) {
    const int lane=threadIdx.x%32, n=bank.first+col+lane/4;
    const auto* weights=bank.weights+e.data;
    const int blocks=bank.k/128;
    for(int j=threadIdx.x/32;j<blocks;j+=blockDim.x/32) {
        int d[4]={};
        const auto& a=act[size_t(src)*blocks+j];
        #pragma unroll
        for(int tile=0;tile<8;tile+=2) {
            const int kt=j*8+tile;
            const uint32_t* x=reinterpret_cast<const uint32_t*>(a.q)+tile*4+(lane&3);
            mma_i8(d,fragment<W>(weights,bank.stride,kt,n,bank.k,lane),
                     fragment<W>(weights,bank.stride,kt,n+8,bank.k,lane),
                     fragment<W>(weights,bank.stride,kt+1,n,bank.k,lane),
                     fragment<W>(weights,bank.stride,kt+1,n+8,bank.k,lane),
                     x[0],x[4]);
        }
        #pragma unroll
        for(int i=0;i<4;i++) partial[j*128+i*32+lane]=d[i];
    }
}

template<bool Routed>
__global__ void project_split(Bank bank, const A8* act, float* out, int rows,
                              int groups, const int* total, const Routes* routes) {
    extern __shared__ int dots[];
    const int col=blockIdx.x*16, t=threadIdx.x, r=(t%32)/4;
    const int tile=blockIdx.y;
    if (Routed && tile>=*total) return;
    const Routes* route=Routed?routes+tile:nullptr;
    const Entry e=bank.entries[Routed?route->expert:0];
    const int group=Routed?0:col/(bank.n/groups);
    const int count=Routed?route->count:min(rows-8*tile,8);
    const int src=(Routed?route->row[r<count?r:0]:8*tile+(r<count?r:0))*groups+group;
    #define SPLIT_CASE(W) case W: split_dots<W>(bank,e,act,col,src,dots); break
    switch(e.words) {
        SPLIT_CASE(0); SPLIT_CASE(4); SPLIT_CASE(6); SPLIT_CASE(8); SPLIT_CASE(10); SPLIT_CASE(12);
        SPLIT_CASE(14); SPLIT_CASE(16); SPLIT_CASE(20); SPLIT_CASE(24); SPLIT_CASE(28); SPLIT_CASE(32);
        SPLIT_CASE(36); SPLIT_CASE(40); SPLIT_CASE(44); SPLIT_CASE(48);
    }
    #undef SPLIT_CASE
    __syncthreads();
    const int token=2*(t&3)+(t/32)%2;
    if (t>=128 || token>=count) return;
    const int dest=Routed?route->row[token]:8*tile+token;
    const int blocks=bank.k/128;
    const auto* base=act+(size_t(dest)*groups+group)*blocks;
    float sum=0.f;
    const float centre=e.centre-((!e.words || e.words>=40)?128.f:0.f);
    #pragma unroll 8
    for(int j=0;j<blocks;j++) {
        const A8& a=base[j];
        sum=fmaf(float(dots[j*128+t])-centre*a.sum,a.scale,sum);
    }
    const int index=col+r+(t/64)*8;
    const float* scales=reinterpret_cast<const float*>(bank.weights+e.scale);
    out[size_t(dest)*bank.n+index]=sum*e.unit*scales[bank.first+index];
}
