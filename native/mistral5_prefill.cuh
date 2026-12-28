// Prompt kernels share the decode state, packing conventions and final head.
namespace {
__global__ void m5_expand_embeddings(float* residual, const float* input, int hidden, int streams) {
    const int row = blockIdx.y;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        residual[(row * streams + blockIdx.x) * hidden + i] = input[row * hidden + i];
}

__global__ void m5_q8_activation(half* dst, const float* src, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float value = src[i];
    float peak = fabsf(value);
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float inv = peak ? 127.f / peak : 0.f;
    dst[i] = __float2half_rn(peak ? roundf(value * inv) / inv : 0.f);
}

__global__ void m5_unpack_planes(const uint8_t* packed, half* out, int groups, int n) {
    const int lane = threadIdx.x & 31;
    const int block = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (block >= n * groups) return;
    const int row = block / groups;
    const int g = block % groups;
    const auto* scales = reinterpret_cast<const half*>(packed + size_t(n) * groups * 32);
    const auto* codes = reinterpret_cast<const int8_t*>(packed) + size_t(row)*groups*32;
    const int word = (lane / 4) * groups + g;
    out[size_t(block) * 32 + lane] = __float2half_rn(float(codes[word * 4 + lane % 4]) * __half2float(scales[block]));
}

__global__ void m5_conv_chunk(float* x, float* history, const float* weights, int rows, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    float a = history[i], b = history[width + i], c = history[2 * width + i];
    const float4 coeff = reinterpret_cast<const float4*>(weights)[i];
    for (int t = 0; t < rows; ++t) {
        const float d = x[t * width + i];
        const float z = a * coeff.x + b * coeff.y + c * coeff.z + d * coeff.w;
        x[t * width + i] = z / (1.f + expf(-z));
        a = b; b = c; c = d;
    }
    history[i] = a; history[width+i] = b; history[2*width+i] = c;
}

// Partition each expert into independent row groups. A hot expert can
// occupy many SMs instead of serializing every group on the same block.
__global__ void m5_route_lists(int* counts, int* list, const int* ids, int rows, int top, int experts) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= rows * top) return;
    const int e = ids[slot], local = atomicAdd(counts + e, 1);
    list[e*rows + local] = slot;
    if (!(local & 15)) {
        const int tile = atomicAdd(counts + experts, 1);
        list[experts*rows + tile] = e*rows + local;
    }
}

__device__ __forceinline__ uint32_t m5_pack(float x, float y) {
    half2 vals = __floats2half2_rn(x, y);
    return reinterpret_cast<const uint32_t&>(vals);
}
__device__ __forceinline__ uint32_t m5_mx_pair(uint32_t pair, half2 scale) {
    const unsigned idx = (pair & 7) | ((pair >> 4) & 0x70);
    const unsigned hi = __byte_perm(0x3e3c3800, 0x46444240, idx);
    unsigned bits = ((hi & 255) << 8) | ((hi & 0xff00) << 16)
                    | ((pair & 8) << 12) | ((pair & 0x800) << 20);
    const half2 z = __hmul2(reinterpret_cast<const half2&>(bits), scale);
    return reinterpret_cast<const uint32_t&>(z);
}

__device__ __forceinline__ uint32_t m5_q2_pair(const uint8_t* block, int j) {
    const int code = (block[16 + j/128*32 + j%32] |
                    (unsigned(block[17 + j/128*32 + j%32]) << 8)) >> ((j/32%4)*2);
    const int meta = block[j/16];
    const auto* scale = reinterpret_cast<const half*>(block + 80);
    const float d = __half2float(scale[0]) * (meta & 15);
    const float m = __half2float(scale[1]) * (meta >> 4);
    return m5_pack(d * (code & 3) - m, d * ((code >> 8) & 3) - m);
}
// A warp holds 16 output coordinates by 16 routed rows. Decode GGUF
// fragments directly into registers in the operand order used by MMA.
template<bool Up>
__global__ void m5_expert_tiles(float* out, const float* input, const uint64_t* bank,
        const int* counts, const int* list, int rows, int top, int k, int n, float clamp, int experts) {
    const int tile = blockIdx.y;
    if (tile >= counts[experts]) return;
    const int off = list[experts*rows + tile];
    const int e = off / rows, start = off % rows;
    const int left = counts[e] - start;
    const int lane = threadIdx.x & 31, group = lane / 4, sub = lane & 3;
    const int row = 64*blockIdx.x + (threadIdx.x / 32)*16 + group;
    if (row - group >= n) return;
    const auto* w = reinterpret_cast<const uint8_t*>(bank[e]);
    const int* slots = list + off;
    int xrow[2];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int s = group + 8*t;
        const int slot = s < left ? slots[s] : 0;
        xrow[t] = Up ? slot / top : slot;
    }
    float acc[2][4] = {};
    for (int d = 0; d < k; d += 32) {
        uint32_t a[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int j = row + r*8;
            if constexpr (Up) {
                const auto* p = w + ((size_t(j)*k+d)/32)*17;
                const half2 scale = __float2half2_rn(__uint_as_float(unsigned(p[0]) << 23));
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int o = 1 + 8*i + 2*sub;
                    const unsigned pair = p[o] | (unsigned(p[o+1]) << 8);
                    a[0][2*i+r] = m5_mx_pair(pair,scale);
                    a[1][2*i+r] = m5_mx_pair(pair >> 4,scale);
                }
            } else {
                const auto* p = w + ((size_t(j)*k+d)/256)*84;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    a[i/2][2*(i%2)+r] = m5_q2_pair(p,d%256+8*i+2*sub);
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const auto* src = input + xrow[t]*k+d+2*sub;
            #pragma unroll
            for (int half_block = 0; half_block < 2; ++half_block) {
                const float2 x = *reinterpret_cast<const float2*>(src + 16*half_block);
                const float2 y = *reinterpret_cast<const float2*>(src + 16*half_block+8);
                const unsigned lo = m5_pack(x.x,x.y), hi = m5_pack(y.x,y.y);
                const auto* aw = a[half_block];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
                    : "r"(aw[0]),"r"(aw[1]),"r"(aw[2]),"r"(aw[3]),"r"(lo),"r"(hi));
            }
        }
    }
    #pragma unroll
    for (int i=0;i<8;++i) {
        const int s = (i/4)*8+2*sub+(i&1);
        if (s>=left) continue;
        float z = acc[i/4][i%4];
        if constexpr (Up) {
            if (clamp > 0.f) z = clamp * tanhf(z / clamp);
            z = z > 0.f ? z*z : 0.f;
        }
        out[slots[s]*n+row+((i/2)&1)*8] = z;
    }
}
__global__ void m5_merge_routes(float* out, const float* down, const float* weights, int top, int dim) {
    const int row = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float val = 0.f;
    for (int j = row*top; j < (row+1)*top; ++j) val += weights[j] * down[j*dim + d];
    out[row*dim+d] = val;
}
}

// All launch dimensions here are derived from the model or current chunk.
extern "C" int ampweave_m5_batch_embed(cudaStream_t s, float* residual, const float* x,
        int rows, int hidden, int streams) {
    m5_expand_embeddings<<<dim3(streams, rows), Threads, 0, s>>>(residual, x, hidden, streams);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_m5_batch_unpack(cudaStream_t s, const uint8_t* w, half* dense, int k, int n) {
    if (k % 32 || k < 32 || n < 1) return cudaErrorInvalidValue;
    m5_unpack_planes<<<(size_t(k)*n + 255)/256, Threads, 0, s>>>(w, dense, k/32, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_m5_batch_activation(cudaStream_t s, half* dst, const float* src, int count) {
    if (count < 32 || count % 32) return cudaErrorInvalidValue;
    m5_q8_activation<<<(count+255)/256, Threads, 0, s>>>(dst, src, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_m5_batch_read(cudaStream_t s, float* out, const float* residual,
        const float* read, const float* norm, int rows, int hidden, int streams, float eps) {
    wide_read_rms<<<rows, Threads, 0, s>>>(out, residual, read, norm, hidden, streams, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_m5_batch_write(cudaStream_t s, float* residual, const float* x,
        const float* extra, const float* write, const float* retain, int rows, int hidden,
        int streams, float forget) {
    wide_write<<<rows, Threads, 0, s>>>(residual, x, extra, write, retain, hidden, streams, forget);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_m5_batch_gdp(cudaStream_t s, int rows, int qheads, int vheads, int vdim,
        int steps, float floor, float eps, float* state, float* out, float* q, float* k, float* v,
        float* histq, float* histk, float* histv, const float* cq, const float* ck, const float* cv,
        const float* decay, const float* beta, const float* gate, const float* bias, const float* alog,
        const float* norm) {
    const int qw = qheads*128, kw = qw*steps, vw = vheads*vdim*steps;
    m5_conv_chunk<<<(qw + 255)/256, Threads, 0, s>>>(q,histq,cq,rows,qw);
    m5_conv_chunk<<<(kw + 255)/256, Threads, 0, s>>>(k,histk,ck,rows,kw);
    m5_conv_chunk<<<(vw + 255)/256, Threads, 0, s>>>(v,histv,cv,rows,vw);
    gdp_scan_128<<<dim3((vdim+3)/4, vheads),128,0,s>>>(out, reinterpret_cast<float4*>(state),
        reinterpret_cast<const float4*>(q), reinterpret_cast<const float4*>(k), v, decay, beta,
        alog, bias, vheads/qheads, vdim, steps, floor, rows);
    const int len = rows * vheads * vdim;
    silu_mul<<<(len + 255)/256, Threads, 0, s>>>(out, gate, len);
    grouped_rms<<<dim3(qheads,rows), Threads, 0, s>>>(out, norm, qheads, vheads*vdim/qheads, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_m5_batch_experts(cudaStream_t s, int rows, int experts, int top,
        int latent, int mid, float clamp, float scale, float eps, const float* logits,
        const float* bias, const float* x, const uint64_t* up, const uint64_t* down,
        const float* norm, int* routes, float* weights, int* counts, int* list,
        float* hidden, float* y, float* sum, float* out) {
    if (top < 1 || top > experts || top > 32 || latent%32 || mid%256) return cudaErrorInvalidValue;
    router_topk<<<rows,32,0,s>>>(logits,bias,routes,weights,experts,top,scale);
    auto rc = cudaMemsetAsync(counts, 0, sizeof(int)*(experts+1),s);
    if (rc != cudaSuccess) return rc;
    m5_route_lists<<<(rows*top+255)/256,Threads,0,s>>>(counts,list,routes,rows,top,experts);
    const int groups = min(rows*top,experts + rows*top/16);
    m5_expert_tiles<true><<<dim3((mid+63)/64,groups),128,0,s>>>(hidden,x,up,counts,list,rows,top,latent,mid,clamp,experts);
    m5_expert_tiles<false><<<dim3((latent+63)/64,groups),128,0,s>>>(y,hidden,down,counts,list,rows,top,mid,latent,0.f,experts);
    m5_merge_routes<<<dim3((latent+255)/256,rows), Threads,0,s>>>(sum,y,weights,top,latent);
    rms_f32<<<rows, Threads,0,s>>>(out,sum,norm,latent,eps);
    return cudaPeekAtLastError();
}

// Batch queries may share the key cache, but their eligible prefixes differ.
namespace {
template<class T>
__global__ void m5_index_scores(float* scores, const float* q, const float* weights, const T* cache,
        int length, int stride, int heads, int dim) {
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (pos >= length + row) return;
    float score = 0;
    for (int h = 0; h < heads; ++h) {
        float dot = 0;
        for (int j = 0; j < dim; ++j)
            dot += q[(row * heads + h)*dim + j] * float(cache[size_t(pos)*dim+j]);
        score += fmaxf(0.f, dot) * weights[row*heads + h];
    }
    scores[size_t(row) * stride + pos] = score * rsqrtf(float(heads * dim));
}

// A warp reuses each block of 16 index keys across a tile of queries.
template<int Rows>
__global__ void m5_index_tile(float* scores, const float* q, const float* weights,
                            const half* cache, int rows, int stride) {
    const int lane = threadIdx.x & 31;
    const int first = blockIdx.y*Rows;
    const int key = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16;
    const int sub = lane % 4, g = lane / 4;
    __shared__ __align__(32) uint32_t queries[Rows*4][68];
    for (int i=threadIdx.x;i<Rows*4*64;i+=blockDim.x) {
        const int j = first*256+i;
        const float2 val = j < rows*256 ? reinterpret_cast<const float2*>(q)[j] : make_float2(0.f,0.f);
        queries[i/64][i%64] = m5_pack(val.x,val.y);
    }
    __syncthreads();
    if (key >= stride) return;
    if (key + 16 > stride) {
        // Keep the scalar reduction order for an incomplete key tile.
        for (int i=lane; i<Rows*16; i+=32) {
            const int r=first+i/16, col=key+i%16;
            if (r>=rows || col>=stride) continue;
            float score=0.f;
            for(int h=0;h<4;++h) {
                const auto* x=reinterpret_cast<const half*>(queries[(i/16)*4+h]);
                float dot=0.f;
                for(int j=0;j<128;++j) dot+=float(x[j])*float(cache[size_t(col)*128+j]);
                score+=fmaxf(dot,0.f)*weights[r*4+h];
            }
            scores[size_t(r)*stride+col]=score*rsqrtf(512.f);
        }
        return;
    }
    float acc[Rows/2][4] = {};
    #pragma unroll
    for(int d=0;d<64;d+=8) {
        uint32_t ax[4];
        #pragma unroll
        for(int r=0;r<2;++r) {
            const int pos = key+g+8*r;
            const auto* a = reinterpret_cast<const uint32_t*>(cache)+size_t(pos)*64;
            ax[r] = pos < stride ? a[d+sub] : 0;
            ax[2+r] = pos < stride ? a[d+sub+4] : 0;
        }
        #pragma unroll
        for(int j=0;j<Rows/2;++j) {
            const auto* b = queries[8*j+g]+d+sub;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                : "r"(ax[0]),"r"(ax[1]),"r"(ax[2]),"r"(ax[3]),"r"(b[0]),"r"(b[4]));
        }
    }
    #pragma unroll
    for(int j=0;j<Rows/2;++j) {
        const int r = first+2*j+(sub>>1);
        const float* wt = weights + min(r,rows-1)*4;
        #pragma unroll
        for(int i=0;i<2;++i){
            const int col = key+g+8*i;
            float a = fmaxf(acc[j][i*2],0.f), b = fmaxf(acc[j][i*2+1],0.f);
            float c = __shfl_xor_sync(0xffffffffu,a,1), d = __shfl_xor_sync(0xffffffffu,b,1);
            if (!(sub&1) && r<rows && col<stride) {
                float total = fmaf(b, wt[1], __fmul_rn(a, wt[0]));
                total = fmaf(c, wt[2], total);
                total = fmaf(d, wt[3], total);
                scores[size_t(r)*stride+col] = total*rsqrtf(512.f);
            }
        }
    }
}

}

extern "C" int ampweave_m5_batch_ln(cudaStream_t s, float* dst, const float* x, const float* w,
        const float* bias, int rows, int dim) {
    layer_norm_affine_f32<<<rows, Threads, 0, s>>>(dst,x,w,bias,dim,1e-6f);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_m5_batch_attention(cudaStream_t s, int rows, int pos, int heads,
        int kv_heads, int dim, int bytes, int ih, int id, int top, const float* q,
        const float* k, const float* v, const float* iq, const float* ik, const float* iw,
        uint8_t* ck, uint8_t* cv, uint8_t* index, float* scratch, size_t scratch_count, int* selected, float* out) {
    const int width = kv_heads * dim;
    if (rows <= 0 || pos < 0 || heads < 1 || kv_heads < 1 || heads % kv_heads ||
        dim < 1 || dim > 256 || (bytes == 1 && (width & 1))) return cudaErrorInvalidValue;
    if (bytes == 4) kv_append<4><<<dim3(2,rows),Threads,0,s>>>(ck,cv,k,v,pos,width);
    else if (bytes == 2) kv_append<2><<<dim3(2,rows),Threads,0,s>>>(ck,cv,k,v,pos,width);
    else if (bytes == 1) kv_append<1><<<dim3(2,rows),Threads,0,s>>>(ck,cv,k,v,pos,width);
    else return cudaErrorInvalidValue;

    if (ih) {
        if (bytes == 4) dsa_index_append<<<dim3(1,rows),Threads,0,s>>>(reinterpret_cast<float*>(index),ik,pos,id);
        else dsa_index_append<<<dim3(1,rows),Threads,0,s>>>(reinterpret_cast<half*>(index),ik,pos,id);
    }
    if (ih && pos+rows > top) {
        // Bound score workspace independently of the caller's prefill chunk.
        const int batch = int(min(size_t(rows),scratch_count / size_t(pos+rows)));
        if (batch < 1) return cudaErrorInvalidValue;
        for (int start = 0; start < rows; start += batch) {
            const int nr = min(batch,rows-start);
            const int first = pos+start+1, stride = pos+start+nr;
            if (stride <= top) continue;
            const float* query = iq + start*ih*id;
            const float* mult = iw + start*ih;
            if (bytes != 4 && ih == 4 && id == 128) {
                m5_index_tile<16><<<dim3((stride+127)/128,(nr+15)/16),256,0,s>>>(
                    scratch,query,mult,reinterpret_cast<const half*>(index),nr,stride);
            } else {
                const dim3 grid((stride+255)/256,nr);
                if (bytes == 4) m5_index_scores<<<grid,Threads,0,s>>>(scratch,query,mult,
                    reinterpret_cast<const float*>(index),first,stride,ih,id);
                else m5_index_scores<<<grid,Threads,0,s>>>(scratch,query,mult,
                    reinterpret_cast<const half*>(index),first,stride,ih,id);
            }
            dsa_topk_f32<<<dim3(1,nr),Threads,0,s>>>(selected + start*top,scratch,first,top,stride);
        }
    }
    const dim3 grid(heads,rows);
    if (!ih) { selected = nullptr; top = 0; }
    if (bytes == 4) mqa_online<4><<<grid,Threads,0,s>>>(out,q,ck,cv,selected,pos+1,heads,kv_heads,dim,top);
    else if (bytes == 2) mqa_online<2><<<grid,Threads,0,s>>>(out,q,ck,cv,selected,pos+1,heads,kv_heads,dim,top);
    else mqa_online<1><<<grid,Threads,0,s>>>(out,q,ck,cv,selected,pos+1,heads,kv_heads,dim,top);
    return cudaPeekAtLastError();
}
