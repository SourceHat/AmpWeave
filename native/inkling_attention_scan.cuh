// Shared scan and output fold. Intentionally included in both kernel bodies.
#if defined(AMPWEAVE_Q8_PREFILL_AUTO) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 800
    // This cubin keeps the original path until the device architecture is qualified.
    constexpr bool RegisterOutput = HeadDim == 256 && RequestedRegisters, PaddedValues = false;
#else
    constexpr bool RegisterOutput = RequestedRegisters, PaddedValues = RequestedPadding;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    constexpr bool Narrow = NarrowSelection;
#else
    constexpr bool Narrow = false;
#endif
    static_assert(!NarrowSelection || (Selected && Rotated && TileQueries == 16));
    constexpr int Queries = Narrow ? DecodeQueries : TileQueries;
    constexpr int D = HeadDim;
    constexpr int V = ValueDim;
    static_assert(V <= D);
    static_assert(!PackedQ6 || (!Selected && !Rotated && D == 256 && V == 256 && std::is_same_v<T, half>));
    if (a.position) a.base = *a.position;
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int heads = a.q_heads / a.kv_heads;
    const int group = blockIdx.y;
    static_assert(!Grouped || Selected);
    const auto query_row = Grouped ? (blockIdx.z << group_log2) + (blockIdx.x & ((1u << group_log2) - 1))
                                   : blockIdx.x;
#ifdef AMPWEAVE_QSA_BUNDLED
    const auto first_split = SplitBundle * (Grouped ? blockIdx.x >> group_log2 : blockIdx.z);
#else
    const auto split_id = Grouped ? blockIdx.x >> group_log2 : blockIdx.z;
#endif
    // These tiles share K/V across the heads of exactly one query position.
    constexpr bool RowTile = Selected || DecodeRows;
    const int idx = query_row * (RowTile ? heads : Queries);
    const int n = RowTile ? idx + heads : a.rows * heads;
    const int visible = a.base + int(query_row) + 1;
    static_assert(!Partitioned || (!Selected && !Rotated));
    static_assert(!DecodeRows || (!Selected && !Rotated && !Partitioned));
    const int first_visible = !Selected && a.window
        ? max(0, a.base + (Partitioned ? idx / heads : 0) - a.window + 1) : 0;
    const int earliest = Partitioned
        ? (first_visible / partition_keys) * partition_keys : first_visible;
    const int last = Selected ? selected_keys(selection, visible)
                              : DecodeRows ? visible : a.base + min(a.rows, (idx + Queries + heads - 1) / heads);
    const int splits = DecodeRows ? decode.rows[query_row]
        : Selected && selection.fixed_order ? qsa_splits(last, a.splits) : a.splits;
    if constexpr (RowTile) {
#ifdef AMPWEAVE_QSA_BUNDLED
        if (first_split >= splits) return;
#else
        if (split_id >= splits) return;
#endif
    }
    const int tiles = (last - earliest + Keys - 1) / Keys;
    const int span = Partitioned ? partition_keys : (tiles + splits - 1) / splits * Keys;
#ifndef AMPWEAVE_QSA_BUNDLED
    const int start = earliest + split_id * span;
    const int end = min(last, start + span);
#endif
    if constexpr (Narrow) {
#ifdef AMPWEAVE_QSA_BUNDLED
        if (earliest + first_split * span >= last) return;
#else
        if (start >= end) return;  // The fixed QSA combiner skips these slots.
#endif
    }
    const int out_rows = a.rows * a.q_heads;
    constexpr int N = 256 / Queries;
    constexpr int OutTiles = V / (4 * N);
    constexpr bool DirectValues = Narrow && RegisterOutput && (Cached == Window::Complete || WarpCopy);
    constexpr int DirectTiles = DirectValues ? V / (4 * 16) : 1;
    static_assert(V % (4 * N) == 0);
#ifdef AMPWEAVE_Q8_PAD_QK
    // Advance one 16-byte bank group per row loaded by ldmatrix.
    constexpr int PromptQkPad = RegisterOutput && PaddedValues ? 8 : 0;
#else
    constexpr int PromptQkPad = 0;
#endif
    constexpr int QkPad = Narrow ? 8 : PromptQkPad;
    constexpr int QkStride = D + QkPad;
    constexpr int ValueStride = V + (Narrow ? 8 : 0);
    // Offset adjacent V fragments by a shared-memory bank group, keeping WMMA alignment.
    constexpr int ValueTile = Keys * N + (PaddedValues ? 16 : 0);
    static_assert(!PaddedValues || Queries == PrefillQueries);
    constexpr int ValueSize = Queries == PrefillQueries ? (V / N) * ValueTile : Keys * ValueStride;
    using Accumulator = wmma::fragment<wmma::accumulator, Queries, N, 16, float>;
    // Once the scan ends, the register path can stage its output over the dead Q/K tiles.
    static_assert(Queries <= Keys);
    __shared__ __align__(32) unsigned char qk[sizeof(T) * (Queries + Keys) * QkStride];
    T *q = reinterpret_cast<T *>(qk), *k = q + Queries * QkStride;
    __shared__ __align__(32) T v[ValueSize], p[Queries * Keys];
    __shared__ __align__(32) float shared_out[RegisterOutput ? 1 : Queries * V];
    __shared__ __align__(32) float scores[Queries * Keys], factor[Queries * (RegisterOutput && !DirectValues ? N : 1)];
    __shared__ float sum[Queries], best[Queries];
    auto *o = RegisterOutput ? reinterpret_cast<float *>(qk) : shared_out;
#ifdef AMPWEAVE_QSA_BUNDLED
    for (int i = t; i < Queries * D; i += blockDim.x) {
        int r = i / D, j = idx + r;
        int row = j / heads * a.q_heads + group * heads + j % heads;
        q[i + r * QkPad] = j < n ? query[size_t(row) * D + i % D] : q8_word<T>(0);
    }
    const bool reuse = Cached == Window::SelectedPools
        && __ldg(window.hits) >= window.threshold;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    // Reuse the query in the partial and selected-pool paths on SM80.
    constexpr bool ReuseQuery = Narrow && WarpCopy &&
        (Cached == Window::Partial || Cached == Window::SelectedPools);
    uint2 score_query[ReuseQuery ? 16 : 1];
#endif
    const int bundles = SplitBundle == 1 ? 1 : min(SplitBundle, splits - int(first_split));
    for (int part = 0; part < bundles; ++part) {
        const int split_id = int(first_split) + part;
        const int start = earliest + split_id * span;
        const int end = min(last, start + span);
        if constexpr (Narrow && SplitBundle != 1) {
            if (start >= end) break;  // The combiner keeps the original nonempty slots.
        }
        if constexpr (!DirectValues) {
            if (part != 0) {
                for (int i = t; i < Queries * D; i += blockDim.x) {
                    int r = i / D, j = idx + r;
                    int row = j / heads * a.q_heads + group * heads + j % heads;
                    q[i + r * QkPad] = j < n ? query[size_t(row) * D + i % D] : q8_word<T>(0);
                }
            }
        }
#endif
    float4 direct[DirectTiles]{};
    Accumulator accum[RegisterOutput && !DirectValues ? OutTiles : 1];
    if constexpr (RegisterOutput && !DirectValues) {
        #pragma unroll
        for (int i = 0; i < OutTiles; ++i) wmma::fill_fragment(accum[i], 0.f);
#ifndef AMPWEAVE_QSA_BUNDLED
    }
    for (int i = t; i < Queries * D; i += blockDim.x) {
        int r = i / D, j = idx + r;
        int row = j / heads * a.q_heads + group * heads + j % heads;
        q[i + r * QkPad] = j < n ? query[size_t(row) * D + i % D] : q8_word<T>(0);
#endif
    }
    if constexpr (!RegisterOutput)
        for (int i = t; i < Queries * V; i += blockDim.x) o[i] = 0;
    if (t < Queries) {
        int j = idx + t;
        int row = j / heads * a.q_heads + group * heads + j % heads;
        // The sink belongs to the first visible partition of this row, even
        // when an earlier row in the query tile starts in another partition.
        const int first_split = Partitioned && a.window
            ? (max(0, a.base + j / heads - a.window + 1) - earliest) / partition_keys : 0;
        bool has_sink = split_id == first_split && sink && j < n;
        best[t] = has_sink ? q8_float(sink[HeadSinks ? row % a.q_heads : row]) : -INFINITY;
        sum[t] = has_sink ? 1.f : 0.f;
    }
    __syncthreads();
#ifndef AMPWEAVE_QSA_BUNDLED
    const bool reuse = Cached == Window::SelectedPools
        && __ldg(window.hits) >= window.threshold;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
#ifdef AMPWEAVE_QSA_BUNDLED
        if constexpr (ReuseQuery) {
            if (part == 0) load_score_query<QkStride>(q, score_query, warp, lane);
        }
#else
    // Reuse the query in the partial and selected-pool paths on SM80.
    constexpr bool ReuseQuery = Narrow && WarpCopy &&
        (Cached == Window::Partial || Cached == Window::SelectedPools);
    uint2 score_query[ReuseQuery ? 16 : 1];
    if constexpr (ReuseQuery)
        load_score_query<QkStride>(q, score_query, warp, lane);
#endif
#endif
    for (int begin = start; begin < end; begin += Keys) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
        if constexpr (Cached == Window::Complete && Narrow) {
            static_assert(D == 256 && V == 256 && QkStride % 8 == 0 && ValueStride % 8 == 0);
            // Complete windows already hold the exact FP16 words. The copy
            // zero-fills the final tile beyond its visible keys.
            for (int i = 8 * t; i < Keys * D; i += 8 * blockDim.x) {
                const int row = i / D, d = i % D, key_at = begin + row;
                const bool valid = key_at < end;
                const int pos = valid ? selected_token(selection, query_row, visible, key_at) : 0;
                const size_t hot = (size_t(pos) * a.kv_heads + group) * D + d;
                copy_cached_half16(k + row * QkStride + d, window.key + hot, valid);
                copy_cached_half16(v + row * ValueStride + d, window.value + hot, valid);
            }
            asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
        } else if constexpr (WarpCopy && Narrow && Cached != Window::Complete) {
            static_assert(D == 256 && V == 256 && QkStride % 8 == 0 && ValueStride % 8 == 0);
            // Each half warp owns one key and branches together on its cache slot.
            const int d = 16 * (lane & 15);
            const unsigned mask = 0xffffu << (lane & 16);
            for (int row = t / 16; row < Keys; row += blockDim.x / 16) {
                const int at = begin + row;
                const bool valid = at < end;
                const int pos = valid ? selected_token(selection, query_row, visible, at) : 0;
                int hot_row = -1;
                if constexpr (Cached == Window::Partial) {
                    if (valid && pos >= window.first && pos - window.first < window.rows)
                        hot_row = pos - window.first;
                } else if constexpr (Cached == Window::SelectedPools) {
                    const unsigned slot = valid && reuse ? __ldg(window.pools + pos / 4) : 0;
                    if (slot) hot_row = int((slot - 1) * 4 + pos % 4);
                }

                half *key_to = k + row * QkStride + d, *value_to = v + row * ValueStride + d;
                if (hot_row >= 0) {
                    const size_t hot = (size_t(hot_row) * a.kv_heads + group) * D + d;
                    copy_cached_half16(key_to, window.key + hot, true);
                    copy_cached_half16(key_to + 8, window.key + hot + 8, true);
                    copy_cached_half16(value_to, window.value + hot, true);
                    copy_cached_half16(value_to + 8, window.value + hot + 8, true);
                } else if (valid) {
                    const int page_row = physical(pos, 0, pages);
                    const size_t idx = (size_t(page_row) * a.kv_heads + group) * D + d;
                    load_rotated16(old.key, old.key_scale, idx, key_to, mask);
                    load_rotated16(old.value, old.value_scale, idx, value_to, mask);
                } else {
                    const auto zero = make_uint4(0, 0, 0, 0);
                    auto *key_words = reinterpret_cast<uint4 *>(key_to);
                    auto *value_words = reinterpret_cast<uint4 *>(value_to);
                    key_words[0] = key_words[1] = zero;
                    value_words[0] = value_words[1] = zero;
                }
            }
            if constexpr (Cached != Window::None)
                asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
        } else
#endif
        // One copy of the K/V tile serves all query heads in this group.
        for (int i = 4 * t; i < Keys * D; i += 4 * blockDim.x) {
            const int key_at = begin + i / D;
            int d = i % D;
            int ki = i + (i / D) * QkPad;
            // Keep each narrow V fragment aligned at the start of its tile.
            int vi = Queries == PrefillQueries ? d / N * ValueTile + i / D * N + d % N
                                               : i / D * ValueStride + d;
            if (key_at < end) {
                const int pos = Selected ? selected_token(selection, query_row, visible, key_at)
                                         : key_at;
                if constexpr (Cached == Window::SelectedPools) {
                    static_assert(Selected && Rotated && D == V && D == 256);
                    const unsigned slot = reuse ? __ldg(window.pools + pos / 4) : 0;
                    if (slot) {
                        const size_t hot = (((size_t(slot) - 1) * 4 + pos % 4) * a.kv_heads + group) * D + d;
                        *reinterpret_cast<uint2 *>(k + ki) = __ldg(reinterpret_cast<const uint2 *>(window.key + hot));
                        *reinterpret_cast<uint2 *>(v + vi) = __ldg(reinterpret_cast<const uint2 *>(window.value + hot));
                        continue;
                    }
                } else if constexpr (Cached != Window::None) {
                    static_assert(Selected && Rotated && D == V && D == 256);
                    if (Cached == Window::Complete || (pos >= window.first && pos - window.first < window.rows)) {
                        const size_t hot = (size_t(pos - window.first) * a.kv_heads + group) * D + d;
                        *reinterpret_cast<uint2 *>(k + ki) = __ldg(reinterpret_cast<const uint2 *>(window.key + hot));
                        *reinterpret_cast<uint2 *>(v + vi) = __ldg(reinterpret_cast<const uint2 *>(window.value + hot));
                        continue;
                    }
                }
                bool fresh = !Selected && !PackedQ6 && pos >= a.base;
                InklingQ8 cache = fresh ? pending : old;
                int row = fresh ? pos - a.base : physical(pos, a.window, pages);
                size_t idx = (size_t(row) * a.kv_heads + group) * D + d;
                uint32_t kk = PackedQ6 ? load_q6_codes4(cache.key, idx)
                    : __ldg(reinterpret_cast<const uint32_t *>(static_cast<const int8_t *>(cache.key) + idx));
                float sk = __half2float(static_cast<const __half *>(cache.key_scale)[idx / ScaleGroup]);
                if constexpr (PackedQ6) {
                    unpack_rotated4<32>(kk, sk, k + ki);
                } else if constexpr (Rotated) {
                    static_assert(Selected && D == 256 && V == 256 && std::is_same_v<T, half>);
                    unpack_rotated4(kk, sk, k + ki);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        k[ki + j] = q8_word<T>(float(int8_t(kk >> (j * 8))) * sk);
                }
                if (d < V) {
                    size_t val = (size_t(row) * a.kv_heads + group) * V + d;
                    uint32_t vv = PackedQ6 ? load_q6_codes4(cache.value, val)
                        : __ldg(reinterpret_cast<const uint32_t *>(static_cast<const int8_t *>(cache.value) + val));
                    float sv = __half2float(static_cast<const __half *>(cache.value_scale)[val / ScaleGroup]);
                    if constexpr (PackedQ6) {
                        unpack_rotated4<32>(vv, sv, v + vi);
                    } else if constexpr (Rotated) {
                        unpack_rotated4(vv, sv, v + vi);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            v[vi + j] = q8_word<T>(float(int8_t(vv >> (j * 8))) * sv);
                    }
                }
            } else {
                *reinterpret_cast<uint2 *>(k + ki) = make_uint2(0, 0);
                if (d < V) *reinterpret_cast<uint2 *>(v + vi) = make_uint2(0, 0);
            }
        }
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
        if constexpr (ReuseQuery) {
            static_assert(Queries == 8 && D == 256 && Keys == 32);
            score_cached_half<QkStride, true>(q, k, scores, warp, lane, score_query);
        } else if constexpr (Narrow && Cached == Window::Complete) {
            score_cached_half<QkStride>(q, k, scores, warp, lane);
        } else
#endif
        if (warp < Keys / N) {
            wmma::fragment<wmma::accumulator, Queries, N, 16, float> ab;
            wmma::fill_fragment(ab, 0.f);
            #pragma unroll
            for (int d = 0; d < D; d += 16) {
                wmma::fragment<wmma::matrix_a, Queries, N, 16, T, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, Queries, N, 16, T, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, q + d, QkStride);
                wmma::load_matrix_sync(kb, k + warp * N * QkStride + d, QkStride);
                wmma::mma_sync(ab, qa, kb, ab);
            }
            wmma::store_matrix_sync(scores + warp * N, ab, Keys, wmma::mem_row_major);
        }
        __syncthreads();
        for (int r = warp; r < Queries; r += blockDim.x / 32) {
            int j = idx + r;
            int qi = j / heads, h = group * heads + j % heads;
            int pos = begin + lane, distance = a.base + qi - pos;
            bool mask = j < n && pos < end &&
                        (Selected || (distance >= 0 && (!a.window || distance < a.window)));
            float s = mask ? scores[r * Keys + lane] * rsqrtf(float(D)) : -INFINITY;
            if (mask && distance < a.relative_extent)
                s += q8_float(relative[(size_t(qi) * a.q_heads + h) * a.relative_extent + distance]);
            float m = s;
            for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
            float prev = best[r];
            m = fmaxf(m, prev);
            float stable = m == -INFINITY ? 0.f : m;
            float u = mask ? expf(s - stable) : 0.f;
            float z = u;
            for (int d = 16; d; d /= 2) z += __shfl_xor_sync(0xffffffff, z, d);
            p[r * Keys + lane] = q8_word<T>(u);
            if constexpr (RegisterOutput && !DirectValues) {
                if (lane < N) factor[r * N + lane] = expf(prev - stable);
            }
            if (!lane) {
                float f = expf(prev - stable);
                best[r] = m;
                if constexpr (!RegisterOutput || DirectValues) factor[r] = f;
                sum[r] = sum[r] * f + z;
            }
        }
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
        if constexpr (DirectValues) {
            static_assert(Queries == 8 && V == 256 && Keys == 32);
            accumulate_cached_value<ValueStride>(v, p, factor, direct, warp, lane);
        } else
#endif
        {
            Accumulator scale;
            if constexpr (RegisterOutput) {
                // A matching accumulator fragment supplies the factor for each register.
                wmma::load_matrix_sync(scale, factor, N, wmma::mem_row_major);
            } else {
                for (int i = t; i < Queries * V; i += blockDim.x) o[i] *= factor[i / V];
                __syncthreads();
            }
            #pragma unroll
            for (int tile = 0; tile < OutTiles; ++tile) {
                int col = (warp + 4 * tile) * N;
                auto &ab = accum[RegisterOutput ? tile : 0];
                if constexpr (RegisterOutput) {
                    #pragma unroll
                    for (int i = 0; i < ab.num_elements; ++i) ab.x[i] *= scale.x[i];
                } else {
                    wmma::load_matrix_sync(ab, o + col, V, wmma::mem_row_major);
                }
                #pragma unroll
                for (int d = 0; d < Keys; d += 16) {
                    wmma::fragment<wmma::matrix_a, Queries, N, 16, T, wmma::row_major> pa;
                    wmma::fragment<wmma::matrix_b, Queries, N, 16, T, wmma::row_major> vb;
                    wmma::load_matrix_sync(pa, p + d, Keys);
                    if constexpr (Queries == PrefillQueries)
                        wmma::load_matrix_sync(vb, v + col / N * ValueTile + d * N, N);
                    else
                        wmma::load_matrix_sync(vb, v + d * ValueStride + col, ValueStride);
                    wmma::mma_sync(ab, pa, vb, ab);
                }
                if constexpr (!RegisterOutput)
                    wmma::store_matrix_sync(o + col, ab, V, wmma::mem_row_major);
            }
        }
        __syncthreads();
    }
    if constexpr (DirectValues) {
        const int base = int(query_row) * a.q_heads + group * Queries;
        const int h = 2 * (lane & 3);
        auto write = [&](int r, int col, float value) {
            const auto row = base + r;
            if (splits == 1) {
                output[size_t(row) * V + col] = q8_word<T>(sum[r] > 0 ? value / sum[r] : 0);
            } else {
                const size_t slot = size_t(split_id) * out_rows + row;
                partials[slot * V + col] = value;
                if (col == 0) {
                    maxima[slot] = best[r];
                    denom[slot] = sum[r];
                }
            }
        };
        #pragma unroll
        for (int tile = 0; tile < DirectTiles; ++tile) {
            const int col = 16 * (warp + 4 * tile) + lane / 4;
            const auto c = direct[tile];
            write(h, col, c.x);
            write(h + 1, col, c.y);
            write(h, col + 8, c.z);
            write(h + 1, col + 8, c.w);
        }
    } else {
        if constexpr (RegisterOutput) {
            #pragma unroll
            for (int tile = 0; tile < OutTiles; ++tile)
                wmma::store_matrix_sync(o + (warp + 4 * tile) * N, accum[tile], V, wmma::mem_row_major);
            __syncthreads();
        }
        for (int i = t; i < Queries * V; i += blockDim.x) {
            int r = i / V, j = idx + r;
            if (j >= n) continue;
            int row = j / heads * a.q_heads + group * heads + j % heads;
            if (splits == 1 && !Partitioned) {
                output[size_t(row) * V + i % V] = q8_word<T>(sum[r] > 0 ? o[i] / sum[r] : 0);
            } else {
                size_t s = size_t(split_id) * out_rows + row;
                partials[s * V + i % V] = o[i];
                if (!(i % V)) {
                    maxima[s] = best[r];
                    denom[s] = sum[r];
                }
            }
        }
#ifdef AMPWEAVE_QSA_BUNDLED
        }
        if constexpr (SplitBundle != 1) __syncthreads();
#endif
    }
