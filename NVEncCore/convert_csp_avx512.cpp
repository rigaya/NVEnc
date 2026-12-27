// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc by rigaya
// -----------------------------------------------------------------------------------------
// The MIT License
//
// Copyright (c) 2011-2016 rigaya
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// ------------------------------------------------------------------------------------------
#if defined(_M_IX86) || defined(_M_X64) || defined(__x86_64)
#include <immintrin.h>
#include <type_traits>
#include "rgy_simd.h"
#include "convert_csp.h"
#include "convert_csp_simd_loop.h"

// 16ビットのレーン上で、輝度と色差に同じ丸めと飽和を適用する。
template<int from, int to>
static RGY_FORCEINLINE __m512i change_depth(__m512i v) {
    if constexpr (from > to) {
        const auto rounded = _mm512_adds_epu16(v, _mm512_set1_epi16(1 << (from - to - 1)));
        const auto shifted = _mm512_srli_epi16(rounded, from - to);
        if constexpr (from == 16) return shifted;
        else return _mm512_min_epu16(shifted, _mm512_set1_epi16((1 << to) - 1));
    } else {
        return _mm512_slli_epi16(v, to - from);
    }
}

template<int from, int to, typename Src>
static RGY_FORCEINLINE __m512i load_plane(const Src *ptr) {
    if constexpr (from == 8) {
        return change_depth<from, to>(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)ptr)));
    } else {
        return change_depth<from, to>(_mm512_loadu_si512(ptr));
    }
}

template<typename Dst>
static RGY_FORCEINLINE void store_plane(Dst *ptr, __m512i v) {
    if constexpr (sizeof(Dst) == 1) _mm256_storeu_si256((__m256i *)ptr, _mm512_cvtepi16_epi8(v));
    else _mm512_storeu_si512(ptr, v);
}

template<int from, int to>
static void convert_plane(void *dst, const void *src, int dstPitch, int srcPitch, int left, int w, const THREAD_Y_RANGE& range) {
    using Src = std::conditional_t<from == 8, uint8_t, uint16_t>;
    using Dst = std::conditional_t<to == 8, uint8_t, uint16_t>;
    for (int y = 0; y < range.len; y++) {
        const auto in = (const Src *)((const uint8_t *)src + (range.start_src + y) * srcPitch) + left;
        auto out = (Dst *)((uint8_t *)dst + (range.start_dst + y) * dstPitch);
        if constexpr (from == to) {
            memcpy(out, in, w * sizeof(Src));
        } else {
            csp_simd_loop<32>(w, [&](int x) {
                store_plane(out + x, load_plane<from, to>(in + x));
            }, [&]() {
                for (int x = 0; x < w; x++) out[x] = (Dst)conv_bit_depth_<to, from, 0>(in[x]);
            });
        }
    }
}

template<typename Dst>
static RGY_FORCEINLINE void store_uv(Dst *out, __m512i a, __m512i b) {
    if constexpr (sizeof(Dst) == 2) {
        // 128ビット境界を越えてUVを交互に並べる。
        const auto idx = _mm512_set_epi16(47,15,46,14,45,13,44,12,43,11,42,10,41,9,40,8,
            39,7,38,6,37,5,36,4,35,3,34,2,33,1,32,0);
        _mm512_storeu_si512(out, _mm512_permutex2var_epi16(a, idx, b));
        _mm512_storeu_si512(out + 32, _mm512_permutex2var_epi16(a, _mm512_add_epi16(idx, _mm512_set1_epi16(16)), b));
    } else {
        _mm512_storeu_si512(out, _mm512_or_si512(a, _mm512_slli_epi16(b, 8)));
    }
}

template<int depth, bool p010, bool uvOnly = false>
void convert_yv12_avx512(void **dst, const void **src, int width, int srcPitch, int uvPitch, int dstPitch, int dstUVPitch, int height, int, int id, int threads, int *crop) {
    using Src = std::conditional_t<depth == 8, uint8_t, uint16_t>;
    using Dst = std::conditional_t<p010, uint16_t, uint8_t>;
    const int w = width - crop[0] - crop[2];
    if constexpr (!uvOnly) {
        const auto yr = thread_y_range(crop[1], height - crop[3], id, threads);
        convert_plane<depth, p010 ? 16 : 8>(dst[0], src[0], dstPitch, srcPitch, crop[0], w, yr);
    }
    const auto cr = thread_y_range(crop[1] / 2, (height - crop[3]) / 2, id, threads);
    for (int y = 0; y < cr.len; y++) {
        const auto offset = (cr.start_src + y) * uvPitch;
        const auto u = (const Src *)((const uint8_t *)src[1] + offset) + crop[0] / 2;
        const auto v = (const Src *)((const uint8_t *)src[2] + offset) + crop[0] / 2;
        auto out = (Dst *)((uint8_t *)dst[1] + (cr.start_dst + y) * dstUVPitch);
        csp_simd_loop<64>(w, [&](int x) {
            const auto a = load_plane<depth, p010 ? 16 : 8>(u + x / 2);
            const auto b = load_plane<depth, p010 ? 16 : 8>(v + x / 2);
            store_uv(out + x, a, b);
        }, [&]() { csp_yv12_short_uv<depth>(out, u, v, w); });
    }
}

template<int inDepth, int outDepth, bool split>
void convert_nv12_avx512(void **dst, const void **src, int width, int srcPitch, int uvPitch, int dstPitch, int dstUVPitch, int height, int, int id, int threads, int *crop) {
    using Src = std::conditional_t<inDepth == 8, uint8_t, uint16_t>;
    using Dst = std::conditional_t<outDepth == 8, uint8_t, uint16_t>;
    const int w = width - crop[0] - crop[2];
    const auto yr = thread_y_range(crop[1], height - crop[3], id, threads);
    const auto cr = thread_y_range(crop[1] / 2, (height - crop[3]) / 2, id, threads);
    convert_plane<inDepth, outDepth>(dst[0], src[0], dstPitch, srcPitch, crop[0], w, yr);
    if constexpr (!split) {
        convert_plane<inDepth, outDepth>(dst[1], src[1], dstUVPitch, uvPitch, crop[0], w, cr);
    } else {
        for (int y = 0; y < cr.len; y++) {
            const auto in = (const Src *)((const uint8_t *)src[1] + (cr.start_src + y) * uvPitch) + crop[0];
            const auto offset = (cr.start_dst + y) * dstUVPitch;
            auto u = (Dst *)((uint8_t *)dst[1] + offset);
            auto v = (Dst *)((uint8_t *)dst[2] + offset);
            csp_simd_loop<32>(w / 2, [&](int x) {
                const auto uv = in + 2 * x;
                __m512i a, b;
                if constexpr (inDepth == 8) {
                    const auto pairs = _mm512_loadu_si512(uv);
                    a = _mm512_and_si512(pairs, _mm512_set1_epi16(255));
                    b = _mm512_srli_epi16(pairs, 8);
                } else {
                    // 2本のレジスタから偶数番目のUと奇数番目のVをそれぞれ取り出す。
                    const auto lo = _mm512_loadu_si512(uv);
                    const auto hi = _mm512_loadu_si512(uv + 32);
                    const auto idx = _mm512_set_epi16(62,60,58,56,54,52,50,48,46,44,42,40,38,36,34,32,
                        30,28,26,24,22,20,18,16,14,12,10,8,6,4,2,0);
                    a = _mm512_permutex2var_epi16(lo, idx, hi);
                    b = _mm512_permutex2var_epi16(lo, _mm512_add_epi16(idx, _mm512_set1_epi16(1)), hi);
                }
                store_plane(u + x, change_depth<inDepth, outDepth>(a));
                store_plane(v + x, change_depth<inDepth, outDepth>(b));
            }, [&]() { split_short_uv<outDepth>(in, u, v, w / 2); });
        }
    }
}

// 縦補間の加重和は最大19ビット。出力精度への丸めを1回だけ行ってから横補間する。
struct ChromaScale {
    int shift;
    int limit;
    __m512i apply(__m512i sum) const {
        if (shift <= 0) return _mm512_sll_epi32(sum, _mm_cvtsi32_si128(-shift));
        const auto rounded = _mm512_add_epi32(sum, _mm512_set1_epi32(1 << (shift - 1)));
        return _mm512_min_epi32(_mm512_srl_epi32(rounded, _mm_cvtsi32_si128(shift)), _mm512_set1_epi32(limit));
    }
};

// 16組ずつ処理する。端数はマスクして、行末に余白がない場合も次の行を読まない。
template<typename Src, bool paired>
static RGY_FORCEINLINE __m512i load_chroma(const Src *ptr, __mmask16 active, int component) {
    if constexpr (!paired && sizeof(Src) == 1) {
        return _mm512_cvtepu8_epi32(_mm512_castsi512_si128(_mm512_maskz_loadu_epi8(active, ptr)));
    } else if constexpr (!paired || sizeof(Src) == 1) {
        const auto v = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(_mm512_maskz_loadu_epi16(active, ptr)));
        if constexpr (!paired) return v;
        else return component ? _mm512_srli_epi32(v, 8) : _mm512_and_si512(v, _mm512_set1_epi32(255));
    } else {
        const auto v = _mm512_maskz_loadu_epi32(active, ptr);
        return component ? _mm512_srli_epi32(v, 16) : _mm512_and_si512(v, _mm512_set1_epi32(65535));
    }
}

template<typename Dst>
static RGY_FORCEINLINE void store_pairs(Dst *dst, __mmask16 active, __m512i a, __m512i b) {
    const auto pairs = _mm512_or_si512(a, _mm512_slli_epi32(b, sizeof(Dst) * 8));
    if constexpr (sizeof(Dst) == 1) _mm512_mask_cvtepi32_storeu_epi16(dst, active, pairs);
    else _mm512_mask_storeu_epi32(dst, active, pairs);
}

// 偶数画素と奇数画素を交互に並べ、QSVが要求する1画素32ビットの形式へ直接格納する。
template<typename Src, typename Dst>
static RGY_FORCEINLINE void store_packed444(uint32_t *dst, const Src *src, int n, ChromaScale luma,
    const __m512i *even, const __m512i *odd) {
    for (int i = 0; i < n * 2; i += 16) {
        const auto active = (__mmask16)((1u << std::min(16, n * 2 - i)) - 1);
        const auto order = _mm512_add_epi32(_mm512_setr_epi32(0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23), _mm512_set1_epi32(i / 2));
        const auto u = _mm512_permutex2var_epi32(even[0], order, odd[0]);
        const auto v = _mm512_permutex2var_epi32(even[1], order, odd[1]);
        const auto y = luma.apply(load_chroma<Src, false>(src + i, active, 0));
        if constexpr (sizeof(Dst) == 1) {
            _mm512_mask_storeu_epi32(dst + i, active, _mm512_or_si512(v, _mm512_or_si512(_mm512_slli_epi32(u, 8), _mm512_slli_epi32(y, 16))));
        } else {
            _mm512_mask_storeu_epi32(dst + i, active, _mm512_or_si512(u, _mm512_or_si512(_mm512_slli_epi32(y, 10), _mm512_slli_epi32(v, 20))));
        }
    }
}

template<typename Src, typename Dst, bool semi, bool packed>
static void expand_chroma(void **dst, const void **src, int srcPitch, int uvPitch, int dstPitch, int left, int top,
    int samples, int rows, const THREAD_Y_RANGE& range, bool field, ChromaScale scale) {
    for (int y = range.start_dst; y < range.start_dst + range.len; y++) {
        // 担当範囲の端でも、画面内なら隣の担当の入力行を参照する。フィールド間は混ぜない。
        int center = field ? (y / 4) * 2 + (y & 1) : y / 2;
        if (center >= rows / 2) center = std::max(0, center - 2);
        const int neighbor = field ? center + ((y & 2) ? 2 : -2) : center + ((y & 1) ? 1 : -1);
        const int other = (neighbor >= 0 && neighbor < rows / 2) ? neighbor : center;
        const int weight = field && ((y & 3) == 1 || (y & 3) == 2) ? 3 : 1;
        // 右から処理すると次のブロックの先頭を横補間に再利用できる。
        __m512i next[2] = { _mm512_setzero_si512(), _mm512_setzero_si512() };
        for (int x = (samples - 1) & ~15; x >= 0; x -= 16) {
            const int n = std::min(16, samples - x);
            const auto active = (__mmask16)((1u << n) - 1);
            __m512i even[2], odd[2];
            for (int c = 0; c < 2; c++) {
                const auto plane = (const uint8_t *)src[semi ? 1 : 1 + c] + (top / 2) * uvPitch;
                const int offset = semi ? left + 2 * x : left / 2 + x;
                const auto a = (const Src *)(plane + center * uvPitch) + offset;
                const auto b = (const Src *)(plane + other * uvPitch) + offset;
                const auto p = load_chroma<Src, semi>(a, active, c);
                const auto q = load_chroma<Src, semi>(b, active, c);
                const auto sum = _mm512_add_epi32(_mm512_mullo_epi32(p, _mm512_set1_epi32((field ? 8 : 4) - weight)),
                    _mm512_mullo_epi32(q, _mm512_set1_epi32(weight)));
                const auto v = scale.apply(sum);
                auto right = _mm512_alignr_epi32(next[c], v, 1);
                if (x + n == samples) right = _mm512_mask_mov_epi32(right, (__mmask16)(1u << (n - 1)), v);
                even[c] = v;
                odd[c] = _mm512_avg_epu16(v, right);
                next[c] = v;
                if constexpr (!packed) {
                    auto out = (Dst *)((uint8_t *)dst[c + 1] + y * dstPitch);
                    store_pairs(out + 2 * x, active, even[c], odd[c]);
                }
            }
            if constexpr (packed) {
                const auto in = (const Src *)((const uint8_t *)src[0] + (top + y) * srcPitch) + left + 2 * x;
                auto out = (uint32_t *)((uint8_t *)dst[0] + y * dstPitch) + 2 * x;
                store_packed444<Src, Dst>(out, in, n, { scale.shift - (field ? 3 : 2), scale.limit }, even, odd);
            }
        }
    }
}

template<typename Src, typename Dst, bool semi, bool field>
static void reduce_chroma(void **dst, const void **src, int srcPitch, int dstPitch, int left, int top,
    int samples, int rows, const THREAD_Y_RANGE& range, ChromaScale scale) {
    for (int y = range.start_dst / 2; y < (range.start_dst + range.len) / 2; y++) {
        const int first = field ? 2 * y - (y & 1) : 2 * y;
        const int second = first + (field ? 2 : 1);
        const int weight = field && !(y & 1) ? 3 : 1;
        const int offset = y * dstPitch;
        // 8ビットのプログレッシブ入力では、偶数列の32組を16ビットレーンで処理できる。
        if constexpr (semi && !field && sizeof(Src) == 1) {
            if (samples >= 32) {
                auto out = (Dst *)((uint8_t *)dst[1] + offset);
                csp_simd_loop<32>(samples, [&](int x) {
                    const auto vertical = [&](int plane) {
                        const auto ptr = (const uint8_t *)src[plane] + (top + first) * srcPitch + left + 2 * x;
                        const auto a = _mm512_loadu_si512(ptr);
                        const auto b = _mm512_loadu_si512(ptr + srcPitch);
                        const auto mask = _mm512_set1_epi16(255);
                        if constexpr (sizeof(Dst) == 1) {
                            return _mm512_and_si512(_mm512_avg_epu8(a, b), mask);
                        } else {
                            // P010では平均の端数を捨てず、加算結果をそのまま上位に詰める。
                            return _mm512_slli_epi16(_mm512_add_epi16(_mm512_and_si512(a, mask), _mm512_and_si512(b, mask)), 7);
                        }
                    };
                    store_uv(out + 2 * x, vertical(1), vertical(2));
                }, []() {});
                continue;
            }
        }
        for (int x = 0; x < samples; x += 16) {
            const auto active = (__mmask16)((1u << std::min(16, samples - x)) - 1);
            const auto chroma = [&](int plane) {
                const auto ptr = (const Src *)src[plane] + left + 2 * x;
                // 横方向は偶数画素を採用する。縦方向は同じフィールドの2行を合成する。
                const auto a = load_chroma<Src, true>(ptr + (top + first) * (srcPitch / sizeof(Src)), active, 0);
                const auto b = load_chroma<Src, true>(ptr + (top + (second < rows ? second : first)) * (srcPitch / sizeof(Src)), active, 0);
                const auto sum = _mm512_add_epi32(_mm512_mullo_epi32(a, _mm512_set1_epi32(weight)),
                    _mm512_mullo_epi32(b, _mm512_set1_epi32((field ? 4 : 2) - weight)));
                return scale.apply(sum);
            };
            const auto u = chroma(1);
            const auto v = chroma(2);
            auto out = (Dst *)((uint8_t *)dst[1] + offset);
            if constexpr (semi) {
                store_pairs(out + 2 * x, active, u, v);
            } else {
                auto outV = (Dst *)((uint8_t *)dst[2] + offset);
                if constexpr (sizeof(Dst) == 1) {
                    _mm512_mask_cvtepi32_storeu_epi8(out + x, active, u);
                    _mm512_mask_cvtepi32_storeu_epi8(outV + x, active, v);
                } else {
                    _mm512_mask_cvtepi32_storeu_epi16(out + x, active, u);
                    _mm512_mask_cvtepi32_storeu_epi16(outV + x, active, v);
                }
            }
        }
    }
}

template<int from, int to, bool expand, bool semi, bool field, bool packed = false>
void convert_chroma_avx512(void **dst, const void **src, int width, int srcPitch, int uvPitch, int dstPitch, int dstUVPitch, int height, int, int id, int threads, int *crop) {
    using Src = std::conditional_t<from == 8, uint8_t, uint16_t>;
    using Dst = std::conditional_t<to == 8, uint8_t, uint16_t>;
    const int w = width - crop[0] - crop[2];
    const int h = height - crop[1] - crop[3];
    const auto range = thread_y_range(crop[1], height - crop[3], id, threads);
    if (range.len <= 0) return;
    if constexpr (!packed) convert_plane<from, to>(dst[0], src[0], dstPitch, srcPitch, crop[0], w, range);
    constexpr ChromaScale scale = { from - to + (expand ? 2 : 1) + (field ? 1 : 0), (1 << to) - 1 };
    if constexpr (expand) {
        expand_chroma<Src, Dst, semi, packed>(dst, src, srcPitch, uvPitch, packed ? dstPitch : dstUVPitch,
            crop[0], crop[1], w / 2, h, range, field, scale);
    } else {
        reduce_chroma<Src, Dst, semi, field>(dst, src, uvPitch, dstUVPitch, crop[0], crop[1], w / 2, h, range, scale);
    }
}

template<int depth>
void unpack_444_avx512(void **dst, const void **src, int width, int srcPitch, int, int dstPitch, int uvPitch, int height, int, int id, int threads, int *crop) {
    unpack_444<depth, 16>(dst, src, width, srcPitch, dstPitch, uvPitch, height, id, threads, crop,
        [](const uint8_t *in, auto y, auto u, auto v) {
            const auto pixels = _mm512_loadu_si512(in);
            if constexpr (depth == 8) {
                _mm_storeu_si128((__m128i *)y, _mm512_cvtepi32_epi8(_mm512_srli_epi32(pixels, 16)));
                _mm_storeu_si128((__m128i *)u, _mm512_cvtepi32_epi8(_mm512_srli_epi32(pixels, 8)));
                _mm_storeu_si128((__m128i *)v, _mm512_cvtepi32_epi8(pixels));
            } else {
                const auto mask = _mm512_set1_epi32(1023);
                _mm256_storeu_si256((__m256i *)y, _mm512_cvtepi32_epi16(_mm512_and_si512(_mm512_srli_epi32(pixels, 10), mask)));
                _mm256_storeu_si256((__m256i *)u, _mm512_cvtepi32_epi16(_mm512_and_si512(pixels, mask)));
                _mm256_storeu_si256((__m256i *)v, _mm512_cvtepi32_epi16(_mm512_and_si512(_mm512_srli_epi32(pixels, 20), mask)));
            }
        });
}

#define INSTANTIATE(...) template void __VA_ARGS__(void **, const void **, int, int, int, int, int, int, int, int, int, int *);
INSTANTIATE(unpack_444_avx512<8>)
INSTANTIATE(unpack_444_avx512<10>)
INSTANTIATE(convert_nv12_avx512<8, 16, false>)
INSTANTIATE(convert_nv12_avx512<16, 8, false>)
INSTANTIATE(convert_yv12_avx512<8, false>)
INSTANTIATE(convert_yv12_avx512<8, false, true>)
INSTANTIATE(convert_yv12_avx512<8, true>)
INSTANTIATE(convert_yv12_avx512<16, false>)
INSTANTIATE(convert_yv12_avx512<14, false>)
INSTANTIATE(convert_yv12_avx512<12, false>)
INSTANTIATE(convert_yv12_avx512<10, false>)
INSTANTIATE(convert_yv12_avx512<9, false>)
INSTANTIATE(convert_yv12_avx512<16, true>)
INSTANTIATE(convert_yv12_avx512<14, true>)
INSTANTIATE(convert_yv12_avx512<12, true>)
INSTANTIATE(convert_yv12_avx512<10, true>)
INSTANTIATE(convert_yv12_avx512<9, true>)
INSTANTIATE(convert_nv12_avx512<8, 8, true>)
INSTANTIATE(convert_nv12_avx512<8, 16, true>)
INSTANTIATE(convert_nv12_avx512<8, 14, true>)
INSTANTIATE(convert_nv12_avx512<8, 12, true>)
INSTANTIATE(convert_nv12_avx512<8, 10, true>)
INSTANTIATE(convert_nv12_avx512<8, 9, true>)
INSTANTIATE(convert_nv12_avx512<16, 8, true>)
INSTANTIATE(convert_nv12_avx512<16, 16, true>)
INSTANTIATE(convert_nv12_avx512<16, 14, true>)
INSTANTIATE(convert_nv12_avx512<16, 12, true>)
INSTANTIATE(convert_nv12_avx512<16, 10, true>)
INSTANTIATE(convert_nv12_avx512<16, 9, true>)
#define CHROMA_PAIR(full, depth, half, bits, semi) \
    INSTANTIATE(convert_chroma_avx512<depth, bits, false, semi, false>) \
    INSTANTIATE(convert_chroma_avx512<depth, bits, false, semi, true>) \
    INSTANTIATE(convert_chroma_avx512<bits, depth, true, semi, false>) \
    INSTANTIATE(convert_chroma_avx512<bits, depth, true, semi, true>)
#define PACKED_444(full, depth, half, bits, semi) \
    INSTANTIATE(convert_chroma_avx512<bits, depth, true, semi, false, true>) \
    INSTANTIATE(convert_chroma_avx512<bits, depth, true, semi, true, true>)
#include "convert_csp_avx512_pairs.inc"
#undef PACKED_444
#undef CHROMA_PAIR
#undef INSTANTIATE
#endif
