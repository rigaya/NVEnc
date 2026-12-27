#pragma once

#include <type_traits>

// 端数は最後のブロックを行末に揃えて再処理する。重複部分を同じ値で上書きできる変換に限る。
// 1ブロックに満たない行だけは巻き戻せないため、小幅用の処理に渡す。
template<int step, typename Block, typename ShortRow>
static RGY_FORCEINLINE void csp_simd_loop(int width, Block block, ShortRow shortRow) {
    static_assert(step > 0);
    if (width < step) {
        shortRow();
        return;
    }
    int x = 0;
    for (; x <= width - step; x += step) {
        block(x);
    }
    if (x < width) {
        block(width - step);
    }
}

// 1ブロック未満の深度変換は命令セットによらず同じ式を使う。
template<int depth, typename Dst, typename Src>
static RGY_FORCEINLINE void csp_short_plane(Dst *dst, const Src *src, int width) {
    for (int x = 0; x < width; x++) {
        dst[x] = (Dst)conv_bit_depth_<sizeof(Dst) * 8, depth, 0>(src[x]);
    }
}

template<int depth, typename Dst, typename Src>
static RGY_FORCEINLINE void csp_yv12_short_uv(Dst *dst, const Src *u, const Src *v, int width) {
    for (int x = 0; x < width; x += 2) {
        dst[x] = (Dst)conv_bit_depth_<sizeof(Dst) * 8, depth, 0>(u[x >> 1]);
        dst[x + 1] = (Dst)conv_bit_depth_<sizeof(Dst) * 8, depth, 0>(v[x >> 1]);
    }
}

// YUY2の2行を変換する。インターレースでは同一フィールドの2行を3対1または1対3で合成する。
static RGY_FORCEINLINE void csp_short_yuy2(uint8_t *dst, uint8_t *uv, const uint8_t *src, int srcPitch, int dstPitch, int width, int weight) {
    for (int x = 0; x < width; x++) {
        dst[x] = src[2 * x];
        dst[dstPitch + x] = src[srcPitch + 2 * x];
        uv[x] = (uint8_t)((src[2 * x + 1] * weight + src[srcPitch + 2 * x + 1] * (4 - weight) + 2) >> 2);
    }
}

template<int depth, typename Src, typename Dst>
static RGY_FORCEINLINE void csp_short_444_packed(Dst *dst, const Src *y, const Src *u, const Src *v, int width) {
    for (int x = 0; x < width; x++) {
        if constexpr (sizeof(Dst) == 4) {
            dst[x] = (conv_bit_depth_<10, depth, 0>(v[x]) << 20)
                   | (conv_bit_depth_<10, depth, 0>(y[x]) << 10) | conv_bit_depth_<10, depth, 0>(u[x]);
        } else {
            dst[4 * x + 0] = (uint8_t)conv_bit_depth_<8, depth, 0>(v[x]);
            dst[4 * x + 1] = (uint8_t)conv_bit_depth_<8, depth, 0>(u[x]);
            dst[4 * x + 2] = (uint8_t)conv_bit_depth_<8, depth, 0>(y[x]);
            dst[4 * x + 3] = 0;
        }
    }
}

// YC48の範囲変換を小幅用に二重実装しないよう、1ブロック未満だけ局所配列で処理する。
template<int step, bool toYC48, typename T, typename Block>
static RGY_FORCEINLINE void csp_yc48_444(int width, short *packed, T *y, T *u, T *v, Block block) {
    csp_simd_loop<step>(width, [&](int x) {
        block(packed + 3 * x, y + x, u + x, v + x);
    }, [&]() {
        alignas(32) short buf[3 * step] = {};
        alignas(32) T planes[3][step] = {};
        T *rows[] = { y, u, v };
        if constexpr (toYC48) {
            for (int p = 0; p < 3; p++) memcpy(planes[p], rows[p], width * sizeof(T));
        } else {
            memcpy(buf, packed, width * 6);
        }
        block(buf, planes[0], planes[1], planes[2]);
        if constexpr (toYC48) {
            memcpy(packed, buf, width * 6);
        } else {
            for (int p = 0; p < 3; p++) memcpy(rows[p], planes[p], width * sizeof(T));
        }
    });
}

template<int step, typename Block>
static RGY_FORCEINLINE void csp_yc48_p010(int width, const short *a, const short *b, short *y, short *yw, short *uv, Block block) {
    csp_simd_loop<step>(width, [&](int x) {
        block(a + 3 * x, b + 3 * x, y + x, yw + x, uv + x);
    }, [&]() {
        alignas(32) short src[2][3 * step] = {};
        alignas(32) short dst[3][step];
        memcpy(src[0], a, width * 6);
        memcpy(src[1], b, width * 6);
        block(src[0], src[1], dst[0], dst[1], dst[2]);
        memcpy(y, dst[0], width * 2);
        memcpy(yw, dst[1], width * 2);
        memcpy(uv, dst[2], width * 2);
    });
}

// 1ブロック未満の幅ではUVの組を個別に分離する。
template<int depth, typename Src, typename Dst>
static RGY_FORCEINLINE void split_short_uv(const Src *src, Dst *u, Dst *v, int width) {
    for (int x = 0; x < width; x++) {
        u[x] = (Dst)conv_bit_depth_<depth, sizeof(Src) * 8, 0>(src[2 * x]);
        v[x] = (Dst)conv_bit_depth_<depth, sizeof(Src) * 8, 0>(src[2 * x + 1]);
    }
}

// AYUVはメモリ上でV,U,Y,A、Y410は下位からU,Y,V,A。アルファは出力しない。
template<int depth, int step, typename Block>
static void unpack_444(void **dst, const void **src, int width, int srcPitch, int dstPitch, int uvPitch,
    int height, int id, int threads, const int *crop, Block block) {
    static_assert(depth == 8 || depth == 10);
    using Dst = std::conditional_t<depth == 8, uint8_t, uint16_t>;
    const int w = width - crop[0] - crop[2];
    const auto range = thread_y_range(crop[1], height - crop[3], id, threads);
    for (int row = 0; row < range.len; row++) {
        const auto in = (const uint8_t *)src[0] + (range.start_src + row) * srcPitch + 4 * crop[0];
        const int line = range.start_dst + row;
        auto y = (Dst *)((uint8_t *)dst[0] + line * dstPitch);
        auto u = (Dst *)((uint8_t *)dst[1] + line * uvPitch);
        auto v = (Dst *)((uint8_t *)dst[2] + line * uvPitch);
        const auto scalar = [&]() {
            for (int x = 0; x < w; x++) {
                const auto pixel = in + x * 4;
                if constexpr (depth == 8) {
                    y[x] = pixel[2];
                    u[x] = pixel[1];
                    v[x] = pixel[0];
                } else {
                    uint32_t value;
                    memcpy(&value, pixel, sizeof(value));
                    y[x] = (value >> 10) & 1023;
                    u[x] = value & 1023;
                    v[x] = (value >> 20) & 1023;
                }
            }
        };
        if constexpr (step == 0) {
            scalar();
        } else {
            csp_simd_loop<step>(w, [&](int x) { block(in + 4 * x, y + x, u + x, v + x); }, scalar);
        }
    }
}
