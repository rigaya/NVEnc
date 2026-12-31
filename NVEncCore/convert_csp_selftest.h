#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "convert_csp.h"

namespace csp_selftest {

struct Case {
    int width, left, right, top, bottom, padding, threads;
    int srcPadding = 0, offset = 0, rows = 36;
};

static int packedRGBBytes(RGY_CSP csp) {
    switch (csp) {
    case RGY_CSP_RGB24: case RGY_CSP_BGR24: case RGY_CSP_BGR24R: return 3;
    case RGY_CSP_RGB32: case RGY_CSP_BGR32: case RGY_CSP_BGR32R:
    case RGY_CSP_ARGB32: case RGY_CSP_ABGR32: return 4;
    default: return 0;
    }
}

// RGB変換は画素ごとにチャンネル順を検査する。
static void referenceRGB(RGY_CSP from, RGY_CSP to, const void **src, int srcPitch, void **dst, int dstPitch, int w, int h) {
    const int in = packedRGBBytes(from);
    const int out = packedRGBBytes(to);
    const bool reverse = from == RGY_CSP_BGR24R || from == RGY_CSP_BGR32R;
    const bool bgr = reverse || from == RGY_CSP_BGR24 || from == RGY_CSP_BGR32 || from == RGY_CSP_ABGR32;
    const int first = from == RGY_CSP_ARGB32 || from == RGY_CSP_ABGR32;
    for (int y = 0; y < h; y++) {
        const int offset = (reverse ? h - 1 - y : y) * srcPitch;
        for (int x = 0; x < w; x++) {
            const auto pixel = (const uint8_t *)src[0] + offset + x * in;
            if (out && !in) {
                // planar入力からpacked RGB32。4バイト目は入力のアルファ、A面がなければ0。
                auto d = (uint8_t *)dst[0] + y * dstPitch + x * out;
                const bool gbr = from == RGY_CSP_GBR || from == RGY_CSP_GBRA;
                for (int c = 0; c < 3; c++) {
                    const int plane = gbr ? (c + 2) % 3 : c;
                    d[to == RGY_CSP_BGR32 ? 2 - c : c] = ((const uint8_t *)src[plane])[offset + x];
                }
                const bool alpha = from == RGY_CSP_RGBA || from == RGY_CSP_GBRA;
                d[3] = alpha ? ((const uint8_t *)src[3])[offset + x] : 0;
            } else if (out) {
                auto d = (uint8_t *)dst[0] + y * dstPitch + x * out;
                const int r = to == RGY_CSP_BGR24 || to == RGY_CSP_BGR32 ? 0 : 2;
                d[0] = pixel[r];
                d[1] = pixel[1];
                d[2] = pixel[2 - r];
                if (out == 4) d[3] = in == 4 ? pixel[3] : 0;
            } else {
                for (int c = 0; c < 3; c++) {
                    const int plane = from == RGY_CSP_GBR ? (c + 2) % 3 : c;
                    ((uint8_t *)dst[c])[y * dstPitch + x] = in ? pixel[first + (bgr ? 2 - c : c)]
                        : ((const uint8_t *)src[plane])[offset + x];
                }
                if (to == RGY_CSP_RGBA) ((uint8_t *)dst[3])[y * dstPitch + x] = pixel[first ? 0 : 3];
            }
        }
    }
}

static bool packed444(RGY_CSP csp) {
    return csp == RGY_CSP_VUYA || csp == RGY_CSP_Y410;
}

static bool is444(RGY_CSP csp) {
    return csp == RGY_CSP_YUV444 || (csp >= RGY_CSP_YUV444_09 && csp <= RGY_CSP_YUV444_16);
}

static bool is420(RGY_CSP csp) {
    return csp == RGY_CSP_NV12 || csp == RGY_CSP_P010 || csp == RGY_CSP_YV12
        || (csp >= RGY_CSP_YV12_09 && csp <= RGY_CSP_YV12_16);
}

// 出力座標ごとに参照画素とフィールドの重みを求める。
static void referenceChroma(const ConvertCSP& entry, const void **src, void **dst, int pitch, int uvPitch,
    const int *outPitch, int w, int h, bool field) {
    const int from = RGY_CSP_BIT_DEPTH[entry.csp_from], to = RGY_CSP_BIT_DEPTH[entry.csp_to];
    const bool expand = is420(entry.csp_from);
    const auto read = [&](int plane, int x, int y) {
        if (plane && RGY_CSP_PLANES[entry.csp_from] == 2) {
            x = x * 2 + plane - 1;
            plane = 1;
        }
        const auto row = (const uint8_t *)src[plane] + y * (plane ? uvPitch : pitch);
        return from == 8 ? (int)row[x] : (int)((const uint16_t *)row)[x];
    };
    const auto scale = [&](int sum, int divisor) {
        const int denom = divisor << from;
        return (int)std::min<int64_t>((1 << to) - 1, (((int64_t)sum << to) + denom / 2) / denom);
    };
    const bool shrink = !expand && is420(entry.csp_to); // 444から420は色差を間引く
    for (int c = 0; c < 3; c++) {
        const bool packed = c && RGY_CSP_PLANES[entry.csp_to] == 2;
        for (int y = 0; y < (c && shrink ? h / 2 : h); y++) {
            const bool single = packed444(entry.csp_to);
            auto row = (uint8_t *)dst[single ? 0 : packed ? 1 : c] + y * outPitch[!single && c != 0];
            for (int x = 0; x < (c && shrink ? w / 2 : w); x++) {
                int val;
                if (!c || (!expand && !shrink)) {
                    val = scale(read(c, x, y), 1);
                } else if (expand) {
                    const auto vertical = [&](int col) {
                        // 各フィールドの先頭と末尾では同一フィールドの端を複製する。
                        int line = field ? y / 4 * 2 + y % 2 : y / 2;
                        if (line >= h / 2) line = std::max(0, line - 2);
                        const int prev = field ? line - 2 : line - 1;
                        const int next = field ? line + 2 : line + 1;
                        const int b = read(c, col, line);
                        const int a = prev < 0 ? b : read(c, col, prev);
                        const int d = next >= h / 2 ? b : read(c, col, next);
                        if (!field) return scale(3 * b + (y % 2 ? d : a), 4);
                        switch (y % 4) {
                        case 0: return scale(a + 7 * b, 8);
                        case 1: return scale(3 * a + 5 * b, 8);
                        case 2: return scale(5 * b + 3 * d, 8);
                        default: return scale(7 * b + d, 8);
                        }
                    };
                    val = vertical(x / 2);
                    if (x % 2 && x + 1 < w) val = (val + vertical(x / 2 + 1) + 1) / 2;
                } else {
                    const int first = field ? y / 2 * 4 + y % 2 : 2 * y;
                    const int a = read(c, 2 * x, first);
                    const int second = first + (field ? 2 : 1);
                    const int b = second < h ? read(c, 2 * x, second) : a;
                    val = field ? scale(y % 2 ? a + 3 * b : 3 * a + b, 4) : scale(a + b, 2);
                }
                if (single) {
                    auto pixel = (uint32_t *)row + x;
                    if (!c) *pixel = 0;
                    const int shifts[] = { 10, 0, 20 };
                    *pixel |= (uint32_t)val << (to == 8 ? (2 - c) * 8 : shifts[c]);
                    continue;
                }
                const int pos = packed ? 2 * x + c - 1 : x;
                if (to == 8) row[pos] = (uint8_t)val;
                else ((uint16_t *)row)[pos] = (uint16_t)val;
            }
        }
    }
}

// 422→444は参照式がないので、crop済みの入力を同じ変換に通した結果と比較する。
static bool selfReferencePair(RGY_CSP from, RGY_CSP to) {
    // 4:2:0のplanar出力と、packed 4:2:2からNV12への変換も参照式がないので、
    // crop済みの入力を同じ変換に通した結果と比較して、cropの読み出し位置を検査する。
    if (RGY_CSP_CHROMA_FORMAT[from] == RGY_CHROMAFMT_YUV420 && RGY_CSP_CHROMA_FORMAT[to] == RGY_CHROMAFMT_YUV420
        && to != RGY_CSP_NV12 && to != RGY_CSP_P010) return true;
    if ((from == RGY_CSP_YUY2 || from == RGY_CSP_UYVY) && to == RGY_CSP_NV12) return true;
    return (from == RGY_CSP_YUV422 || (from >= RGY_CSP_YUV422_09 && from <= RGY_CSP_YUV422_16)) && is444(to);
}

// 画素単位の参照式で直接検査できるスカラー変換。
static bool checkScalarPair(RGY_CSP from, RGY_CSP to) {
    if (from == RGY_CSP_NV24 || selfReferencePair(from, to)) return true;
    if (is420(from)) {
        return packed444(to) || is444(to);
    }
    if (is444(from)) return is420(to) && to != RGY_CSP_NV12 && to != RGY_CSP_P010;
    switch (from) {
    case RGY_CSP_BGR24: return to == RGY_CSP_RGB24;
    case RGY_CSP_BGR32: return to == RGY_CSP_RGB32 || to == RGY_CSP_RGBA;
    case RGY_CSP_BGR24R: return to == RGY_CSP_BGR24 || to == RGY_CSP_BGR32 || to == RGY_CSP_RGB;
    case RGY_CSP_BGR32R: return to == RGY_CSP_BGR32 || to == RGY_CSP_RGB || to == RGY_CSP_RGBA;
    case RGY_CSP_RGB32: return to == RGY_CSP_RGBA;
    case RGY_CSP_ARGB32: case RGY_CSP_ABGR32: return to == RGY_CSP_RGB || to == RGY_CSP_RGBA;
    case RGY_CSP_RGB: case RGY_CSP_GBR: return to == RGY_CSP_RGB || to == RGY_CSP_RGB32 || to == RGY_CSP_BGR32;
    case RGY_CSP_RGBA: case RGY_CSP_GBRA: return to == RGY_CSP_RGB32 || to == RGY_CSP_BGR32;
    default: return false;
    }
}

// packed 4:2:2→NV12のスカラー版はdst[1]を使わずY面の直後にUVを書くので、面を分ける通常の検査とは別に扱う。
// cropありの出力が、入力位置を先に合わせたcropなしの出力と一致することを確認する。
static bool checkPacked422Crop(const ConvertCSP& entry, const Case& c, int field) {
    const int width = c.width + c.left + c.right;
    const int outHeight = c.rows;
    const int height = outHeight + c.top + c.bottom;
    const int srcPitch = width * 2 + c.srcPadding;
    const int dstPitch = c.width + c.padding;
    const int guard = 1024;
    constexpr uint8_t sentinel = 0xcd;
    std::vector<uint8_t> input((size_t)srcPitch * height + guard);
    unsigned seed = 0x64327u;
    for (auto& v : input) {
        seed = seed * 1664525u + 1013904223u;
        v = (uint8_t)(seed >> 24);
    }
    std::vector<uint8_t> expected((size_t)dstPitch * outHeight * 3 / 2 + 2 * guard, sentinel);
    auto actual = expected;
    const void *src[4] = { input.data() };
    const void *cropped[4] = { input.data() + (size_t)c.top * srcPitch + c.left * 2 };
    void *dstExpected[4] = { expected.data() + guard };
    void *dstActual[4] = { actual.data() + guard };
    int noCrop[4] = {};
    int crop[4] = { c.left, c.top, c.right, c.bottom };
    entry.func[field](dstExpected, cropped, c.width, srcPitch, srcPitch, dstPitch, dstPitch, outHeight, outHeight, 0, 1, noCrop);
    // cropなしの出力は参照式と比較する。インタレの色差は同じフィールドの2行を3:1(下フィールドは1:3)で混ぜる。
    std::vector<uint8_t> reference(expected.size(), sentinel);
    const bool uyvy = entry.csp_from == RGY_CSP_UYVY;
    for (int y = 0; y < outHeight; y++) {
        const auto row = (const uint8_t *)cropped[0] + (size_t)y * srcPitch;
        for (int x = 0; x < c.width; x++) {
            reference[guard + (size_t)y * dstPitch + x] = row[2 * x + (uyvy ? 1 : 0)];
        }
    }
    for (int y = 0; y < outHeight / 2; y++) {
        const auto row = (const uint8_t *)cropped[0] + (size_t)(field ? 2 * y - (y & 1) : 2 * y) * srcPitch;
        const auto next = row + (size_t)(field ? 2 : 1) * srcPitch;
        const int weight = field ? ((y & 1) ? 1 : 3) : 2;
        for (int x = 0; x < c.width; x++) {
            const int pos = 2 * x + (uyvy ? 0 : 1);
            reference[guard + (size_t)(outHeight + y) * dstPitch + x] = (uint8_t)((weight * row[pos] + (4 - weight) * next[pos] + 2) / 4);
        }
    }
    for (int id = 0; id < c.threads; id++) {
        entry.func[field](dstActual, src, width, srcPitch, srcPitch, dstPitch, dstPitch, height, outHeight, id, c.threads, crop);
    }
    if (reference == expected && expected == actual) return true;
    const auto& wrong = reference != expected ? expected : actual;
    const auto& correct = reference != expected ? reference : expected;
    const int offset = (int)(std::mismatch(correct.begin(), correct.end(), wrong.begin()).first - correct.begin()) - guard;
    _ftprintf(stderr, _T("幅=%d crop=%d,%d,%d,%d pitch=%d 行=%d 行内バイト=%d\n"),
        width, c.left, c.top, c.right, c.bottom, dstPitch, offset / dstPitch, offset % dstPitch);
    return false;
}

// 先頭スレッドだけでも次の担当範囲への書き込みを検出できるよう、各担当を独立に検査する。
static bool checkPlanes(const ConvertCSP& simd, const ConvertCSP *scalar, const Case& c, int field) {
    if (simd.simd == RGY_SIMD::NONE && (simd.csp_from == RGY_CSP_YUY2 || simd.csp_from == RGY_CSP_UYVY) && simd.csp_to == RGY_CSP_NV12) {
        return checkPacked422Crop(simd, c, field);
    }
    const bool half = RGY_CSP_CHROMA_FORMAT[simd.csp_from] == RGY_CHROMAFMT_YUV420;
    const bool dstHalf = RGY_CSP_CHROMA_FORMAT[simd.csp_to] == RGY_CHROMAFMT_YUV420;
    const bool packed422 = simd.csp_from == RGY_CSP_YUY2;
    const bool subsampled = half || RGY_CSP_CHROMA_FORMAT[simd.csp_from] == RGY_CHROMAFMT_YUV422;
    const bool planarSrc = simd.csp_from != RGY_CSP_NV12 && simd.csp_from != RGY_CSP_P010;
    const bool nv24 = simd.csp_from == RGY_CSP_NV24; // 色差は1画素にU,Vの2要素
    const int depth = RGY_CSP_BIT_DEPTH[simd.csp_from];
    const int srcBytes = packed444(simd.csp_from) ? 4 : simd.csp_from == RGY_CSP_YC48 ? 6 : packed422 || depth > 8 ? 2 : std::max(1, packedRGBBytes(simd.csp_from));
    const int srcPlanes = RGY_CSP_PLANES[simd.csp_from];
    const int dstBytes = simd.csp_to == RGY_CSP_YC48 ? 6 : (simd.csp_to == RGY_CSP_VUYA || simd.csp_to == RGY_CSP_Y410) ? 4 : RGY_CSP_BIT_DEPTH[simd.csp_to] > 8 ? 2 : std::max(1, packedRGBBytes(simd.csp_to));
    const int planes = RGY_CSP_PLANES[simd.csp_to];
    const int width = c.width + c.left + c.right;
    const int outHeight = c.rows;
    const int height = outHeight + c.top + c.bottom;
    const int rowBytes[] = { c.width * dstBytes, c.width * dstBytes / (dstHalf && planes == 3 ? 2 : 1) };
    const int pitches[] = { rowBytes[0] + c.padding, rowBytes[1] + c.padding };
    int crop[] = { c.left, c.top, c.right, c.bottom };
    const int guard = 1024 + 4 * pitches[0] + c.offset;
    constexpr uint8_t sentinel = 0xcd;
    using Buffer = std::vector<uint8_t>;
    std::array<Buffer, 4> input;
    const int srcPitch = width * srcBytes + c.srcPadding;
    const int uvPitch = nv24 ? srcPitch * 2 : srcPitch / (subsampled && planarSrc ? 2 : 1);
    unsigned seed = 0x64327u;
    const void *src[4] = {};
    for (int p = 0; p < srcPlanes; p++) {
        const int samples = (p ? uvPitch : srcPitch) * (p && half ? height / 2 : height) / srcBytes;
        // 末尾に余白を付けず、ASanビルドで最終行からの読み越しを検出できるようにする。
        input[p].resize(samples * srcBytes + guard);
        const unsigned mask = (1u << depth) - 1;
        for (int i = 0; i < samples * (depth == 8 || packed444(simd.csp_from) ? srcBytes : srcBytes / 2); i++) {
            // 固定シードで再現し、縮小時の丸め境界と飽和域も含める。
            seed = seed * 1664525u + 1013904223u;
            const unsigned mid = (mask + 1) >> 9;
            const unsigned edge[] = { 0, mask, mid - 1, mid, mid + 1, mask - mid, mask - mid + 1 };
            const unsigned v = (i % 17 < 7 ? edge[i % 17] : seed >> 16) & mask;
            if (simd.csp_from == RGY_CSP_YC48) ((int16_t *)(input[p].data() + guard))[i] = (int16_t)((i * 73 % 4097) - (i % 3 ? 2048 : 0));
            else if (packed444(simd.csp_from)) input[p][guard + i] = (uint8_t)(seed >> 24);
            else if (depth == 8) input[p][guard + i] = (uint8_t)v;
            else ((uint16_t *)(input[p].data() + guard))[i] = (uint16_t)v;
        }
        src[p] = input[p].data() + guard;
    }
    const auto original = input;
    using Output = std::array<Buffer, 4>;
    Output reference;
    for (int p = 0; p < planes; p++) {
        reference[p].resize(2 * guard + pitches[p != 0] * (p && dstHalf ? outHeight / 2 : outHeight));
    }
    auto pointers = [&](Output& out) {
        std::array<void *, 4> ptr = {};
        for (int p = 0; p < planes; p++) ptr[p] = out[p].data() + guard;
        return ptr;
    };
    // 比較側は入力位置を画素単位で先に合わせ、cropなしの変換で期待値を作る。
    const void *cropped[4] = {};
    for (int p = 0; p < srcPlanes; p++) {
        const int y = p && half ? c.top / 2 : c.top;
        const int x = p && nv24 ? c.left * 2 : p && subsampled && planarSrc ? c.left / 2 : c.left;
        const bool reverse = simd.csp_from == RGY_CSP_BGR24R || simd.csp_from == RGY_CSP_BGR32R;
        cropped[p] = (const uint8_t *)src[p] + (reverse ? c.bottom : y) * (p ? uvPitch : srcPitch) + x * srcBytes;
    }
    int noCrop[4] = {};
    if (simd.csp_from == RGY_CSP_YC48 || simd.csp_to == RGY_CSP_YC48) {
        // YC48にはスカラー実装がないので、端数もcropもないSSE2版と比較する。
        const int aligned = (c.width + 15) & ~15;
        Output srcAligned, dstAligned;
        const void *in[3] = {};
        void *out[3] = {};
        for (int p = 0; p < srcPlanes; p++) {
            srcAligned[p].resize(aligned * srcBytes * outHeight);
            in[p] = srcAligned[p].data();
            for (int y = 0; y < outHeight; y++)
                memcpy(srcAligned[p].data() + y * aligned * srcBytes, (const uint8_t *)cropped[p] + y * srcPitch, c.width * srcBytes);
        }
        for (int p = 0; p < planes; p++) {
            dstAligned[p].resize(aligned * dstBytes * outHeight);
            out[p] = dstAligned[p].data();
        }
        scalar->func[field](out, in, aligned, aligned * srcBytes, aligned * srcBytes, aligned * dstBytes, aligned * dstBytes,
            outHeight, outHeight, 0, 1, noCrop);
        for (int p = 0; p < planes; p++) {
            for (int y = 0; y < (p && dstHalf ? outHeight / 2 : outHeight); y++)
                memcpy(reference[p].data() + guard + y * pitches[0], dstAligned[p].data() + y * aligned * dstBytes, c.width * dstBytes);
        }
    } else if (nv24) {
        // NV24はスカラー版しかないので、参照式と比較する。
        referenceChroma(simd, cropped, pointers(reference).data(), srcPitch, uvPitch, pitches, c.width, outHeight, field != 0);
    } else if ((!scalar && (is444(simd.csp_from) || is444(simd.csp_to) || packed444(simd.csp_to)))
        || (half && outHeight == 2 && is444(simd.csp_to) && !checkScalarPair(simd.csp_from, simd.csp_to))) {
        referenceChroma(simd, cropped, pointers(reference).data(), srcPitch, uvPitch, pitches, c.width, outHeight, field != 0);
    } else if (scalar) {
        // YUY2のスカラー版はYの直後にUVを出力する。
        if (packed422) reference[0].resize(reference[0].size() + pitches[1] * outHeight / 2);
        scalar->func[field](pointers(reference).data(), cropped, c.width, srcPitch, uvPitch, pitches[0], pitches[1],
            outHeight, outHeight, 0, 1, noCrop);
        if (packed422) {
            memcpy(reference[1].data() + guard, reference[0].data() + guard + pitches[0] * outHeight, pitches[1] * outHeight / 2);
        }
    } else {
        referenceRGB(simd.csp_from, simd.csp_to, cropped, srcPitch, pointers(reference).data(), pitches[0], c.width, outHeight);
    }
    for (int id = 0; id < c.threads; id++) {
        Output expected, actual;
        for (int p = 0; p < planes; p++) {
            expected[p].assign(reference[p].size(), sentinel);
            actual[p] = expected[p];
            if (simd.uv_only && p == 0) continue;
            const bool sharedRows = dstHalf && !half && p != 0;
            const auto range = thread_y_range(0, outHeight >> (half && dstHalf && p != 0 ? 1 : 0), id, c.threads);
            const int step = sharedRows ? 2 : 1;
            for (int y = range.start_dst; y < range.start_dst + range.len; y += step) {
                const int offset = guard + (sharedRows ? y / 2 : y) * pitches[p != 0];
                memcpy(expected[p].data() + offset, reference[p].data() + offset, rowBytes[p != 0]);
            }
        }
        simd.func[field](pointers(actual).data(), src, width, srcPitch, uvPitch, pitches[0], pitches[1],
            height, outHeight, id, c.threads, crop);
        if (input != original) {
            _ftprintf(stderr, _T("入力バッファが変更されました。\n"));
            return false;
        }
        for (int p = 0; p < planes; p++) {
            if (expected[p] == actual[p]) continue;
            const int i = (int)(std::mismatch(expected[p].begin(), expected[p].end(), actual[p].begin()).first - expected[p].begin());
            const int offset = i - guard;
            const int pitch = pitches[p != 0];
            _ftprintf(stderr, _T("幅=%d crop=%d,%d,%d,%d pitch=%d 担当=%d/%d 面=%d 行=%d 行内バイト=%d 期待=%02x 実際=%02x\n"),
                width, c.left, c.top, c.right, c.bottom, pitch, id, c.threads, p, offset / pitch, offset % pitch, expected[p][i], actual[p][i]);
            return false;
        }
    }
    return true;
}

// 同一の入力を繰り返して計測し、初回を除く5回の中央値を返す。
static double benchmark(const ConvertCSP& entry, int width, int height) {
    const int pitch = width * (packed444(entry.csp_from) ? 4 : RGY_CSP_BIT_DEPTH[entry.csp_from] > 8 ? 2 : 1);
    const int outPitch = width * (packed444(entry.csp_to) ? 4 : RGY_CSP_BIT_DEPTH[entry.csp_to] > 8 ? 2 : 1);
    const int size = pitch * height;
    const int outSize = outPitch * height;
    const int srcC = packed444(entry.csp_from) ? 0 : is444(entry.csp_from) ? size : size / 4;
    const int dstC = packed444(entry.csp_to) ? 0 : is444(entry.csp_to) ? outSize : outSize / 4;
    const int srcUVPitch = is444(entry.csp_from) || RGY_CSP_PLANES[entry.csp_from] == 2 ? pitch : pitch / 2;
    const int dstUVPitch = is444(entry.csp_to) || RGY_CSP_PLANES[entry.csp_to] == 2 ? outPitch : outPitch / 2;
    // 4Kは複数面を巡回し、同一フレームのキャッシュ再利用を避ける。
    const int frames = height >= 2160 ? 8 : 1;
    std::vector<uint8_t> input((size + 2 * srcC) * frames, 1), output((outSize + 2 * dstC) * frames);
    int crop[4] = {};
    const int loops = std::max(frames, 16000000 / (width * height));
    std::array<double, 5> times;
    for (int i = -1; i < (int)times.size(); i++) {
        const auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < loops; j++) {
            auto in = input.data() + (j % frames) * (size + 2 * srcC);
            auto out = output.data() + (j % frames) * (outSize + 2 * dstC);
            const void *src[] = { in, in + size, in + size + srcC };
            void *dst[] = { out, out + outSize, out + outSize + dstC };
            entry.func[0](dst, src, width, pitch, srcUVPitch, outPitch, dstUVPitch, height, height, 0, 1, crop);
        }
        if (i >= 0) times[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / loops;
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static int run(const tstring& options = {}) {
    tstring input, output, simd;
    bool bench = false;
    for (size_t pos = 0; pos < options.size();) {
        const auto end = options.find(_T(','), pos);
        const auto opt = options.substr(pos, end - pos);
        if (opt.find(_T("from=")) == 0) input = opt.substr(5);
        else if (opt.find(_T("to=")) == 0) output = opt.substr(3);
        else if (opt.find(_T("simd=")) == 0) simd = opt.substr(5);
        else if (opt == _T("bench=true")) bench = true;
        else {
            _ftprintf(stderr, _T("無効な検査条件 %s\n"), opt.c_str());
            return -1;
        }
        if (end == tstring::npos) break;
        pos = end + 1;
    }
    size_t count = 0;
    const auto list = get_convert_csp_list(count);
    const auto available = get_availableSIMD();
    const bool scalarOnly = !_tcsicmp(simd.c_str(), _T("none"));
    int tested = 0, failed = 0;
    for (size_t i = 0; i < count; i++) {
        const auto& entry = list[i];
        const auto from = entry.csp_from;
        // NV24はスカラー版しかないので、SIMDの指定がない場合も検査する。
        const bool nv24 = from == RGY_CSP_NV24;
        const bool targetImpl = nv24 ? entry.simd == RGY_SIMD::NONE : (entry.simd == RGY_SIMD::NONE) == scalarOnly;
        if (!targetImpl || (available & entry.simd) != entry.simd) continue;
        if (scalarOnly && !checkScalarPair(from, entry.csp_to)) continue;
        if ((!input.empty() && _tcsicmp(input.c_str(), RGY_CSP_NAMES[from]))
            || (!output.empty() && _tcsicmp(output.c_str(), RGY_CSP_NAMES[entry.csp_to]))
            || (!scalarOnly && !simd.empty() && _tcsicmp(simd.c_str(), get_simd_str(entry.simd)))) continue;
        const auto implName = entry.simd == RGY_SIMD::NONE ? _T("none") : get_simd_str(entry.simd);
        const bool resample = (is444(from) && is420(entry.csp_to)) || (is420(from) && (is444(entry.csp_to) || packed444(entry.csp_to)));
        if (bench && !resample && !packed444(from) && (from == entry.csp_to || !is420(from) || !is420(entry.csp_to))) continue;
        const bool yc48 = from == RGY_CSP_YC48 || entry.csp_to == RGY_CSP_YC48;
        // UVのみの実装も全成分版のスカラー出力を参照し、Yは番兵値のままか調べる。
        auto scalar = scalarOnly ? (selfReferencePair(from, entry.csp_to) ? &entry : nullptr)
            : get_convert_csp_func(from, entry.csp_to, false, RGY_SIMD::NONE);
        if (yc48) {
            for (size_t j = 0; j < count; j++) {
                if (list[j].csp_from == from && list[j].csp_to == entry.csp_to && list[j].simd == RGY_SIMD::SSE2) scalar = &list[j];
            }
        }
        bool ok = scalarOnly || scalar != nullptr;
        for (int field = 0; ok && field < 2; field++) {
            if (!yc48 && !nv24 && !selfReferencePair(from, entry.csp_to) && scalar && entry.func[field] == scalar->func[field]) continue;
            if (field && entry.func[0] == entry.func[1] && (!scalar || scalar->func[0] == scalar->func[1])) continue;
            auto check = [&](Case c) {
                if (ok) ok = checkPlanes(entry, scalar, c, field);
            };
            check({ 1456, 232, 232, 0, 0, 32, 4 });
            check({ 1792, 64, 64, 4, 4, 0, 8 });
            check({ 1440, 240, 240, 0, 0, 0, 4 });
            // 4:2:0の色差幅が奇数になる実用幅を、余白なしと余白ありの両方で検査する。
            check({ 1918, 0, 0, 0, 0, 0, 4 });
            check({ 1458, 230, 232, 4, 4, 0, 8 });
            check({ 1366, 0, 0, 0, 0, 32, 4, 32 });
            const auto chroma = RGY_CSP_CHROMA_FORMAT[entry.csp_to];
            const int unit = resample || selfReferencePair(from, entry.csp_to)
                || chroma == RGY_CHROMAFMT_YUV420 || chroma == RGY_CHROMAFMT_YUV422 ? 2 : 1;
            if (resample) {
                if (!field || checkScalarPair(from, entry.csp_to)) {
                    check({ 34, 2, 4, 2, 2, 8, 4, 8, 4, 2 });
                    check({ 62, 4, 2, 2, 0, 0, 3, 0, 0, 10 });
                }
                check({ 66, 0, 0, 0, 0, 0, 4, 0, 0, 8 });
            }
            for (int w : { unit, 32 - unit, 64 + unit, 128 - unit, 256 + unit }) {
                check({ w, unit, 2 * unit, 4, 4, 12, 8, 24, 4, 4 });
                check({ w, 0, 0, 0, 0, 0, 2, 12, 12, 12 });
            }
            for (int w = unit; w <= 130; w += unit) {
                check({ w, 0, 0, 0, 0, 0, 1 });
                check({ w, unit, 0, 4, 0, packed444(entry.csp_to) ? 4 : 2, 3 });
                check({ w, 0, 6, 0, 4, 128, 4 });
            }
        }
        tested++;
        failed += !ok;
        _ftprintf(stderr, _T("%s %s→%s %s%s\n"), ok ? _T("OK") : _T("NG"), RGY_CSP_NAMES[from],
            RGY_CSP_NAMES[entry.csp_to], implName, entry.uv_only ? _T(" UVのみ") : _T(""));
        if (ok && bench) {
            const auto cached = benchmark(entry, 256, 64);
            const auto full = benchmark(entry, 3840, 2160);
            _ftprintf(stderr, _T("  256x64 %.2f us  3840x2160 %.2f us\n"), cached, full);
        }
    }
    _ftprintf(stderr, _T("色変換 検査=%d 失敗=%d\n"), tested, failed);
    return tested && !failed ? 1 : -1;
}
}
