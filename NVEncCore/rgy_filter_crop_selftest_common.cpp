// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc/VCEEnc/rkmppenc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2026 rigaya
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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <thread>
#include <tuple>
#include "rgy_filter_crop_selftest_common.h"
#include "rgy_simd.h"
#include "rgy_thread_pool.h"
#if defined(_M_IX86) || defined(_M_X64) || defined(__i386__) || defined(__x86_64__)
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#define CROPCSP_AVX2 __attribute__((target("avx2"), noinline))
#else
#define CROPCSP_AVX2 __declspec(noinline)
#endif
#endif

namespace rgy_cropcsp_selftest {

bool isPacked(const RGY_CSP csp) {
    return csp == RGY_CSP_VUYA || csp == RGY_CSP_VUYA_16 || csp == RGY_CSP_Y410 || csp == RGY_CSP_Y416
        || RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_RGB_PACKED;
}

static bool isPackedRGB24(const RGY_CSP csp) {
    return csp == RGY_CSP_RGB24 || csp == RGY_CSP_BGR24 || csp == RGY_CSP_BGR24R;
}

bool isSemiPlanar(const RGY_CSP csp) {
    return csp == RGY_CSP_NV12 || csp == RGY_CSP_P010 || csp == RGY_CSP_NV16 || csp == RGY_CSP_P210 || csp == RGY_CSP_NV24;
}

static bool isGBR(const RGY_CSP csp) {
    return csp == RGY_CSP_GBR || csp == RGY_CSP_GBRA || csp == RGY_CSP_GBR_16 || csp == RGY_CSP_GBRA_16;
}

// packed形式の1画素のバイト数。
static int packedPixelBytes(const RGY_CSP csp) {
    const int sample = (RGY_CSP_BIT_DEPTH[csp] + 7) / 8;
    if (csp == RGY_CSP_Y410) return 4;
    return sample * (isPackedRGB24(csp) ? 3 : 4);
}

// YC48はQSVEncCのCPU表にないので対象外。
static Layout getLayout(const RGY_CSP csp, const int width, const int height) {
    Layout layout;
    // 面の並び(GBR等の入れ替え)はgetPlaneに従う。ポインタ値を面番号の目印にする。
    RGYFrameInfo info(width, height, csp, RGY_CSP_BIT_DEPTH[csp]);
    layout.planes = RGY_CSP_PLANES[csp];
    for (int i = 0; i < layout.planes; i++) {
        info.ptr[i] = reinterpret_cast<uint8_t *>((size_t)i + 1);
    }
    const int depth = RGY_CSP_BIT_DEPTH[csp];
    const int sample = (depth + 7) / 8;
    // P010/P210は、丸めない(outShiftを使わない)経路では16bitとして扱うので、下位ビットも含めて生成・比較する。
    const auto add = [&](int plane, const TCHAR *name, int offset, int step, int w, int h) {
        layout.comps.push_back({ plane, name, offset, step, sample, 0, depth, 0, sample * 8, w, h, false, false });
    };
    const auto addPlane = [&](const RGY_PLANE logical, const int rowBytes) {
        const auto plane = getPlane(&info, logical);
        const int idx = (int)reinterpret_cast<size_t>(plane.ptr[0]) - 1;
        layout.rowBytes[idx] = rowBytes;
        layout.height[idx] = plane.height;
        return std::make_pair(idx, plane);
    };
    if (isPacked(csp)) {
        const int pixelBytes = packedPixelBytes(csp);
        const auto p = addPlane(RGY_PLANE_Y, width * pixelBytes);
        if (csp == RGY_CSP_Y410) {
            const TCHAR *names[] = { _T("U"), _T("Y"), _T("V"), _T("A") };
            for (int i = 0; i < 4; i++) {
                const int fieldBits = i < 3 ? 10 : 2;
                layout.comps.push_back({ p.first, names[i], 0, 4, 4, i * 10, fieldBits, i * 10, fieldBits, width, height, i == 3, false });
            }
        } else {
            const TCHAR *vuya[] = { _T("V"), _T("U"), _T("Y"), _T("A") };
            const TCHAR *y416[] = { _T("U"), _T("Y"), _T("V"), _T("A") };
            const TCHAR *rgb[] = { _T("C0"), _T("C1"), _T("C2"), _T("C3") }; // packed RGBは行内のバイト位置で示す
            const bool isRGB = RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_RGB_PACKED;
            const auto names = isRGB ? rgb : csp == RGY_CSP_Y416 ? y416 : vuya;
            for (int i = 0; i < pixelBytes / sample; i++) {
                add(p.first, names[i], i * sample, pixelBytes, width, height);
                layout.comps.back().unused = !isRGB && i == 3;
                layout.comps.back().packedAlpha = isRGB && i == 3;
            }
        }
    } else if (csp == RGY_CSP_YUY2 || csp == RGY_CSP_UYVY) {
        const auto p = addPlane(RGY_PLANE_Y, width * 2);
        const int y = csp == RGY_CSP_YUY2 ? 0 : 1;
        add(p.first, _T("Y"), y, 2, width, height);
        add(p.first, _T("U"), 1 - y, 4, width / 2, height);
        add(p.first, _T("V"), 3 - y, 4, width / 2, height);
    } else if (isSemiPlanar(csp)) {
        // NV24の色差面は幅方向が間引かれないので、行幅はY面の2倍になる。
        const int chromaWidth = csp == RGY_CSP_NV24 ? width : width / 2;
        const auto y = addPlane(RGY_PLANE_Y, width * sample);
        const auto c = addPlane(RGY_PLANE_C, chromaWidth * 2 * sample);
        add(y.first, _T("Y"), 0, sample, width, height);
        add(c.first, _T("U"), 0, sample * 2, chromaWidth, c.second.height);
        add(c.first, _T("V"), sample, sample * 2, chromaWidth, c.second.height);
    } else {
        const bool rgb = RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_RGB;
        const TCHAR *rgbNames[] = { _T("R"), _T("G"), _T("B"), _T("A") };
        const TCHAR *yuvNames[] = { _T("Y"), _T("U"), _T("V"), _T("A") };
        for (int i = 0; i < layout.planes; i++) {
            const auto plane = getPlane(&info, (RGY_PLANE)i);
            const auto p = addPlane((RGY_PLANE)i, plane.width * sample);
            add(p.first, rgb ? rgbNames[i] : yuvNames[i], 0, sample, p.second.width, p.second.height);
        }
    }
    return layout;
}

#if defined(CROPCSP_AVX2)
static bool useAvx2() {
    static const bool available = (get_availableSIMD() & RGY_SIMD::AVX2) != RGY_SIMD::NONE;
    return available;
}

// 直後にCPU変換や比較で使うため、大きいフレームでもキャッシュを通して初期化する。
static CROPCSP_AVX2 void fillAvx2(uint8_t *dst, size_t size, uint8_t fill) {
    const auto value = _mm256_set1_epi8((char)fill);
    for (; size >= 32; size -= 32, dst += 32) {
        _mm256_storeu_si256((__m256i *)dst, value);
    }
    _mm256_zeroupper();
    if (size) memset(dst, fill, size);
}

// 一致判定だけなので差分をまとめて調べる。行末の余白は読まない。
static CROPCSP_AVX2 bool equalAvx2(const uint8_t *a, const uint8_t *b, size_t size) {
    auto diff = _mm256_setzero_si256();
    for (; size >= 32; size -= 32, a += 32, b += 32) {
        const auto x = _mm256_loadu_si256((const __m256i *)a);
        const auto y = _mm256_loadu_si256((const __m256i *)b);
        diff = _mm256_or_si256(diff, _mm256_xor_si256(x, y));
    }
    const bool same = _mm256_testz_si256(diff, diff) != 0;
    _mm256_zeroupper();
    return same && (size == 0 || memcmp(a, b, size) == 0);
}
#endif

static bool equalBytes(const uint8_t *a, const uint8_t *b, size_t size) {
#if defined(CROPCSP_AVX2)
    if (size >= 128 && useAvx2()) return equalAvx2(a, b, size);
#endif
    return memcmp(a, b, size) == 0;
}

static constexpr int HOST_GUARD_BYTES = 256; // 領域の前後の番兵。面の先頭の64バイト境界を崩さない大きさにする

bool HostFrame::alloc(const RGY_CSP csp, const int width, const int height, const uint8_t fill, const int gapRows, const int *pitch) {
    info = RGYFrameInfo(width, height, csp, RGY_CSP_BIT_DEPTH[csp], RGY_PICSTRUCT_FRAME, RGY_MEM_TYPE_CPU);
    layout = getLayout(csp, width, height);
    size_t size = HOST_GUARD_BYTES * 2;
    for (int i = 0; i < layout.planes; i++) {
        info.pitch[i] = pitch ? pitch[i] : ALIGN(layout.rowBytes[i] + 64, 64);
        if (info.pitch[i] < layout.rowBytes[i]) return false;
        size += (size_t)info.pitch[i] * (layout.height[i] + gapRows);
    }
    // 確保済みの領域を再利用する。番兵の初期化と検査は毎回、今回のサイズで行う。
    if (size > capacity) {
        buf.reset((uint8_t *)_aligned_malloc(size, 64));
        capacity = buf ? size : 0;
        if (!buf) return false;
    }
    bufSize = size;
#if defined(CROPCSP_AVX2)
    if (size >= 4096 && useAvx2()) {
        fillAvx2(buf.get(), size, fill);
    } else
#endif
    {
        memset(buf.get(), fill, size);
    }
    size_t offset = HOST_GUARD_BYTES;
    for (int i = 0; i < layout.planes; i++) {
        info.ptr[i] = buf.get() + offset;
        offset += (size_t)info.pitch[i] * (layout.height[i] + gapRows);
    }
    return true;
}

bool HostFrame::checkGuard(tstring& mes) const {
    std::vector<std::pair<size_t, size_t>> valid; // 有効領域の[開始,終了)。面の順なのでアドレス順
    for (int i = 0; i < layout.planes; i++) {
        for (int y = 0; y < layout.height[i]; y++) {
            const size_t start = (size_t)(info.ptr[i] - buf.get()) + (size_t)y * info.pitch[i];
            valid.push_back({ start, start + layout.rowBytes[i] });
        }
    }
    valid.push_back({ bufSize, bufSize });
    size_t pos = 0;
    for (const auto& range : valid) {
        for (; pos < range.first; pos++) {
            if (buf.get()[pos] == GUARD_VALUE) continue;
            int plane = -1;
            for (int i = 0; i < layout.planes; i++) {
                if (buf.get() + pos >= info.ptr[i]) plane = i;
            }
            if (plane < 0) {
                mes += strsprintf(_T(" [先頭面の手前 %lldバイト]"), (long long)(HOST_GUARD_BYTES - pos));
            } else {
                const size_t offset = buf.get() + pos - info.ptr[plane];
                mes += strsprintf(_T(" [面%d 行%lld 行内%lld (行幅%d pitch%d 高さ%d)]"), plane, (long long)(offset / info.pitch[plane]),
                    (long long)(offset % info.pitch[plane]), layout.rowBytes[plane], info.pitch[plane], layout.height[plane]);
            }
            return false;
        }
        pos = std::max(pos, range.second);
    }
    return true;
}

uint32_t HostFrame::read(const Component& c, const int x, const int y) const {
    const uint8_t *ptr = info.ptr[c.plane] + (size_t)y * info.pitch[c.plane] + (size_t)x * c.step + c.offset;
    // 画素ごとの可変長memcpyを避ける。Y410だけは4バイト単位で扱う。
    if (c.bytes == 1) return *ptr;
    if (c.bytes == 2) {
        uint16_t value;
        memcpy(&value, ptr, sizeof(value));
        return value;
    }
    uint32_t value;
    memcpy(&value, ptr, sizeof(value));
    return value;
}

void HostFrame::write(const Component& c, const int x, const int y, const uint32_t value) {
    uint8_t *ptr = info.ptr[c.plane] + (size_t)y * info.pitch[c.plane] + (size_t)x * c.step + c.offset;
    if (c.bytes == 1) {
        *ptr = (uint8_t)value;
    } else if (c.bytes == 2) {
        const auto word = (uint16_t)value;
        memcpy(ptr, &word, sizeof(word));
    } else {
        memcpy(ptr, &value, sizeof(value));
    }
}

bool checkGuardTail(const std::vector<uint8_t>& tail, const int plane, const int pitch, const int height, tstring& mes) {
    const auto it = std::find_if(tail.begin(), tail.end(), [](const uint8_t v) { return v != GUARD_VALUE; });
    if (it == tail.end()) return true;
    const size_t offset = it - tail.begin();
    mes += strsprintf(_T(" [面%d 行%lld 行内%lld (pitch%d 高さ%d)]"), plane, (long long)(height + offset / pitch),
        (long long)(offset % pitch), pitch, height);
    return false;
}

std::vector<RGY_CSP> CropCspBackend::inputCsps() const {
    // F32を除く。
    return {
        RGY_CSP_NV12, RGY_CSP_P010,
        RGY_CSP_YV12, RGY_CSP_YV12_09, RGY_CSP_YV12_10, RGY_CSP_YV12_12, RGY_CSP_YV12_14, RGY_CSP_YV12_16,
        RGY_CSP_YUV444, RGY_CSP_YUV444_09, RGY_CSP_YUV444_10, RGY_CSP_YUV444_12, RGY_CSP_YUV444_14, RGY_CSP_YUV444_16,
        RGY_CSP_VUYA, RGY_CSP_VUYA_16, RGY_CSP_Y410, RGY_CSP_Y416,
        RGY_CSP_RGB, RGY_CSP_RGBA, RGY_CSP_GBR, RGY_CSP_GBRA,
        RGY_CSP_RGB_16, RGY_CSP_RGBA_16, RGY_CSP_GBR_16, RGY_CSP_GBRA_16, RGY_CSP_BGR_16, RGY_CSP_BGRA_16,
        RGY_CSP_RGB32, RGY_CSP_BGR32, RGY_CSP_BGR32R, RGY_CSP_ARGB32, RGY_CSP_ABGR32, RGY_CSP_RBGA32,
    };
}

namespace {

static uint32_t bitMask(const int bits) {
    return bits >= 32 ? 0xffffffffu : (1u << bits) - 1;
}

// 固定シードで再現可能な入力を作る。乱数だけでは補間差が丸め差と区別しにくいので、
// 境界値と滑らかなグラデーションの領域を混ぜる。cropされる領域にも同様に値を入れる。
static void fillInput(HostFrame& frame) {
    uint32_t seed = 0x64327u;
    const auto random = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 12;
    };
    for (int ic = 0; ic < (int)frame.layout.comps.size(); ic++) {
        const auto& c = frame.layout.comps[ic];
        const uint32_t maxVal = bitMask(c.bits);
        const uint32_t mid = (maxVal + 1) >> 1;
        const uint32_t edges[] = { 0, maxVal, mid - 1, mid, std::min(mid + 1, maxVal) };
        for (int y = 0; y < c.height; y++) {
            for (int x = 0; x < c.width; x++) {
                uint32_t v = 0;
                switch ((x / 48 + y / 24) % 3) {
                case 0:  v = random() & maxVal; break;
                case 1:  v = edges[random() % _countof(edges)]; break;
                default: v = (uint32_t)(x * 2 + y * 3 + ic * 37) & maxVal; break;
                }
                // bit fieldは同じ32bit語に順に重ねるので、最初の成分で語全体を初期化する。
                const uint32_t prev = c.shift == 0 || c.bytes < 4 ? 0 : frame.read(c, x, y) & ~(maxVal << c.shift);
                frame.write(c, x, y, prev | (v << c.shift));
            }
        }
    }
}

// 値が大きいほど重い分類。ペアの代表値には最も重いものを使う。
enum class Result { OK, UNSUP_GPU, UNSUP_CPU, PADBIT, DIFF1, NG, ERR, COUNT };
static const TCHAR *RESULT_NAMES[] = { _T("OK"), _T("UNSUP-GPU"), _T("UNSUP-CPU"), _T("PADBIT"), _T("DIFF1"), _T("NG"), _T("ERR") };
using Counts = std::array<int, (size_t)Result::COUNT>;

// 出力の有効領域だけを成分ごとに比較する。差は有効ビットの単位で求め、
// それ以外のビットの差はPADBITとして区別する。
// DIFF1はPADBITより重い分類なので、両方ある場合に備えてPADBITの有無はpadDiffでも返す。
static Result compareFrames(const HostFrame& expect, const HostFrame& actual, const bool srcHasAlpha, tstring& mes, bool *padDiff = nullptr) {
    Result result = Result::OK;
    // 全行が一致する場合は成分ごとの比較を省く(網羅の大半を占める)。
    bool same = true;
    for (int i = 0; same && i < expect.layout.planes; i++) {
        for (int y = 0; same && y < expect.layout.height[i]; y++) {
            same = equalBytes(expect.info.ptr[i] + (size_t)y * expect.info.pitch[i],
                actual.info.ptr[i] + (size_t)y * actual.info.pitch[i], expect.layout.rowBytes[i]);
        }
    }
    if (same) return result;
    for (const auto& c : expect.layout.comps) {
        const bool unused = c.unused || (c.packedAlpha && !srcHasAlpha);
        const uint32_t mask = bitMask(c.bits);
        const uint32_t padMask = (bitMask(c.padBits) << c.padShift) & ~(unused ? 0u : mask << c.shift);
        int64_t count = 0, padCount = 0;
        uint32_t maxDiff = 0, firstExpect = 0, firstActual = 0, padExpect = 0, padActual = 0;
        int firstX = 0, firstY = 0, padX = 0, padY = 0;
        for (int y = 0; y < c.height; y++) {
            // 丸め差が少数の画素に限られる場合、一致する区間はまとめて飛ばす。
            const auto eRow = expect.info.ptr[c.plane] + (size_t)y * expect.info.pitch[c.plane];
            const auto aRow = actual.info.ptr[c.plane] + (size_t)y * actual.info.pitch[c.plane];
            constexpr int block = 128;
            for (int x = 0; x < c.width; x++) {
                if (x % block == 0 && x + block <= c.width
                    && equalBytes(eRow + x * c.step, aRow + x * c.step, block * c.step)) {
                    x += block - 1;
                    continue;
                }
                const uint32_t rawExpect = expect.read(c, x, y);
                const uint32_t rawActual = actual.read(c, x, y);
                if ((rawExpect ^ rawActual) & padMask) {
                    if (padCount++ == 0) {
                        padX = x; padY = y; padExpect = rawExpect & padMask; padActual = rawActual & padMask;
                    }
                }
                const uint32_t e = (rawExpect >> c.shift) & mask;
                const uint32_t a = (rawActual >> c.shift) & mask;
                if (unused || e == a) continue;
                if (count++ == 0) {
                    firstX = x; firstY = y; firstExpect = e; firstActual = a;
                }
                maxDiff = std::max(maxDiff, e > a ? e - a : a - e);
            }
        }
        if (count > 0) {
            mes += strsprintf(_T(" [%s 不一致=%lld 最大差=%u 最初=(%d,%d) 期待=%u 実際=%u]"),
                c.name, (long long)count, maxDiff, firstX, firstY, firstExpect, firstActual);
            result = std::max(result, maxDiff <= 1 ? Result::DIFF1 : Result::NG);
        }
        if (padCount > 0) {
            if (padDiff) *padDiff = true;
            mes += strsprintf(_T(" [%s 未使用ビット不一致=%lld 最初=(%d,%d) 期待=0x%x 実際=0x%x]"),
                c.name, (long long)padCount, padX, padY, padExpect, padActual);
            result = std::max(result, Result::PADBIT);
        }
    }
    return result;
}

// ---- 420⇔RGBの検査専用のCPU参照 ----
// この組はconvert_cspに変換がないので、GPUの結果を確かめるためだけの参照をここに持つ。本番の変換には使わない。
// 色差の補間/間引きはconvert_cspの420→444・444→420と同じ(crop後の範囲で端を複製、インタレはフィールド単位)。
// progressiveのRGB→420も、444→420と同じく左の列の縦2点平均とする。
// 行列の係数は、GPU側の定数の誤りを検出できるよう、各規格のKr,Kbから標準の式で求める(GPU側の定数は写さない)。
// 演算順はfloatの行ごとの積和とする。

struct RefMatrix {
    CspMatrix matrix;
    const TCHAR *name; // オプションmatrix=の指定名
    double kr, kb;
};

// 先頭はフィルタの既定値。
static const RefMatrix REF_MATRICES[] = {
    { RGY_MATRIX_ST170_M,    _T("bt601"),  0.299,  0.114  },
    { RGY_MATRIX_BT709,      _T("bt709"),  0.2126, 0.0722 },
    { RGY_MATRIX_BT2020_NCL, _T("bt2020"), 0.2627, 0.0593 },
    { RGY_MATRIX_ST240_M,    _T("st240m"), 0.212,  0.087  },
};

static const RefMatrix& refMatrix(const CspMatrix matrix) {
    for (const auto& m : REF_MATRICES) {
        if (m.matrix == matrix) return m;
    }
    return REF_MATRICES[0];
}

static bool isDefaultColor(const ColorSpec& color) {
    return color.matrix == ColorSpec().matrix && color.range == ColorSpec().range;
}

static tstring colorStr(const ColorSpec& color) {
    return strsprintf(_T("matrix=%s range=%s"), refMatrix(color.matrix).name, color.range == RGY_COLORRANGE_FULL ? _T("full") : _T("limited"));
}

// 正規化した値(Y:0～1, U,V:-0.5～0.5)と画素値の対応。画素値 = 値×range+offset。
struct RefRange {
    float yRange, yOffset, cRange, cOffset;
};

static RefRange refRange(const CspColorRange range, const int depth) {
    const float cOffset = (float)(1 << (depth - 1));
    if (range == RGY_COLORRANGE_FULL) {
        const float full = (float)((1 << depth) - 1);
        return { full, 0.0f, full, cOffset };
    }
    return { (float)(219 << (depth - 8)), (float)(16 << (depth - 8)), (float)(224 << (depth - 8)), cOffset };
}

static bool isRefYUV420(const RGY_CSP csp) {
    return csp == RGY_CSP_NV12 || csp == RGY_CSP_P010 || csp == RGY_CSP_YV12
        || (csp >= RGY_CSP_YV12_09 && csp <= RGY_CSP_YV12_16);
}

static const std::vector<std::pair<RGY_CSP, RGY_CSP>>& referencePairs() {
    static const auto pairs = []() {
        const RGY_CSP yuv[] = { RGY_CSP_NV12, RGY_CSP_P010,
            RGY_CSP_YV12, RGY_CSP_YV12_09, RGY_CSP_YV12_10, RGY_CSP_YV12_12, RGY_CSP_YV12_14, RGY_CSP_YV12_16 };
        // fp32は、GPUとCPUでfloatの丸めまで一致する保証がなく整数の差として分類できないので対象外。
        const RGY_CSP rgbOut[] = { RGY_CSP_RGB, RGY_CSP_GBR, RGY_CSP_RGB_16, RGY_CSP_BGR_16, RGY_CSP_GBR_16, RGY_CSP_RGB32 };
        const RGY_CSP rgbIn[] = { RGY_CSP_RGB, RGY_CSP_GBR, RGY_CSP_RGB_16, RGY_CSP_BGR_16, RGY_CSP_GBR_16,
            RGY_CSP_RGB24, RGY_CSP_RGB32, RGY_CSP_BGR32 };
        std::vector<std::pair<RGY_CSP, RGY_CSP>> list;
        for (const auto from : yuv) {
            for (const auto to : rgbOut) list.push_back({ from, to });
        }
        for (const auto from : rgbIn) {
            for (const auto to : yuv) list.push_back({ from, to });
        }
        return list;
    }();
    return pairs;
}

static bool isReferencePair(const RGY_CSP from, const RGY_CSP to) {
    const auto& pairs = referencePairs();
    return std::find(pairs.begin(), pairs.end(), std::make_pair(from, to)) != pairs.end();
}

// 参照の値は書いたとおりの演算順で丸める必要がある。MSVCの/fp:fastは演算の並べ替えや積和への融合をするので止める。
#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

// 変換方向・処理する面が変わっても同じスレッドを使う。
static constexpr int MAX_ROW_THREADS = 8;
static int rowThreads() {
    static const int count = std::max(1, std::min((int)std::thread::hardware_concurrency(), MAX_ROW_THREADS));
    return count;
}

static RGYThreadPool& rowPool() {
    static RGYThreadPool pool(rowThreads() - 1);
    return pool;
}

// 大きい画像の参照は行を分けて並列に計算する。funcは互いに独立な行を処理すること。
template<typename Func>
static void parallelRows(const int rows, const int width, const Func& func) {
    const int threads = (rows * width < 256 * 256) ? 1 : rowThreads();
    const auto run = [&](int t) {
        for (int y = rows * t / threads; y < rows * (t + 1) / threads; y++) func(y);
    };
    std::array<std::future<void>, MAX_ROW_THREADS - 1> workers;
    for (int t = 1; t < threads; t++) {
        workers[t - 1] = rowPool().enqueue(run, t);
    }
    run(0);
    for (int t = 1; t < threads; t++) workers[t - 1].get();
}

static float clampf(const float v, const float low, const float high) {
    return std::min(std::max(v, low), high);
}

// RGBの成分番号(R,G,Bの順)に対応するLayout::compsの添字。planarは論理面の順なのでそのまま。
static int rgbCompIndex(const RGY_CSP csp, const int channel) {
    return csp == RGY_CSP_BGR32 ? 2 - channel : channel;
}

static void convertReference420ToRGB(const HostFrame& input, HostFrame& output, const sInputCrop& crop, const bool interlaced, const ColorSpec& color) {
    const int width = output.info.width, height = output.info.height;
    const int inDepth = RGY_CSP_BIT_DEPTH[input.info.csp];
    const int outDepth = RGY_CSP_BIT_DEPTH[output.info.csp];
    const auto& in = input.layout.comps;  // Y,U,V
    const auto& out = output.layout.comps; // planarはR,G,B、packedはバイト順
    const auto range = refRange(color.range, inDepth);
    const float yInv = 1.0f / range.yRange;
    const float yOffsetInv = -range.yOffset * yInv;
    const float cInv = 1.0f / range.cRange;
    const float cOffsetInv = -range.cOffset * cInv;
    // R = Y + 2(1-Kr)V, B = Y + 2(1-Kb)U, GはY = KrR + KgG + KbBを解いて求まる。
    const auto& m = refMatrix(color.matrix);
    const double kg = 1.0 - m.kr - m.kb;
    const float coef[3][3] = {
        { 1.0f, 0.0f, (float)(2.0 * (1.0 - m.kr)) },
        { 1.0f, (float)(-2.0 * m.kb * (1.0 - m.kb) / kg), (float)(-2.0 * m.kr * (1.0 - m.kr) / kg) },
        { 1.0f, (float)(2.0 * (1.0 - m.kb)), 0.0f }
    };
    const float rgbRange = (float)((1ll << outDepth) - 1);
    const float rgbMax = (float)(1ll << outDepth) - 0.5f;
    parallelRows(height, width, [&](const int y) {
        // crop後の色差の行番号で考える。
        int line = interlaced ? (y / 4) * 2 + (y & 1) : y / 2;
        if (line >= height / 2) line = std::max(0, line - 2);
        const int neighbor = interlaced ? line + ((y & 2) ? 2 : -2) : line + ((y & 1) ? 1 : -1);
        const int other = neighbor >= 0 && neighbor < height / 2 ? neighbor : line;
        const int weight = interlaced && ((y & 3) == 1 || (y & 3) == 2) ? 3 : 1; // otherの重み
        const int shift = interlaced ? 3 : 2;
        const auto vertical = [&](const Component& c, const int cx) {
            const int cur = (int)input.read(c, (crop.e.left >> 1) + cx, (crop.e.up >> 1) + line);
            const int oth = (int)input.read(c, (crop.e.left >> 1) + cx, (crop.e.up >> 1) + other);
            return (cur * ((1 << shift) - weight) + oth * weight + (1 << (shift - 1))) >> shift;
        };
        // 奇数列で使う右隣の補間結果を次の偶数列でも使い、縦補間を色差画素ごとに1回にする。
        int current[2] = { vertical(in[1], 0), vertical(in[2], 0) };
        for (int x = 0; x < width; x++) {
            int chroma[2] = { current[0], current[1] };
            if ((x & 1) && x + 1 < width) {
                for (int i = 0; i < 2; i++) {
                    current[i] = vertical(in[1 + i], (x + 1) >> 1);
                    chroma[i] = (chroma[i] + current[i] + 1) >> 1;
                }
            }
            const float yf = clampf((float)input.read(in[0], crop.e.left + x, crop.e.up + y) * yInv + yOffsetInv, 0.0f, 1.0f);
            const float uf = clampf((float)chroma[0] * cInv + cOffsetInv, -0.5f, 0.5f);
            const float vf = clampf((float)chroma[1] * cInv + cOffsetInv, -0.5f, 0.5f);
            float rgb[3];
            for (int i = 0; i < 3; i++) {
                rgb[i] = coef[i][0] * yf + coef[i][1] * uf + coef[i][2] * vf;
            }
            for (int i = 0; i < 3; i++) {
                output.write(out[rgbCompIndex(output.info.csp, i)], x, y, (uint32_t)clampf(rgb[i] * rgbRange + 0.5f, 0.0f, rgbMax));
            }
            if (output.info.csp == RGY_CSP_RGB32) {
                output.write(out[3], x, y, 255); // 入力にアルファがないので比較には使われない。
            }
        }
    });
}

static void convertReferenceRGBTo420(const HostFrame& input, HostFrame& output, const sInputCrop& crop, const bool interlaced, const ColorSpec& color) {
    const int width = output.info.width, height = output.info.height;
    const int inDepth = RGY_CSP_BIT_DEPTH[input.info.csp];
    const int outDepth = RGY_CSP_BIT_DEPTH[output.info.csp];
    const auto& in = input.layout.comps;
    const auto& out = output.layout.comps; // Y,U,V
    const float rgbInv = 1.0f / (float)((1ll << inDepth) - 1);
    const float outMax = (float)(1ll << outDepth) - 0.5f;
    const auto range = refRange(color.range, outDepth);
    // Y = KrR + KgG + KbB, U = (B-Y)/(2(1-Kb)), V = (R-Y)/(2(1-Kr))
    const auto& m = refMatrix(color.matrix);
    const double kg = 1.0 - m.kr - m.kb;
    const double uScale = 0.5 / (1.0 - m.kb), vScale = 0.5 / (1.0 - m.kr);
    const float coef[3][3] = {
        { (float)m.kr, (float)kg, (float)m.kb },
        { (float)(-m.kr * uScale), (float)(-kg * uScale), 0.5f },
        { 0.5f, (float)(-kg * vScale), (float)(-m.kb * vScale) }
    };
    const auto toYUV = [&](const int x, const int y) {
        float rgb[3];
        for (int i = 0; i < 3; i++) {
            const uint32_t v = input.read(in[rgbCompIndex(input.info.csp, i)], crop.e.left + x, crop.e.up + y);
            rgb[i] = clampf((float)v * rgbInv, 0.0f, 1.0f);
        }
        std::array<float, 3> yuv;
        for (int i = 0; i < 3; i++) {
            yuv[i] = coef[i][0] * rgb[0] + coef[i][1] * rgb[1] + coef[i][2] * rgb[2];
        }
        return yuv;
    };
    // 色差に使う左列の変換結果から輝度も書く。420の高さはプログレで偶数、インタレで4の倍数。
    const auto writeY = [&](int x, int y, float luma) {
        const float v = luma * range.yRange + range.yOffset + 0.5f;
        output.write(out[0], x, y, (uint32_t)clampf(v, 0.0f, outMax));
    };
    parallelRows(height / 2, width, [&](const int cy) {
        // インタレは同じフィールドの2行を上フィールドは3:1、下フィールドは1:3で混ぜる。
        const int first = interlaced ? (cy >> 1) * 4 + (cy & 1) : cy * 2;
        const int second = first + (interlaced ? 2 : 1);
        const float weight = (cy & 1) ? 1.0f : 3.0f;
        for (int cx = 0; cx < width / 2; cx++) {
            const int x = cx * 2;
            const auto a = toYUV(x, first);
            const auto b = toYUV(x, second);
            writeY(x, first, a[0]);
            writeY(x, second, b[0]);
            writeY(x + 1, first, toYUV(x + 1, first)[0]);
            writeY(x + 1, second, toYUV(x + 1, second)[0]);
            float chroma[2];
            for (int i = 0; i < 2; i++) {
                chroma[i] = interlaced ? (a[1 + i] * weight + b[1 + i] * (4.0f - weight)) * 0.25f
                                      : (a[1 + i] + b[1 + i]) * 0.5f;
            }
            for (int i = 0; i < 2; i++) {
                output.write(out[1 + i], cx, cy, (uint32_t)clampf(chroma[i] * range.cRange + range.cOffset + 0.5f, 0.0f, outMax));
            }
        }
    });
}

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif

static const TCHAR *MEM_NAMES[] = { _T("buf>buf"), _T("img>buf"), _T("buf>img"), _T("img>img") };

struct ConvCase {
    RGY_CSP from, to;
    Size size;
    sInputCrop crop;
    int interlace;
    MemMode mem;
    ColorSpec color; // 420⇔RGBの組だけが使う。他の組は既定値
};

struct Options {
    RGY_CSP from = RGY_CSP_NA, to = RGY_CSP_NA;
    Size size = { 0, 0 };
    bool useCrop = false;
    sInputCrop crop = initCrop();
    tstring mem;       // 未指定の場合はlevelごとの組み合わせを使う
    tstring interlace; // 同上
    tstring matrix;    // 420⇔RGBの行列。指定した場合は420⇔RGBの組だけを比較する
    tstring range;     // 420⇔RGBのrange。同上
    bool unevenPitch = false; // GPU側の面ごとにpitchを変える
    RGY_SIMD simd = RGY_SIMD::SIMD_ALL;
    bool full = false; // 全解像度×全cropを回す
    bool verbose = false;
};

// RGY_CSP_NAMES("yv12(10bit)"等)に加え、enum名の後ろ("YV12_10","VUYA_16"等)も受け付ける。
static RGY_CSP parseCsp(const tstring& name) {
    const auto normalize = [](const tstring& str) {
        tstring out = tolowercase(str);
        for (const auto& [from, to] : { std::make_pair(_T("vuya"), _T("ayuv444")), std::make_pair(_T("("), _T("_")),
                                        std::make_pair(_T("bit)"), _T("")), std::make_pair(_T("_09"), _T("_9")) }) {
            out = str_replace(out, from, to);
        }
        return out;
    };
    for (int i = RGY_CSP_NA + 1; i < RGY_CSP_COUNT; i++) {
        if (normalize(name) == normalize(RGY_CSP_NAMES[i])) return (RGY_CSP)i;
    }
    return RGY_CSP_NA;
}

static bool parseOptions(const tstring& options, Options& prm) {
    for (size_t pos = 0; pos < options.size();) {
        const auto end = options.find(_T(','), pos);
        const auto opt = options.substr(pos, end == tstring::npos ? tstring::npos : end - pos);
        const auto eq = opt.find(_T('='));
        const auto key = opt.substr(0, eq);
        const auto value = eq == tstring::npos ? tstring() : opt.substr(eq + 1);
        bool valid = false;
        int parsed = 0; // %nで末尾まで読めたことを確認する
        if (key == _T("from")) {
            valid = (prm.from = parseCsp(value)) != RGY_CSP_NA;
        } else if (key == _T("to")) {
            valid = (prm.to = parseCsp(value)) != RGY_CSP_NA;
        } else if (key == _T("size")) {
            valid = _stscanf_s(value.c_str(), _T("%dx%d%n"), &prm.size.width, &prm.size.height, &parsed) == 2
                && parsed == (int)value.length() && prm.size.width > 0 && prm.size.height > 0;
        } else if (key == _T("crop")) {
            auto& e = prm.crop.e;
            valid = prm.useCrop = _stscanf_s(value.c_str(), _T("%d:%d:%d:%d%n"), &e.left, &e.up, &e.right, &e.bottom, &parsed) == 4
                && parsed == (int)value.length() && e.left >= 0 && e.up >= 0 && e.right >= 0 && e.bottom >= 0;
        } else if (key == _T("mem")) {
            prm.mem = value;
            valid = value == _T("buffer") || value == _T("image") || value == _T("all");
        } else if (key == _T("interlace")) {
            prm.interlace = value;
            valid = value == _T("0") || value == _T("1") || value == _T("all");
        } else if (key == _T("matrix")) {
            prm.matrix = value;
            valid = value == _T("all") || std::any_of(std::begin(REF_MATRICES), std::end(REF_MATRICES), [&](const auto& m) { return value == m.name; });
        } else if (key == _T("range")) {
            prm.range = value;
            valid = value == _T("limited") || value == _T("full") || value == _T("all");
        } else if (key == _T("pitch")) {
            valid = value == _T("default") || value == _T("uneven");
            prm.unevenPitch = value == _T("uneven");
        } else if (key == _T("level")) {
            valid = value == _T("default") || value == _T("full");
            prm.full = value == _T("full");
        } else if (key == _T("simd")) {
            valid = value == _T("none");
            prm.simd = RGY_SIMD::NONE;
        } else if (key == _T("verbose")) {
            valid = value == _T("0") || value == _T("1");
            prm.verbose = value == _T("1");
        }
        if (!valid) {
            _ftprintf(stderr, _T("無効な検査条件 %s\n"), opt.c_str());
            return false;
        }
        if (end == tstring::npos) break;
        pos = end + 1;
    }
    return true;
}

// 420/422の面は偶数サイズのみ扱う。インタレの420は各フィールドの色差行が必要なので高さは4の倍数とする。
static bool sizeValid(const RGY_CSP csp, const Size& size, const int interlace = 0) {
    const auto chroma = RGY_CSP_CHROMA_FORMAT[csp];
    if (chroma == RGY_CHROMAFMT_YUV420) return (size.width & 1) == 0 && size.height % (interlace ? 4 : 2) == 0;
    if (chroma == RGY_CHROMAFMT_YUV422) return (size.width & 1) == 0;
    return true;
}

class CropCspTest {
public:
    CropCspTest(const Options& prm, CropCspBackend& backend) : m_prm(prm), m_backend(backend) {};

    // 同一csp・crop無のH2D→D2Hが入力と一致することを確認し、転送経路の問題を比較結果から切り離す。
    Result roundTrip(const RGY_CSP csp, const Size& size, const bool image) {
        HostFrame input, output;
        tstring mes;
        Result result = Result::ERR;
        if (!input.alloc(csp, size.width, size.height, 0xa5) || !output.alloc(csp, size.width, size.height, 0xcd)) {
            mes = _T(" CPUメモリの確保に失敗");
        } else {
            fillInput(input);
            const auto err = m_backend.roundTrip(input, output, image);
            if (err != RGY_ERR_NONE) {
                mes = strsprintf(_T(" %s"), get_err_mes(err));
            } else {
                result = compareFrames(input, output, true, mes);
            }
        }
        report(result, strsprintf(_T("往復%s %s %dx%d"), image ? _T("(image)") : _T(""), RGY_CSP_NAMES[csp], size.width, size.height), mes);
        return result;
    }

    Result compare(const ConvCase& c) {
        tstring mes, overrunCpu, overrunGpu;
        m_allowedDiff1 = false;
        const auto result = compareRun(c, mes, overrunCpu, overrunGpu);
        const auto& e = c.crop.e;
        auto name = strsprintf(_T("比較 %s -> %s %dx%d crop=%d:%d:%d:%d mem=%s interlace=%d"), RGY_CSP_NAMES[c.from], RGY_CSP_NAMES[c.to],
            c.size.width, c.size.height, e.left, e.up, e.right, e.bottom, MEM_NAMES[(int)c.mem], c.interlace);
        if (isReferencePair(c.from, c.to)) name += _T(" ") + colorStr(c.color);
        // 網羅数が多いので、同じペア・同じ分類の詳細は最初の数件だけ表示する。
        const int shown = m_shown[{ c.from, c.to, result, c.mem, c.interlace, (int)c.color.matrix * 4 + (int)c.color.range }]++;
        if (m_prm.verbose || shown < 3) {
            report(result, name, mes);
        }
        if (!overrunCpu.empty()) {
            if (m_prm.verbose || m_shownOverrun[{ c.from, c.to, 0 }]++ < 3) {
                _ftprintf(stderr, _T("OVERRUN-CPU %s%s\n"), name.c_str(), overrunCpu.c_str());
            }
            m_overrunCpu++;
        }
        if (!overrunGpu.empty()) {
            if (m_prm.verbose || m_shownOverrun[{ c.from, c.to, 1 }]++ < 3) {
                _ftprintf(stderr, _T("OVERRUN-GPU %s%s\n"), name.c_str(), overrunGpu.c_str());
            }
            m_overrunGpu++;
        }
        return result;
    }
    // 直前のcompareの結果が、成功扱いにする差1かどうか。
    bool allowedDiff1() const { return m_allowedDiff1; }
    int overrunCpu() const { return m_overrunCpu; }
    int overrunGpu() const { return m_overrunGpu; }

private:
    void report(const Result result, const tstring& name, const tstring& mes) const {
        if (result != Result::OK || m_prm.verbose) {
            _ftprintf(stderr, _T("%-9s %s%s\n"), RESULT_NAMES[(int)result], name.c_str(), mes.c_str());
        }
    }

    // フィルタが明示的に断った場合だけを未対応とする。run_filterはcopyFrameの失敗等をINVALID_PARAMで返すので、
    // 実行段のINVALID_PARAMは実行失敗として扱う。未対応の形式の多くはinitではなく実行段でUNSUPPORTEDになる。
    static Result errorResult(const RGY_ERR err, const bool initStage) {
        return err == RGY_ERR_UNSUPPORTED || (initStage && err == RGY_ERR_INVALID_PARAM) ? Result::UNSUP_GPU : Result::ERR;
    }

    // CPU関数に渡す面の順序を実際の呼び出し元に合わせる。
    // 出力側は各リーダーともRGYFrame::ptrArray(getPlaneの論理順)を渡す。
    // GBR系の入力元はrgy_input_avcodec.cppだけで、AVFrame::dataのG,B,R順をそのまま渡す。
    // GBR系の出力(GBR→GBR等)は面を順にコピーするだけの関数なので、出力側も同じ順にする。
    static void planePointers(const HostFrame& frame, void *ptr[RGY_MAX_PLANES], const bool gbrOrder) {
        for (int i = 0; i < RGY_MAX_PLANES; i++) {
            ptr[i] = getPlane(&frame.info, (RGY_PLANE)i).ptr[0];
        }
        if (gbrOrder) {
            void *r = ptr[0];
            ptr[0] = ptr[1];
            ptr[1] = ptr[2];
            ptr[2] = r;
        }
    }

    // 同じ入力形式・解像度のケースが続く間は、生成した入力と転送済みのGPUバッファを使い回す。
    RGY_ERR prepareInput(const RGY_CSP csp, const Size& size, tstring& mes) {
        if (m_inputReady && m_input.info.csp == csp && m_input.info.width == size.width && m_input.info.height == size.height) {
            return RGY_ERR_NONE;
        }
        m_inputReady = false;
        if (!m_input.alloc(csp, size.width, size.height, 0xa5)) {
            mes = _T(" CPUメモリの確保に失敗");
            return RGY_ERR_MEMORY_ALLOC;
        }
        fillInput(m_input);
        const auto err = m_backend.setInput(m_input, m_prm.unevenPitch, mes);
        m_inputReady = err == RGY_ERR_NONE;
        return err;
    }

    Result runGpu(const ConvCase& c, tstring& mes, tstring& overrunGpu) {
        auto& gpuOut = m_gpuOut;
        const auto outputErr = m_backend.allocOutput(c.to, m_cpuOut.info.width, m_cpuOut.info.height, m_cpuOut.layout, m_prm.unevenPitch, mes);
        if (outputErr != RGY_ERR_NONE) {
            return outputErr == RGY_ERR_UNSUPPORTED ? Result::UNSUP_GPU : Result::ERR;
        }
        auto stage = FilterStage::Other;
        auto err = m_backend.runFilter(c.to, c.crop, c.interlace, c.mem, c.color, stage, mes);
        if (err != RGY_ERR_NONE) {
            if (stage == FilterStage::Other) return Result::ERR;
            mes = strsprintf(stage == FilterStage::Init ? _T(" init: %s") : _T(" filter: %s"), get_err_mes(err));
            return errorResult(err, stage == FilterStage::Init);
        }
        if (!gpuOut.alloc(c.to, m_cpuOut.info.width, m_cpuOut.info.height, GUARD_VALUE, 0, m_backend.downloadPitch())) {
            mes = _T(" CPUメモリの確保に失敗");
            return Result::ERR;
        }
        err = m_backend.download(gpuOut);
        bool guardOk = true;
        if (err == RGY_ERR_NONE) err = m_backend.checkOutputGuard(guardOk, overrunGpu);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" D2H: %s"), get_err_mes(err));
            return Result::ERR;
        }
        return Result::OK;
    }

    Result compareRun(const ConvCase& c, tstring& mes, tstring& overrunCpu, tstring& overrunGpu) {
        // 420⇔RGBはconvert_cspにないので、検査専用の参照を使う。
        const bool useRef = isReferencePair(c.from, c.to);
        const auto conv = useRef ? nullptr : get_convert_csp_func(c.from, c.to, false, m_prm.simd);
        if (!useRef && (!conv || !conv->func[c.interlace])) return Result::UNSUP_CPU;

        // imageはpacked形式に対応していない。
        if ((imageInput(c.mem) && !m_backend.imageSupported(c.from)) || (imageOutput(c.mem) && !m_backend.imageSupported(c.to))) {
            mes = _T(" imageで比較できない形式");
            return Result::UNSUP_GPU;
        }

        const int outWidth = c.size.width - c.crop.e.left - c.crop.e.right;
        const int outHeight = c.size.height - c.crop.e.up - c.crop.e.bottom;
        const auto inputErr = prepareInput(c.from, c.size, mes);
        if (inputErr != RGY_ERR_NONE) {
            return inputErr == RGY_ERR_UNSUPPORTED ? Result::UNSUP_GPU : Result::ERR;
        }
        const HostFrame& input = m_input;
        // packed 4:2:2を入力とする関数はdst[1]を使わないので、面を詰めて確保する。
        const int gapRows = c.from == RGY_CSP_YUY2 || c.from == RGY_CSP_UYVY ? 0 : GUARD_ROWS;
        auto& cpuOut = m_cpuOut;
        auto& gpuOut = m_gpuOut;
        if (!cpuOut.alloc(c.to, outWidth, outHeight, GUARD_VALUE, gapRows)) {
            mes = _T(" CPUメモリの確保に失敗");
            return Result::ERR;
        }

        const auto runCpu = [&]() {
            if (useRef) {
                if (isRefYUV420(c.from)) {
                    convertReference420ToRGB(input, cpuOut, c.crop, c.interlace != 0, c.color);
                } else {
                    convertReferenceRGBTo420(input, cpuOut, c.crop, c.interlace != 0, c.color);
                }
            } else {
                // CPU側はスレッド分割せずに直接呼ぶ(分割の正しさは--check-cspで検査する)。
                void *dst[RGY_MAX_PLANES] = {};
                void *src[RGY_MAX_PLANES] = {};
                planePointers(input, src, isGBR(c.from));
                planePointers(cpuOut, dst, isGBR(c.to));
                int crop[4] = { c.crop.e.left, c.crop.e.up, c.crop.e.right, c.crop.e.bottom };
                conv->func[c.interlace](dst, (const void **)src, c.size.width,
                    input.info.pitch[0], getPlane(&input.info, RGY_PLANE_C).pitch[0],
                    cpuOut.info.pitch[0], getPlane(&cpuOut.info, RGY_PLANE_C).pitch[0],
                    c.size.height, outHeight, 0, 1, crop);
                // パイプラインのRGYConvertCSP::runと同じ条件・面のオフセットでアルファを写す。
                if (const auto alpha = get_copy_alpha_func(c.from, c.to); alpha) {
                    const int dstPlaneOffset = RGY_CSP_PLANES[c.to] - 1;
                    const int srcPlaneOffset = RGY_CSP_PLANES[c.from] - 1;
                    alpha(dst + dstPlaneOffset, (const void **)src + srcPlaneOffset, c.size.width,
                        input.info.pitch[0], getPlane(&input.info, RGY_PLANE_C).pitch[0],
                        cpuOut.info.pitch[0], getPlane(&cpuOut.info, RGY_PLANE_C).pitch[0],
                        c.size.height, outHeight, 0, 1, crop);
                }
            }
            cpuOut.checkGuard(overrunCpu);
        };
        // 転送済みの入力を使うGPUと、ホスト上の入力を読むCPUは独立に実行できる。
        // 小さい画像はスレッド間の受け渡しのほうが高くつくので直列のままにする。
        std::future<void> cpu;
        if (outWidth * outHeight >= 256 * 256) {
            cpu = m_cpuWorker.enqueue(runCpu);
        } else {
            runCpu();
        }
        const auto gpuResult = runGpu(c, mes, overrunGpu);
        // GPUが未対応でもCPU側の番兵検査を終えてから次のケースへ進む。
        if (cpu.valid()) cpu.get();
        if (gpuResult != Result::OK) return gpuResult;
        const bool srcHasAlpha = rgy_csp_has_alpha(c.from)
            || (RGY_CSP_CHROMA_FORMAT[c.from] == RGY_CHROMAFMT_RGB_PACKED && !isPackedRGB24(c.from));
        bool padDiff = false;
        const auto result = compareFrames(cpuOut, gpuOut, srcHasAlpha, mes, &padDiff);
        // 420⇔RGBの行列変換はfloat演算で、積和への融合(FMA)や係数の実行時計算により参照と丸めが1ずれることがある。
        // この組だけは差1を許容する。他の組は完全一致が必要。
        m_allowedDiff1 = useRef && result == Result::DIFF1 && !padDiff;
        if (result != Result::OK || m_prm.verbose) {
            mes = strsprintf(_T(" (CPU=%s)"), useRef ? _T("REF") : get_simd_str(conv->simd)) + mes;
        }
        return result;
    }

    Options m_prm;
    CropCspBackend& m_backend;
    RGYThreadPool m_cpuWorker{ 1 };
    HostFrame m_cpuOut, m_gpuOut;
    HostFrame m_input;          // 直前のケースの入力
    bool m_inputReady = false;  // m_inputをbackendへ設定済みか
    std::map<std::tuple<RGY_CSP, RGY_CSP, Result, MemMode, int, int>, int> m_shown;
    std::map<std::tuple<RGY_CSP, RGY_CSP, int>, int> m_shownOverrun;
    bool m_allowedDiff1 = false;
    int m_overrunCpu = 0;
    int m_overrunGpu = 0;
};

static tstring countsStr(const Counts& counts) {
    tstring str;
    for (int i = 0; i < (int)Result::COUNT; i++) {
        str += strsprintf(_T(" %s=%d"), RESULT_NAMES[i], counts[i]);
    }
    return str;
}

// CPU側(convert_csp)が仕様として扱えるcropか。YUV420/422入力は横が偶数のみ、
// YUV420入力は縦も偶数のみ(インタレ時は4の倍数のみ)。
bool isCropSupportedByCpu(const RGY_CSP csp, const sInputCrop& crop, const int interlace) {
    const auto chroma = RGY_CSP_CHROMA_FORMAT[csp];
    if (chroma != RGY_CHROMAFMT_YUV420 && chroma != RGY_CHROMAFMT_YUV422) return true;
    if (crop.e.left % 2 || crop.e.right % 2) return false;
    if (chroma == RGY_CHROMAFMT_YUV422) return true;
    const int verticalUnit = (interlace) ? 4 : 2;
    return crop.e.up % verticalUnit == 0 && crop.e.bottom % verticalUnit == 0;
}

static sInputCrop makeCrop(const int left, const int up, const int right, const int bottom) {
    auto crop = initCrop();
    crop.e.left = left; crop.e.up = up; crop.e.right = right; crop.e.bottom = bottom;
    return crop;
}

struct Shape {
    Size size;
    sInputCrop crop;
};

// 網羅するcrop。先頭は「なし」。
static const std::vector<sInputCrop>& allCrops() {
    static const std::vector<sInputCrop> crops = {
        makeCrop(0, 0, 0, 0),
        makeCrop(2, 2, 2, 2), makeCrop(8, 4, 8, 4),                                                   // 偶数・対称
        makeCrop(232, 0, 232, 0), makeCrop(0, 2, 0, 6), makeCrop(16, 0, 0, 0), makeCrop(0, 0, 2, 0),  // 非対称
        makeCrop(6, 2, 10, 2),                                                                        // 4の倍数でない偶数
        makeCrop(1, 1, 1, 1), makeCrop(1, 0, 0, 0), makeCrop(0, 1, 0, 1),                             // 奇数
    };
    return crops;
}

// level=fullで使う解像度(4Kは対象ペアを限るので別に扱う)。
static const std::vector<Size>& allSizes() {
    static const std::vector<Size> sizes = {
        { 1920, 1080 }, { 1280, 720 }, { 720, 480 }, { 1440, 1080 },  // 標準
        { 1918, 1078 }, { 1366, 768 }, { 1442, 1082 }, { 722, 482 },  // 2で割れるが4で割れない
        { 1922, 1080 }, { 1886, 1080 }, { 130, 66 },                  // SIMD端数
        { 2, 2 }, { 6, 4 }, { 34, 18 },                               // 極小
        { 1919, 1079 }, { 1, 1 }, { 3, 5 }, { 129, 65 },              // 奇数
    };
    return sizes;
}

// 既定の網羅範囲。全ペアを1分程度で回せるよう、大きい解像度は少数にして、cropの網羅は小さい解像度で行う。
static std::vector<Shape> defaultShapes() {
    const auto& crops = allCrops();
    std::vector<Shape> shapes = {
        { { 1920, 1080 }, crops[0] }, { { 1920, 1080 }, makeCrop(232, 0, 232, 0) },
        { { 1918, 1078 }, crops[0] }, { { 1918, 1078 }, makeCrop(6, 2, 10, 2) },
    };
    for (const auto& size : { Size{ 130, 66 }, Size{ 34, 18 }, Size{ 129, 65 }, Size{ 6, 4 } }) {
        for (const auto& crop : crops) shapes.push_back({ size, crop });
    }
    for (const auto& size : { Size{ 2, 2 }, Size{ 1, 1 }, Size{ 3, 5 } }) {
        shapes.push_back({ size, crops[0] });
    }
    return shapes;
}

// 4Kを回す主要ペア(4:2:0のplanar/semi-planar入力→NV12/P010/YUV444系)。
static bool isMajorPair(const RGY_CSP from, const RGY_CSP to) {
    return RGY_CSP_CHROMA_FORMAT[from] == RGY_CHROMAFMT_YUV420
        && (to == RGY_CSP_NV12 || to == RGY_CSP_P010
            || (RGY_CSP_CHROMA_FORMAT[to] == RGY_CHROMAFMT_YUV444 && !isPacked(to)));
}

// インタレで追加するサイズとcrop。420は高さと上下のcropが4の倍数のものしか使えないため。
static const std::vector<Size>& interlaceSizes() {
    static const std::vector<Size> sizes = { { 130, 68 }, { 34, 20 }, { 18, 8 } };
    return sizes;
}

static const std::vector<sInputCrop>& interlaceCrops() {
    static const std::vector<sInputCrop> crops = { makeCrop(2, 4, 2, 4), makeCrop(0, 4, 0, 8), makeCrop(6, 4, 10, 0) };
    return crops;
}

// 実行する条件の組。interlaceとmemごとに解像度とcropの組を持つ。
struct Pass {
    int interlace;
    MemMode mem;
    std::vector<Shape> shapes;
};

static std::vector<Shape> crossShapes(const std::vector<Size>& sizes, const std::vector<sInputCrop>& crops) {
    std::vector<Shape> shapes;
    for (const auto& size : sizes) {
        for (const auto& crop : crops) shapes.push_back({ size, crop });
    }
    return shapes;
}

// level=fullの条件。progressiveのbufferは解像度とcropの全組み合わせを回す。
// インタレとimageは全組み合わせだと30分近くかかるので、小さい解像度と代表的なcropに絞る(full全体で5分程度)。
static std::vector<Shape> fullShapes(const int interlace, const MemMode mem) {
    const bool image = mem != MemMode::BUF_BUF;
    if (!interlace && !image) return crossShapes(allSizes(), allCrops());
    const auto none = makeCrop(0, 0, 0, 0);
    std::vector<Shape> shapes;
    if (interlace && !image) {
        auto crops = interlaceCrops();
        crops.insert(crops.end(), { none, makeCrop(8, 4, 8, 4), makeCrop(232, 0, 232, 0), makeCrop(16, 0, 0, 0),
            makeCrop(0, 0, 2, 0), makeCrop(1, 1, 1, 1) });
        shapes = crossShapes({ { 130, 68 }, { 34, 20 }, { 18, 8 }, { 6, 4 } }, crops);
        shapes.push_back({ { 1920, 1080 }, none });
        shapes.push_back({ { 1920, 1080 }, makeCrop(232, 0, 232, 0) });
    } else if (interlace) {
        shapes = crossShapes({ { 130, 68 }, { 34, 20 } }, { none, makeCrop(2, 4, 2, 4), makeCrop(6, 4, 10, 0) });
        shapes.push_back({ { 6, 4 }, none });
    } else {
        shapes = crossShapes({ { 130, 66 }, { 34, 18 }, { 6, 4 } },
            { none, makeCrop(2, 2, 2, 2), makeCrop(6, 2, 10, 2), makeCrop(1, 1, 1, 1) });
        shapes.push_back({ { 1920, 1080 }, none });
    }
    return shapes;
}

// 既定で回す条件。buffer・progressiveを中心に、インタレとimageは小さい解像度の部分集合にする。
static std::vector<Shape> defaultShapes(const int interlace, const MemMode mem) {
    const bool image = mem != MemMode::BUF_BUF;
    if (!interlace && !image) return defaultShapes();
    const auto none = makeCrop(0, 0, 0, 0);
    if (interlace && !image) {
        std::vector<Shape> shapes = { { { 1920, 1080 }, none }, { { 6, 4 }, none }, { { 34, 20 }, none }, { { 34, 20 }, makeCrop(2, 4, 2, 4) } };
        for (const auto& crop : interlaceCrops()) shapes.push_back({ { 130, 68 }, crop });
        shapes.push_back({ { 130, 68 }, none });
        shapes.push_back({ { 130, 68 }, makeCrop(1, 1, 1, 1) });
        return shapes;
    }
    if (interlace) {
        return { { { 130, 68 }, none }, { { 130, 68 }, makeCrop(2, 4, 2, 4) } };
    }
    return { { { 1920, 1080 }, none }, { { 130, 66 }, none }, { { 130, 66 }, makeCrop(2, 2, 2, 2) },
        { { 130, 66 }, makeCrop(6, 2, 10, 2) }, { { 130, 66 }, makeCrop(1, 1, 1, 1) } };
}

// 既定値以外の行列とrangeを回す条件。係数の違いは画素ごとの計算にしか影響しないので、
// progressiveとインタレの両方で使える1解像度をcropの有無で回すだけにする。
// 既定ではbuffer→bufferのみ、level=fullではすべてのmemで回す。
static const std::vector<Shape>& colorShapes() {
    static const std::vector<Shape> shapes = { { { 130, 68 }, makeCrop(0, 0, 0, 0) }, { { 130, 68 }, makeCrop(2, 4, 2, 4) } };
    return shapes;
}

} // namespace

int run(const tstring& options, CropCspBackend& backend) {
    const auto startTime = std::chrono::steady_clock::now();
    Options prm;
    if (!parseOptions(options, prm)) return -1;

    // CPU表の(from,to)をSIMD違いをまとめて列挙する。GPUが扱えない形式も結果に残す。
    std::vector<std::pair<RGY_CSP, RGY_CSP>> pairs;
    size_t listCount = 0;
    const auto list = get_convert_csp_list(listCount);
    for (size_t i = 0; i < listCount; i++) {
        const auto pair = std::make_pair(list[i].csp_from, list[i].csp_to);
        if (!list[i].uv_only && std::find(pairs.begin(), pairs.end(), pair) == pairs.end()) {
            pairs.push_back(pair);
        }
    }
    for (const auto& pair : referencePairs()) {
        if (std::find(pairs.begin(), pairs.end(), pair) == pairs.end()) pairs.push_back(pair);
    }
    // size/cropを指定した場合は、指定しない側を一覧すべてと組み合わせる。mem/interlaceの指定は組を絞る。
    std::vector<Pass> passes;
    for (int interlace = 0; interlace < 2; interlace++) {
        if (!prm.interlace.empty() && prm.interlace != _T("all") && prm.interlace != (interlace ? _T("1") : _T("0"))) continue;
        for (int imem = 0; imem < (int)MemMode::COUNT; imem++) {
            const auto mem = (MemMode)imem;
            if (!prm.mem.empty() && prm.mem != _T("all") && (prm.mem == _T("image")) != (mem != MemMode::BUF_BUF)) continue;
            if (mem != MemMode::BUF_BUF && !backend.hasImage()) continue;
            Pass pass = { interlace, mem, {} };
            if (prm.size.width > 0 || prm.useCrop) {
                std::vector<Size> sizes = { prm.size };
                if (prm.size.width == 0) {
                    sizes = allSizes();
                    if (interlace) sizes.insert(sizes.end(), interlaceSizes().begin(), interlaceSizes().end());
                    if (!prm.full) sizes = { { 1920, 1080 }, { 1918, 1078 }, { 130, 66 }, { 130, 68 }, { 34, 18 }, { 34, 20 }, { 129, 65 }, { 2, 2 }, { 6, 4 }, { 1, 1 }, { 3, 5 } };
                }
                auto crops = prm.useCrop ? std::vector<sInputCrop>{ prm.crop } : allCrops();
                if (interlace && !prm.useCrop) crops.insert(crops.end(), interlaceCrops().begin(), interlaceCrops().end());
                for (const auto& size : sizes) {
                    for (const auto& crop : crops) pass.shapes.push_back({ size, crop });
                }
            } else {
                pass.shapes = prm.full ? fullShapes(interlace, mem) : defaultShapes(interlace, mem);
            }
            passes.push_back(std::move(pass));
        }
    }
    std::vector<Shape> shapes4K; // 主要ペアのprogressiveのbufferだけで回す
    if (prm.full && prm.size.width == 0 && !prm.useCrop) {
        for (const auto& crop : { makeCrop(0, 0, 0, 0), makeCrop(2, 2, 2, 2), makeCrop(232, 0, 232, 0) }) {
            shapes4K.push_back({ { 3840, 2160 }, crop });
        }
        for (auto& pass : passes) {
            if (pass.mem == MemMode::BUF_BUF && !pass.interlace) pass.shapes.insert(pass.shapes.end(), shapes4K.begin(), shapes4K.end());
        }
    }

    // 往復検査は(形式,解像度,image経路か)ごとに1回行う。
    struct RoundTrip {
        RGY_CSP csp;
        Size size;
        bool image;
    };
    std::vector<RoundTrip> roundTrips;
    for (const auto csp : backend.inputCsps()) {
        // from/to指定時は、指定された形式の往復だけを行う。
        if ((prm.from != RGY_CSP_NA || prm.to != RGY_CSP_NA) && csp != prm.from && csp != prm.to) continue;
        for (const auto& pass : passes) {
            const bool image = pass.mem != MemMode::BUF_BUF;
            if (image && !backend.imageSupported(csp)) continue;
            for (const auto& shape : pass.shapes) {
                const auto& size = shape.size;
                const bool added = std::any_of(roundTrips.begin(), roundTrips.end(), [&](const auto& r) {
                    return r.csp == csp && r.image == image && r.size.width == size.width && r.size.height == size.height; });
                if (!added && sizeValid(csp, size)) roundTrips.push_back({ csp, size, image });
            }
        }
    }
    // 420⇔RGBの組で回す行列とrange。既定値以外はcolorShapesだけで回す。
    // ただしsize/cropやmatrix/rangeを指定して絞り込んだ場合は、指定の条件すべてで回す。
    std::vector<ColorSpec> colors;
    for (const auto& m : REF_MATRICES) {
        if (!prm.matrix.empty() && prm.matrix != _T("all") && prm.matrix != m.name) continue;
        if (!backend.matrixSupported(m.matrix)) {
            _ftprintf(stderr, _T("GPU側が未対応のため比較しない行列: %s\n"), m.name);
            continue;
        }
        for (const auto range : { RGY_COLORRANGE_LIMITED, RGY_COLORRANGE_FULL }) {
            if (!prm.range.empty() && prm.range != _T("all") && (prm.range == _T("full")) != (range == RGY_COLORRANGE_FULL)) continue;
            colors.push_back({ m.matrix, range });
        }
    }
    const bool colorOnly = !prm.matrix.empty() || !prm.range.empty(); // 行列に依存しない組は回さない
    const bool colorAllShapes = prm.size.width > 0 || prm.useCrop || colorOnly;
    std::vector<ConvCase> cases;
    int skipped = 0; // CPU側の仕様外のcropで比較しなかった件数
    for (const auto& pair : pairs) {
        if ((prm.from != RGY_CSP_NA && pair.first != prm.from) || (prm.to != RGY_CSP_NA && pair.second != prm.to)) continue;
        const bool refPair = isReferencePair(pair.first, pair.second);
        if (colorOnly && !refPair) continue;
        for (const auto& pass : passes) {
            const auto addCases = [&](const std::vector<Shape>& shapes, const ColorSpec& color) {
                for (const auto& shape : shapes) {
                    const auto& size = shape.size;
                    const auto& crop = shape.crop;
                    if (size.width == 3840 && !isMajorPair(pair.first, pair.second) && prm.size.width == 0) continue;
                    const Size out = { size.width - crop.e.left - crop.e.right, size.height - crop.e.up - crop.e.bottom };
                    if (out.width <= 0 || out.height <= 0
                        || !sizeValid(pair.first, size, pass.interlace) || !sizeValid(pair.second, out, pass.interlace)) continue;
                    if (!isCropSupportedByCpu(pair.first, crop, pass.interlace)) {
                        skipped++;
                        continue;
                    }
                    cases.push_back({ pair.first, pair.second, size, crop, pass.interlace, pass.mem, color });
                }
            };
            if (!refPair) {
                addCases(pass.shapes, ColorSpec());
                continue;
            }
            for (const auto& color : colors) {
                if (color.range == RGY_COLORRANGE_FULL && !backend.fullRangeSupported(pair.first, pair.second)) continue;
                if (colorAllShapes || isDefaultColor(color)) {
                    addCases(pass.shapes, color);
                } else if (prm.full || pass.mem == MemMode::BUF_BUF) {
                    addCases(colorShapes(), color);
                }
            }
        }
    }
    // 入力の生成と転送を使い回せるよう、入力形式と解像度が同じケースを続けて実行する。
    std::stable_sort(cases.begin(), cases.end(), [](const ConvCase& a, const ConvCase& b) {
        return std::make_tuple(a.from, a.size.width, a.size.height) < std::make_tuple(b.from, b.size.width, b.size.height);
    });
    // 条件の指定で比較対象がなくなった場合は、何も検査せずに成功扱いしない。
    if (cases.empty() && skipped == 0) {
        _ftprintf(stderr, _T("指定条件に該当する比較ケースがありません。\n"));
        return -1;
    }

    CropCspTest test(prm, backend);
    if (!backend.init(prm.verbose)) {
        _ftprintf(stderr, _T("GPUの%s初期化に失敗しました。\n"), backend.apiName());
        return -1;
    }

    Counts roundCounts = {};
    for (const auto& r : roundTrips) {
        roundCounts[(int)test.roundTrip(r.csp, r.size, r.image)]++;
    }
    _ftprintf(stderr, _T("往復検査 %d件:%s\n"), (int)roundTrips.size(), countsStr(roundCounts).c_str());

    // 集計は(mem, interlace)の組ごとに行う。
    using Group = std::pair<int, int>; // (interlace, mem)
    Counts total = {};
    std::map<Group, Counts> groupCounts;
    std::map<Group, std::map<std::pair<RGY_CSP, RGY_CSP>, Counts>> pairCounts;
    std::vector<std::pair<RGY_CSP, RGY_CSP>> comparedPairs;
    std::map<tstring, int> failedSizes, failedCrops, failedColors; // 不一致の解像度・crop・行列別の件数
    int allowedDiff1 = 0; // 420⇔RGBの組の差1(成功扱い)
    std::map<Group, std::map<std::pair<RGY_CSP, RGY_CSP>, int>> pairAllowed;
    for (const auto& c : cases) {
        const int result = (int)test.compare(c);
        const Group group = { c.interlace, (int)c.mem };
        const auto pair = std::make_pair(c.from, c.to);
        total[result]++;
        groupCounts[group][result]++;
        pairCounts[group][pair][result]++;
        if (std::find(comparedPairs.begin(), comparedPairs.end(), pair) == comparedPairs.end()) comparedPairs.push_back(pair);
        if (test.allowedDiff1()) {
            allowedDiff1++;
            pairAllowed[group][pair]++;
        } else if (result >= (int)Result::PADBIT) {
            failedSizes[strsprintf(_T("%dx%d"), c.size.width, c.size.height)]++;
            failedCrops[strsprintf(_T("%d:%d:%d:%d"), c.crop.e.left, c.crop.e.up, c.crop.e.right, c.crop.e.bottom)]++;
            if (isReferencePair(c.from, c.to)) failedColors[_T("[") + colorStr(c.color) + _T("]")]++;
        }
    }
    for (const auto& [group, counts] : groupCounts) {
        const auto label = strsprintf(_T("mem=%s interlace=%d"), MEM_NAMES[group.second], group.first);
        const auto& byPair = pairCounts[group];
        // 不一致のあるペアは内訳を表示する。
        for (const auto& pair : pairs) {
            const auto it = byPair.find(pair);
            if (it == byPair.end()) continue;
            tstring str;
            bool failedPair = false;
            for (int i = 0; i < (int)Result::COUNT; i++) {
                if (!it->second[i]) continue;
                str += strsprintf(_T(" %s=%d"), RESULT_NAMES[i], it->second[i]);
                const int allowed = i == (int)Result::DIFF1 ? pairAllowed[group][pair] : 0;
                failedPair |= i >= (int)Result::PADBIT && it->second[i] > allowed;
            }
            if (failedPair || prm.verbose) {
                _ftprintf(stderr, _T("  %s -> %s %s:%s\n"), RGY_CSP_NAMES[pair.first], RGY_CSP_NAMES[pair.second], label.c_str(), str.c_str());
            }
        }
        // 各ペアは最も重い分類に1回だけ載せる。
        for (int i = 0; i < (int)Result::COUNT; i++) {
            tstring str;
            int count = 0;
            for (const auto& pair : pairs) {
                const auto it = byPair.find(pair);
                if (it == byPair.end()) continue;
                int worst = 0;
                for (int j = 0; j < (int)Result::COUNT; j++) {
                    if (it->second[j]) worst = j;
                }
                if (worst != i) continue;
                str += strsprintf(_T(" %s>%s"), RGY_CSP_NAMES[pair.first], RGY_CSP_NAMES[pair.second]);
                count++;
            }
            if (i >= (int)Result::PADBIT && count) {
                _ftprintf(stderr, _T("%s %sのペア(%d):%s\n"), label.c_str(), RESULT_NAMES[i], count, str.c_str());
            }
        }
        _ftprintf(stderr, _T("%s 集計:%s\n"), label.c_str(), countsStr(counts).c_str());
    }
    for (const auto& [label, counts] : { std::make_pair(_T("解像度"), &failedSizes), std::make_pair(_T("crop"), &failedCrops), std::make_pair(_T("行列"), &failedColors) }) {
        if (counts->empty()) continue;
        tstring str;
        for (const auto& [key, count] : *counts) str += strsprintf(_T(" %s=%d"), key.c_str(), count);
        _ftprintf(stderr, _T("不一致の%s別:%s\n"), label, str.c_str());
    }
    _ftprintf(stderr, _T("CPU/GPU比較 %dペア %d件:%s\n"), (int)comparedPairs.size(), (int)cases.size(), countsStr(total).c_str());
    if (allowedDiff1) _ftprintf(stderr, _T("DIFF1のうち420⇔RGBの組の差1(許容): %d件\n"), allowedDiff1);
    _ftprintf(stderr, _T("範囲外書き込み: CPU=%d件 GPU=%d件\n"), test.overrunCpu(), test.overrunGpu());

    const auto failed = [](const Counts& counts) {
        return counts[(int)Result::PADBIT] + counts[(int)Result::DIFF1] + counts[(int)Result::NG] + counts[(int)Result::ERR];
    };
    // 往復は対象形式がすべて扱える前提。比較の未対応は失敗にしないが、1件も一致確認できなければ失敗とする。
    const bool success = roundCounts[(int)Result::OK] == (int)roundTrips.size() && failed(total) == allowedDiff1
        && (cases.empty() || total[(int)Result::OK] + allowedDiff1 > 0)
        && test.overrunCpu() == 0 && test.overrunGpu() == 0;
    if (skipped) _ftprintf(stderr, _T("仕様上比較しないcropの条件: %d件\n"), skipped);
    _ftprintf(stderr, _T("level=%s 所要時間 %.1f秒\n"), prm.full ? _T("full") : _T("default"),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count());
    _ftprintf(stderr, _T("check-cropcsp: %s\n"), success ? _T("成功") : _T("失敗"));
    return success ? 1 : -1;
}

} // namespace rgy_cropcsp_selftest
