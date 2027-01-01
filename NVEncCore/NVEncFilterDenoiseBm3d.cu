// -----------------------------------------------------------------------------------------
// NVEnc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2014-2026 rigaya
// Copyright (c) 2015 Sampsa Sarjanoja
// Copyright (c) 2015-2016 mawen1250
// Copyright (c) 2021 HuangZhangming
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
#include <climits>
#include <cmath>
#include "NVEncFilterDenoiseBm3d.h"
#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)
#include "rgy_cuda_util_kernel.h"

static constexpr int BM3D_BLOCK_SIZE = 8;
static constexpr int BM3D_MAX_GROUP_SIZE_BASIC = 16;
static constexpr int BM3D_MAX_GROUP_SIZE_WIENER = 32;
static constexpr int BM3D_MAX_GROUP_SIZE_TEMPORAL = 16;

static constexpr float BM3D_DCT_C3A = 0.83146961230254523707878837761791f;
static constexpr float BM3D_DCT_C3B = 0.55557023301960222474283081394853f;
static constexpr float BM3D_DCT_C1A = 0.98078528040323044912618223613424f;
static constexpr float BM3D_DCT_C1B = 0.19509032201612826784828486847702f;
static constexpr float BM3D_DCT_S2C3A = 0.54119610014619698439972320536639f;
static constexpr float BM3D_DCT_S2C3B = 1.3065629648763765278566431734272f;
static constexpr float BM3D_DCT_NORM_2D = 0.125f;
static constexpr float BM3D_DCT_SQRT2 = 1.4142135623730950488016887242097f;
static constexpr float BM3D_HAAR_INV_SQRT2 = 0.70710678118654752440084436210485f;

__device__ __constant__ float c_bm3dKaiser[4] = { 0.43863424f, 0.68132224f, 0.87681241f, 0.98579917f };

template<typename Type>
__device__ __forceinline__ float bm3dReadPixel(const uint8_t *src, int pitch, int x, int y, int width, int height) {
    x = max(0, min(x, width - 1));
    y = max(0, min(y, height - 1));
    return (float)((const Type *)(src + (size_t)y * pitch))[x];
}

__device__ __forceinline__ float bm3dReadPixelF32(const float *src, int pitch, int x, int y, int width, int height) {
    x = max(0, min(x, width - 1));
    y = max(0, min(y, height - 1));
    return ((const float *)((const uint8_t *)src + (size_t)y * pitch))[x];
}

__device__ __forceinline__ void bm3dDct8(float v[8]) {
    float s[8], t[2], tmp;
    s[0] = v[0] + v[7]; s[1] = v[1] + v[6]; s[2] = v[2] + v[5]; s[3] = v[3] + v[4];
    s[4] = v[3] - v[4]; s[5] = v[2] - v[5]; s[6] = v[1] - v[6]; s[7] = v[0] - v[7];
    const float u0 = s[0] + s[3];
    const float u1 = s[1] + s[2];
    const float u2 = s[1] - s[2];
    const float u3 = s[0] - s[3];
    tmp = BM3D_DCT_C3A * (s[4] + s[7]);
    const float u4 = tmp + (BM3D_DCT_C3B - BM3D_DCT_C3A) * s[7];
    const float u7 = tmp - (BM3D_DCT_C3A + BM3D_DCT_C3B) * s[4];
    tmp = BM3D_DCT_C1A * (s[5] + s[6]);
    const float u5 = tmp + (BM3D_DCT_C1B - BM3D_DCT_C1A) * s[6];
    const float u6 = tmp - (BM3D_DCT_C1A + BM3D_DCT_C1B) * s[5];
    v[0] = u0 + u1;
    v[4] = u0 - u1;
    tmp = BM3D_DCT_S2C3A * (u2 + u3);
    v[2] = tmp + (BM3D_DCT_S2C3B - BM3D_DCT_S2C3A) * u3;
    v[6] = tmp - (BM3D_DCT_S2C3A + BM3D_DCT_S2C3B) * u2;
    t[0] = u4 + u6;
    t[1] = u5 + u7;
    v[3] = (u7 - u5) * BM3D_DCT_SQRT2;
    v[5] = (u4 - u6) * BM3D_DCT_SQRT2;
    v[1] = t[0] + t[1];
    v[7] = t[1] - t[0];
}

__device__ __forceinline__ void bm3dIdct8(float v[8]) {
    float r[8], s4[2], tmp;
    s4[0] = v[1] - v[7];
    const float st5 = v[3] * BM3D_DCT_SQRT2;
    const float st6 = v[5] * BM3D_DCT_SQRT2;
    s4[1] = v[1] + v[7];
    r[0] = v[0] + v[4]; r[1] = v[0] - v[4];
    tmp = BM3D_DCT_S2C3A * (v[2] + v[6]);
    r[2] = tmp - (BM3D_DCT_S2C3A + BM3D_DCT_S2C3B) * v[6];
    r[3] = tmp + (BM3D_DCT_S2C3B - BM3D_DCT_S2C3A) * v[2];
    r[4] = s4[0] + st6; r[5] = s4[1] - st5; r[6] = s4[0] - st6; r[7] = st5 + s4[1];
    float w[8];
    w[0] = r[0] + r[3]; w[1] = r[1] + r[2]; w[2] = r[1] - r[2]; w[3] = r[0] - r[3];
    tmp = BM3D_DCT_C3A * (r[4] + r[7]);
    w[4] = tmp - (BM3D_DCT_C3A + BM3D_DCT_C3B) * r[7];
    w[7] = tmp + (BM3D_DCT_C3B - BM3D_DCT_C3A) * r[4];
    tmp = BM3D_DCT_C1A * (r[5] + r[6]);
    w[5] = tmp - (BM3D_DCT_C1A + BM3D_DCT_C1B) * r[6];
    w[6] = tmp + (BM3D_DCT_C1B - BM3D_DCT_C1A) * r[5];
    v[0] = w[0] + w[7]; v[1] = w[1] + w[6]; v[2] = w[2] + w[5]; v[3] = w[3] + w[4];
    v[4] = w[3] - w[4]; v[5] = w[2] - w[5]; v[6] = w[1] - w[6]; v[7] = w[0] - w[7];
}

__device__ __forceinline__ void bm3dHaar8(float x[8], float y[8]) {
    int count = 8;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const int prevCount = count;
        count >>= 1;
        for (int i = 0; i < count; i++) {
            const int i2 = i << 1;
            y[i] = (x[i2] + x[i2 + 1]) * BM3D_HAAR_INV_SQRT2;
            y[i + count] = (x[i2] - x[i2 + 1]) * BM3D_HAAR_INV_SQRT2;
        }
        for (int i = 0; i < prevCount; i++) x[i] = y[i];
    }
}

__device__ __forceinline__ void bm3dIHaar8(float x[8], float y[8]) {
    int count = 1;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < count; i++) {
            const int i2 = i << 1;
            y[i2] = (x[i] + x[i + count]) * BM3D_HAAR_INV_SQRT2;
            y[i2 + 1] = (x[i] - x[i + count]) * BM3D_HAAR_INV_SQRT2;
        }
        count <<= 1;
        for (int i = 0; i < count; i++) x[i] = y[i];
    }
}

// 8bit原画の4画素の内積。整数内積命令のないGPUでも同じ値を求める。
__device__ __forceinline__ unsigned bm3dDot(unsigned x, unsigned y, unsigned sum) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(x, y, sum);
#else
#pragma unroll
    for (int i = 0; i < 4; i++) sum += ((x >> (8 * i)) & 255) * ((y >> (8 * i)) & 255);
    return sum;
#endif
}

// 原画と推定画像で探索を共用する。保持数だけを8、16、32に特殊化し、
// 任意のgroupSizeでも出力先の間隔と採用数は指定値を使う。
template<typename Type, int capacity>
__global__ void kernelBm3dMatch(const Type *src, int srcPitch,
    const Type *ring, int ringPitch, int slotStride, int ringCursor, int ringRadius, int ringFilled,
    int width, int height, int refCountX, int refCountY,
    short *similarCoords, uint8_t *similarFrameIdx, uint8_t *blockCounts,
    int blockStep, int bmRange, int groupSize, float threshold) {
    const int rgx = blockIdx.x * blockDim.x + threadIdx.x;
    const int rgy = blockIdx.y * blockDim.y + threadIdx.y;
    if (rgx >= refCountX || rgy >= refCountY) return;
    const int rx = rgx * blockStep;
    const int ry = rgy * blockStep;
    const int refId = rgy * refCountX + rgx;
    constexpr bool packed = sizeof(Type) == 1;
    constexpr int candidates = packed ? 8 : 4;
    // 上位候補の保持量が増えるほど、打ち切りまでに使う参照行を優先する。
    constexpr int cacheRows = (packed || capacity <= 16) ? 8 : 4;
    float ref[8][8];
    unsigned refWords[8][2], refSq[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (j < cacheRows) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                ref[j][i] = bm3dReadPixel<Type>((const uint8_t *)src, srcPitch, rx + i, ry + j, width, height);
            }
        }
        if (packed) {
            refSq[j] = 0;
#pragma unroll
            for (int k = 0; k < 2; k++) {
                unsigned word = 0;
#pragma unroll
                for (int i = 0; i < 4; i++) word |= (unsigned)ref[j][4 * k + i] << (8 * i);
                refWords[j][k] = word;
                refSq[j] = bm3dDot(word, word, refSq[j]);
            }
        }
    }
    // 距離15ビット、履歴と相対座標17ビットで上位候補を1ワードに収める。
    const float scale = threshold > 0.0f ? 32766.0f / threshold : 0.0f;
    const float step = threshold / 32766.0f;
    unsigned positions[capacity];
#pragma unroll
    for (int i = 0; i < capacity; i++) {
        positions[i] = UINT_MAX;
    }
    int count = 0;
    const int first = -bmRange - (packed ? ((rx - bmRange) & 3) : 0);
    for (int back = 0; back <= ringFilled; back++) {
        const int slot = back ? (ringCursor + ringRadius - back) % ringRadius : 0;
        const uint8_t *frame = back ? (const uint8_t *)ring + (size_t)slot * slotStride : (const uint8_t *)src;
        const int pitch = back ? ringPitch : srcPitch;
        // 中心から外側へ進み、早い段階で打ち切り距離を絞る。
        for (int rowIdx = 0; rowIdx <= 2 * bmRange; rowIdx++) {
            const int wy = (rowIdx & 1) ? (rowIdx + 1) / 2 : -(rowIdx / 2);
            for (int wx = first; wx <= bmRange; wx += candidates) {
                const int x = rx + wx;
                float dist[candidates] = {};
                if (packed) {
                    // 参照の二乗和は使い回し、候補の二乗和と内積からSSDを求める。
                    const unsigned limit = min((unsigned)threshold, positions[capacity - 1] >> 17);
                    unsigned sum[8] = {};
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const uint8_t *row = frame + (size_t)max(0, min(ry + wy + j, height - 1)) * pitch;
                        unsigned words[4] = {};
                        if ((pitch & 3) == 0 && x >= 0 && x + 16 <= width) {
#pragma unroll
                            for (int i = 0; i < 4; i++) words[i] = ((const unsigned *)(row + x))[i];
                        } else {
#pragma unroll
                            for (int i = 0; i < 15; i++) {
                                words[i / 4] |= (unsigned)row[max(0, min(x + i, width - 1))] << (8 * (i % 4));
                            }
                        }
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            const unsigned p = __funnelshift_r(words[0], words[1], 8 * c);
                            const unsigned q = __funnelshift_r(words[1], words[2], 8 * c);
                            const unsigned r = __funnelshift_r(words[2], words[3], 8 * c);
                            // 4画素ずれた2候補で中央の4画素の二乗和を共有する。
                            const unsigned mid = bm3dDot(q, q, refSq[j]);
                            const unsigned prod0 = bm3dDot(refWords[j][0], p, bm3dDot(refWords[j][1], q, 0));
                            const unsigned prod1 = bm3dDot(refWords[j][0], q, bm3dDot(refWords[j][1], r, 0));
                            sum[c] += bm3dDot(p, p, mid) - 2 * prod0;
                            sum[c + 4] += bm3dDot(r, r, mid) - 2 * prod1;
                        }
                        if (j <= 1 || j == 3 || j == 5) {
                            const unsigned lo = min(min(sum[0], sum[1]), min(sum[2], sum[3]));
                            const unsigned hi = min(min(sum[4], sum[5]), min(sum[6], sum[7]));
                            if (min(lo, hi) > limit) break;
                        }
                    }
#pragma unroll
                    for (int c = 0; c < 8; c++) dist[c] = (float)sum[c];
                } else {
                    // 部分SSDが全候補で上限を超えたら残りを省略する。
                    const unsigned worst = positions[capacity - 1] >> 17;
                    const float limit = worst < 32767u ? (worst + 1) * step : threshold;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const Type *row = (const Type *)(frame + (size_t)max(0, min(ry + wy + j, height - 1)) * pitch);
                        float pixels[11];
#pragma unroll
                        for (int i = 0; i < 11; i++) pixels[i] = (float)row[max(0, min(x + i, width - 1))];
#pragma unroll
                        for (int i = 0; i < 8; i++) {
                            const float r = j < cacheRows ? ref[j][i]
                                : bm3dReadPixel<Type>((const uint8_t *)src, srcPitch, rx + i, ry + j, width, height);
#pragma unroll
                            for (int c = 0; c < 4; c++) {
                                const float diff = r - pixels[i + c];
                                dist[c] += diff * diff;
                            }
                        }
                        if (fminf(fminf(dist[0], dist[1]), fminf(dist[2], dist[3])) > limit) break;
                    }
                }
#pragma unroll
                for (int c = 0; c < candidates; c++) {
                    const float d = dist[c];
                    if (wx + c < -bmRange || wx + c > bmRange || d > threshold) continue;
                    const unsigned pos = (back << 14) | ((wy + 32) << 7) | (wx + c + 32);
                    const unsigned qd = packed ? (unsigned)d : min(__float2uint_rn(d * scale), 32766u);
                    const unsigned key = (qd << 17) | pos;
                    if (key >= positions[capacity - 1]) continue;
#pragma unroll
                    for (int i = capacity - 1; i > 0; i--) {
                        positions[i] = min(max(key, positions[i - 1]), positions[i]);
                    }
                    positions[0] = min(positions[0], key);
                    count = min(count + 1, groupSize);
                }
            }
        }
    }
    blockCounts[refId] = (uint8_t)count;
#pragma unroll
    for (int i = 0; i < capacity; i++) {
        if (i < count) {
            const unsigned pos = positions[i];
            const int idx = refId * groupSize + i;
            similarCoords[2 * idx] = (short)((int)(pos & 127) - 32);
            similarCoords[2 * idx + 1] = (short)((int)((pos >> 7) & 127) - 32);
            if (similarFrameIdx) similarFrameIdx[idx] = (uint8_t)((pos >> 14) & 7);
        }
    }
}

// 各行の8要素を連続配置すると、行方向の共有メモリアクセスをまとめられる。
__device__ __forceinline__ int bm3dTileIndex(int n, int y, int x) {
    return n * 64 + y * 8 + x;
}

// 行を変換して列に持ち替える。逆変換でも元の行→列の順を保つ。
__device__ __forceinline__ void bm3dTransformTile(float *tile, float v[8], int n, int line, bool inverse, bool valid) {
    // 同じブロックの8スレッドでvalidは共通。無効なブロックも同期には参加する。
    if (valid) {
        if (inverse) bm3dIdct8(v);
        else bm3dDct8(v);
#pragma unroll
        for (int i = 0; i < 8; i++) tile[bm3dTileIndex(n, line, i)] = v[i];
    }
    __syncthreads();
    if (valid) {
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = tile[bm3dTileIndex(n, i, line)];
        if (inverse) bm3dIdct8(v);
        else bm3dDct8(v);
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] *= BM3D_DCT_NORM_2D;
    }
    if (!inverse) {
        // 未使用のブロックもHaarの入力になるため、呼び出し側で初期化したゼロを書き込む。
#pragma unroll
        for (int i = 0; i < 8; i++) tile[bm3dTileIndex(n, i, line)] = v[i];
        __syncthreads();
    }
}

// BasicとWienerの変換と散布を共用する。共有メモリは8枚単位で確保する。
template<typename Type, bool temporal, bool wiener>
__global__ void kernelBm3dFilter(const uint8_t *src, int srcPitch,
    const uint8_t *noisyRing, int noisyRingPitch, int noisyRingSlotStride,
    const float *basic, int basicPitch,
    const float *basicRing, int basicRingPitch, int basicRingSlotStride,
    int ringCursor, int ringRadius, int width, int height,
    const short *similarCoords, const uint8_t *similarFrameIdx, const uint8_t *blockCounts,
    float *accumulator, int accPitch, float *weightMap, int weightPitch,
    int blockStep, int groupSize, float sigmaScaled) {
    extern __shared__ float stack[];
    __shared__ float weights[64];

    const int rx = blockIdx.x * blockStep;
    const int ry = blockIdx.y * blockStep;
    const int refId = blockIdx.y * gridDim.x + blockIdx.x;
    const int count = blockCounts[refId];
    if (count == 0) return;
    const int base = refId * groupSize;
    const int line = threadIdx.x;
    const int n = threadIdx.y;
    const float sigmaSq = sigmaScaled * sigmaScaled;
    float sum = 0.0f;

    // 8枚ずつ2組のタイルを交互に使う。再利用までに別の組の変換で必ず同期する。
    // 17枚以上のWienerで上書きされる組だけ、逆変換まで各スレッドで保持する。
    float first[8], second[8];
    // Haarは8枚単位。最後の組の不足分はゼロで埋め、全員が同期に参加する。
    for (int offset = 0; offset < count; offset += 8) {
        float *tile = stack + (offset % 16) * 64;
        float noise[8] = { 0 };
        float clean[8] = { 0 };
        const bool valid = offset + n < count;
        if (valid) {
            const int idx = base + offset + n;
            const int x = rx + similarCoords[2 * idx];
            const int y = ry + similarCoords[2 * idx + 1] + line;
            const uint8_t *input = src;
            const float *guide = basic;
            int pitch = srcPitch, guidePitch = basicPitch;
            const int back = temporal ? similarFrameIdx[idx] : 0;
            if (back > 0) {
                const int slot = (ringCursor + ringRadius - back) % ringRadius;
                input = noisyRing + (size_t)slot * noisyRingSlotStride;
                pitch = noisyRingPitch;
                if (wiener) {
                    guide = (const float *)((const uint8_t *)basicRing + (size_t)slot * basicRingSlotStride);
                    guidePitch = basicRingPitch;
                }
            }
            // 4バイト境界に揃えた3ワードからDCT用の8画素を取り出す。
            const int left = x & ~3;
            if (sizeof(Type) == 1 && (!wiener || temporal) && (pitch & 3) == 0 && left >= 0 && left + 11 < width) {
                const int py = max(0, min(y, height - 1));
                const unsigned *p = (const unsigned *)(input + (size_t)py * pitch + left);
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    const unsigned data = __funnelshift_r(p[k], p[k + 1], 8 * (x & 3));
#pragma unroll
                    for (int i = 0; i < 4; i++) noise[4 * k + i] = (float)((data >> (8 * i)) & 255);
                }
                if (wiener) {
                    const float *row = (const float *)((const uint8_t *)guide + (size_t)py * guidePitch);
#pragma unroll
                    for (int i = 0; i < 8; i++) clean[i] = row[x + i];
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    noise[i] = bm3dReadPixel<Type>(input, pitch, x + i, y, width, height);
                    if (wiener) clean[i] = bm3dReadPixelF32(guide, guidePitch, x + i, y, width, height);
                }
            }
        }
        bm3dTransformTile(tile, noise, n, line, false, valid);
        // 各スレッドが同一周波数の係数を8枚分受け持つ。
#pragma unroll
        for (int i = 0; i < 8; i++) noise[i] = tile[bm3dTileIndex(i, n, line)];
        if (wiener) {
            // 原画の係数を読み終えてから、同じタイルで推定画像を変換する。
            __syncthreads();
            bm3dTransformTile(tile, clean, n, line, false, valid);
#pragma unroll
            for (int i = 0; i < 8; i++) clean[i] = tile[bm3dTileIndex(i, n, line)];
        }
        float coeff[8], guideCoeff[8];
        bm3dHaar8(noise, coeff);
        if (wiener) bm3dHaar8(clean, guideCoeff);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if (wiener) {
                const float b2 = guideCoeff[i] * guideCoeff[i];
                const float w = b2 * (1.0f / (b2 + sigmaSq));
                sum += w * w;
                coeff[i] *= w;
            } else if (fabsf(coeff[i]) <= 2.7f * sigmaScaled) {
                coeff[i] = 0.0f;
            } else {
                sum += 1.0f;
            }
        }
        bm3dIHaar8(coeff, noise);
        if (wiener && !temporal && groupSize > 16 && offset + 16 < count) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                if (offset == 0) first[i] = noise[i];
                else second[i] = noise[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) tile[bm3dTileIndex(i, n, line)] = noise[i];
        }
    }

    // 重みは8枚ごとに分けず、全ブロックの係数から算出する。
    weights[n * 8 + line] = sum;
    __syncthreads();
    if (n == 0) {
#pragma unroll
        for (int i = 1; i < 8; i++) sum += weights[i * 8 + line];
        weights[line] = sum;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) total += weights[i];
    const float wx = (total > 1e-12f) ? 1.0f / (sigmaSq * total) : 1.0f;
    // Kaiser窓は上下左右と転置で対称。列ごとの重みは4個で足りる。
    float window[4];
#pragma unroll
    for (int i = 0; i < 4; i++) window[i] = wx * (c_bm3dKaiser[min(line, 7 - line)] * c_bm3dKaiser[i]);

    for (int offset = 0; offset < count; offset += 8) {
        float *tile = stack + (offset % 16) * 64;
        if (wiener && !temporal && groupSize > 16 && offset + 16 < count) {
            // 保存分を専用タイルで逆変換する。2組目は前の列読み出し完了を待つ。
            tile = stack + 16 * 64;
            if (offset != 0) __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; i++) tile[bm3dTileIndex(i, n, line)] = (offset == 0) ? first[i] : second[i];
            __syncthreads();
        }
        const int idx = base + offset + n;
        bool active = offset + n < count;
        // 過去のブロックは係数と重みにだけ寄与し、現在フレームへの散布には使わない。
        if (temporal) active = active && similarFrameIdx[idx] == 0;
        float v[8];
        if (active) {
#pragma unroll
            for (int i = 0; i < 8; i++) v[i] = tile[bm3dTileIndex(n, line, i)];
        }
        bm3dTransformTile(tile, v, n, line, true, active);
        if (!active) continue;
        const int x = rx + similarCoords[2 * idx] + line;
        const int y = ry + similarCoords[2 * idx + 1];
        // 同じ座標のブロックは重みだけを先に集約し、窓の適用は正規化時に行う。
        // 左端の画素が画面外でも、ブロックの一部が画面に入れば集約対象になる。
        if (line == 0 && x >= -7 && x < width && y >= -7 && y < height) {
            float *row = (float *)((uint8_t *)weightMap + (size_t)(y + 7) * weightPitch);
            atomicAdd(&row[x + 7], wx);
        }
        if (x < 0 || x >= width) continue;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int py = y + i;
            if (py < 0 || py >= height) continue;
            float *accRow = (float *)((uint8_t *)accumulator + (size_t)py * accPitch);
            const float pixW = window[min(i, 7 - i)];
            atomicAdd(&accRow[x], v[i] * pixW);
        }
    }
}

__device__ __forceinline__ float bm3dWeight(const float *map, int pitch, int width, int height) {
    // 32×8画素に必要な重みを周辺7画素まで共同で読み込む。
    __shared__ float tile[15][39];
    const int bx = blockIdx.x * 32, by = blockIdx.y * 8;
    for (int j = threadIdx.y; j < 15; j += 8) {
        for (int i = threadIdx.x; i < 39; i += 32) {
            tile[j][i] = bx + i < width + 7 && by + j < height + 7
                ? ((const float *)((const uint8_t *)map + (size_t)(by + j) * pitch))[bx + i] : 0.0f;
        }
    }
    __syncthreads();
    const int x = threadIdx.x, y = threadIdx.y;
    // 散布時と同じ1次元の窓を使い、左右対称な係数を共有して横・縦の順に畳み込む。
    __shared__ float horizontal[15][32];
    for (int j = y; j < 15; j += 8) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            sum += c_bm3dKaiser[i] * (tile[j][x + i] + tile[j][x + 7 - i]);
        }
        horizontal[j][x] = sum;
    }
    __syncthreads();
    float weight = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        weight += c_bm3dKaiser[i] * (horizontal[y + i][x] + horizontal[y + 7 - i][x]);
    }
    return weight;
}

// 読み込み中の重みは隣のブロックからも参照されるため、次の段で使う別の面を消去する。
__device__ __forceinline__ void bm3dClearWeights(float *map, int pitch, int width, int height, int x, int y) {
    for (int j = y; j < height + BM3D_BLOCK_SIZE; j += height) {
        auto row = (float *)((uint8_t *)map + (size_t)j * pitch);
        for (int i = x; i < width + BM3D_BLOCK_SIZE; i += width) row[i] = 0.0f;
    }
}

template<typename Type>
__global__ void kernelBm3dNormalizeF32(float *dst, int dstPitch, uint8_t *guide, const uint8_t *src, int srcPitch,
    int width, int height, float *accumulator, int accPitch, const float *weightMap, float *clearMap, int weightPitch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const float weight = bm3dWeight(weightMap, weightPitch, width, height);
    if (x >= width || y >= height) return;
    float *accRow = (float *)((uint8_t *)accumulator + (size_t)y * accPitch);
    float *dstRow = (float *)((uint8_t *)dst + (size_t)y * dstPitch);
    dstRow[x] = (weight <= 0.0f) ? (float)((const Type *)(src + (size_t)y * srcPitch))[x] : accRow[x] / weight;
    if (guide) guide[(size_t)y * width + x] = (uint8_t)(fminf(fmaxf(dstRow[x], 0.0f), 255.0f) + 0.5f);
    accRow[x] = 0.0f;
    bm3dClearWeights(clearMap, weightPitch, width, height, x, y);
}

template<typename Type>
__global__ void kernelBm3dNormalize(uint8_t *dst, int dstPitch, const uint8_t *src, int srcPitch,
    int width, int height, float *accumulator, int accPitch, const float *weightMap, float *clearMap, int weightPitch,
    float pixelMax) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const float weight = bm3dWeight(weightMap, weightPitch, width, height);
    if (x >= width || y >= height) return;
    float *accRow = (float *)((uint8_t *)accumulator + (size_t)y * accPitch);
    Type *dstRow = (Type *)(dst + (size_t)y * dstPitch);
    if (weight <= 0.0f) {
        dstRow[x] = ((const Type *)(src + (size_t)y * srcPitch))[x];
    } else {
        dstRow[x] = (Type)(fminf(fmaxf(accRow[x] / weight, 0.0f), pixelMax) + 0.5f);
    }
    accRow[x] = 0.0f;
    bm3dClearWeights(clearMap, weightPitch, width, height, x, y);
}

template<typename Type, bool temporal>
static RGY_ERR bm3dProcessPlaneCuda(RGYFrameInfo *output, const RGYFrameInfo *input,
    short *similarCoords, uint8_t *similarFrameIdx, uint8_t *blockCounts,
    float *accumulator, int accPitch, float *weightMap, float *weightMap2, int weightPitch, float *basic, int basicPitch,
    const uint8_t *noisyRing, int noisyRingPitch, const float *basicRing, int basicRingPitch,
    int ringCursor, int ringRadius, int ringFilled,
    int blockStep, int groupSize, int bmRange, float sigmaScaled, int distThreshold, int bitDepth,
    cudaStream_t stream) {
    const int width = input->width;
    const int height = input->height;
    const int refCountX = divCeil(width, blockStep);
    const int refCountY = divCeil(height, blockStep);
    const int noisySlotStride = noisyRingPitch * height;
    const int basicSlotStride = basicRingPitch * height;
    const dim3 blockRef(8, 8);
    const dim3 gridRef(divCeil(refCountX, (int)blockRef.x), divCeil(refCountY, (int)blockRef.y));
    const dim3 gridFilter(refCountX, refCountY);
    const int basicSize = min(groupSize, BM3D_MAX_GROUP_SIZE_BASIC);
    const auto stackBytes = [](int count) { return (size_t)divCeil(count, 8) * 8 * 64 * sizeof(float); };
    const dim3 blockPixel(32, 8);
    const dim3 gridPixel(divCeil(width, (int)blockPixel.x), divCeil(height, (int)blockPixel.y));
    cudaError_t cudaerr;
    const auto match = [&](auto kernel, auto src, int pitch, auto ring, int ringPitch, int stride, int count, float threshold) {
        kernel<<<gridRef, blockRef, 0, stream>>>(src, pitch, ring, ringPitch, stride,
            ringCursor, ringRadius, ringFilled, width, height, refCountX, refCountY,
            similarCoords, similarFrameIdx, blockCounts, blockStep, bmRange, count, threshold);
    };
    match(basicSize <= 8 ? kernelBm3dMatch<Type, 8> : kernelBm3dMatch<Type, 16>,
        (const Type *)input->ptr[0], input->pitch[0], (const Type *)noisyRing, noisyRingPitch, noisySlotStride, basicSize, (float)distThreshold);
    if ((cudaerr = cudaGetLastError()) != cudaSuccess) return err_to_rgy(cudaerr);
    kernelBm3dFilter<Type, temporal, false><<<gridFilter, blockRef, stackBytes(basicSize), stream>>>(
        input->ptr[0], input->pitch[0], noisyRing, noisyRingPitch, noisySlotStride,
        nullptr, 0, nullptr, 0, 0, ringCursor, ringRadius, width, height,
        similarCoords, similarFrameIdx, blockCounts, accumulator, accPitch, weightMap, weightPitch,
        blockStep, basicSize, sigmaScaled);
    if ((cudaerr = cudaGetLastError()) != cudaSuccess) return err_to_rgy(cudaerr);
    // 浮動小数点の基本推定値に探索用8bitガイドを続けて配置する。
    auto guide = sizeof(Type) == 1 ? (uint8_t *)basic + (size_t)basicPitch * height : nullptr;
    kernelBm3dNormalizeF32<Type><<<gridPixel, blockPixel, 0, stream>>>(
        basic, basicPitch, guide, input->ptr[0], input->pitch[0], width, height,
        accumulator, accPitch, weightMap, weightMap2, weightPitch);
    if ((cudaerr = cudaGetLastError()) != cudaSuccess) return err_to_rgy(cudaerr);
    if constexpr (sizeof(Type) == 1) {
        const auto pastGuide = basicRing ? (const uint8_t *)basicRing + (size_t)basicSlotStride * ringRadius : nullptr;
        match(groupSize <= 8 ? kernelBm3dMatch<uint8_t, 8> : groupSize <= 16 ? kernelBm3dMatch<uint8_t, 16> : kernelBm3dMatch<uint8_t, 32>,
            guide, width, pastGuide, width, width * height, groupSize, (float)distThreshold / 6.25f);
    } else {
        match(groupSize <= 8 ? kernelBm3dMatch<float, 8> : groupSize <= 16 ? kernelBm3dMatch<float, 16> : kernelBm3dMatch<float, 32>,
            basic, basicPitch, basicRing, basicRingPitch, basicSlotStride, groupSize, (float)distThreshold / 6.25f);
    }
    if ((cudaerr = cudaGetLastError()) != cudaSuccess) return err_to_rgy(cudaerr);
    kernelBm3dFilter<Type, temporal, true><<<gridFilter, blockRef, stackBytes(min(groupSize, 24)), stream>>>(
        input->ptr[0], input->pitch[0], noisyRing, noisyRingPitch, noisySlotStride,
        basic, basicPitch, basicRing, basicRingPitch, basicSlotStride,
        ringCursor, ringRadius, width, height,
        similarCoords, similarFrameIdx, blockCounts, accumulator, accPitch, weightMap2, weightPitch,
        blockStep, groupSize, sigmaScaled);
    if ((cudaerr = cudaGetLastError()) != cudaSuccess) return err_to_rgy(cudaerr);
    kernelBm3dNormalize<Type><<<gridPixel, blockPixel, 0, stream>>>(
        output->ptr[0], output->pitch[0], input->ptr[0], input->pitch[0], width, height,
        accumulator, accPitch, weightMap2, weightMap, weightPitch, (float)((1 << bitDepth) - 1));
    return err_to_rgy(cudaGetLastError());
}

NVEncFilterDenoiseBm3d::NVEncFilterDenoiseBm3d() :
    m_bufSimilarCoords(), m_bufBlockCounts(),
    m_bufAccumulator(), m_bufWeightMap(), m_bufBasicEstimate(), m_bufSimilarFrameIdx(),
    m_pastNoisyRing(), m_pastBasicRing(),
    m_ringW({ 0, 0, 0 }), m_ringH({ 0, 0, 0 }),
    m_ringNoisyPitch({ 0, 0, 0 }), m_ringBasicPitch({ 0, 0, 0 }),
    m_ringRadius(0), m_ringSlotCursor(0), m_ringFilled(0),
    m_scratchW(0), m_scratchH(0), m_scratchBlockStep(0), m_scratchGroupSize(0),
    m_accPitch(0), m_wmapPitch(0), m_basicPitch(0) {
    m_name = _T("bm3d");
}

NVEncFilterDenoiseBm3d::~NVEncFilterDenoiseBm3d() {
    close();
}

void NVEncFilterDenoiseBm3d::resetTemporalState() {
    m_ringSlotCursor = 0;
    m_ringFilled = 0;
}

RGY_ERR NVEncFilterDenoiseBm3d::ensureScratch(int width, int height, cudaStream_t stream) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamDenoiseBm3d>(m_param);
    if (!prm) return RGY_ERR_INVALID_PARAM;
    const int blockStep = std::min(prm->bm3d.block_step, BM3D_BLOCK_SIZE);
    const int groupSize = std::min(prm->bm3d.group_size, BM3D_MAX_GROUP_SIZE_WIENER);
    const int weightPad = BM3D_BLOCK_SIZE;
    const bool sameLayout = blockStep == m_scratchBlockStep && groupSize == m_scratchGroupSize;
    if (m_bufSimilarCoords && m_bufBlockCounts && m_bufAccumulator && m_bufWeightMap && m_bufBasicEstimate
        && (m_ringRadius == 0 || m_bufSimilarFrameIdx)
        && width <= m_scratchW && height <= m_scratchH && sameLayout) {
        m_accPitch = width * (int)sizeof(float);
        m_wmapPitch = (width + weightPad) * (int)sizeof(float);
        m_basicPitch = width * (int)sizeof(float);
        return RGY_ERR_NONE;
    }
    // 色差面へ移っても最大確保寸法を維持し、フレーム内の再確保を避ける。
    const int allocWidth = sameLayout ? std::max(width, m_scratchW) : width;
    const int allocHeight = sameLayout ? std::max(height, m_scratchH) : height;
    const size_t refCount = (size_t)divCeil(allocWidth, blockStep) * divCeil(allocHeight, blockStep);
    const size_t coordBytes = refCount * (size_t)groupSize * 2 * sizeof(int16_t);
    const size_t countBytes = refCount * sizeof(uint8_t);
    const size_t floatBytes = (size_t)allocWidth * allocHeight * sizeof(float);
    auto allocBuffer = [](size_t bytes) -> std::unique_ptr<CUMemBuf> {
        auto buffer = std::make_unique<CUMemBuf>(bytes);
        return (buffer->alloc() == RGY_ERR_NONE) ? std::move(buffer) : nullptr;
    };
    auto similarCoords = allocBuffer(coordBytes);
    auto blockCounts = allocBuffer(countBytes);
    auto accumulator = allocBuffer(floatBytes);
    auto weightMap = allocBuffer(2 * (size_t)(allocWidth + weightPad) * (allocHeight + weightPad) * sizeof(float));
    auto basicEstimate = allocBuffer(floatBytes + (RGY_CSP_BIT_DEPTH[prm->frameOut.csp] == 8 ? (size_t)allocWidth * allocHeight : 0));
    auto similarFrameIdx = (m_ringRadius > 0)
        ? allocBuffer(refCount * BM3D_MAX_GROUP_SIZE_TEMPORAL * sizeof(uint8_t))
        : nullptr;
    if (!similarCoords || !blockCounts || !accumulator || !weightMap || !basicEstimate
        || (m_ringRadius > 0 && !similarFrameIdx)) {
        AddMessage(RGY_LOG_ERROR, _T("BM3D用作業バッファの確保に失敗しました。\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    // 以降は各段の正規化が次の面を消去する。プレーン切替時も2面の境界は動かさない。
    auto err = cudaMemsetAsync(accumulator->ptr, 0, floatBytes, stream);
    if (err != cudaSuccess) return err_to_rgy(err);
    err = cudaMemsetAsync(weightMap->ptr, 0, weightMap->nSize / 2, stream);
    if (err != cudaSuccess) return err_to_rgy(err);
    m_bufSimilarCoords = std::move(similarCoords);
    m_bufBlockCounts = std::move(blockCounts);
    m_bufAccumulator = std::move(accumulator);
    m_bufWeightMap = std::move(weightMap);
    m_bufBasicEstimate = std::move(basicEstimate);
    m_bufSimilarFrameIdx = std::move(similarFrameIdx);
    m_scratchW = allocWidth;
    m_scratchH = allocHeight;
    m_scratchBlockStep = blockStep;
    m_scratchGroupSize = groupSize;
    m_accPitch = width * (int)sizeof(float);
    m_wmapPitch = (width + weightPad) * (int)sizeof(float);
    m_basicPitch = width * (int)sizeof(float);
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterDenoiseBm3d::ensureRingBuffers(int planeIdx, int width, int height) {
    if (planeIdx < 0 || planeIdx >= 3) return RGY_ERR_INVALID_PARAM;
    if (m_ringRadius <= 0) return RGY_ERR_NONE;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamDenoiseBm3d>(m_param);
    if (!prm) return RGY_ERR_INVALID_PARAM;
    const int bytesPerSample = (RGY_CSP_BIT_DEPTH[prm->frameOut.csp] > 8) ? 2 : 1;
    const int noisyPitch = width * bytesPerSample;
    const int basicPitch = width * (int)sizeof(float);
    if (m_pastNoisyRing[planeIdx] && m_pastBasicRing[planeIdx]
        && m_ringW[planeIdx] == width && m_ringH[planeIdx] == height
        && m_ringNoisyPitch[planeIdx] == noisyPitch && m_ringBasicPitch[planeIdx] == basicPitch) {
        return RGY_ERR_NONE;
    }
    auto noisy = std::make_unique<CUMemBuf>((size_t)noisyPitch * height * m_ringRadius);
    auto basic = std::make_unique<CUMemBuf>((size_t)(basicPitch + (bytesPerSample == 1 ? width : 0)) * height * m_ringRadius);
    if (noisy->alloc() != RGY_ERR_NONE || basic->alloc() != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("BM3D時間方向履歴バッファの確保に失敗しました (plane %d)。\n"), planeIdx);
        return RGY_ERR_MEMORY_ALLOC;
    }
    m_pastNoisyRing[planeIdx] = std::move(noisy);
    m_pastBasicRing[planeIdx] = std::move(basic);
    m_ringW[planeIdx] = width;
    m_ringH[planeIdx] = height;
    m_ringNoisyPitch[planeIdx] = noisyPitch;
    m_ringBasicPitch[planeIdx] = basicPitch;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterDenoiseBm3d::pushNoisyToRing(int planeIdx, const RGYFrameInfo *input, cudaStream_t stream) {
    if (m_ringRadius <= 0 || !m_pastNoisyRing[planeIdx]) return RGY_ERR_NONE;
    const int slot = m_ringSlotCursor;
    uint8_t *dst = (uint8_t *)m_pastNoisyRing[planeIdx]->ptr
        + (size_t)slot * m_ringNoisyPitch[planeIdx] * input->height;
    const size_t rowBytes = (size_t)input->width * ((RGY_CSP_BIT_DEPTH[m_param->frameOut.csp] > 8) ? 2 : 1);
    return err_to_rgy(cudaMemcpy2DAsync(dst, m_ringNoisyPitch[planeIdx],
        input->ptr[0], input->pitch[0], rowBytes, input->height, cudaMemcpyDeviceToDevice, stream));
}

RGY_ERR NVEncFilterDenoiseBm3d::pushBasicToRing(int planeIdx, cudaStream_t stream) {
    if (m_ringRadius <= 0 || !m_pastBasicRing[planeIdx] || !m_bufBasicEstimate) return RGY_ERR_NONE;
    const int slot = m_ringSlotCursor;
    uint8_t *dst = (uint8_t *)m_pastBasicRing[planeIdx]->ptr
        + (size_t)slot * m_ringBasicPitch[planeIdx] * m_ringH[planeIdx];
    const size_t bytes = (size_t)m_ringBasicPitch[planeIdx] * m_ringH[planeIdx];
    auto err = cudaMemcpyAsync(dst, m_bufBasicEstimate->ptr, bytes, cudaMemcpyDeviceToDevice, stream);
    if (err == cudaSuccess && RGY_CSP_BIT_DEPTH[m_param->frameOut.csp] == 8) {
        const size_t pixels = (size_t)m_ringW[planeIdx] * m_ringH[planeIdx];
        auto pastGuide = (uint8_t *)m_pastBasicRing[planeIdx]->ptr + bytes * m_ringRadius;
        err = cudaMemcpyAsync(pastGuide + pixels * slot, (uint8_t *)m_bufBasicEstimate->ptr + bytes, pixels, cudaMemcpyDeviceToDevice, stream);
    }
    return err_to_rgy(err);
}

RGY_ERR NVEncFilterDenoiseBm3d::procPlane(int planeIdx, RGYFrameInfo *output, const RGYFrameInfo *input, cudaStream_t stream) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamDenoiseBm3d>(m_param);
    if (!prm) return RGY_ERR_INVALID_PARAM;
    auto sts = ensureScratch(input->width, input->height, stream);
    if (sts != RGY_ERR_NONE) return sts;
    const bool temporal = m_ringRadius > 0;
    if (temporal) {
        sts = ensureRingBuffers(planeIdx, input->width, input->height);
        if (sts != RGY_ERR_NONE) return sts;
    }
    auto weightMap2 = (float *)((uint8_t *)m_bufWeightMap->ptr + m_bufWeightMap->nSize / 2);
    const int bitDepth = RGY_CSP_BIT_DEPTH[prm->frameOut.csp];
    const float pixelScale = (float)(1 << (bitDepth - 8));
    const float sigmaScaled = prm->bm3d.sigma * pixelScale;
    const int distThreshold = (int)(2500.0f * pixelScale * pixelScale);
    const int groupSize = temporal
        ? std::min(prm->bm3d.group_size, BM3D_MAX_GROUP_SIZE_TEMPORAL)
        : std::min(prm->bm3d.group_size, BM3D_MAX_GROUP_SIZE_WIENER);
    const uint8_t *noisyRing = temporal ? (const uint8_t *)m_pastNoisyRing[planeIdx]->ptr : nullptr;
    const float *basicRing = temporal ? (const float *)m_pastBasicRing[planeIdx]->ptr : nullptr;
    const int noisyPitch = temporal ? m_ringNoisyPitch[planeIdx] : 0;
    const int basicRingPitch = temporal ? m_ringBasicPitch[planeIdx] : 0;
    if (bitDepth > 8) {
        if (temporal) {
            sts = bm3dProcessPlaneCuda<uint16_t, true>(output, input,
                (short *)m_bufSimilarCoords->ptr, (uint8_t *)m_bufSimilarFrameIdx->ptr, (uint8_t *)m_bufBlockCounts->ptr,
                (float *)m_bufAccumulator->ptr, m_accPitch, (float *)m_bufWeightMap->ptr, weightMap2, m_wmapPitch,
                (float *)m_bufBasicEstimate->ptr, m_basicPitch,
                noisyRing, noisyPitch, basicRing, basicRingPitch, m_ringSlotCursor, m_ringRadius, m_ringFilled,
                m_scratchBlockStep, groupSize, prm->bm3d.bm_range, sigmaScaled, distThreshold, bitDepth, stream);
        } else {
            sts = bm3dProcessPlaneCuda<uint16_t, false>(output, input,
                (short *)m_bufSimilarCoords->ptr, nullptr, (uint8_t *)m_bufBlockCounts->ptr,
                (float *)m_bufAccumulator->ptr, m_accPitch, (float *)m_bufWeightMap->ptr, weightMap2, m_wmapPitch,
                (float *)m_bufBasicEstimate->ptr, m_basicPitch,
                nullptr, 0, nullptr, 0, 0, 0, 0,
                m_scratchBlockStep, groupSize, prm->bm3d.bm_range, sigmaScaled, distThreshold, bitDepth, stream);
        }
    } else {
        if (temporal) {
            sts = bm3dProcessPlaneCuda<uint8_t, true>(output, input,
                (short *)m_bufSimilarCoords->ptr, (uint8_t *)m_bufSimilarFrameIdx->ptr, (uint8_t *)m_bufBlockCounts->ptr,
                (float *)m_bufAccumulator->ptr, m_accPitch, (float *)m_bufWeightMap->ptr, weightMap2, m_wmapPitch,
                (float *)m_bufBasicEstimate->ptr, m_basicPitch,
                noisyRing, noisyPitch, basicRing, basicRingPitch, m_ringSlotCursor, m_ringRadius, m_ringFilled,
                m_scratchBlockStep, groupSize, prm->bm3d.bm_range, sigmaScaled, distThreshold, bitDepth, stream);
        } else {
            sts = bm3dProcessPlaneCuda<uint8_t, false>(output, input,
                (short *)m_bufSimilarCoords->ptr, nullptr, (uint8_t *)m_bufBlockCounts->ptr,
                (float *)m_bufAccumulator->ptr, m_accPitch, (float *)m_bufWeightMap->ptr, weightMap2, m_wmapPitch,
                (float *)m_bufBasicEstimate->ptr, m_basicPitch,
                nullptr, 0, nullptr, 0, 0, 0, 0,
                m_scratchBlockStep, groupSize, prm->bm3d.bm_range, sigmaScaled, distThreshold, bitDepth, stream);
        }
    }
    return sts;
}

RGY_ERR NVEncFilterDenoiseBm3d::init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamDenoiseBm3d>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("パラメータ型が不正です。\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->frameOut.height <= 0 || prm->frameOut.width <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("解像度が不正です。\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const int planeCount = RGY_CSP_PLANES[prm->frameOut.csp];
    if ((RGY_CSP_DATA_TYPE[prm->frameOut.csp] != RGY_DATA_TYPE_U8
            && RGY_CSP_DATA_TYPE[prm->frameOut.csp] != RGY_DATA_TYPE_U16)
        || (planeCount != 1 && planeCount != 3)
        || rgy_chromafmt_is_rgb(RGY_CSP_CHROMA_FORMAT[prm->frameOut.csp])) {
        AddMessage(RGY_LOG_ERROR, _T("BM3Dは内部形式が8bitまたは16bitのplanar YUVにのみ対応しています: %s。\n"),
            RGY_CSP_NAMES[prm->frameOut.csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    if (!std::isfinite(prm->bm3d.sigma)) {
        AddMessage(RGY_LOG_ERROR, _T("sigmaには有限値を指定してください。\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->bm3d.sigma != 0.0f && (prm->bm3d.sigma < 0.5f || prm->bm3d.sigma > 100.0f)) {
        prm->bm3d.sigma = clamp(prm->bm3d.sigma, 0.5f, 100.0f);
        AddMessage(RGY_LOG_WARN, _T("sigmaを%.2f～%.2fの範囲に補正しました。\n"), 0.5f, 100.0f);
    }
    if (prm->bm3d.block_step < 1 || prm->bm3d.block_step > BM3D_BLOCK_SIZE) {
        prm->bm3d.block_step = clamp(prm->bm3d.block_step, 1, BM3D_BLOCK_SIZE);
        AddMessage(RGY_LOG_WARN, _T("block_stepを%d～%dの範囲に補正しました。\n"), 1, BM3D_BLOCK_SIZE);
    }
    if (prm->bm3d.group_size < 1 || prm->bm3d.group_size > BM3D_MAX_GROUP_SIZE_WIENER) {
        prm->bm3d.group_size = clamp(prm->bm3d.group_size, 1, BM3D_MAX_GROUP_SIZE_WIENER);
        AddMessage(RGY_LOG_WARN, _T("group_sizeを%d～%dの範囲に補正しました。\n"), 1, BM3D_MAX_GROUP_SIZE_WIENER);
    }
    if (prm->bm3d.bm_range < 1 || prm->bm3d.bm_range > 32) {
        prm->bm3d.bm_range = clamp(prm->bm3d.bm_range, 1, 32);
        AddMessage(RGY_LOG_WARN, _T("bm_rangeを%d～%dの範囲に補正しました。\n"), 1, 32);
    }
    if (prm->bm3d.radius < 0 || prm->bm3d.radius > 4) {
        prm->bm3d.radius = clamp(prm->bm3d.radius, 0, 4);
        AddMessage(RGY_LOG_WARN, _T("radiusを%d～%dの範囲に補正しました。\n"), 0, 4);
    }
    if (prm->bm3d.radius > 0 && prm->bm3d.group_size > BM3D_MAX_GROUP_SIZE_TEMPORAL) {
        AddMessage(RGY_LOG_WARN, _T("時間方向BM3Dではgroup_sizeを%dに補正します。\n"), BM3D_MAX_GROUP_SIZE_TEMPORAL);
        prm->bm3d.group_size = BM3D_MAX_GROUP_SIZE_TEMPORAL;
    }

    auto prev = std::dynamic_pointer_cast<NVEncFilterParamDenoiseBm3d>(m_param);
    const bool resetRing = !prev
        || prev->bm3d.radius != prm->bm3d.radius
        || prev->bm3d.chroma != prm->bm3d.chroma
        || cmpFrameInfoCspResolution(&prev->frameOut, &prm->frameOut);
    if (resetRing) {
        for (int plane = 0; plane < 3; plane++) {
            m_pastNoisyRing[plane].reset();
            m_pastBasicRing[plane].reset();
            m_ringW[plane] = 0;
            m_ringH[plane] = 0;
            m_ringNoisyPitch[plane] = 0;
            m_ringBasicPitch[plane] = 0;
        }
        resetTemporalState();
    }
    m_ringRadius = prm->bm3d.radius;
    if (prev && (RGY_CSP_BIT_DEPTH[prev->frameOut.csp] != RGY_CSP_BIT_DEPTH[prm->frameOut.csp]
        || prev->bm3d.block_step != prm->bm3d.block_step
        || prev->bm3d.group_size != prm->bm3d.group_size
        || prev->bm3d.radius != prm->bm3d.radius)) {
        m_bufSimilarCoords.reset();
        m_bufBlockCounts.reset();
        m_bufAccumulator.reset();
        m_bufWeightMap.reset();
        m_bufBasicEstimate.reset();
        m_bufSimilarFrameIdx.reset();
        m_scratchW = 0;
        m_scratchH = 0;
        m_scratchBlockStep = 0;
        m_scratchGroupSize = 0;
    }
    auto sts = AllocFrameBuf(prm->frameOut, 1);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("出力フレームの確保に失敗しました: %s。\n"), get_err_mes(sts));
        return sts;
    }
    for (int plane = 0; plane < RGY_CSP_PLANES[m_frameBuf[0]->frame.csp]; plane++) {
        prm->frameOut.pitch[plane] = m_frameBuf[0]->frame.pitch[plane];
    }
    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterDenoiseBm3d::run_filter(const RGYFrameInfo *pInputFrame,
    RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) {
    if (pInputFrame->ptr[0] == nullptr) {
        *pOutputFrameNum = 0;
        ppOutputFrames[0] = nullptr;
        return RGY_ERR_NONE;
    }
    *pOutputFrameNum = 1;
    if (ppOutputFrames[0] == nullptr) {
        ppOutputFrames[0] = &m_frameBuf[m_nFrameIdx]->frame;
        m_nFrameIdx = (m_nFrameIdx + 1) % m_frameBuf.size();
    }
    ppOutputFrames[0]->picstruct = pInputFrame->picstruct;
    if (getCudaMemcpyKind(pInputFrame->mem_type, ppOutputFrames[0]->mem_type) != cudaMemcpyDeviceToDevice) {
        AddMessage(RGY_LOG_ERROR, _T("BM3DはGPUメモリ上のフレームのみ対応しています。\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (m_param->frameOut.csp != m_param->frameIn.csp) {
        AddMessage(RGY_LOG_ERROR, _T("入出力の色空間が一致しません。\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamDenoiseBm3d>(m_param);
    if (!prm) return RGY_ERR_INVALID_PARAM;
    if (prm->bm3d.sigma == 0.0f) {
        return copyFrameAsync(ppOutputFrames[0], pInputFrame, stream);
    }
    const int planeCount = RGY_CSP_PLANES[pInputFrame->csp];
    for (int plane = 0; plane < planeCount; plane++) {
        auto outputPlane = getPlane(ppOutputFrames[0], (RGY_PLANE)plane);
        auto inputPlane = getPlane(pInputFrame, (RGY_PLANE)plane);
        RGY_ERR sts = RGY_ERR_NONE;
        if (plane == 0 || prm->bm3d.chroma) {
            sts = procPlane(plane, &outputPlane, &inputPlane, stream);
            if (sts == RGY_ERR_NONE && m_ringRadius > 0) {
                sts = pushNoisyToRing(plane, &inputPlane, stream);
            }
            if (sts == RGY_ERR_NONE && m_ringRadius > 0) {
                sts = pushBasicToRing(plane, stream);
            }
        } else {
            sts = copyPlaneAsync(&outputPlane, &inputPlane, stream);
        }
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("BM3D処理に失敗しました (%s, plane %d): %s。\n"),
                RGY_CSP_NAMES[pInputFrame->csp], plane, get_err_mes(sts));
            return sts;
        }
    }
    if (m_ringRadius > 0) {
        m_ringSlotCursor = (m_ringSlotCursor + 1) % m_ringRadius;
        m_ringFilled = std::min(m_ringFilled + 1, m_ringRadius);
    }
    return RGY_ERR_NONE;
}

void NVEncFilterDenoiseBm3d::close() {
    m_frameBuf.clear();
    m_bufSimilarCoords.reset();
    m_bufBlockCounts.reset();
    m_bufAccumulator.reset();
    m_bufWeightMap.reset();
    m_bufBasicEstimate.reset();
    m_bufSimilarFrameIdx.reset();
    for (int plane = 0; plane < 3; plane++) {
        m_pastNoisyRing[plane].reset();
        m_pastBasicRing[plane].reset();
        m_ringW[plane] = 0;
        m_ringH[plane] = 0;
        m_ringNoisyPitch[plane] = 0;
        m_ringBasicPitch[plane] = 0;
    }
    m_ringRadius = 0;
    resetTemporalState();
    m_scratchW = 0;
    m_scratchH = 0;
    m_scratchBlockStep = 0;
    m_scratchGroupSize = 0;
    m_accPitch = 0;
    m_wmapPitch = 0;
    m_basicPitch = 0;
}
