// -----------------------------------------------------------------------------------------
// NVEnc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2014-2026 rigaya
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
#include "convert_csp.h"
#include "NVEncFilterMosquitoNR.h"
#include "rgy_prm.h"
#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)
#include "rgy_cuda_util_kernel.h"

static const int MOSQUITONR_BLOCK_X = 32;
static const int MOSQUITONR_BLOCK_Y = 8;

// 内側の2点と外側の1点を片側ずつ指定する。反対側は中心に対して点対称。
// 基本方向では内側の2点を重ね、中間方向と同じ式で近傍の重みを計算する。
__constant__ int2 mosquitonr_inner_first[8] = {
    { -1, 0 }, { -1, -1 }, { 0, -1 }, { 1, -1 }, { -1, -1 }, { -1, -1 }, { 1, -1 }, { 1, -1 }
};
__constant__ int2 mosquitonr_inner_second[8] = {
    { -1, 0 }, { -1, -1 }, { 0, -1 }, { 1, -1 }, { -1, 0 }, { 0, -1 }, { 0, -1 }, { 1, 0 }
};
__constant__ int2 mosquitonr_outer_offset[8] = {
    { -2, 0 }, { -2, -2 }, { 0, -2 }, { 2, -2 }, { -2, -1 }, { -1, -2 }, { 1, -2 }, { 2, -1 }
};

// 中間係数へのポインタ束。実体は NVEncFilterMosquitoNR の CUMemBuf が持つ。
struct MosquitonRTempPtr {
    int *smoothed;
    int *originalVerticalLow;
    int *smoothedVerticalLow;
    int *smoothedVerticalHigh;
    int *mixedLow;
    int *horizontalHigh;
    int *restoredVerticalLow;
};

__device__ __forceinline__ int mosquitonr_reflect_index(const int pos, const int length) {
    return pos < 0 ? -pos : pos >= length ? 2 * length - 2 - pos : pos;
}

template<typename Type>
__device__ __forceinline__ int mosquitonr_read_sample(const uint8_t *src, const int pitch, const int2 pos, const int width, const int height) {
    // 端の不完全なタイルでは、反射範囲を超えた未使用部分も安全な座標から読む。
    const int x = mosquitonr_reflect_index(min(pos.x, width + 1), width);
    const int y = mosquitonr_reflect_index(min(pos.y, height + 1), height);
    const Type *row = (const Type *)(src + y * pitch);
    return (int)row[x] << 4;
}

template<typename Type, int bit_depth>
__device__ __forceinline__ void mosquitonr_write_sample(uint8_t *dst, const int pitch, const int2 pos, const int value) {
    Type *row = (Type *)(dst + pos.y * pitch);
    row[pos.x] = (Type)clamp((value + 8) >> 4, 0, (1 << bit_depth) - 1);
}

// 平滑化。タイル単位で共有メモリに周囲2画素を読んでから方向探索する。
template<typename Type, int bit_depth, int radius>
__global__ void kernel_mosquitonr_smooth(
    const uint8_t *__restrict__ pSrc, const int src_pitch, const int width, const int height,
    const int strength, const int direct_output,
    uint8_t *__restrict__ pDst, const int dst_pitch, int *__restrict__ pSmoothed) {
    const int2 pos = make_int2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    // タイルの左上は、そのタイル内の任意のスレッドから同じ値になる。出力範囲外も余白2画素を読む。
    const int2 origin = make_int2(pos.x - (tx + 2), pos.y - (ty + 2));
    __shared__ int tile[MOSQUITONR_BLOCK_Y + 4][MOSQUITONR_BLOCK_X + 4];

    // 端では出力範囲外のスレッドも周囲2画素の読み込みと同期に参加する。
    for (int y = ty; y < MOSQUITONR_BLOCK_Y + 4; y += MOSQUITONR_BLOCK_Y) {
        for (int x = tx; x < MOSQUITONR_BLOCK_X + 4; x += MOSQUITONR_BLOCK_X) {
            tile[y][x] = mosquitonr_read_sample<Type>(pSrc, src_pitch,
                make_int2(origin.x + x, origin.y + y), width, height);
        }
    }
    __syncthreads();
    if (pos.x >= width || pos.y >= height) return;

    const int x = tx + 2;
    const int y = ty + 2;
    const int center = tile[y][x];
    int best_score = INT_MAX;
    int best_weight = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int2 first = mosquitonr_inner_first[i];
        const int2 second = mosquitonr_inner_second[i];
        const int left = tile[y + first.y][x + first.x] + tile[y + second.y][x + second.x];
        const int right = tile[y - first.y][x - first.x] + tile[y - second.y][x - second.x];
        // 評価には片側ごとの平均を使い、平滑化には平均前の和を使う。
        int score = abs((left >> 1) - center) + abs((right >> 1) - center);
        int weight = left + right;
        if (radius == 2) {
            const int2 outer = mosquitonr_outer_offset[i];
            const int a = tile[y + outer.y][x + outer.x];
            const int b = tile[y - outer.y][x - outer.x];
            score += abs(a - center) + abs(b - center);
            weight += 2 * (a + b);
        }
        // 同点の場合は表の先頭に近い方向を優先する。
        if (score < best_score) {
            best_score = score;
            best_weight = weight;
        }
    }
    constexpr int denom = 128 * radius;
    const int value = best_score == 0 ? center
        : ((denom - 4 * radius * strength) * center + strength * best_weight + denom / 2) >> (6 + radius);
    if (direct_output) {
        mosquitonr_write_sample<Type, bit_depth>(pDst, dst_pitch, pos, value);
    } else {
        pSmoothed[pos.y * width + pos.x] = value;
    }
}

// 原画と平滑画像を対にして同じ位置の係数を求める。
// 方向探索の反射とは異なり、偶数列と奇数列に分けてから各列の端に固定する。
template<typename Type>
__device__ __forceinline__ int2 mosquitonr_vertical_pair(const uint8_t *src, const int pitch, const int *smoothed,
                                                         const int width, const int x, const int y) {
    const Type *row = (const Type *)(src + y * pitch);
    return make_int2((int)row[x] << 4, smoothed[y * width + x]);
}

template<typename Type>
__device__ __forceinline__ int2 mosquitonr_vertical_detail(const uint8_t *src, const int pitch, const int *smoothed,
                                                          const int width, const int height, const int x, const int index) {
    const int y = 2 * index;
    const int next = min(y + 2, (height - 1) & ~1);
    const int2 a = mosquitonr_vertical_pair<Type>(src, pitch, smoothed, width, x, y);
    const int2 b = mosquitonr_vertical_pair<Type>(src, pitch, smoothed, width, x, next);
    const int2 c = mosquitonr_vertical_pair<Type>(src, pitch, smoothed, width, x, y + 1);
    // OpenCLの int2 - int 相当を各成分ごとに計算する。
    return make_int2(c.x - ((a.x + b.x) >> 1), c.y - ((a.y + b.y) >> 1));
}

// 縦分解。原画低域と平滑画像の低域・高域を同時に出す。
template<typename Type>
__global__ void kernel_mosquitonr_vertical_forward(
    const uint8_t *__restrict__ pSrc, const int pitch, const int width, const int height,
    const int *__restrict__ pSmoothed, int *__restrict__ pOriginalLow, int *__restrict__ pSmoothedLow,
    int *__restrict__ pSmoothedHigh) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || 2 * i >= height) return;

    const int2 prev = mosquitonr_vertical_detail<Type>(pSrc, pitch, pSmoothed, width, height, x, max(i - 1, 0));
    const int2 curr = mosquitonr_vertical_detail<Type>(pSrc, pitch, pSmoothed, width, height, x, min(i, height / 2 - 1));
    const int2 base = mosquitonr_vertical_pair<Type>(pSrc, pitch, pSmoothed, width, x, 2 * i);
    const int2 low = make_int2(base.x + ((prev.x + curr.x) >> 2), base.y + ((prev.y + curr.y) >> 2));
    const int offset = i * width + x;
    pOriginalLow[offset] = low.x;
    pSmoothedLow[offset] = low.y;
    if (i < height / 2) pSmoothedHigh[offset] = curr.y;
}

__device__ __forceinline__ int mosquitonr_horizontal_detail(const int *row, const int width, const int index) {
    const int x = 2 * index;
    const int next = min(x + 2, (width - 1) & ~1);
    return row[x + 1] - ((row[x] + row[next]) >> 1);
}

// 横分解と低域の混合。高域には常に平滑画像の係数を使い、低域だけ原画を混ぜる。
__global__ void kernel_mosquitonr_horizontal_forward_mix(
    const int *__restrict__ pOriginalLow, const int *__restrict__ pSmoothedLow,
    const int width, const int low_height, const int restore,
    int *__restrict__ pMixedLow, int *__restrict__ pHorizontalHigh) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (2 * j >= width || y >= low_height) return;

    const int prev = max(j - 1, 0);
    const int curr = min(j, width / 2 - 1);
    const int *original = pOriginalLow + y * width;
    const int *filtered = pSmoothedLow + y * width;
    const int detail = mosquitonr_horizontal_detail(filtered, width, curr);
    if (j < width / 2) pHorizontalHigh[y * (width / 2) + j] = detail;

    // 復元量が最大でも高域には平滑画像の係数を使う。
    int low = original[2 * j] + ((mosquitonr_horizontal_detail(original, width, prev) + mosquitonr_horizontal_detail(original, width, curr)) >> 2);
    if (restore != 128) {
        const int smooth_low = filtered[2 * j] + ((mosquitonr_horizontal_detail(filtered, width, prev) + detail) >> 2);
        low = (restore * low + (128 - restore) * smooth_low + 64) >> 7;
    }
    pMixedLow[y * ((width + 1) / 2) + j] = low;
}

// 横合成は隣の列、縦合成は隣の行を参照する。奇数位置には丸め前の復元偶数値を使う。
__device__ __forceinline__ int mosquitonr_inverse_even(const int *low, const int *high,
                                                       const int stride, const int length, const int index) {
    const int prev = max(index - 1, 0);
    const int curr = min(index, length / 2 - 1);
    return low[index * stride] - ((high[prev * stride] + high[curr * stride]) >> 2);
}

__device__ __forceinline__ int mosquitonr_inverse_sample(const int *low, const int *high,
                                                         const int stride, const int length, const int pos) {
    const int index = pos / 2;
    const int even = mosquitonr_inverse_even(low, high, stride, length, index);
    if ((pos & 1) == 0) return even;
    const int next = mosquitonr_inverse_even(low, high, stride, length, min(index + 1, (length - 1) / 2));
    return high[index * stride] + ((even + next) >> 1);
}

// 横合成
__global__ void kernel_mosquitonr_horizontal_inverse(
    const int *__restrict__ pMixedLow, const int *__restrict__ pHorizontalHigh,
    const int width, const int low_height, int *__restrict__ pRestoredLow) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= low_height) return;
    pRestoredLow[y * width + x] = mosquitonr_inverse_sample(pMixedLow + y * ((width + 1) / 2),
        pHorizontalHigh + y * (width / 2), 1, width, x);
}

// 縦合成と出力
template<typename Type, int bit_depth>
__global__ void kernel_mosquitonr_vertical_inverse_output(
    const int *__restrict__ pRestoredLow, const int *__restrict__ pSmoothedHigh,
    const int width, const int height, uint8_t *__restrict__ pDst, const int pitch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int value = mosquitonr_inverse_sample(pRestoredLow + x, pSmoothedHigh + x, width, height, y);
    mosquitonr_write_sample<Type, bit_depth>(pDst, pitch, make_int2(x, y), value);
}

template<typename Type, int bit_depth, int radius>
static RGY_ERR mosquitonr_plane(
    RGYFrameInfo &dst, const RGYFrameInfo &src, const VppMosquitoNR &settings,
    const MosquitonRTempPtr &tmp, cudaStream_t stream) {
    const dim3 blockSize(MOSQUITONR_BLOCK_X, MOSQUITONR_BLOCK_Y);
    const bool direct = settings.restore == 0;
    dim3 fullGrid(divCeil(src.width, (int)blockSize.x), divCeil(src.height, (int)blockSize.y));

    kernel_mosquitonr_smooth<Type, bit_depth, radius><<<fullGrid, blockSize, 0, stream>>>(
        (const uint8_t *)src.ptr[0], src.pitch[0], src.width, src.height, settings.strength,
        (int)direct, (uint8_t *)dst.ptr[0], dst.pitch[0], tmp.smoothed);
    if (auto ret = err_to_rgy(cudaGetLastError()); ret != RGY_ERR_NONE) {
        return ret;
    }
    if (direct) {
        return RGY_ERR_NONE;
    }

    // 同一streamへ投入し、CUDAのstream順序保証で依存関係を保つ。
    const int lowHeight = (src.height + 1) / 2;
    dim3 verticalGrid(divCeil(src.width, (int)blockSize.x), divCeil(lowHeight, (int)blockSize.y));
    dim3 horizontalGrid(divCeil((src.width + 1) / 2, (int)blockSize.x), divCeil(lowHeight, (int)blockSize.y));
    kernel_mosquitonr_vertical_forward<Type><<<verticalGrid, blockSize, 0, stream>>>(
        (const uint8_t *)src.ptr[0], src.pitch[0], src.width, src.height, tmp.smoothed,
        tmp.originalVerticalLow, tmp.smoothedVerticalLow, tmp.smoothedVerticalHigh);
    if (auto ret = err_to_rgy(cudaGetLastError()); ret != RGY_ERR_NONE) {
        return ret;
    }
    kernel_mosquitonr_horizontal_forward_mix<<<horizontalGrid, blockSize, 0, stream>>>(
        tmp.originalVerticalLow, tmp.smoothedVerticalLow, src.width, lowHeight, settings.restore,
        tmp.mixedLow, tmp.horizontalHigh);
    if (auto ret = err_to_rgy(cudaGetLastError()); ret != RGY_ERR_NONE) {
        return ret;
    }
    kernel_mosquitonr_horizontal_inverse<<<verticalGrid, blockSize, 0, stream>>>(
        tmp.mixedLow, tmp.horizontalHigh, src.width, lowHeight, tmp.restoredVerticalLow);
    if (auto ret = err_to_rgy(cudaGetLastError()); ret != RGY_ERR_NONE) {
        return ret;
    }
    kernel_mosquitonr_vertical_inverse_output<Type, bit_depth><<<fullGrid, blockSize, 0, stream>>>(
        tmp.restoredVerticalLow, tmp.smoothedVerticalHigh, src.width, src.height, (uint8_t *)dst.ptr[0], dst.pitch[0]);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type, int bit_depth>
static RGY_ERR mosquitonr_plane_dispatch_radius(
    RGYFrameInfo &dst, const RGYFrameInfo &src, const VppMosquitoNR &settings,
    const MosquitonRTempPtr &tmp, cudaStream_t stream) {
    switch (settings.radius) {
    case 1: return mosquitonr_plane<Type, bit_depth, 1>(dst, src, settings, tmp, stream);
    case 2: return mosquitonr_plane<Type, bit_depth, 2>(dst, src, settings, tmp, stream);
    default: return RGY_ERR_UNSUPPORTED;
    }
}

NVEncFilterMosquitoNR::NVEncFilterMosquitoNR() :
    m_smoothed(), m_originalVerticalLow(), m_smoothedVerticalLow(), m_smoothedVerticalHigh(),
    m_mixedLow(), m_horizontalHigh(), m_restoredVerticalLow() {
    m_name = _T("mosquitonr");
}

NVEncFilterMosquitoNR::~NVEncFilterMosquitoNR() {
    close();
}

RGY_ERR NVEncFilterMosquitoNR::allocTempBuffer(std::unique_ptr<CUMemBuf>& buffer, size_t nElems) {
    const size_t bytes = nElems * sizeof(int32_t);
    if (buffer && buffer->nSize >= bytes) {
        return RGY_ERR_NONE;
    }
    auto newBuf = std::make_unique<CUMemBuf>(bytes);
    auto ret = newBuf->alloc();
    if (ret != RGY_ERR_NONE) {
        return ret;
    }
    // 確保に成功してから差し替える(失敗時に古いバッファを失わないようにするため)
    buffer = std::move(newBuf);
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterMosquitoNR::init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamMosquitoNR>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (!prm->mosquitonr.valid()) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid mosquitonr parameters.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const auto& frame = prm->frameIn;
    const auto format = RGY_CSP_CHROMA_FORMAT[frame.csp];
    if (format != RGY_CHROMAFMT_MONOCHROME
        && (RGY_CSP_PLANES[frame.csp] < 3
            || (format != RGY_CHROMAFMT_YUV420 && format != RGY_CHROMAFMT_YUV422 && format != RGY_CHROMAFMT_YUV444))) {
        AddMessage(RGY_LOG_ERROR, _T("Unsupported color format: %s.\n"), RGY_CSP_NAMES[frame.csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    const int planes = prm->mosquitonr.chroma ? std::min<int>(3, RGY_CSP_PLANES[frame.csp]) : 1;
    for (int i = 0; i < planes; i++) {
        const auto plane = getPlane(&frame, (RGY_PLANE)i);
        if (plane.width < 4 || plane.height < 4) {
            AddMessage(RGY_LOG_ERROR, _T("Plane %d must be at least 4x4 pixels.\n"), i);
            return RGY_ERR_INVALID_PARAM;
        }
    }

    // 前段で生成された下位ビットも保持するため、格納深度のまま演算する。
    const int depth = RGY_CSP_BIT_DEPTH[frame.csp];
    if (depth < 8 || depth > 16) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid bit depth %d for %s.\n"), depth, RGY_CSP_NAMES[frame.csp]);
        return RGY_ERR_INVALID_PARAM;
    }

    // 色差の処理にも輝度用の領域を再利用する。奇数寸法では低域が高域より1要素多い。
    const size_t width = frame.width;
    const size_t height = frame.height;
    const size_t lowWidth = (width + 1) / 2;
    const size_t lowHeight = (height + 1) / 2;
    const auto allocate = [this](std::unique_ptr<CUMemBuf>& buffer, size_t count) {
        return allocTempBuffer(buffer, count) == RGY_ERR_NONE;
    };
    if (!allocate(m_smoothed, width * height)
        || !allocate(m_originalVerticalLow, width * lowHeight)
        || !allocate(m_smoothedVerticalLow, width * lowHeight)
        || !allocate(m_smoothedVerticalHigh, width * (height / 2))
        || !allocate(m_mixedLow, lowWidth * lowHeight)
        || !allocate(m_horizontalHigh, (width / 2) * lowHeight)
        || !allocate(m_restoredVerticalLow, width * lowHeight)) {
        AddMessage(RGY_LOG_ERROR, _T("Failed to allocate intermediate buffers.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    prm->frameOut.picstruct = prm->frameIn.picstruct;
    auto ret = AllocFrameBuf(prm->frameOut, 1);
    if (ret != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory: %s.\n"), get_err_mes(ret));
        return RGY_ERR_MEMORY_ALLOC;
    }
    for (int i = 0; i < RGY_CSP_PLANES[m_frameBuf[0]->frame.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }

    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterMosquitoNR::procPlane(
    RGYFrameInfo &dst, const RGYFrameInfo &src, const VppMosquitoNR &settings,
    int storageBitdepth, cudaStream_t stream) {
    const MosquitonRTempPtr tmp = {
        (int *)m_smoothed->ptr,
        (int *)m_originalVerticalLow->ptr,
        (int *)m_smoothedVerticalLow->ptr,
        (int *)m_smoothedVerticalHigh->ptr,
        (int *)m_mixedLow->ptr,
        (int *)m_horizontalHigh->ptr,
        (int *)m_restoredVerticalLow->ptr,
    };
    switch (storageBitdepth) {
    case 8:  return mosquitonr_plane_dispatch_radius<uint8_t,   8>(dst, src, settings, tmp, stream);
    case 9:  return mosquitonr_plane_dispatch_radius<uint16_t,  9>(dst, src, settings, tmp, stream);
    case 10: return mosquitonr_plane_dispatch_radius<uint16_t, 10>(dst, src, settings, tmp, stream);
    case 12: return mosquitonr_plane_dispatch_radius<uint16_t, 12>(dst, src, settings, tmp, stream);
    case 14: return mosquitonr_plane_dispatch_radius<uint16_t, 14>(dst, src, settings, tmp, stream);
    case 16: return mosquitonr_plane_dispatch_radius<uint16_t, 16>(dst, src, settings, tmp, stream);
    default:
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp %s.\n"), RGY_CSP_NAMES[src.csp]);
        return RGY_ERR_UNSUPPORTED;
    }
}

RGY_ERR NVEncFilterMosquitoNR::run_filter(
    const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) {
    if (pInputFrame->ptr[0] == nullptr) {
        return RGY_ERR_NONE;
    }

    *pOutputFrameNum = 1;
    if (ppOutputFrames[0] == nullptr) {
        auto pOutFrame = m_frameBuf[m_nFrameIdx].get();
        ppOutputFrames[0] = &pOutFrame->frame;
        m_nFrameIdx = (m_nFrameIdx + 1) % m_frameBuf.size();
    }
    ppOutputFrames[0]->picstruct = pInputFrame->picstruct;
    if (interlaced(*pInputFrame)) {
        return filter_as_interlaced_pair(pInputFrame, ppOutputFrames[0], stream);
    }
    if (getCudaMemcpyKind(pInputFrame->mem_type, ppOutputFrames[0]->mem_type) != cudaMemcpyDeviceToDevice) {
        AddMessage(RGY_LOG_ERROR, _T("only supported on device memory.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (m_param->frameOut.csp != m_param->frameIn.csp) {
        AddMessage(RGY_LOG_ERROR, _T("csp does not match.\n"));
        return RGY_ERR_UNSUPPORTED;
    }

    const auto& settings = std::static_pointer_cast<NVEncFilterParamMosquitoNR>(m_param)->mosquitonr;
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    for (int i = 0; i < planes; i++) {
        auto dst = getPlane(ppOutputFrames[0], (RGY_PLANE)i);
        const auto src = getPlane(pInputFrame, (RGY_PLANE)i);
        RGY_ERR ret = RGY_ERR_NONE;
        if (settings.strength == 0 || (i != 0 && (!settings.chroma || i >= 3))) {
            ret = copyPlaneAsync(&dst, &src, stream);
        } else {
            ret = procPlane(dst, src, settings, RGY_CSP_BIT_DEPTH[pInputFrame->csp], stream);
        }
        if (ret != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("Failed to process plane %d: %s.\n"), i, get_err_mes(ret));
            return ret;
        }
    }
    return RGY_ERR_NONE;
}

void NVEncFilterMosquitoNR::close() {
    m_frameBuf.clear();
    m_smoothed.reset();
    m_originalVerticalLow.reset();
    m_smoothedVerticalLow.reset();
    m_smoothedVerticalHigh.reset();
    m_mixedLow.reset();
    m_horizontalHigh.reset();
    m_restoredVerticalLow.reset();
}
