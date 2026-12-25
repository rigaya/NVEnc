// -----------------------------------------------------------------------------------------
// NVEnc by rigaya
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

#include "NVEncFilterRtgmcRetouch.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <fstream>
#include <vector>

#include "rgy_cuda_util_kernel.h"
#include "NVEncFilterDegrain.cuh"
#include "rgy_util.h"

#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)

namespace {
static constexpr int RTGMC_RETOUCH_BLOCK_X = 32;
static constexpr int RTGMC_RETOUCH_BLOCK_Y = 8;
static constexpr int RTGMC_RETOUCH_FRAMEBUF_COUNT = 5;
static constexpr int RTGMC_RETOUCH_BACKBLEND_GAUSS_RADIUS = 4;
static constexpr float RTGMC_RETOUCH_BACKBLEND_GAUSS_P = 5.0f;
static constexpr float RTGMC_RETOUCH_DETAIL_BASE_GAIN = 0.20f;
static constexpr float RTGMC_RETOUCH_DETAIL_TR1_GAIN = 0.15f;
static constexpr float RTGMC_RETOUCH_DETAIL_TR2_GAIN = 0.25f;
static constexpr float RTGMC_RETOUCH_DETAIL_SMODE1_BIAS = 0.10f;
static constexpr float RTGMC_RETOUCH_EDGE_NARROW_GAIN_SCALE = 6.0f;

float calcRtgmcDetailGain(const VppRtgmcRetouch& retouch) {
    float limitModeBoost = 1.0f;
    if (retouch.slmode == 2 || retouch.slmode == 4) {
        limitModeBoost = 2.0f;
    } else if (retouch.slmode == 1 || retouch.slmode == 3) {
        limitModeBoost = 1.5f;
    }

    float radiusGain = RTGMC_RETOUCH_DETAIL_BASE_GAIN;
    radiusGain += retouch.tr1 * RTGMC_RETOUCH_DETAIL_TR1_GAIN;
    radiusGain += retouch.tr2 * RTGMC_RETOUCH_DETAIL_TR2_GAIN;

    float gain = limitModeBoost * radiusGain;
    if (retouch.smode == 1) {
        gain += RTGMC_RETOUCH_DETAIL_SMODE1_BIAS;
    }
    return retouch.sharpness * gain;
}

float calcRtgmcEdgeNarrowGain(const VppRtgmcRetouch& retouch) {
    return retouch.svthin * RTGMC_RETOUCH_EDGE_NARROW_GAIN_SCALE;
}

bool isFrameCompatible(const RGYFrameInfo *base, const RGYFrameInfo *frame) {
    return base && frame
        && base->csp == frame->csp
        && base->width == frame->width
        && base->height == frame->height
        && base->bitdepth == frame->bitdepth
        && base->mem_type == frame->mem_type;
}

bool isRetouchChromaPlane(const int iplane) {
    return iplane > 0;
}

bool isRtgmcRetouchDumpStageSupported(const std::string& stage) {
    return stage == "input"
        || stage == "detail_boost_edge_ref"
        || stage == "detail_boost_regularized_ref"
        || stage == "detail_boost_blur_ref"
        || stage == "detail_boost"
        || stage == "prelimit_rollback"
        || stage == "prelimit_rollback_delta"
        || stage == "prelimit_rollback_smooth_delta"
        || stage == "prelimit_rollback_soft_delta"
        || stage == "spatial_guard"
        || stage == "postlimit_rollback"
        || stage == "postlimit_rollback_delta"
        || stage == "postlimit_rollback_smooth_delta"
        || stage == "postlimit_rollback_soft_delta"
        || stage == "edge_narrow_delta"
        || stage == "edge_narrow_blur_delta"
        || stage == "edge_narrow_guard_delta"
        || stage == "edge_narrow"
        || stage == "postlimit_spatial_guard_src"
        || stage == "postlimit_spatial_guard_ref"
        || stage == "postlimit_spatial_guard"
        || stage == "temporal_guard_src"
        || stage == "temporal_guard_ref"
        || stage == "temporal_guard_motionback"
        || stage == "temporal_guard_motionforw"
        || stage == "temporal_guard"
        || stage == "postlimit_temporal_guard_src"
        || stage == "postlimit_temporal_guard_ref"
        || stage == "postlimit_temporal_guard_motionback"
        || stage == "postlimit_temporal_guard_motionforw"
        || stage == "postlimit_temporal_guard";
}

bool rtgmcRetouchDumpStageChromaReady(const std::string& stage) {
    return stage == "input"
        || (stage.size() >= 4 && stage.compare(stage.size() - 4, 4, "_ref") == 0)
        || (stage.size() >= 11 && stage.compare(stage.size() - 11, 11, "_motionback") == 0)
        || (stage.size() >= 11 && stage.compare(stage.size() - 11, 11, "_motionforw") == 0);
}

const char *rtgmcRetouchDumpTargetForStage(const std::string& stage) {
    if (stage.find("rollback") != std::string::npos) {
        return "rollback";
    }
    if (stage.rfind("postlimit_", 0) == 0) {
        return "postlimit";
    }
    if (stage.rfind("temporal_guard_", 0) == 0 || stage == "temporal_guard") {
        return "limitover";
    }
    if (stage.rfind("edge_narrow", 0) == 0) {
        return "edge_narrow";
    }
    return "retouch";
}

static RGY_ERR rtgmcRetouchWaitEvents(cudaStream_t stream, const std::vector<RGYCudaEvent> &waitEvents) {
    for (const auto& waitEvent : waitEvents) {
        const auto sts = waitEvent.waitOnStream(stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    return RGY_ERR_NONE;
}

static RGY_ERR rtgmcRetouchRecordEvent(cudaStream_t stream, RGYCudaEvent *event) {
    if (event) {
        event->recordStream(stream);
    }
    return RGY_ERR_NONE;
}
}

#ifndef clamp
#define clamp(x, low, high) (((x) <= (high)) ? (((x) >= (low)) ? (x) : (low)) : (high))
#endif

template<typename Type>
__device__ int rtgmc_retouch_read_pix(
    const uint8_t *__restrict__ src, int x, int y,
    const int pitch, const int width, const int height
) {
    x = clamp(x, 0, width - 1);
    y = clamp(y, 0, height - 1);
    return (int)(*(const Type *)(src + y * pitch + x * (int)sizeof(Type)));
}

template<typename Type>
__device__ void rtgmc_retouch_write_pix(
    uint8_t *__restrict__ dst, int x, int y, const int pitch, const int value, const int maxVal
) {
    *(Type *)(dst + y * pitch + x * (int)sizeof(Type)) = (Type)clamp(value, 0, maxVal);
}

__device__ int rtgmc_retouch_median3(const int a, const int b, const int c) {
    const int lo = min(a, b);
    const int hi = max(a, b);
    return max(lo, min(hi, c));
}

__device__ void rtgmc_retouch_sort2(int *a, int *b) {
    const int lo = min(*a, *b);
    const int hi = max(*a, *b);
    *a = lo;
    *b = hi;
}

__device__ void rtgmc_retouch_sort2_desc(int *a, int *b) {
    const int lo = min(*a, *b);
    const int hi = max(*a, *b);
    *a = hi;
    *b = lo;
}

__device__ void rtgmc_retouch_sort8(int *v) {
    rtgmc_retouch_sort2     (&v[0], &v[1]); rtgmc_retouch_sort2_desc(&v[2], &v[3]); rtgmc_retouch_sort2     (&v[4], &v[5]); rtgmc_retouch_sort2_desc(&v[6], &v[7]);
    rtgmc_retouch_sort2     (&v[0], &v[2]); rtgmc_retouch_sort2     (&v[1], &v[3]); rtgmc_retouch_sort2_desc(&v[4], &v[6]); rtgmc_retouch_sort2_desc(&v[5], &v[7]);
    rtgmc_retouch_sort2     (&v[0], &v[1]); rtgmc_retouch_sort2     (&v[2], &v[3]); rtgmc_retouch_sort2_desc(&v[4], &v[5]); rtgmc_retouch_sort2_desc(&v[6], &v[7]);
    rtgmc_retouch_sort2     (&v[0], &v[4]); rtgmc_retouch_sort2     (&v[1], &v[5]); rtgmc_retouch_sort2     (&v[2], &v[6]); rtgmc_retouch_sort2     (&v[3], &v[7]);
    rtgmc_retouch_sort2     (&v[0], &v[2]); rtgmc_retouch_sort2     (&v[1], &v[3]); rtgmc_retouch_sort2     (&v[4], &v[6]); rtgmc_retouch_sort2     (&v[5], &v[7]);
    rtgmc_retouch_sort2     (&v[0], &v[1]); rtgmc_retouch_sort2     (&v[2], &v[3]); rtgmc_retouch_sort2     (&v[4], &v[5]); rtgmc_retouch_sort2     (&v[6], &v[7]);
}

template<typename Type>
__device__ int rtgmc_retouch_detail_ref_vertical_value(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    const int pixCenter = rtgmc_retouch_read_pix<Type>(src, x, y, pitch, width, height);
    const int pixUpper = (y > 0) ? rtgmc_retouch_read_pix<Type>(src, x, y - 1, pitch, width, height) : pixCenter;
    const int pixLower = (y + 1 < height) ? rtgmc_retouch_read_pix<Type>(src, x, y + 1, pitch, width, height) : pixCenter;
    const int triadSum = pixUpper + pixCenter + pixLower;
    const int pairLowerMin = min(pixUpper, pixCenter);
    const int pairLowerMax = max(pixUpper, pixCenter);
    const int triadMedian = max(pairLowerMin, min(pairLowerMax, pixLower));
    return (triadSum - triadMedian + 1) >> 1;
}

template<typename Type>
__device__ int rtgmc_retouch_removegrain12_value(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return rtgmc_retouch_read_pix<Type>(src, x, y, pitch, width, height);
    }
    const int p00 = rtgmc_retouch_read_pix<Type>(src, x - 1, y - 1, pitch, width, height);
    const int p10 = rtgmc_retouch_read_pix<Type>(src, x,     y - 1, pitch, width, height);
    const int p20 = rtgmc_retouch_read_pix<Type>(src, x + 1, y - 1, pitch, width, height);
    const int p01 = rtgmc_retouch_read_pix<Type>(src, x - 1, y,     pitch, width, height);
    const int p11 = rtgmc_retouch_read_pix<Type>(src, x,     y,     pitch, width, height);
    const int p21 = rtgmc_retouch_read_pix<Type>(src, x + 1, y,     pitch, width, height);
    const int p02 = rtgmc_retouch_read_pix<Type>(src, x - 1, y + 1, pitch, width, height);
    const int p12 = rtgmc_retouch_read_pix<Type>(src, x,     y + 1, pitch, width, height);
    const int p22 = rtgmc_retouch_read_pix<Type>(src, x + 1, y + 1, pitch, width, height);
    const int sum =
        p00 + 2 * p10 + p20 +
        2 * p01 + 4 * p11 + 2 * p21 +
        p02 + 2 * p12 + p22;
    return (sum + 8) >> 4;
}

template<typename Type>
__device__ int rtgmc_retouch_removegrain_smooth_value(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    return rtgmc_retouch_removegrain12_value<Type>(src, x, y, pitch, width, height);
}

template<typename Type>
__device__ int rtgmc_retouch_verticalcleaner1_value(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    if (y <= 0 || y >= height - 1) {
        return rtgmc_retouch_read_pix<Type>(src, x, y, pitch, width, height);
    }
    const int top = rtgmc_retouch_read_pix<Type>(src, x, y - 1, pitch, width, height);
    const int center = rtgmc_retouch_read_pix<Type>(src, x, y, pitch, width, height);
    const int bottom = rtgmc_retouch_read_pix<Type>(src, x, y + 1, pitch, width, height);
    return rtgmc_retouch_median3(top, center, bottom);
}

template<typename Type>
__device__ int rtgmc_retouch_blur10h_value(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    const int center = rtgmc_retouch_read_pix<Type>(src, x, y, pitch, width, height);
    const int left = (x > 0) ? rtgmc_retouch_read_pix<Type>(src, x - 1, y, pitch, width, height) : center;
    const int right = (x + 1 < width) ? rtgmc_retouch_read_pix<Type>(src, x + 1, y, pitch, width, height) : center;
    return (left + 2 * center + right + 2) >> 2;
}

__device__ int rtgmc_retouch_precise_clamp_value(const int src, const int ref, const int maxVal) {
    if (src < ref) {
        return min(src + 1, maxVal);
    }
    if (src > ref) {
        return max(src - 1, 0);
    }
    return src;
}

__device__ int rtgmc_retouch_make_diff_value(const int a, const int b, const int rangeHalf, const int maxVal) {
    return clamp(a - b + rangeHalf, 0, maxVal);
}

__device__ int rtgmc_retouch_add_diff_value(const int src, const int diff, const int rangeHalf, const int maxVal) {
    return clamp(src + diff - rangeHalf, 0, maxVal);
}

__device__ int rtgmc_retouch_round_clamp(const float value, const int maxVal) {
    return (int)(clamp(value, 0.0f, (float)maxVal) + 0.5f);
}

template<typename Type>
__device__ void rtgmc_retouch_collect_ref_ring(
    int *dst, const uint8_t *__restrict__ ref,
    const int x, const int y, const int refPitch,
    const int width, const int height
) {
    int count = 0;
#pragma unroll
    for (int dy = -1; dy <= 1; dy++) {
#pragma unroll
        for (int dx = -1; dx <= 1; dx++) {
            if (dx != 0 || dy != 0) {
                dst[count++] = rtgmc_retouch_read_pix<Type>(ref, x + dx, y + dy, refPitch, width, height);
            }
        }
    }
}

template<typename Type>
__device__ int rtgmc_retouch_repair_mode1_value(
    const uint8_t *__restrict__ src, const uint8_t *__restrict__ ref,
    const int x, const int y,
    const int srcPitch, const int refPitch,
    const int width, const int height
) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return rtgmc_retouch_read_pix<Type>(src, x, y, srcPitch, width, height);
    }
    const int s = rtgmc_retouch_read_pix<Type>(src, x, y, srcPitch, width, height);
    int minv = s;
    int maxv = s;
#pragma unroll
    for (int dy = -1; dy <= 1; dy++) {
#pragma unroll
        for (int dx = -1; dx <= 1; dx++) {
            if (dx != 0 || dy != 0) {
                const int sample = rtgmc_retouch_read_pix<Type>(ref, x + dx, y + dy, refPitch, width, height);
                minv = min(minv, sample);
                maxv = max(maxv, sample);
            }
        }
    }
    return clamp(s, minv, maxv);
}

template<typename Type>
__device__ int rtgmc_retouch_repair_mode12_value(
    const uint8_t *__restrict__ src, const uint8_t *__restrict__ ref,
    const int x, const int y,
    const int srcPitch, const int refPitch,
    const int width, const int height
) {
    const int s = rtgmc_retouch_read_pix<Type>(src, x, y, srcPitch, width, height);
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return s;
    }
    int v[8];
    rtgmc_retouch_collect_ref_ring<Type>(v, ref, x, y, refPitch, width, height);
    rtgmc_retouch_sort8(v);
    const int c = rtgmc_retouch_read_pix<Type>(ref, x, y, refPitch, width, height);
    const int lo = min(v[1], c);
    const int hi = max(v[6], c);
    return clamp(s, lo, hi);
}

template<typename Type>
__device__ int rtgmc_retouch_removegrain12_diff_value(
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ base, const int basePitch,
    const int x, const int y, const int width, const int height,
    const int rangeHalf, const int maxVal
) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return rtgmc_retouch_make_diff_value(
            rtgmc_retouch_read_pix<Type>(src, x, y, srcPitch, width, height),
            rtgmc_retouch_read_pix<Type>(base, x, y, basePitch, width, height),
            rangeHalf, maxVal);
    }
    const int p00 = rtgmc_retouch_make_diff_value(rtgmc_retouch_read_pix<Type>(src, x - 1, y - 1, srcPitch, width, height), rtgmc_retouch_read_pix<Type>(base, x - 1, y - 1, basePitch, width, height), rangeHalf, maxVal);
    const int p10 = rtgmc_retouch_make_diff_value(rtgmc_retouch_read_pix<Type>(src, x,     y - 1, srcPitch, width, height), rtgmc_retouch_read_pix<Type>(base, x,     y - 1, basePitch, width, height), rangeHalf, maxVal);
    const int p20 = rtgmc_retouch_make_diff_value(rtgmc_retouch_read_pix<Type>(src, x + 1, y - 1, srcPitch, width, height), rtgmc_retouch_read_pix<Type>(base, x + 1, y - 1, basePitch, width, height), rangeHalf, maxVal);
    const int p01 = rtgmc_retouch_make_diff_value(rtgmc_retouch_read_pix<Type>(src, x - 1, y,     srcPitch, width, height), rtgmc_retouch_read_pix<Type>(base, x - 1, y,     basePitch, width, height), rangeHalf, maxVal);
    const int p11 = rtgmc_retouch_make_diff_value(rtgmc_retouch_read_pix<Type>(src, x,     y,     srcPitch, width, height), rtgmc_retouch_read_pix<Type>(base, x,     y,     basePitch, width, height), rangeHalf, maxVal);
    const int p21 = rtgmc_retouch_make_diff_value(rtgmc_retouch_read_pix<Type>(src, x + 1, y,     srcPitch, width, height), rtgmc_retouch_read_pix<Type>(base, x + 1, y,     basePitch, width, height), rangeHalf, maxVal);
    const int p02 = rtgmc_retouch_make_diff_value(rtgmc_retouch_read_pix<Type>(src, x - 1, y + 1, srcPitch, width, height), rtgmc_retouch_read_pix<Type>(base, x - 1, y + 1, basePitch, width, height), rangeHalf, maxVal);
    const int p12 = rtgmc_retouch_make_diff_value(rtgmc_retouch_read_pix<Type>(src, x,     y + 1, srcPitch, width, height), rtgmc_retouch_read_pix<Type>(base, x,     y + 1, basePitch, width, height), rangeHalf, maxVal);
    const int p22 = rtgmc_retouch_make_diff_value(rtgmc_retouch_read_pix<Type>(src, x + 1, y + 1, srcPitch, width, height), rtgmc_retouch_read_pix<Type>(base, x + 1, y + 1, basePitch, width, height), rangeHalf, maxVal);
    const int sum =
        p00 + 2 * p10 + p20 +
        2 * p01 + 4 * p11 + 2 * p21 +
        p02 + 2 * p12 + p22;
    return (sum + 8) >> 4;
}

template<typename Type>
__device__ int rtgmc_retouch_detail_ref_value(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height,
    const int precise, const int maxVal
) {
    const int detailRef = rtgmc_retouch_detail_ref_vertical_value<Type>(src, x, y, pitch, width, height);
    if (precise == 0) {
        return detailRef;
    }
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, x, y, pitch, width, height);
    return rtgmc_retouch_precise_clamp_value(detailRef, srcPix, maxVal);
}

template<typename Type>
__device__ int rtgmc_retouch_detail_ref_blur_value(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height,
    const int precise, const int maxVal
) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return rtgmc_retouch_detail_ref_value<Type>(src, x, y, pitch, width, height, precise, maxVal);
    }
    const int p00 = rtgmc_retouch_detail_ref_value<Type>(src, x - 1, y - 1, pitch, width, height, precise, maxVal);
    const int p10 = rtgmc_retouch_detail_ref_value<Type>(src, x,     y - 1, pitch, width, height, precise, maxVal);
    const int p20 = rtgmc_retouch_detail_ref_value<Type>(src, x + 1, y - 1, pitch, width, height, precise, maxVal);
    const int p01 = rtgmc_retouch_detail_ref_value<Type>(src, x - 1, y,     pitch, width, height, precise, maxVal);
    const int p11 = rtgmc_retouch_detail_ref_value<Type>(src, x,     y,     pitch, width, height, precise, maxVal);
    const int p21 = rtgmc_retouch_detail_ref_value<Type>(src, x + 1, y,     pitch, width, height, precise, maxVal);
    const int p02 = rtgmc_retouch_detail_ref_value<Type>(src, x - 1, y + 1, pitch, width, height, precise, maxVal);
    const int p12 = rtgmc_retouch_detail_ref_value<Type>(src, x,     y + 1, pitch, width, height, precise, maxVal);
    const int p22 = rtgmc_retouch_detail_ref_value<Type>(src, x + 1, y + 1, pitch, width, height, precise, maxVal);
    const int sum =
        p00 + 2 * p10 + p20 +
        2 * p01 + 4 * p11 + 2 * p21 +
        p02 + 2 * p12 + p22;
    return (sum + 8) >> 4;
}

__device__ int rtgmc_retouch_stronger_non_neutral(const int candidate, const int baseline, const int rangeHalf) {
    const int candidateOffset = candidate - rangeHalf;
    const int baselineOffset = baseline - rangeHalf;
    return (abs(candidateOffset) > abs(baselineOffset)) ? candidate : rangeHalf;
}

template<typename Type>
__device__ int rtgmc_retouch_vertical_balance_delta_value(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height,
    const float edgeNarrowingGain, const int rangeHalf, const int maxVal
) {
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, x, y, pitch, width, height);
    const int cleaned = rtgmc_retouch_verticalcleaner1_value<Type>(src, x, y, pitch, width, height);
    const float value = fmaf((float)(cleaned - srcPix), edgeNarrowingGain, (float)rangeHalf);
    return rtgmc_retouch_round_clamp(value, maxVal);
}

template<typename Type>
__device__ int rtgmc_retouch_horizontal_balance_delta_value(
    const uint8_t *__restrict__ src, int x, int y,
    const int pitch, const int width, const int height,
    const float edgeNarrowingGain, const int rangeHalf, const int maxVal
) {
    x = clamp(x, 0, width - 1);
    y = clamp(y, 0, height - 1);
    const int center = rtgmc_retouch_vertical_balance_delta_value<Type>(src, x, y, pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int left = (x > 0)
        ? rtgmc_retouch_vertical_balance_delta_value<Type>(src, x - 1, y, pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal)
        : center;
    const int right = (x + 1 < width)
        ? rtgmc_retouch_vertical_balance_delta_value<Type>(src, x + 1, y, pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal)
        : center;
    return (left + 2 * center + right + 2) >> 2;
}

template<typename Type>
__device__ int rtgmc_retouch_area_balance_delta_value(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height,
    const float edgeNarrowingGain, const int rangeHalf, const int maxVal
) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return rtgmc_retouch_horizontal_balance_delta_value<Type>(src, x, y, pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    }
    const int p00 = rtgmc_retouch_horizontal_balance_delta_value<Type>(src, x - 1, y - 1, pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int p10 = rtgmc_retouch_horizontal_balance_delta_value<Type>(src, x,     y - 1, pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int p20 = rtgmc_retouch_horizontal_balance_delta_value<Type>(src, x + 1, y - 1, pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int p01 = rtgmc_retouch_horizontal_balance_delta_value<Type>(src, x - 1, y,     pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int p11 = rtgmc_retouch_horizontal_balance_delta_value<Type>(src, x,     y,     pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int p21 = rtgmc_retouch_horizontal_balance_delta_value<Type>(src, x + 1, y,     pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int p02 = rtgmc_retouch_horizontal_balance_delta_value<Type>(src, x - 1, y + 1, pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int p12 = rtgmc_retouch_horizontal_balance_delta_value<Type>(src, x,     y + 1, pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int p22 = rtgmc_retouch_horizontal_balance_delta_value<Type>(src, x + 1, y + 1, pitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int sum =
        p00 + 2 * p10 + p20 +
        2 * p01 + 4 * p11 + 2 * p21 +
        p02 + 2 * p12 + p22;
    return (sum + 8) >> 4;
}

template<typename Type>
__device__ int rtgmc_retouch_temporal_detail_guard_value(
    const int srcPix,
    const uint8_t *__restrict__ ref,
    const uint8_t *__restrict__ motionBack,
    const uint8_t *__restrict__ motionForw,
    const int x, const int y,
    const int refPitch, const int motionBackPitch, const int motionForwPitch,
    const int width, const int height,
    const int sovs, const int maxVal
) {
    const int refPix = rtgmc_retouch_read_pix<Type>(ref, x, y, refPitch, width, height);
    const int motionBackPix = rtgmc_retouch_read_pix<Type>(motionBack, x, y, motionBackPitch, width, height);
    const int motionForwPix = rtgmc_retouch_read_pix<Type>(motionForw, x, y, motionForwPitch, width, height);
    const int lower = min(refPix, min(motionBackPix, motionForwPix)) - sovs;
    const int upper = max(refPix, max(motionBackPix, motionForwPix)) + sovs;
    return clamp(srcPix, max(0, lower), min(maxVal, upper));
}

// 前後方向でブロック位置・重み・範囲判定を共有し、方向ごとの積算順序と丸めを維持する。
template<typename TypePixel>
__device__ __forceinline__ int2 rtgmcRetouchCompensateOverlapPixelValuePair(
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *refBack,
    const uint8_t *refForw,
    const int refDirectionBack,
    const int refDirectionForw,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const RGYDegrainSAD *sad,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const uint32_t thsad,
    const uint32_t disableMask,
    const float *windowRamp,
    const int x,
    const int y,
    const int refs,
    const int pel,
    const int subpelInterp) {
    const int fallback = degrainPixelLoad<TypePixel>(cur, cur_pitch, width, height, x, y);
    const int scaleX = degrainPlaneScaleX(planeScaleX);
    const int scaleY = degrainPlaneScaleY(planeScaleY);
    const int renderBlockSize = degrainRenderConstBlockSize(blockSize);
    const int renderOverlap = degrainRenderConstOverlap(overlap);
    const int renderStep = degrainRenderConstStep(step);
    const int renderBlocksX = degrainRenderConstBlocksX(blocksX);
    const int renderBlocksY = degrainRenderConstBlocksY(blocksY);
    const int renderCoveredWidth = degrainRenderConstCoveredWidth(coveredWidth, scaleX);
    const int renderCoveredHeight = degrainRenderConstCoveredHeight(coveredHeight, scaleY);
    if (!degrainIsCoveredPixel(x, y, renderCoveredWidth, renderCoveredHeight)) {
        return make_int2(fallback, fallback);
    }

    const int planeBlockSizeX = max(degrainRenderScaleFloor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(degrainRenderScaleFloor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(degrainRenderScaleFloor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(degrainRenderScaleFloor(renderOverlap, scaleY), 0);
    const int planeStepX = max(degrainRenderScaleFloor(renderStep, scaleX), 1);
    const int planeStepY = max(degrainRenderScaleFloor(renderStep, scaleY), 1);
    const int primaryBlockX = min(x / planeStepX, renderBlocksX - 1);
    const int primaryBlockY = min(y / planeStepY, renderBlocksY - 1);
    const int primaryBaseX = degrainBlockOrigin(primaryBlockX, planeStepX);
    const int primaryBaseY = degrainBlockOrigin(primaryBlockY, planeStepY);
    const int primaryLocalX = x - primaryBaseX;
    const int primaryLocalY = y - primaryBaseY;
    const int primaryBlock = primaryBlockY * renderBlocksX + primaryBlockX;
    const int usePrevBlockX = planeOverlapX > 0 && primaryBlockX > 0 && primaryLocalX < planeOverlapX;
    const int usePrevBlockY = planeOverlapY > 0 && primaryBlockY > 0 && primaryLocalY < planeOverlapY;
    const float wxPrev = usePrevBlockX ? windowRamp[primaryLocalX] : 0.0f;
    const float wyPrev = usePrevBlockY ? windowRamp[planeOverlapX + primaryLocalY] : 0.0f;
    const float wxCurrent = 1.0f - wxPrev;
    const float wyCurrent = 1.0f - wyPrev;
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;
    const int directionDisabledBack = degrainRefDirectionDisabled(disableMask, refDirectionBack);
    const int directionDisabledForw = degrainRefDirectionDisabled(disableMask, refDirectionForw);

    float sampleSumBack = 0.0f, weightSumBack = 0.0f;
    float sampleSumForw = 0.0f, weightSumForw = 0.0f;
    // 動的添字の配列をなくし、補償処理の複製によるコード増大も避ける。
    // Y→Xの走査順と方向別のFMA・重み和の順序は元のままにする。
    #pragma unroll 1
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = primaryBlockY - byIndex;
        const int localY = primaryLocalY + byIndex * planeStepY;
        const int blockRow = primaryBlock - byIndex * renderBlocksX;
        const float weightY = byIndex == 0 ? wyCurrent : wyPrev;
        #pragma unroll 1
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = primaryBlockX - bxIndex;
            const int localX = primaryLocalX + bxIndex * planeStepX;
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY
                || blockX < 0 || blockX >= renderBlocksX || blockY < 0 || blockY >= renderBlocksY) {
                continue;
            }
            const int block = blockRow - bxIndex;
            const float weightX = bxIndex == 0 ? wxCurrent : wxPrev;
            const float weight = weightX * weightY;
            const int sampleBack = degrainCompensateBlockSample<TypePixel>(
                cur, refBack, cur_pitch,
                width, height,
                mv, sad,
                block, refDirectionBack, thsad, directionDisabledBack,
                planeScaleX, planeScaleY,
                x, y,
                refs, pel, subpelInterp);
            const int sampleForw = degrainCompensateBlockSample<TypePixel>(
                cur, refForw, cur_pitch,
                width, height,
                mv, sad,
                block, refDirectionForw, thsad, directionDisabledForw,
                planeScaleX, planeScaleY,
                x, y,
                refs, pel, subpelInterp);
            degrainAccumulateWeightedSampleFp32(&sampleSumBack, &weightSumBack, sampleBack, weight);
            degrainAccumulateWeightedSampleFp32(&sampleSumForw, &weightSumForw, sampleForw, weight);
        }
    }

    return make_int2(
        degrainFinalizeWeightedSampleFp32(sampleSumBack, weightSumBack, fallback),
        degrainFinalizeWeightedSampleFp32(sampleSumForw, weightSumForw, fallback));
}

template<typename Type>
__device__ int rtgmc_retouch_temporal_detail_guard_value_inline_comp(
    const int srcPix,
    const uint8_t *__restrict__ ref,
    const int x, const int y,
    const int refPitch,
    const int width, const int height,
    const RGYDegrainCompensateInlineParams &compParams,
    const int sovs, const int maxVal
) {
    const int refPix = rtgmc_retouch_read_pix<Type>(ref, x, y, refPitch, width, height);
    const int2 motionPix = rtgmcRetouchCompensateOverlapPixelValuePair<Type>(
        compParams.cur, compParams.cur_pitch,
        compParams.refBack, compParams.refForw,
        compParams.refDirBack, compParams.refDirForw,
        compParams.width, compParams.height,
        compParams.mv, compParams.sad,
        compParams.blocksX, compParams.blocksY,
        compParams.blockSize, compParams.overlap, compParams.step,
        compParams.coveredWidth, compParams.coveredHeight,
        compParams.planeScaleX, compParams.planeScaleY,
        compParams.thsad, compParams.disableMask,
        compParams.windowRamp,
        x, y,
        compParams.refs, compParams.pel, compParams.subpelInterp);
    const int motionBackPix = motionPix.x;
    const int motionForwPix = motionPix.y;
    const int lower = min(refPix, min(motionBackPix, motionForwPix)) - sovs;
    const int upper = max(refPix, max(motionBackPix, motionForwPix)) + sovs;
    return clamp(srcPix, max(0, lower), min(maxVal, upper));
}

template<typename Type>
__device__ int rtgmc_retouch_spatial_min(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height,
    const int radius, const int maxVal
) {
    int value = maxVal;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            value = min(value, rtgmc_retouch_read_pix<Type>(src, x + dx, y + dy, pitch, width, height));
        }
    }
    return value;
}

template<typename Type>
__device__ int rtgmc_retouch_spatial_max(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height,
    const int radius
) {
    int value = 0;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            value = max(value, rtgmc_retouch_read_pix<Type>(src, x + dx, y + dy, pitch, width, height));
        }
    }
    return value;
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_copy(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height, const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch,
        rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_repair1(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ ref, const int refPitch,
    const int width, const int height, const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch,
        rtgmc_retouch_repair_mode1_value<Type>(src, ref, ix, iy, srcPitch, refPitch, width, height), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_repair12(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ ref, const int refPitch,
    const int width, const int height, const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch,
        rtgmc_retouch_repair_mode12_value<Type>(src, ref, ix, iy, srcPitch, refPitch, width, height), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_removegrain12(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height, const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch,
        rtgmc_retouch_removegrain12_value<Type>(src, ix, iy, srcPitch, width, height), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_removegrain11(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height, const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch,
        rtgmc_retouch_removegrain12_value<Type>(src, ix, iy, srcPitch, width, height), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_detail_ref_vertical(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height, const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch,
        rtgmc_retouch_detail_ref_vertical_value<Type>(src, ix, iy, srcPitch, width, height), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_precise_clamp(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ ref, const int refPitch,
    const int width, const int height, const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    const int refPix = rtgmc_retouch_read_pix<Type>(ref, ix, iy, refPitch, width, height);
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, rtgmc_retouch_precise_clamp_value(srcPix, refPix, maxVal), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_detail_boost(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ blur, const int blurPitch,
    const int width, const int height,
    const float detailGain, const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    const int blurPix = rtgmc_retouch_read_pix<Type>(blur, ix, iy, blurPitch, width, height);
    const float value = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, rtgmc_retouch_round_clamp(value, maxVal), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_detail_boost_fused(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height,
    const int smode,
    const int precise,
    const float detailGain,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    const int blurPix = (smode == 2)
        ? rtgmc_retouch_detail_ref_blur_value<Type>(src, ix, iy, srcPitch, width, height, precise, maxVal)
        : rtgmc_retouch_removegrain12_value<Type>(src, ix, iy, srcPitch, width, height);
    const float value = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, rtgmc_retouch_round_clamp(value, maxVal), maxVal);
}

// 縦3画素から作るdetail_refをhalo込みで一度だけ求め、3x3二項平均で共有する。
// 1ワープで左右4画素ずつを含めて読み、縦方向の補正結果だけを共有する。
template<bool PRECISE, typename Store>
__device__ __forceinline__ void rtgmcRetouchDetailTileU8x4(
    const uint8_t *src, int srcPitch, int width, int height, float detailGain, Store store) {
    __shared__ uint32_t detail[18][32];
    const int lx = threadIdx.x, ly = threadIdx.y;
    const int x = (int)blockIdx.x * 120 + (lx - 1) * 4;
    const int y0 = blockIdx.y * 16;
    const int start = ly * 4;
    const auto load = [&](int y) {
        const auto row = src + clamp(y, 0, height - 1) * srcPitch;
        if (x >= 0 && x + 4 <= width) return *reinterpret_cast<const uint32_t *>(row + x);
        uint32_t packed = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) packed |= (uint32_t)row[clamp(x + i, 0, width - 1)] << (8 * i);
        return packed;
    };
    const auto adjust = [](uint32_t a, uint32_t b, uint32_t c) {
        const uint32_t avg = __vavgu4(__vminu4(__vminu4(a, b), c), __vmaxu4(__vmaxu4(a, b), c));
        if constexpr (PRECISE) {
            // 各バイトは中央画素の方向へ1だけ動くため、隣のバイトへの桁上がりはない。
            return avg + (__vcmpltu4(avg, b) & 0x01010101u) - (__vcmpgtu4(avg, b) & 0x01010101u);
        }
        return avg;
    };
    uint32_t saved[4];
    uint32_t prev = load(y0 + start - 1), cur = load(y0 + start);
    if (ly == 0) detail[0][lx] = adjust(load(y0 - 2), prev, cur);
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint32_t next = load(y0 + start + k + 1);
        detail[start + k + 1][lx] = adjust(prev, cur, next);
        saved[k] = cur;
        prev = cur; cur = next;
    }
    if (ly == 3) detail[17][lx] = adjust(prev, cur, load(y0 + 17));
    __syncthreads();
    if (lx == 0 || lx == 31 || x >= width) return;
    const auto horizontal = [&](int r) {
        const uint32_t mid = detail[r][lx];
        const uint32_t left = __byte_perm(detail[r][lx - 1], mid, 0x6543);
        const uint32_t right = __byte_perm(mid, detail[r][lx + 1], 0x4321);
        constexpr uint32_t mask = 0x00ff00ffu;
        return make_uint2((left & mask) + 2 * (mid & mask) + (right & mask),
            ((left >> 8) & mask) + 2 * ((mid >> 8) & mask) + ((right >> 8) & mask));
    };
    uint2 h0 = horizontal(start), h1 = horizontal(start + 1);
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const int y = y0 + start + k;
        if (y >= height) break;
        const uint2 h2 = horizontal(start + k + 2);
        const uint32_t even = h0.x + 2 * h1.x + h2.x, odd = h0.y + 2 * h1.y + h2.y;
        uint32_t out = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int pix = (saved[k] >> (8 * i)) & 255;
            const int sum = (((i & 1) ? odd : even) >> (16 * (i / 2))) & 65535;
            const int blur = (x + i <= 0 || x + i >= width - 1 || y == 0 || y == height - 1)
                ? (int)((detail[start + k + 1][lx] >> (8 * i)) & 255) : (sum + 8) >> 4;
            const float value = (float)pix + (float)(pix - blur) * detailGain;
            out |= (uint32_t)rtgmc_retouch_round_clamp(value, 255) << (8 * i);
        }
        store(x, y, out);
        h0 = h1; h1 = h2;
    }
}

template<bool PRECISE>
__global__ void kernel_rtgmc_retouch_detail_boost_ref_blur_tile_u8x4(
    uint8_t *dst, int dstPitch, const uint8_t *src, int srcPitch, int width, int height, float detailGain) {
    rtgmcRetouchDetailTileU8x4<PRECISE>(src, srcPitch, width, height, detailGain, [&](int x, int y, uint32_t out) {
        auto p = dst + y * dstPitch + x;
        if (x + 4 <= width) *reinterpret_cast<uint32_t *>(p) = out;
        else for (int i = 0; i < width - x; i++) p[i] = (uint8_t)(out >> (8 * i));
    });
}

#define RTGMC_RETOUCH_TILE_W 64
#define RTGMC_RETOUCH_TILE_H 16
#define RTGMC_RETOUCH_TILE_LOCAL_Y 4
template<typename Type, bool PRECISE>
__global__ void kernel_rtgmc_retouch_detail_boost_ref_blur_tile(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height,
    const float detailGain, const int maxVal
) {
    __shared__ int detailRef[RTGMC_RETOUCH_TILE_H + 2][RTGMC_RETOUCH_TILE_W + 2];
    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int x0 = blockIdx.x * RTGMC_RETOUCH_TILE_W;
    const int y0 = blockIdx.y * RTGMC_RETOUCH_TILE_H;
    const uint8_t *srcPtr = (const uint8_t *)src;
    // 各スレッドが連続行を担当し、縦3画素のうち上下の窓で重なる2画素を再利用する。
    constexpr int rows = RTGMC_RETOUCH_TILE_H / RTGMC_RETOUCH_TILE_LOCAL_Y;
    static_assert(rows * RTGMC_RETOUCH_TILE_LOCAL_Y == RTGMC_RETOUCH_TILE_H);
    // 内側タイルでは境界クランプを省き、Stage 1で読んだ元画素4行をレジスタへ保持してStage 2のグローバル再読込を排除する。
    const bool fastInterior = (x0 >= 1) && (x0 + RTGMC_RETOUCH_TILE_W < width)
        && (y0 >= 2) && (y0 + RTGMC_RETOUCH_TILE_H + 2 <= height);
    if (fastInterior) {
        const int x = x0 + lx;
        const int iyBegin = (ly == 0) ? 0 : (ly * rows + 1);
        const int iyEnd = (ly == RTGMC_RETOUCH_TILE_LOCAL_Y - 1) ? (RTGMC_RETOUCH_TILE_H + 2) : ((ly + 1) * rows + 1);
        int srcSaved[4];
        {
            const Type *colBase = (const Type *)(srcPtr + x * (int)sizeof(Type));
            const int pitchT = srcPitch / (int)sizeof(Type);
            int upper = (int)colBase[(y0 - 2 + iyBegin) * pitchT];
            int center = (int)colBase[(y0 - 1 + iyBegin) * pitchT];
            for (int iy = iyBegin; iy < iyEnd; iy++) {
                const int lower = (int)colBase[(y0 + iy) * pitchT];
                const int value = (min(min(upper, center), lower) + max(max(upper, center), lower) + 1) >> 1;
                detailRef[iy][lx + 1] = PRECISE ? rtgmc_retouch_precise_clamp_value(value, center, maxVal) : value;
                const int outRow = iy - 1 - ly * rows;
                if ((unsigned int)outRow < (unsigned int)rows) {
                    srcSaved[outRow] = center;
                }
                upper = center;
                center = lower;
            }
        }
        if (lx < 2) {
            const int ix = (lx == 0) ? 0 : (RTGMC_RETOUCH_TILE_W + 1);
            const int sx = x0 - 1 + ix;
            const Type *colBase = (const Type *)(srcPtr + sx * (int)sizeof(Type));
            const int pitchT = srcPitch / (int)sizeof(Type);
            int upper = (int)colBase[(y0 - 2 + iyBegin) * pitchT];
            int center = (int)colBase[(y0 - 1 + iyBegin) * pitchT];
            for (int iy = iyBegin; iy < iyEnd; iy++) {
                const int lower = (int)colBase[(y0 + iy) * pitchT];
                const int value = (min(min(upper, center), lower) + max(max(upper, center), lower) + 1) >> 1;
                detailRef[iy][ix] = PRECISE ? rtgmc_retouch_precise_clamp_value(value, center, maxVal) : value;
                upper = center;
                center = lower;
            }
        }
        __syncthreads();
        const auto horizontal = [&](int r) {
            return detailRef[r][lx] + 2 * detailRef[r][lx + 1] + detailRef[r][lx + 2];
        };
        const int outBase = ly * rows;
        int h0 = horizontal(outBase), h1 = horizontal(outBase + 1);
        #pragma unroll
        for (int k = 0; k < rows; k++) {
            const int iy = outBase + k;
            const int h2 = horizontal(iy + 2);
            const int blurPix = (h0 + 2 * h1 + h2 + 8) >> 4;
            h0 = h1;
            h1 = h2;
            const int srcPix = srcSaved[k];
            const float value = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
            rtgmc_retouch_write_pix<Type>((uint8_t *)dst, x, y0 + iy, dstPitch, rtgmc_retouch_round_clamp(value, maxVal), maxVal);
        }
        return;
    }
    for (int ix = lx; ix < RTGMC_RETOUCH_TILE_W + 2; ix += RTGMC_RETOUCH_TILE_W) {
        const int px = x0 - 1 + ix;
        const int start = ly * rows;
        const int end = start + rows + (ly == RTGMC_RETOUCH_TILE_LOCAL_Y - 1 ? 2 : 0);
        int upper = rtgmc_retouch_read_pix<Type>(srcPtr, px, y0 - 2 + start, srcPitch, width, height);
        int center = rtgmc_retouch_read_pix<Type>(srcPtr, px, y0 - 1 + start, srcPitch, width, height);
        for (int iy = start; iy < end; iy++) {
            const int lower = rtgmc_retouch_read_pix<Type>(srcPtr, px, y0 + iy, srcPitch, width, height);
            // 中央値を除いた2画素の和は最小値と最大値の和に等しい。
            const int value = (min(min(upper, center), lower) + max(max(upper, center), lower) + 1) >> 1;
            detailRef[iy][ix] = PRECISE ? rtgmc_retouch_precise_clamp_value(value, center, maxVal) : value;
            upper = center;
            center = lower;
        }
    }
    __syncthreads();
    const int x = x0 + lx;
    if (x >= width) return;
    const auto horizontal = [&](int r) {
        return detailRef[r][lx] + 2 * detailRef[r][lx + 1] + detailRef[r][lx + 2];
    };
    int h0 = horizontal(ly * rows), h1 = horizontal(ly * rows + 1);
    for (int iy = ly * rows; iy < (ly + 1) * rows; iy++) {
        const int y = y0 + iy;
        if (y >= height) break;
        const int srcPix = rtgmc_retouch_read_pix<Type>(srcPtr, x, y, srcPitch, width, height);
        const int h2 = horizontal(iy + 2);
        const int blurPix = (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1)
            ? detailRef[iy + 1][lx + 1] : ((h0 + 2 * h1 + h2 + 8) >> 4);
        h0 = h1;
        h1 = h2;
        const float value = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
        rtgmc_retouch_write_pix<Type>((uint8_t *)dst, x, y, dstPitch, rtgmc_retouch_round_clamp(value, maxVal), maxVal);
    }
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_detail_boost_edge_narrow_fused(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height,
    const int smode,
    const int precise,
    const float detailGain,
    const float edgeNarrowingGain,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    const int blurPix = (smode == 2)
        ? rtgmc_retouch_detail_ref_blur_value<Type>(src, ix, iy, srcPitch, width, height, precise, maxVal)
        : rtgmc_retouch_removegrain12_value<Type>(src, ix, iy, srcPitch, width, height);
    const float boosted = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
    const int boostedPix = rtgmc_retouch_round_clamp(boosted, maxVal);
    const int centerDiff = rtgmc_retouch_horizontal_balance_delta_value<Type>(src, ix, iy, srcPitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int smoothDiff = rtgmc_retouch_area_balance_delta_value<Type>(src, ix, iy, srcPitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int correction = rtgmc_retouch_stronger_non_neutral(smoothDiff, centerDiff, rangeHalf);
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, rtgmc_retouch_add_diff_value(boostedPix, correction, rangeHalf, maxVal), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_edge_narrow_delta(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height,
    const float edgeNarrowingGain,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch,
        rtgmc_retouch_vertical_balance_delta_value<Type>(src, ix, iy, srcPitch, width, height, edgeNarrowingGain, rangeHalf, maxVal), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_blur_h(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height, const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch,
        rtgmc_retouch_blur10h_value<Type>(src, ix, iy, srcPitch, width, height), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_edge_narrow_guard_delta(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    const int rgPix = rtgmc_retouch_removegrain_smooth_value<Type>(src, ix, iy, srcPitch, width, height);
    const int value = rtgmc_retouch_stronger_non_neutral(rgPix, srcPix, rangeHalf);
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, value, maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_edge_narrow_guard_delta11(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    const int rgPix = rtgmc_retouch_removegrain_smooth_value<Type>(src, ix, iy, srcPitch, width, height);
    const int value = rtgmc_retouch_stronger_non_neutral(rgPix, srcPix, rangeHalf);
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, value, maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_adddiff(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ diff, const int diffPitch,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    const int diffPix = rtgmc_retouch_read_pix<Type>(diff, ix, iy, diffPitch, width, height);
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, rtgmc_retouch_add_diff_value(srcPix, diffPix, rangeHalf, maxVal), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_edge_narrow_fused(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ base, const int basePitch,
    const int width, const int height,
    const float edgeNarrowingGain,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    const int centerDiff = rtgmc_retouch_horizontal_balance_delta_value<Type>(base, ix, iy, basePitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int smoothDiff = rtgmc_retouch_area_balance_delta_value<Type>(base, ix, iy, basePitch, width, height, edgeNarrowingGain, rangeHalf, maxVal);
    const int correction = rtgmc_retouch_stronger_non_neutral(smoothDiff, centerDiff, rangeHalf);
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, rtgmc_retouch_add_diff_value(srcPix, correction, rangeHalf, maxVal), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_make_delta(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ base, const int basePitch,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    const int srcPix = rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    const int basePix = rtgmc_retouch_read_pix<Type>(base, ix, iy, basePitch, width, height);
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, rtgmc_retouch_make_diff_value(srcPix, basePix, rangeHalf, maxVal), maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_smooth_delta_fused(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ base, const int basePitch,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch,
        rtgmc_retouch_removegrain12_diff_value<Type>(src, srcPitch, base, basePitch, ix, iy, width, height, rangeHalf, maxVal), maxVal);
}

template<typename Type>
__device__ float rtgmc_retouch_gauss_weight(const int targetPos, const float srcPos) {
    const float delta = (float)targetPos - (srcPos - 0.5f);
    return exp2f(-(RTGMC_RETOUCH_BACKBLEND_GAUSS_P * 0.1f) * delta * delta);
}

template<typename Type>
__device__ float rtgmc_retouch_gauss_h_value(
    const uint8_t *__restrict__ src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    (void)height;
    const float srcX = (float)x + 0.5f;
    const int srcFirstX = max(0, (int)floorf(srcX - RTGMC_RETOUCH_BACKBLEND_GAUSS_RADIUS));
    const int srcEndX = min(width - 1, (int)ceilf(srcX + RTGMC_RETOUCH_BACKBLEND_GAUSS_RADIUS));
    float clr = 0.0f;
    float sumWeight = 0.0f;
    for (int ix = srcFirstX; ix <= srcEndX; ix++) {
        const float wx = rtgmc_retouch_gauss_weight<Type>(ix, srcX);
        sumWeight += wx;
        clr += (float)rtgmc_retouch_read_pix<Type>(src, ix, y, pitch, width, height) * wx;
    }
    return (sumWeight > 0.0f) ? (clr / sumWeight) : 0.0f;
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_gauss_soft_delta(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const int width, const int height,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;

    const float srcY = (float)iy + 0.5f;
    const int srcFirstY = max(0, (int)floorf(srcY - RTGMC_RETOUCH_BACKBLEND_GAUSS_RADIUS));
    const int srcEndY = min(height - 1, (int)ceilf(srcY + RTGMC_RETOUCH_BACKBLEND_GAUSS_RADIUS));
    float clr = 0.0f;
    float sumWeight = 0.0f;
    for (int jy = srcFirstY; jy <= srcEndY; jy++) {
        const float wy = rtgmc_retouch_gauss_weight<Type>(jy, srcY);
        sumWeight += wy;
        clr += rtgmc_retouch_gauss_h_value<Type>(src, ix, jy, srcPitch, width, height) * wy;
    }
    if (sumWeight > 0.0f) {
        clr /= sumWeight;
    }
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, (int)(clamp(clr, 0.0f, (float)maxVal) + 0.5f), maxVal);
}

struct RtgmcRetouchTemporalPlane {
    uint8_t *dst;
    int dstPitch;
    const uint8_t *src;
    int srcPitch;
    const uint8_t *ref;
    int refPitch;
    const uint8_t *back;
    int backPitch;
    const uint8_t *forw;
    int forwPitch;
};

// 色差2面の強調と時間方向の制限をまとめ、丸め後の強調結果をそのまま制限する。
template<bool PRECISE>
__global__ void kernel_rtgmc_retouch_detail_boost_limit_temporal_uv_u8x4(
    RtgmcRetouchTemporalPlane u, RtgmcRetouchTemporalPlane v, int width, int height, float detailGain, int sovs) {
    const auto p = blockIdx.z ? v : u;
    const uint32_t margin = (uint32_t)sovs * 0x01010101u;
    rtgmcRetouchDetailTileU8x4<PRECISE>(p.src, p.srcPitch, width, height, detailGain, [&](int x, int y, uint32_t boosted) {
        const auto load = [&](const uint8_t *src, int pitch) {
            const auto ptr = src + y * pitch + x;
            if (x + 4 <= width) return *reinterpret_cast<const uint32_t *>(ptr);
            uint32_t value = 0;
            for (int i = 0; i < width - x; i++) value |= (uint32_t)ptr[i] << (8 * i);
            return value;
        };
        const uint32_t ref = load(p.ref, p.refPitch);
        uint32_t lo = ref, hi = ref;
        if (p.back != p.ref || p.forw != p.ref || p.backPitch != p.refPitch || p.forwPitch != p.refPitch) {
            const uint32_t back = load(p.back, p.backPitch), forw = load(p.forw, p.forwPitch);
            lo = __vminu4(ref, __vminu4(back, forw));
            hi = __vmaxu4(ref, __vmaxu4(back, forw));
        }
        const uint32_t result = __vminu4(__vmaxu4(boosted, __vsubus4(lo, margin)), __vaddus4(hi, margin));
        auto dst = p.dst + y * p.dstPitch + x;
        if (x + 4 <= width) *reinterpret_cast<uint32_t *>(dst) = result;
        else for (int i = 0; i < width - x; i++) dst[i] = (uint8_t)(result >> (8 * i));
    });
}

// 8bit時間方向リミット専用の4画素一括処理カーネル (出力はkernel_rtgmc_retouch_limitと完全一致)。
__global__ void kernel_rtgmc_retouch_limit_temporal_u8x4(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ ref, const int refPitch,
    const uint8_t *__restrict__ motionBack, const int motionBackPitch,
    const uint8_t *__restrict__ motionForw, const int motionForwPitch,
    const int width, const int height,
    const int sovs
) {
    const int ix = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    if (ix + 3 < width) {
        const uint32_t sP = *reinterpret_cast<const uint32_t *>(src + iy * srcPitch + ix);
        const uint32_t rP = *reinterpret_cast<const uint32_t *>(ref + iy * refPitch + ix);
        const uint32_t mbP = *reinterpret_cast<const uint32_t *>(motionBack + iy * motionBackPitch + ix);
        const uint32_t mfP = *reinterpret_cast<const uint32_t *>(motionForw + iy * motionForwPitch + ix);
        uint32_t outP = 0u;
        #pragma unroll
        for (int px = 0; px < 4; ++px) {
            const int s = (int)((sP >> (px * 8)) & 0xffu);
            const int r = (int)((rP >> (px * 8)) & 0xffu);
            const int mb = (int)((mbP >> (px * 8)) & 0xffu);
            const int mf = (int)((mfP >> (px * 8)) & 0xffu);
            const int lo = max(0, min(r, min(mb, mf)) - sovs);
            const int hi = min(255, max(r, max(mb, mf)) + sovs);
            outP |= ((uint32_t)clamp(s, lo, hi)) << (px * 8);
        }
        *reinterpret_cast<uint32_t *>(dst + iy * dstPitch + ix) = outP;
    } else {
        for (int px = 0; px < 4 && ix + px < width; ++px) {
            const int x = ix + px;
            const int s = (int)src[iy * srcPitch + x];
            const int r = (int)ref[iy * refPitch + x];
            const int mb = (int)motionBack[iy * motionBackPitch + x];
            const int mf = (int)motionForw[iy * motionForwPitch + x];
            const int lo = max(0, min(r, min(mb, mf)) - sovs);
            const int hi = min(255, max(r, max(mb, mf)) + sovs);
            dst[iy * dstPitch + x] = (uint8_t)clamp(s, lo, hi);
        }
    }
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_limit(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ base, const int basePitch,
    const uint8_t *__restrict__ ref, const int refPitch,
    const uint8_t *__restrict__ motionBack, const int motionBackPitch,
    const uint8_t *__restrict__ motionForw, const int motionForwPitch,
    const int width, const int height,
    const int slmode,
    const int slrad,
    const int sovs,
    const float limitStrength,
    const int useTemporalLimit,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;

    float value = (float)rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    if ((slmode == 2 || slmode == 4) && useTemporalLimit != 0) {
        value = (float)rtgmc_retouch_temporal_detail_guard_value<Type>(
            rtgmc_retouch_round_clamp(value, maxVal),
            ref, motionBack, motionForw,
            ix, iy,
            refPitch, motionBackPitch, motionForwPitch,
            width, height,
            sovs, maxVal);
    } else if (slmode == 1 || slmode == 2 || slmode == 4 || limitStrength > 0.0f) {
        const int radius = clamp(slrad, 1, 3);
        const float localMin = (float)max(0, rtgmc_retouch_spatial_min<Type>(base, ix, iy, basePitch, width, height, radius, maxVal) - sovs);
        const float localMax = (float)min(maxVal, rtgmc_retouch_spatial_max<Type>(base, ix, iy, basePitch, width, height, radius) + sovs);
        const float limited = clamp(value, localMin, localMax);
        const float strength = (slmode == 1 || slmode == 2) ? 1.0f : clamp(limitStrength, 0.0f, 1.0f);
        value = value + (limited - value) * strength;
    }
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, rtgmc_retouch_round_clamp(value, maxVal), maxVal);
}

// 32画素ブロック・半分重複・整数画素探索では、16x16画素で参照する最大4ブロックが共通になる。
__device__ __forceinline__ int2 rtgmcRetouchCompensate16(const RGYDegrainCompensateInlineParams &p, int x, int y) {
    __shared__ int3 motion[2][4];
    const int bx = min((int)blockIdx.x, p.blocksX - 1);
    const int by = min((int)blockIdx.y, p.blocksY - 1);
    const bool prevX = bx > 0 && bx == blockIdx.x;
    const bool prevY = by > 0 && by == blockIdx.y;
    const int tx = threadIdx.x, ty = threadIdx.y;
    if (ty == 0 && tx < 8) {
        const int dir = tx / 4, k = tx % 4;
        const int ref = dir ? p.refDirForw : p.refDirBack;
        // 重複しない端では主ブロックを複製し、重みを0にする。
        const int block = (by - (prevY && (k & 2))) * p.blocksX + bx - (prevX && (k & 1));
        const int valid = degrainReferenceIsValid(p.mv, p.sad, block, ref, p.thsad,
            degrainRefDirectionDisabled(p.disableMask, ref), p.refs);
        const auto mv = p.mv[degrainRefIndex(block, ref, p.refs)];
        motion[dir][k] = valid ? make_int3(mv.dx, mv.dy, 1) : make_int3(0, 0, 0);
    }
    __syncthreads();
    const int fallback = degrainPixelLoad<uint8_t>(p.cur, p.cur_pitch, p.width, p.height, x, y);
    if (!degrainIsCoveredPixel(x, y, p.coveredWidth, p.coveredHeight)) return make_int2(fallback, fallback);
    const float wx = prevX ? p.windowRamp[tx] : 0.0f;
    const float wy = prevY ? p.windowRamp[16 + ty] : 0.0f;
    const auto compensate = [&](int dir, const uint8_t *ref) {
        const auto first = motion[dir][0];
        const auto sample = [&](int3 m) {
            return m.z ? degrainPixelLoadMirror<uint8_t>(ref, p.cur_pitch, p.width, p.height, x + m.x, y + m.y) : fallback;
        };
        bool same = true;
        #pragma unroll
        for (int k = 1; k < 4; k++) {
            const auto m = motion[dir][k];
            same &= first.x == m.x && first.y == m.y && first.z == m.z;
        }
        if (same) return sample(first);
        float sum = 0.0f, weights = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const float weight = ((k & 1) ? wx : 1.0f - wx) * ((k & 2) ? wy : 1.0f - wy);
            degrainAccumulateWeightedSampleFp32(&sum, &weights, sample(motion[dir][k]), weight);
        }
        return degrainFinalizeWeightedSampleFp32(sum, weights, fallback);
    };
    return make_int2(compensate(0, p.refBack), compensate(1, p.refForw));
}

// 8bit / pel==1 / blockSize==32 / overlap==16 / step==16 / scale==1 向け専用 4画素/スレッド版:
// local=(4,16) で16x16重複タイルを横4画素 uint32_t 一括ロード/ストア処理し、
// MV/SAD と windowRamp を共有メモリへキャッシュした上で同一MV畳み込みと不要なcur読込スキップを行う。
__global__ void kernel_rtgmc_retouch_limit_inline_comp_u8x4(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ ref, const int refPitch,
    const RGYDegrainCompensateInlineParams p,
    const int width, const int height,
    const int sovs
) {
    __shared__ int3 sMotion[2][4];
    __shared__ float sRampX[16];
    __shared__ float sRampY[16];

    const int lx = (int)threadIdx.x;
    const int ly = (int)threadIdx.y;
    const int lid = ly * 4 + lx;
    const int gx = (int)blockIdx.x;
    const int gy = (int)blockIdx.y;
    const int bx = min(gx, p.blocksX - 1);
    const int by = min(gy, p.blocksY - 1);
    const bool prevX = bx > 0 && bx == gx;
    const bool prevY = by > 0 && by == gy;

    if (lid < 8) {
        const int dir = lid >> 2;
        const int k = lid & 3;
        const int refDir = dir ? p.refDirForw : p.refDirBack;
        const int block = (by - (prevY && (k & 2))) * p.blocksX + bx - (prevX && (k & 1));
        const int valid = degrainReferenceIsValid(p.mv, p.sad, block, refDir, p.thsad,
            degrainRefDirectionDisabled(p.disableMask, refDir), p.refs);
        const auto mv = p.mv[degrainRefIndex(block, refDir, p.refs)];
        sMotion[dir][k] = valid ? make_int3(mv.dx, mv.dy, 1) : make_int3(0, 0, 0);
    }
    if (lid < 16) {
        sRampX[lid] = p.windowRamp[lid];
        sRampY[lid] = p.windowRamp[16 + lid];
    }
    __syncthreads();

    const int ix = gx * 16 + lx * 4;
    const int iy = gy * 16 + ly;
    if (ix >= width || iy >= height) return;

    const bool full4 = (ix + 4 <= min(min(width, p.width), p.coveredWidth)) && (iy < min(height, p.coveredHeight));
    if (full4) {
        const int3 mB0 = sMotion[0][0];
        const bool sameBack = (mB0.x == sMotion[0][1].x && mB0.y == sMotion[0][1].y && mB0.z == sMotion[0][1].z)
            && (mB0.x == sMotion[0][2].x && mB0.y == sMotion[0][2].y && mB0.z == sMotion[0][2].z)
            && (mB0.x == sMotion[0][3].x && mB0.y == sMotion[0][3].y && mB0.z == sMotion[0][3].z);
        const int3 mF0 = sMotion[1][0];
        const bool sameForw = (mF0.x == sMotion[1][1].x && mF0.y == sMotion[1][1].y && mF0.z == sMotion[1][1].z)
            && (mF0.x == sMotion[1][2].x && mF0.y == sMotion[1][2].y && mF0.z == sMotion[1][2].z)
            && (mF0.x == sMotion[1][3].x && mF0.y == sMotion[1][3].y && mF0.z == sMotion[1][3].z);

        const bool needFallback = (!sameBack || !mB0.z) || (!sameForw || !mF0.z);
        const uint32_t fbPacked = needFallback ? *reinterpret_cast<const uint32_t *>(p.cur + iy * p.cur_pitch + ix) : 0u;
        int fb[4];
        #pragma unroll
        for (int px = 0; px < 4; ++px) fb[px] = (int)((fbPacked >> (px * 8)) & 0xffu);

        auto loadRef4 = [&](const uint8_t *refPtr, const int3 m, int out[4]) {
            if (!m.z) {
                #pragma unroll
                for (int px = 0; px < 4; ++px) out[px] = fb[px];
                return;
            }
            const int sx = ix + m.x;
            const int sy = degrainMirrorCoord(iy + m.y, p.height);
            const uint8_t *row = refPtr + sy * p.cur_pitch;
            if (sx >= 0 && sx <= p.width - 4) {
                #pragma unroll
                for (int px = 0; px < 4; ++px) out[px] = (int)row[sx + px];
            } else {
                #pragma unroll
                for (int px = 0; px < 4; ++px) out[px] = (int)row[degrainMirrorCoord(sx + px, p.width)];
            }
        };

        int mBack[4], mForw[4];
        const float wy = prevY ? sRampY[ly] : 0.0f;
        if (sameBack) {
            loadRef4(p.refBack, mB0, mBack);
        } else {
            float sum[4] = {}, wsum[4] = {};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int s[4];
                loadRef4(p.refBack, sMotion[0][k], s);
                const float wyK = (k & 2) ? wy : (1.0f - wy);
                #pragma unroll
                for (int px = 0; px < 4; ++px) {
                    const float wx = prevX ? sRampX[lx * 4 + px] : 0.0f;
                    const float w = ((k & 1) ? wx : (1.0f - wx)) * wyK;
                    degrainAccumulateWeightedSampleFp32(&sum[px], &wsum[px], s[px], w);
                }
            }
            #pragma unroll
            for (int px = 0; px < 4; ++px) mBack[px] = degrainFinalizeWeightedSampleFp32(sum[px], wsum[px], fb[px]);
        }
        if (sameForw) {
            loadRef4(p.refForw, mF0, mForw);
        } else {
            float sum[4] = {}, wsum[4] = {};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int s[4];
                loadRef4(p.refForw, sMotion[1][k], s);
                const float wyK = (k & 2) ? wy : (1.0f - wy);
                #pragma unroll
                for (int px = 0; px < 4; ++px) {
                    const float wx = prevX ? sRampX[lx * 4 + px] : 0.0f;
                    const float w = ((k & 1) ? wx : (1.0f - wx)) * wyK;
                    degrainAccumulateWeightedSampleFp32(&sum[px], &wsum[px], s[px], w);
                }
            }
            #pragma unroll
            for (int px = 0; px < 4; ++px) mForw[px] = degrainFinalizeWeightedSampleFp32(sum[px], wsum[px], fb[px]);
        }

        const uint32_t srcPacked = *reinterpret_cast<const uint32_t *>(src + iy * srcPitch + ix);
        const uint32_t refPacked = *reinterpret_cast<const uint32_t *>(ref + iy * refPitch + ix);
        uint32_t outPacked = 0u;
        #pragma unroll
        for (int px = 0; px < 4; ++px) {
            const int sVal = (int)((srcPacked >> (px * 8)) & 0xffu);
            const int rVal = (int)((refPacked >> (px * 8)) & 0xffu);
            const int lo = max(0, min(rVal, min(mBack[px], mForw[px])) - sovs);
            const int hi = min(255, max(rVal, max(mBack[px], mForw[px])) + sovs);
            outPacked |= ((uint32_t)clamp(sVal, lo, hi)) << (px * 8);
        }
        *reinterpret_cast<uint32_t *>(dst + iy * dstPitch + ix) = outPacked;
        return;
    }

    for (int px = 0; px < 4; ++px) {
        const int x = ix + px;
        if (x >= width) break;
        const int fb = degrainPixelLoad<uint8_t>(p.cur, p.cur_pitch, p.width, p.height, x, iy);
        int mb = fb, mf = fb;
        if (degrainIsCoveredPixel(x, iy, p.coveredWidth, p.coveredHeight)) {
            const float wx = prevX ? sRampX[lx * 4 + px] : 0.0f;
            const float wy = prevY ? sRampY[ly] : 0.0f;
            auto comp1 = [&](int dir, const uint8_t *refPtr) {
                float sum = 0.0f, wsum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int3 m = sMotion[dir][k];
                    const int s = m.z ? degrainPixelLoadMirror<uint8_t>(refPtr, p.cur_pitch, p.width, p.height, x + m.x, iy + m.y) : fb;
                    const float w = ((k & 1) ? wx : (1.0f - wx)) * ((k & 2) ? wy : (1.0f - wy));
                    degrainAccumulateWeightedSampleFp32(&sum, &wsum, s, w);
                }
                return degrainFinalizeWeightedSampleFp32(sum, wsum, fb);
            };
            mb = comp1(0, p.refBack);
            mf = comp1(1, p.refForw);
        }
        const int center = (int)ref[iy * refPitch + x];
        const int lo = max(0, min(center, min(mb, mf)) - sovs);
        const int hi = min(255, max(center, max(mb, mf)) + sovs);
        dst[iy * dstPitch + x] = (uint8_t)clamp((int)src[iy * srcPitch + x], lo, hi);
    }
}

template<typename Type>
__global__ void kernel_rtgmc_retouch_limit_inline_comp(
    uint8_t *__restrict__ dst, const int dstPitch,
    const uint8_t *__restrict__ src, const int srcPitch,
    const uint8_t *__restrict__ ref, const int refPitch,
    const RGYDegrainCompensateInlineParams compParams,
    const int width, const int height,
    const int sovs,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if constexpr (sizeof(Type) == 1) {
        if (blockDim.x == 16) {
            // 共有メモリへの書き込みがあるので、端の画素も同期に参加する。
            const auto motion = rtgmcRetouchCompensate16(compParams, ix, iy);
            if (ix >= width || iy >= height) return;
            const int center = ref[iy * refPitch + ix];
            const int lo = min(center, min(motion.x, motion.y)) - sovs;
            const int hi = max(center, max(motion.x, motion.y)) + sovs;
            dst[iy * dstPitch + ix] = (uint8_t)clamp((int)src[iy * srcPitch + ix], max(0, lo), min(maxVal, hi));
            return;
        }
    }
    if (ix >= width || iy >= height) return;

    const float value = (float)rtgmc_retouch_read_pix<Type>(src, ix, iy, srcPitch, width, height);
    const int result = rtgmc_retouch_temporal_detail_guard_value_inline_comp<Type>(
        rtgmc_retouch_round_clamp(value, maxVal),
        ref, ix, iy, refPitch,
        width, height,
        compParams,
        sovs, maxVal);
    rtgmc_retouch_write_pix<Type>(dst, ix, iy, dstPitch, result, maxVal);
}

NVEncFilterRtgmcRetouch::NVEncFilterRtgmcRetouch() :
    NVEncFilter(),
    m_buildOptions(),
    m_lumaDump(),
    m_lumaDumpPath(),
    m_lumaDumpStage("edge_narrow_blur_delta"),
    m_lumaDumpTarget(),
    m_lumaDumpMaxFrames(0),
    m_lumaDumpFrameCount(0),
    m_lumaDumpEnabled(false),
    m_lumaDumpHeaderWritten(false),
    m_lumaDumpChroma(false),
    m_useKernel(false),
    m_temporalLimitFrames(),
    m_spatialLimitBaseFrame(nullptr),
    m_loggedTemporalFallback(false) {
    m_name = _T("rtgmc-retouch");
}

NVEncFilterRtgmcRetouch::~NVEncFilterRtgmcRetouch() {
    close();
}

RGY_ERR NVEncFilterRtgmcRetouch::checkParam(const std::shared_ptr<NVEncFilterParamRtgmcRetouch> &prm) {
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->frameIn.width <= 0 || prm->frameIn.height <= 0
        || prm->frameOut.width <= 0 || prm->frameOut.height <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid frame size.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->frameIn.csp != prm->frameOut.csp
        || prm->frameIn.width != prm->frameOut.width
        || prm->frameIn.height != prm->frameOut.height) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-retouch requires identical input/output csp and resolution.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->rtgmc_retouch.sharpness < 0.0f || prm->rtgmc_retouch.sharpness > 1.0f) {
        prm->rtgmc_retouch.sharpness = clamp(prm->rtgmc_retouch.sharpness, 0.0f, 1.0f);
        AddMessage(RGY_LOG_WARN, _T("rtgmc-retouch sharpness should be in range of %.1f - %.1f.\n"), 0.0f, 1.0f);
    }
    if (prm->rtgmc_retouch.limit < 0.0f || prm->rtgmc_retouch.limit > 1.0f) {
        prm->rtgmc_retouch.limit = clamp(prm->rtgmc_retouch.limit, 0.0f, 1.0f);
        AddMessage(RGY_LOG_WARN, _T("rtgmc-retouch limit should be in range of %.1f - %.1f.\n"), 0.0f, 1.0f);
    }
    if (prm->rtgmc_retouch.smode < 0 || prm->rtgmc_retouch.smode > 2) {
        prm->rtgmc_retouch.smode = clamp(prm->rtgmc_retouch.smode, 0, 2);
        AddMessage(RGY_LOG_WARN, _T("rtgmc-retouch smode should be in range of 0 - 2.\n"));
    }
    if (prm->rtgmc_retouch.slmode < 0 || prm->rtgmc_retouch.slmode > 4) {
        prm->rtgmc_retouch.slmode = clamp(prm->rtgmc_retouch.slmode, 0, 4);
        AddMessage(RGY_LOG_WARN, _T("rtgmc-retouch slmode should be in range of 0 - 4.\n"));
    }
    if (prm->rtgmc_retouch.slrad < 0 || prm->rtgmc_retouch.slrad > 3) {
        prm->rtgmc_retouch.slrad = clamp(prm->rtgmc_retouch.slrad, 0, 3);
        AddMessage(RGY_LOG_WARN, _T("rtgmc-retouch slrad should be in range of 0 - 3.\n"));
    }
    if (prm->rtgmc_retouch.sovs < 0) {
        prm->rtgmc_retouch.sovs = 0;
        AddMessage(RGY_LOG_WARN, _T("rtgmc-retouch sovs should be 0 or greater.\n"));
    }
    if (prm->rtgmc_retouch.svthin < 0.0f || prm->rtgmc_retouch.svthin > 1.0f) {
        prm->rtgmc_retouch.svthin = clamp(prm->rtgmc_retouch.svthin, 0.0f, 1.0f);
        AddMessage(RGY_LOG_WARN, _T("rtgmc-retouch svthin should be in range of %.1f - %.1f.\n"), 0.0f, 1.0f);
    }
    if (prm->rtgmc_retouch.sbb < 0 || prm->rtgmc_retouch.sbb > 3) {
        prm->rtgmc_retouch.sbb = clamp(prm->rtgmc_retouch.sbb, 0, 3);
        AddMessage(RGY_LOG_WARN, _T("rtgmc-retouch sbb should be in range of 0 - 3.\n"));
    }
    if ((prm->rtgmc_retouch.smode == 0 || prm->rtgmc_retouch.sharpness <= 0.0f || prm->rtgmc_retouch.slrad <= 0)
        && prm->rtgmc_retouch.slmode < 3) {
        prm->rtgmc_retouch.slmode = 0;
    }
    if (prm->rtgmc_retouch.slmode >= 3 && prm->skipPostTR2LimitModes) {
        AddMessage(RGY_LOG_DEBUG, _T("rtgmc-retouch slmode=%d is a post-TR2 mode and is not applied in this stage.\n"), prm->rtgmc_retouch.slmode);
    }
    return RGY_ERR_NONE;
}

void NVEncFilterRtgmcRetouch::setSpatialLimitBaseFrame(const RGYFrameInfo *frame) {
    m_spatialLimitBaseFrame = frame;
}

void NVEncFilterRtgmcRetouch::clearSpatialLimitBaseFrame() {
    m_spatialLimitBaseFrame = nullptr;
}

void NVEncFilterRtgmcRetouch::setTemporalLimitFrames(const RGYRtgmcRetouchTemporalLimitFrames &frames) {
    m_temporalLimitFrames = frames;
    m_temporalLimitFrames.useInlineComp = false;
    m_loggedTemporalFallback = false;
}

void NVEncFilterRtgmcRetouch::clearTemporalLimitFrames() {
    m_temporalLimitFrames = RGYRtgmcRetouchTemporalLimitFrames();
    m_loggedTemporalFallback = false;
}

void NVEncFilterRtgmcRetouch::setTemporalLimitInlineComp(const RGYFrameInfo *ref, const std::array<RGYDegrainCompensateInlineParams, 3> &params, bool processChroma) {
    m_temporalLimitFrames.ref = ref;
    m_temporalLimitFrames.motionBack = nullptr;
    m_temporalLimitFrames.motionForw = nullptr;
    m_temporalLimitFrames.useInlineComp = true;
    m_temporalLimitFrames.inlineCompChroma = processChroma;
    m_temporalLimitFrames.inlineCompParams = params;
    m_loggedTemporalFallback = false;
}

bool NVEncFilterRtgmcRetouch::temporalLimitFramesCompatible(const RGYFrameInfo *srcFrame) const {
    const auto &frames = m_temporalLimitFrames;
    if (frames.useInlineComp) {
        return isFrameCompatible(srcFrame, frames.ref);
    }
    return isFrameCompatible(srcFrame, frames.ref)
        && isFrameCompatible(srcFrame, frames.motionBack)
        && isFrameCompatible(srcFrame, frames.motionForw);
}

bool NVEncFilterRtgmcRetouch::temporalLimitFramesReady(const RGYFrameInfo *srcFrame) const {
    return m_temporalLimitFrames.valid() && temporalLimitFramesCompatible(srcFrame);
}

RGY_ERR NVEncFilterRtgmcRetouch::buildKernels(const std::shared_ptr<NVEncFilterParamRtgmcRetouch> &prm) {
    const int bitdepth = RGY_CSP_BIT_DEPTH[prm->frameOut.csp];
    const int pixelMax = (bitdepth >= 16) ? std::numeric_limits<uint16_t>::max() : ((1 << bitdepth) - 1);
    const int rangeHalf = 1 << (bitdepth - 1);
    m_buildOptions = strsprintf(
        "Type=%s bit_depth=%d max_val=%d range_half=%d",
        bitdepth > 8 ? "ushort" : "uchar",
        bitdepth,
        pixelMax,
        rangeHalf);
    m_useKernel = bitdepth <= 16;
    return m_useKernel ? RGY_ERR_NONE : RGY_ERR_UNSUPPORTED;
}

RGY_ERR NVEncFilterRtgmcRetouch::initLumaDump(const RGYFrameInfo &frameInfo, const NVEncFilterParamRtgmcRetouch &prm) {
    UNREFERENCED_PARAMETER(prm);
    m_lumaDumpEnabled = false;
    m_lumaDumpHeaderWritten = false;
    m_lumaDumpFrameCount = 0;
    m_lumaDumpMaxFrames = 0;
    m_lumaDumpPath.clear();
    m_lumaDumpStage = "edge_narrow_blur_delta";
    m_lumaDumpTarget.clear();
    m_lumaDumpChroma = false;
    if (m_lumaDump.is_open()) {
        m_lumaDump.close();
    }

    const char *dumpPathEnv = std::getenv("NVENC_RTGMC_RETOUCH_LUMA_DUMP_Y4M");
    if (dumpPathEnv == nullptr || dumpPathEnv[0] == '\0') {
        dumpPathEnv = std::getenv("QSVENC_RTGMC_RETOUCH_LUMA_DUMP_Y4M");
    }
    if (dumpPathEnv == nullptr || dumpPathEnv[0] == '\0') {
        return RGY_ERR_NONE;
    }
    m_lumaDumpPath = dumpPathEnv;

    if (const char *stageEnv = std::getenv("NVENC_RTGMC_RETOUCH_LUMA_DUMP_STAGE"); stageEnv != nullptr && stageEnv[0] != '\0') {
        m_lumaDumpStage = stageEnv;
    } else if (const char *stageEnvQsv = std::getenv("QSVENC_RTGMC_RETOUCH_LUMA_DUMP_STAGE"); stageEnvQsv != nullptr && stageEnvQsv[0] != '\0') {
        m_lumaDumpStage = stageEnvQsv;
    }
    if (!isRtgmcRetouchDumpStageSupported(m_lumaDumpStage)) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported rtgmc retouch luma dump stage: %s.\n"),
            char_to_tstring(m_lumaDumpStage).c_str());
        return RGY_ERR_INVALID_PARAM;
    }

    if (const char *targetEnv = std::getenv("NVENC_RTGMC_RETOUCH_LUMA_DUMP_TARGET"); targetEnv != nullptr && targetEnv[0] != '\0') {
        m_lumaDumpTarget = targetEnv;
    } else if (const char *targetEnvQsv = std::getenv("QSVENC_RTGMC_RETOUCH_LUMA_DUMP_TARGET"); targetEnvQsv != nullptr && targetEnvQsv[0] != '\0') {
        m_lumaDumpTarget = targetEnvQsv;
    }
    const char *activeTarget = rtgmcRetouchDumpTargetForStage(m_lumaDumpStage);
    if (!m_lumaDumpTarget.empty() && m_lumaDumpTarget != activeTarget) {
        AddMessage(RGY_LOG_DEBUG, _T("rtgmc retouch luma dump target %s skipped for inactive %s instance.\n"),
            char_to_tstring(m_lumaDumpTarget).c_str(), char_to_tstring(activeTarget).c_str());
        return RGY_ERR_NONE;
    }

    const int bitdepth = RGY_CSP_BIT_DEPTH[frameInfo.csp];
    if (bitdepth > 8) {
        AddMessage(RGY_LOG_WARN, _T("NVENC_RTGMC_RETOUCH_LUMA_DUMP_Y4M supports only 8bit input, disabling dump for %s.\n"),
            RGY_CSP_NAMES[frameInfo.csp]);
        return RGY_ERR_NONE;
    }
    if (RGY_CSP_CHROMA_FORMAT[frameInfo.csp] != RGY_CHROMAFMT_YUV420 && RGY_CSP_PLANES[frameInfo.csp] != 1) {
        AddMessage(RGY_LOG_WARN, _T("NVENC_RTGMC_RETOUCH_LUMA_DUMP_Y4M supports only 4:2:0/Y8 input, disabling dump for %s.\n"),
            RGY_CSP_NAMES[frameInfo.csp]);
        return RGY_ERR_NONE;
    }

    const char *maxFrames = std::getenv("NVENC_RTGMC_RETOUCH_LUMA_DUMP_MAX_FRAMES");
    if (maxFrames == nullptr || maxFrames[0] == '\0') {
        maxFrames = std::getenv("QSVENC_RTGMC_RETOUCH_LUMA_DUMP_MAX_FRAMES");
    }
    if (maxFrames != nullptr && maxFrames[0] != '\0') {
        char *endptr = nullptr;
        const long parsed = std::strtol(maxFrames, &endptr, 10);
        if (endptr != maxFrames && parsed > 0) {
            m_lumaDumpMaxFrames = (int)std::min<long>(parsed, std::numeric_limits<int>::max());
        }
    }
    const char *dumpChroma = std::getenv("NVENC_RTGMC_RETOUCH_DUMP_CHROMA");
    if (dumpChroma == nullptr || dumpChroma[0] == '\0') {
        dumpChroma = std::getenv("QSVENC_RTGMC_RETOUCH_DUMP_CHROMA");
    }
    if (dumpChroma != nullptr && dumpChroma[0] != '\0' && dumpChroma[0] != '0') {
        m_lumaDumpChroma = true;
    }

    m_lumaDump.open(m_lumaDumpPath, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!m_lumaDump) {
        AddMessage(RGY_LOG_ERROR, _T("failed to open rtgmc retouch luma dump: %s.\n"),
            char_to_tstring(m_lumaDumpPath).c_str());
        return RGY_ERR_FILE_OPEN;
    }
    m_lumaDumpEnabled = true;
    AddMessage(RGY_LOG_INFO, _T("rtgmc retouch luma dump enabled: %s (target=%s, stage=%s).\n"),
        char_to_tstring(m_lumaDumpPath).c_str(), char_to_tstring(activeTarget).c_str(), char_to_tstring(m_lumaDumpStage).c_str());
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterRtgmcRetouch::dumpLumaFrame(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, bool dumpChroma) {
    if (!m_lumaDumpEnabled) {
        return RGY_ERR_NONE;
    }
    if (m_lumaDumpMaxFrames > 0 && m_lumaDumpFrameCount >= m_lumaDumpMaxFrames) {
        return RGY_ERR_NONE;
    }
    if (frame == nullptr || frame->ptr[0] == nullptr) {
        return RGY_ERR_NULL_PTR;
    }
    const int bitdepth = RGY_CSP_BIT_DEPTH[frame->csp];
    if (bitdepth > 8 || (RGY_CSP_CHROMA_FORMAT[frame->csp] != RGY_CHROMAFMT_YUV420 && RGY_CSP_PLANES[frame->csp] != 1)) {
        AddMessage(RGY_LOG_WARN, _T("rtgmc retouch luma dump disabled by unsupported frame csp: %s.\n"),
            RGY_CSP_NAMES[frame->csp]);
        m_lumaDumpEnabled = false;
        return RGY_ERR_NONE;
    }

    auto sts = rtgmcRetouchWaitEvents(stream, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    CUFrameBuf hostFrame(frame->width, frame->height, frame->csp);
    hostFrame.frame.mem_type = RGY_MEM_TYPE_CPU;
    sts = hostFrame.allocHost();
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate rtgmc retouch luma dump host buffer: %s.\n"), get_err_mes(sts));
        return sts;
    }
    sts = copyFrameAsync(&hostFrame.frame, frame, stream);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to read rtgmc retouch luma dump frame: %s.\n"), get_err_mes(sts));
        return sts;
    }
    sts = err_to_rgy(cudaStreamSynchronize(stream));
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to wait rtgmc retouch luma dump read: %s.\n"), get_err_mes(sts));
        return sts;
    }

    const auto planeY = getPlane(&hostFrame.frame, RGY_PLANE_Y);
    const auto planeU = getPlane(&hostFrame.frame, RGY_PLANE_U);
    const auto planeV = getPlane(&hostFrame.frame, RGY_PLANE_V);
    const int chromaWidth = (planeY.width + 1) >> 1;
    const int chromaHeight = (planeY.height + 1) >> 1;
    std::vector<uint8_t> hostU;
    std::vector<uint8_t> hostV;
    if (dumpChroma && RGY_CSP_CHROMA_FORMAT[frame->csp] == RGY_CHROMAFMT_YUV420 && planeU.ptr[0] != nullptr) {
        hostU.resize((size_t)chromaWidth * chromaHeight);
        hostV.resize((size_t)chromaWidth * chromaHeight);
        if (frame->csp == RGY_CSP_NV12) {
            for (int y = 0; y < chromaHeight; y++) {
                const auto *srcUV = planeU.ptr[0] + (size_t)y * planeU.pitch[0];
                auto *dstU = hostU.data() + (size_t)y * chromaWidth;
                auto *dstV = hostV.data() + (size_t)y * chromaWidth;
                for (int x = 0; x < chromaWidth; x++) {
                    dstU[x] = srcUV[x * 2 + 0];
                    dstV[x] = srcUV[x * 2 + 1];
                }
            }
        } else if (planeV.ptr[0] != nullptr) {
            for (int y = 0; y < chromaHeight; y++) {
                memcpy(hostU.data() + (size_t)y * chromaWidth, planeU.ptr[0] + (size_t)y * planeU.pitch[0], chromaWidth);
                memcpy(hostV.data() + (size_t)y * chromaWidth, planeV.ptr[0] + (size_t)y * planeV.pitch[0], chromaWidth);
            }
        } else {
            hostU.clear();
            hostV.clear();
        }
    }

    if (!m_lumaDumpHeaderWritten) {
        m_lumaDump << "YUV4MPEG2 W" << planeY.width << " H" << planeY.height << " F30000:1001 Ip A0:0 C420jpeg\n";
        m_lumaDumpHeaderWritten = true;
    }
    m_lumaDump << "FRAME\n";
    for (int y = 0; y < planeY.height; y++) {
        m_lumaDump.write(reinterpret_cast<const char *>(planeY.ptr[0] + (size_t)y * planeY.pitch[0]), planeY.width);
    }
    if (!hostU.empty() && !hostV.empty()) {
        m_lumaDump.write(reinterpret_cast<const char *>(hostU.data()), hostU.size());
        m_lumaDump.write(reinterpret_cast<const char *>(hostV.data()), hostV.size());
    } else {
        std::vector<uint8_t> neutralUV((size_t)chromaWidth * chromaHeight, 128);
        m_lumaDump.write(reinterpret_cast<const char *>(neutralUV.data()), neutralUV.size());
        m_lumaDump.write(reinterpret_cast<const char *>(neutralUV.data()), neutralUV.size());
    }
    if (!m_lumaDump) {
        AddMessage(RGY_LOG_ERROR, _T("failed to write rtgmc retouch luma dump: %s.\n"),
            char_to_tstring(m_lumaDumpPath).c_str());
        return RGY_ERR_FILE_OPEN;
    }
    m_lumaDumpFrameCount++;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterRtgmcRetouch::dumpStageFrame(const char *stage, const RGYFrameInfo *frame, const char *target,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events) {
    if (!m_lumaDumpEnabled || m_lumaDumpStage != stage || (!m_lumaDumpTarget.empty() && m_lumaDumpTarget != target)) {
        return RGY_ERR_NONE;
    }
    const bool dumpChroma = m_lumaDumpChroma && rtgmcRetouchDumpStageChromaReady(m_lumaDumpStage);
    return dumpLumaFrame(frame, stream, wait_events, dumpChroma);
}

RGY_ERR NVEncFilterRtgmcRetouch::setupDetailRollbackGaussFilter(const NVEncFilterParamRtgmcRetouch &prm) {
    UNREFERENCED_PARAMETER(prm);
    return RGY_ERR_NONE;
}

NVEncFilterRtgmcRetouch::RtgmcRetouchPlan NVEncFilterRtgmcRetouch::buildRtgmcRetouchPlan(
    const VppRtgmcRetouch &retouch, bool chromaPlane, bool skipPostTR2LimitModes, float detailGain) const {
    RtgmcRetouchPlan plan;

    const bool allowDetailBoost = retouch.smode > 0 && detailGain > 0.0f;
    const bool allowSpatialGuard = retouch.slmode == 1 || (retouch.slmode == 3 && !skipPostTR2LimitModes);
    const bool allowTemporalGuard = retouch.slmode == 2 || (retouch.slmode == 4 && !skipPostTR2LimitModes) || retouch.limit > 0.0f;
    if (allowDetailBoost) {
        plan.nodes.push_back({ RtgmcRetouchNodeKind::DetailBoost, 0, 1, 3, 4, "detail_boost" });
    }

    if (!chromaPlane) {
        if (retouch.svthin > 0.0f) {
            plan.nodes.push_back({ RtgmcRetouchNodeKind::EdgeNarrowCorrection, 0, 2, 3, 4, "edge_narrow" });
        }
        if (retouch.sbb == 1 || retouch.sbb == 3) {
            plan.nodes.push_back({ RtgmcRetouchNodeKind::PreLimitRollback, 0, 2, 3, 4, "prelimit_rollback" });
        }
    }
    if (allowSpatialGuard) {
        plan.nodes.push_back({ RtgmcRetouchNodeKind::SpatialOvershootGuard, 0, 2, 3, 4,
            (retouch.slmode == 3) ? "postlimit_spatial_guard" : "spatial_guard" });
    }
    if (allowTemporalGuard) {
        plan.nodes.push_back({ RtgmcRetouchNodeKind::TemporalOvershootGuard, 0, 2, 3, 4,
            (retouch.slmode == 4) ? "postlimit_temporal_guard" : "temporal_guard" });
    }
    if (!chromaPlane && retouch.sbb >= 2) {
        plan.nodes.push_back({ RtgmcRetouchNodeKind::PostLimitRollback, 0, 2, 3, 4, "postlimit_rollback" });
    }
    return plan;
}

std::string NVEncFilterRtgmcRetouch::describeRtgmcRetouchPlan(const RtgmcRetouchPlan &plan) const {
    if (plan.nodes.empty()) {
        return "copy";
    }
    std::string desc;
    for (const auto &node : plan.nodes) {
        const char *kind = "unknown";
        switch (node.kind) {
        case RtgmcRetouchNodeKind::DetailBoost:
            kind = "detail_boost";
            break;
        case RtgmcRetouchNodeKind::EdgeNarrowCorrection:
            kind = "edge_narrow";
            break;
        case RtgmcRetouchNodeKind::PreLimitRollback:
            kind = "prelimit_rollback";
            break;
        case RtgmcRetouchNodeKind::SpatialOvershootGuard:
            kind = "spatial_guard";
            break;
        case RtgmcRetouchNodeKind::TemporalOvershootGuard:
            kind = "temporal_guard";
            break;
        case RtgmcRetouchNodeKind::PostLimitRollback:
            kind = "postlimit_rollback";
            break;
        }
        if (!desc.empty()) {
            desc += " -> ";
        }
        desc += kind;
        if (node.dumpStage != nullptr && node.dumpStage[0] != '\0') {
            desc += "(";
            desc += node.dumpStage;
            desc += ")";
        }
    }
    return desc;
}

RGY_ERR NVEncFilterRtgmcRetouch::init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamRtgmcRetouch>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    auto sts = checkParam(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    m_pathThrough = FILTER_PATHTHROUGH_ALL;
    auto prmPrev = std::dynamic_pointer_cast<NVEncFilterParamRtgmcRetouch>(m_param);
    if (!m_param
        || !prmPrev
        || RGY_CSP_BIT_DEPTH[prmPrev->frameOut.csp] != RGY_CSP_BIT_DEPTH[pParam->frameOut.csp]) {
        sts = buildKernels(prm);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to build rtgmc-retouch kernel.\n"));
            return sts;
        }
    }

    sts = AllocFrameBuf(prm->frameOut, RTGMC_RETOUCH_FRAMEBUF_COUNT);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory: %s.\n"), get_err_mes(sts));
        return RGY_ERR_MEMORY_ALLOC;
    }
    for (int i = 0; i < RGY_CSP_PLANES[m_frameBuf[0]->frame.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }
    sts = initLumaDump(m_frameBuf[0]->frame, *prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = setupDetailRollbackGaussFilter(*prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    const float detailGain = calcRtgmcDetailGain(prm->rtgmc_retouch);
    for (int iplane = 0; iplane < RGY_CSP_PLANES[prm->frameOut.csp]; iplane++) {
        const bool chromaPlane = isRetouchChromaPlane(iplane);
        const auto plan = buildRtgmcRetouchPlan(prm->rtgmc_retouch, chromaPlane, prm->skipPostTR2LimitModes, detailGain);
        AddMessage(RGY_LOG_DEBUG, _T("rtgmc-retouch plan plane %d (%s): %s.\n"),
            iplane,
            chromaPlane ? _T("chroma") : _T("luma"),
            char_to_tstring(describeRtgmcRetouchPlan(plan)).c_str());
    }

    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterRtgmcRetouch::processFrame(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
    const NVEncFilterParamRtgmcRetouch &prm,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    const float detailGain = calcRtgmcDetailGain(prm.rtgmc_retouch);
    const int bitdepth = RGY_CSP_BIT_DEPTH[pInputFrame->csp];
    const int maxVal = (bitdepth >= 16) ? std::numeric_limits<uint16_t>::max() : ((1 << bitdepth) - 1);
    const int rangeHalf = 1 << (bitdepth - 1);
    const int scaledSovs = prm.rtgmc_retouch.sovs << std::max(bitdepth - 8, 0);
    const bool hasTemporalLimitFrames = temporalLimitFramesReady(pInputFrame);
    const auto refFrame = hasTemporalLimitFrames ? m_temporalLimitFrames.ref : pInputFrame;
    const auto motionBackFrame = hasTemporalLimitFrames ? m_temporalLimitFrames.motionBack : pInputFrame;
    const auto motionForwFrame = hasTemporalLimitFrames ? m_temporalLimitFrames.motionForw : pInputFrame;
    const auto baseFrame = isFrameCompatible(pInputFrame, m_spatialLimitBaseFrame) ? m_spatialLimitBaseFrame : pInputFrame;
    const char *disableFusionEnv = std::getenv("NVENC_RTGMC_RETOUCH_DISABLE_FUSION");
    if (disableFusionEnv == nullptr || disableFusionEnv[0] == '\0') {
        disableFusionEnv = std::getenv("QSVENC_RTGMC_RETOUCH_DISABLE_FUSION");
    }
    const bool disableFusionByEnv = disableFusionEnv != nullptr && disableFusionEnv[0] != '\0' && disableFusionEnv[0] != '0';
    const bool disableFusion = m_lumaDumpEnabled || disableFusionByEnv;
    const char *mergeDetailLineEnv = std::getenv("NVENC_RTGMC_KERNEL_MERGE_RETOUCH_DETAIL_LINE");
    if (mergeDetailLineEnv == nullptr) {
        mergeDetailLineEnv = std::getenv("QSVENC_RTGMC_KERNEL_MERGE_RETOUCH_DETAIL_LINE");
    }
    const bool enableDetailLineMerge = mergeDetailLineEnv == nullptr || mergeDetailLineEnv[0] != '0';
    const char *mergeRollbackEnv = std::getenv("NVENC_RTGMC_KERNEL_MERGE_RETOUCH_ROLLBACK");
    if (mergeRollbackEnv == nullptr) {
        mergeRollbackEnv = std::getenv("QSVENC_RTGMC_KERNEL_MERGE_RETOUCH_ROLLBACK");
    }
    const bool enableRollbackMerge = mergeRollbackEnv == nullptr || mergeRollbackEnv[0] != '0';

    auto launchCommon = [&](const char *kernelName, int iplane, const std::vector<RGYCudaEvent> &wait) {
        auto err = rtgmcRetouchWaitEvents(stream, wait);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error waiting for %s (plane %d): %s.\n"),
                char_to_tstring(kernelName).c_str(), iplane, get_err_mes(err));
            return err;
        }
        return RGY_ERR_NONE;
    };
    auto checkLaunch = [&](const char *kernelName, int iplane) {
        const auto cudaerr = cudaGetLastError();
        if (cudaerr != cudaSuccess) {
            auto err = err_to_rgy(cudaerr);
            AddMessage(RGY_LOG_ERROR, _T("error at %s (plane %d): %s.\n"),
                char_to_tstring(kernelName).c_str(), iplane, get_err_mes(err));
            return err;
        }
        return RGY_ERR_NONE;
    };

#define LAUNCH_RETOUCH_TYPED(kernel, gridSize, blockSize, ...) \
    do { \
        if (bitdepth <= 8) { \
            kernel<uint8_t><<<gridSize, blockSize, 0, stream>>>(__VA_ARGS__); \
        } else { \
            kernel<uint16_t><<<gridSize, blockSize, 0, stream>>>(__VA_ARGS__); \
        } \
    } while (0)

    auto launchCopy = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const int iplane,
        const std::vector<RGYCudaEvent> &wait, RGYCudaEvent *ev) {
        const char *kernelName = "kernel_rtgmc_retouch_copy";
        auto err = launchCommon(kernelName, iplane, wait);
        if (err != RGY_ERR_NONE) return err;
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_copy, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            maxVal);
        err = checkLaunch(kernelName, iplane);
        if (err != RGY_ERR_NONE) return err;
        return rtgmcRetouchRecordEvent(stream, ev);
    };
    auto launchRemoveGrain = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const int iplane, const int smoothingMode) {
        const char *kernelName = (smoothingMode == 11) ? "kernel_rtgmc_retouch_removegrain11" : "kernel_rtgmc_retouch_removegrain12";
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        if (smoothingMode == 11) {
            LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_removegrain11, gridSize, blockSize,
                (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
                (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                dstPlane.width, dstPlane.height,
                maxVal);
        } else {
            LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_removegrain12, gridSize, blockSize,
                (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
                (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                dstPlane.width, dstPlane.height,
                maxVal);
        }
        return checkLaunch(kernelName, iplane);
    };
    auto launchRepairMode1 = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const RGYFrameInfo *refFrame, const int iplane) {
        const char *kernelName = "kernel_rtgmc_retouch_repair1";
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const auto refPlane = getPlane(refFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_repair1, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            (const uint8_t *)refPlane.ptr[0], refPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchRepairMode12 = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const RGYFrameInfo *refFrame, const int iplane) {
        const char *kernelName = "kernel_rtgmc_retouch_repair12";
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const auto refPlane = getPlane(refFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_repair12, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            (const uint8_t *)refPlane.ptr[0], refPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchDetailBoostEdgeRef = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const int iplane,
        const std::vector<RGYCudaEvent> &wait) {
        const char *kernelName = "kernel_rtgmc_retouch_detail_ref_vertical";
        auto err = launchCommon(kernelName, iplane, wait);
        if (err != RGY_ERR_NONE) return err;
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_detail_ref_vertical, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchPreciseClamp = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const RGYFrameInfo *refFrame, const int iplane) {
        const char *kernelName = "kernel_rtgmc_retouch_precise_clamp";
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const auto refPlane = getPlane(refFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_precise_clamp, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            (const uint8_t *)refPlane.ptr[0], refPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchBlurH = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const int iplane) {
        const char *kernelName = "kernel_rtgmc_retouch_blur_h";
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_blur_h, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchEdgeNarrowDelta = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const int iplane,
        const std::vector<RGYCudaEvent> &wait) {
        const char *kernelName = "kernel_rtgmc_retouch_edge_narrow_delta";
        auto err = launchCommon(kernelName, iplane, wait);
        if (err != RGY_ERR_NONE) return err;
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_edge_narrow_delta, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            calcRtgmcEdgeNarrowGain(prm.rtgmc_retouch),
            rangeHalf,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchEdgeNarrowGuardDelta = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const int iplane, const int smoothingMode) {
        const char *kernelName = (smoothingMode == 11) ? "kernel_rtgmc_retouch_edge_narrow_guard_delta11" : "kernel_rtgmc_retouch_edge_narrow_guard_delta";
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        if (smoothingMode == 11) {
            LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_edge_narrow_guard_delta11, gridSize, blockSize,
                (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
                (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                dstPlane.width, dstPlane.height,
                rangeHalf,
                maxVal);
        } else {
            LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_edge_narrow_guard_delta, gridSize, blockSize,
                (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
                (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                dstPlane.width, dstPlane.height,
                rangeHalf,
                maxVal);
        }
        return checkLaunch(kernelName, iplane);
    };
    auto launchDetailRollback = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *tmpFrame, const RGYFrameInfo *auxFrame,
        const RGYFrameInfo *srcFrame, const RGYFrameInfo *baseFrame, const int iplane, const char *dumpPrefix) {
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto tmpPlane = getPlane(tmpFrame, (RGY_PLANE)iplane);
        const auto auxPlane = getPlane(auxFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const auto basePlane = getPlane(baseFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        const bool needRollbackDeltaDump = iplane == 0 && dumpPrefix != nullptr && m_lumaDumpEnabled
            && m_lumaDumpStage == std::string(dumpPrefix) + "_delta"
            && (m_lumaDumpTarget.empty() || m_lumaDumpTarget == "rollback");
        const bool mergeRollbackSmoothDelta = enableRollbackMerge && !disableFusionByEnv && !needRollbackDeltaDump;
        auto err = RGY_ERR_NONE;
        if (mergeRollbackSmoothDelta) {
            LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_smooth_delta_fused, gridSize, blockSize,
                (uint8_t *)tmpPlane.ptr[0], tmpPlane.pitch[0],
                (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                (const uint8_t *)basePlane.ptr[0], basePlane.pitch[0],
                tmpPlane.width, tmpPlane.height,
                rangeHalf,
                maxVal);
            err = checkLaunch("kernel_rtgmc_retouch_smooth_delta_fused", iplane);
            if (err != RGY_ERR_NONE) return err;
        } else {
            LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_make_delta, gridSize, blockSize,
                (uint8_t *)auxPlane.ptr[0], auxPlane.pitch[0],
                (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                (const uint8_t *)basePlane.ptr[0], basePlane.pitch[0],
                auxPlane.width, auxPlane.height,
                rangeHalf,
                maxVal);
            err = checkLaunch("kernel_rtgmc_retouch_make_delta", iplane);
            if (err != RGY_ERR_NONE) return err;
            if (iplane == 0 && dumpPrefix != nullptr) {
                const auto stage = std::string(dumpPrefix) + "_delta";
                err = dumpStageFrame(stage.c_str(), auxFrame, "rollback", stream, {});
                if (err != RGY_ERR_NONE) return err;
            }
            err = launchRemoveGrain(tmpFrame, auxFrame, iplane, 12);
            if (err != RGY_ERR_NONE) return err;
        }
        if (iplane == 0 && dumpPrefix != nullptr) {
            const auto stage = std::string(dumpPrefix) + "_smooth_delta";
            err = dumpStageFrame(stage.c_str(), tmpFrame, "rollback", stream, {});
            if (err != RGY_ERR_NONE) return err;
        }
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_gauss_soft_delta, gridSize, blockSize,
            (uint8_t *)auxPlane.ptr[0], auxPlane.pitch[0],
            (const uint8_t *)tmpPlane.ptr[0], tmpPlane.pitch[0],
            auxPlane.width, auxPlane.height,
            maxVal);
        err = checkLaunch("kernel_rtgmc_retouch_gauss_soft_delta", iplane);
        if (err != RGY_ERR_NONE) return err;
        if (iplane == 0 && dumpPrefix != nullptr) {
            const auto stage = std::string(dumpPrefix) + "_soft_delta";
            err = dumpStageFrame(stage.c_str(), auxFrame, "rollback", stream, {});
            if (err != RGY_ERR_NONE) return err;
        }
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_make_delta, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            (const uint8_t *)auxPlane.ptr[0], auxPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            rangeHalf,
            maxVal);
        return checkLaunch("kernel_rtgmc_retouch_make_delta", iplane);
    };
    auto launchDetailBoost = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const RGYFrameInfo *blurFrame, const int iplane,
        const std::vector<RGYCudaEvent> &wait) {
        const char *kernelName = "kernel_rtgmc_retouch_detail_boost";
        auto err = launchCommon(kernelName, iplane, wait);
        if (err != RGY_ERR_NONE) return err;
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const auto blurPlane = getPlane(blurFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_detail_boost, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            (const uint8_t *)blurPlane.ptr[0], blurPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            detailGain,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    static const bool tileEnabled = []() {
        const auto value = std::getenv("NVENC_RTGMC_RETOUCH_DETAIL_TILE");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    auto launchDetailBoostFused = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const int iplane,
        const std::vector<RGYCudaEvent> &wait) {
        const char *kernelName = "kernel_rtgmc_retouch_detail_boost_fused";
        auto err = launchCommon(kernelName, iplane, wait);
        if (err != RGY_ERR_NONE) return err;
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        if (prm.rtgmc_retouch.smode == 2 && tileEnabled) {
            if (bitdepth == 8 && (((uintptr_t)dstPlane.ptr[0] | (uintptr_t)srcPlane.ptr[0]
                | dstPlane.pitch[0] | srcPlane.pitch[0]) & 3) == 0) {
                const dim3 grid(divCeil(dstPlane.width, 120), divCeil(dstPlane.height, 16));
                const dim3 block(32, 4);
                if (prm.rtgmc_retouch.precise) {
                    kernel_rtgmc_retouch_detail_boost_ref_blur_tile_u8x4<true><<<grid, block, 0, stream>>>(
                        dstPlane.ptr[0], dstPlane.pitch[0], srcPlane.ptr[0], srcPlane.pitch[0], dstPlane.width, dstPlane.height, detailGain);
                } else {
                    kernel_rtgmc_retouch_detail_boost_ref_blur_tile_u8x4<false><<<grid, block, 0, stream>>>(
                        dstPlane.ptr[0], dstPlane.pitch[0], srcPlane.ptr[0], srcPlane.pitch[0], dstPlane.width, dstPlane.height, detailGain);
                }
                return checkLaunch("kernel_rtgmc_retouch_detail_boost_ref_blur_tile_u8x4", iplane);
            }
            kernelName = "kernel_rtgmc_retouch_detail_boost_ref_blur_tile";
            const dim3 tileBlock(RTGMC_RETOUCH_TILE_W, RTGMC_RETOUCH_TILE_LOCAL_Y);
            const dim3 tileGrid(divCeil(dstPlane.width, RTGMC_RETOUCH_TILE_W), divCeil(dstPlane.height, RTGMC_RETOUCH_TILE_H));
            if (bitdepth <= 8) {
                if (prm.rtgmc_retouch.precise) {
                    kernel_rtgmc_retouch_detail_boost_ref_blur_tile<uint8_t, true><<<tileGrid, tileBlock, 0, stream>>>(
                        (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
                        (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                        dstPlane.width, dstPlane.height, detailGain, maxVal);
                }
                else {
                    kernel_rtgmc_retouch_detail_boost_ref_blur_tile<uint8_t, false><<<tileGrid, tileBlock, 0, stream>>>(
                        (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
                        (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                        dstPlane.width, dstPlane.height, detailGain, maxVal);
                }
            }
            else {
                if (prm.rtgmc_retouch.precise) {
                    kernel_rtgmc_retouch_detail_boost_ref_blur_tile<uint16_t, true><<<tileGrid, tileBlock, 0, stream>>>(
                        (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
                        (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                        dstPlane.width, dstPlane.height, detailGain, maxVal);
                }
                else {
                    kernel_rtgmc_retouch_detail_boost_ref_blur_tile<uint16_t, false><<<tileGrid, tileBlock, 0, stream>>>(
                        (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
                        (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                        dstPlane.width, dstPlane.height, detailGain, maxVal);
                }
            }
            return checkLaunch(kernelName, iplane);
        }
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_detail_boost_fused, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            prm.rtgmc_retouch.smode,
            prm.rtgmc_retouch.precise ? 1 : 0,
            detailGain,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchDetailBoostEdgeNarrowFused = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const int iplane,
        const std::vector<RGYCudaEvent> &wait) {
        const char *kernelName = "kernel_rtgmc_retouch_detail_boost_edge_narrow_fused";
        auto err = launchCommon(kernelName, iplane, wait);
        if (err != RGY_ERR_NONE) return err;
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_detail_boost_edge_narrow_fused, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            prm.rtgmc_retouch.smode,
            prm.rtgmc_retouch.precise ? 1 : 0,
            detailGain,
            calcRtgmcEdgeNarrowGain(prm.rtgmc_retouch),
            rangeHalf,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchAddDiff = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const RGYFrameInfo *diffFrame, const int iplane) {
        const char *kernelName = "kernel_rtgmc_retouch_adddiff";
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const auto diffPlane = getPlane(diffFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_adddiff, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            (const uint8_t *)diffPlane.ptr[0], diffPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            rangeHalf,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchEdgeNarrowFused = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const RGYFrameInfo *baseFrame,
        const int iplane, const std::vector<RGYCudaEvent> &wait) {
        const char *kernelName = "kernel_rtgmc_retouch_edge_narrow_fused";
        auto err = launchCommon(kernelName, iplane, wait);
        if (err != RGY_ERR_NONE) return err;
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const auto basePlane = getPlane(baseFrame, (RGY_PLANE)iplane);
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_edge_narrow_fused, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            (const uint8_t *)basePlane.ptr[0], basePlane.pitch[0],
            dstPlane.width, dstPlane.height,
            calcRtgmcEdgeNarrowGain(prm.rtgmc_retouch),
            rangeHalf,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchLimitSink = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const RGYFrameInfo *baseFrame,
        const RGYFrameInfo *refLimitFrame, const RGYFrameInfo *motionBackLimitFrame, const RGYFrameInfo *motionForwLimitFrame,
        const int iplane) {
        const char *kernelName = "kernel_rtgmc_retouch_limit";
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const auto basePlane = getPlane(baseFrame, (RGY_PLANE)iplane);
        const auto refPlane = getPlane(refLimitFrame, (RGY_PLANE)iplane);
        const auto motionBackPlane = getPlane(motionBackLimitFrame, (RGY_PLANE)iplane);
        const auto motionForwPlane = getPlane(motionForwLimitFrame, (RGY_PLANE)iplane);
        if (bitdepth <= 8
            && hasTemporalLimitFrames
            && (prm.rtgmc_retouch.slmode == 2 || prm.rtgmc_retouch.slmode == 4)
            && (((dstPlane.pitch[0] | srcPlane.pitch[0] | refPlane.pitch[0] | motionBackPlane.pitch[0] | motionForwPlane.pitch[0]) & 3) == 0)) {
            const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
            const dim3 gridSize(divCeil(divCeil(dstPlane.width, 4), blockSize.x), divCeil(dstPlane.height, blockSize.y));
            kernel_rtgmc_retouch_limit_temporal_u8x4<<<gridSize, blockSize, 0, stream>>>(
                (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
                (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                (const uint8_t *)refPlane.ptr[0], refPlane.pitch[0],
                (const uint8_t *)motionBackPlane.ptr[0], motionBackPlane.pitch[0],
                (const uint8_t *)motionForwPlane.ptr[0], motionForwPlane.pitch[0],
                dstPlane.width, dstPlane.height,
                scaledSovs);
            return checkLaunch("kernel_rtgmc_retouch_limit_temporal_u8x4", iplane);
        }
        const dim3 blockSize(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_limit, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            (const uint8_t *)basePlane.ptr[0], basePlane.pitch[0],
            (const uint8_t *)refPlane.ptr[0], refPlane.pitch[0],
            (const uint8_t *)motionBackPlane.ptr[0], motionBackPlane.pitch[0],
            (const uint8_t *)motionForwPlane.ptr[0], motionForwPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            prm.rtgmc_retouch.slmode,
            prm.rtgmc_retouch.slrad,
            scaledSovs,
            prm.rtgmc_retouch.limit,
            hasTemporalLimitFrames ? 1 : 0,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };
    auto launchLimitSinkInlineComp = [&](const RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame,
        const RGYFrameInfo *refLimitFrame, const int iplane) {
        const char *kernelName = "kernel_rtgmc_retouch_limit_inline_comp";
        const auto dstPlane = getPlane(dstFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(srcFrame, (RGY_PLANE)iplane);
        const auto refPlane = getPlane(refLimitFrame, (RGY_PLANE)iplane);
        const auto &compParams = m_temporalLimitFrames.inlineCompParams[iplane];
        const bool tile16 = bitdepth == 8 && compParams.pel == 1 && compParams.blockSize == 32
            && compParams.step == 16 && compParams.overlap == 16 && compParams.planeScaleX == 1 && compParams.planeScaleY == 1;
        const bool useU8x4 = tile16
            && (((dstPlane.pitch[0] | srcPlane.pitch[0] | refPlane.pitch[0] | compParams.cur_pitch) & 3) == 0);
        if (useU8x4) {
            const dim3 blockSize(4, 16);
            const dim3 gridSize(divCeil(dstPlane.width, 16), divCeil(dstPlane.height, 16));
            kernel_rtgmc_retouch_limit_inline_comp_u8x4<<<gridSize, blockSize, 0, stream>>>(
                (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
                (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
                (const uint8_t *)refPlane.ptr[0], refPlane.pitch[0],
                compParams,
                dstPlane.width, dstPlane.height,
                scaledSovs);
            return checkLaunch("kernel_rtgmc_retouch_limit_inline_comp_u8x4", iplane);
        }
        const dim3 blockSize = tile16 ? dim3(16, 16) : dim3(RTGMC_RETOUCH_BLOCK_X, RTGMC_RETOUCH_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x), divCeil(dstPlane.height, blockSize.y));
        LAUNCH_RETOUCH_TYPED(kernel_rtgmc_retouch_limit_inline_comp, gridSize, blockSize,
            (uint8_t *)dstPlane.ptr[0], dstPlane.pitch[0],
            (const uint8_t *)srcPlane.ptr[0], srcPlane.pitch[0],
            (const uint8_t *)refPlane.ptr[0], refPlane.pitch[0],
            compParams,
            dstPlane.width, dstPlane.height,
            scaledSovs,
            maxVal);
        return checkLaunch(kernelName, iplane);
    };

    auto *curA = &m_frameBuf[1]->frame;
    auto *curB = &m_frameBuf[2]->frame;
    auto *work0 = &m_frameBuf[3]->frame;
    auto *work1 = &m_frameBuf[4]->frame;

    for (int iplane = 0; iplane < planes; iplane++) {
        const bool chromaPlane = isRetouchChromaPlane(iplane);
        const int smoothingMode = prm.rtgmc_retouch.precise ? 11 : 12;
        const auto &waitHere = (iplane == 0) ? wait_events : std::vector<RGYCudaEvent>();
        if (chromaPlane && !prm.processChroma) {
            auto err = launchCopy(pOutputFrame, pInputFrame, iplane, waitHere, (iplane == planes - 1) ? event : nullptr);
            if (err != RGY_ERR_NONE) {
                return err;
            }
            continue;
        }
        const auto plan = buildRtgmcRetouchPlan(prm.rtgmc_retouch, chromaPlane, prm.skipPostTR2LimitModes, detailGain);

        if (iplane == 0) {
            auto err = dumpStageFrame("input", pInputFrame, "retouch", stream, waitHere);
            if (err != RGY_ERR_NONE) {
                return err;
            }
        }

        if (plan.nodes.empty()) {
            auto err = launchCopy(pOutputFrame, pInputFrame, iplane, waitHere, (iplane == planes - 1) ? event : nullptr);
            if (err != RGY_ERR_NONE) {
                return err;
            }
            continue;
        }

        // 中間段のダンプと色差のインライン動き補償が不要な場合だけ融合できる。
        if (iplane == 1 && planes == 3 && prm.processChroma && bitdepth == 8 && !disableFusion
            && prm.rtgmc_retouch.smode == 2 && hasTemporalLimitFrames
            && !(m_temporalLimitFrames.useInlineComp && m_temporalLimitFrames.inlineCompChroma)
            && (prm.rtgmc_retouch.slmode == 2 || prm.rtgmc_retouch.slmode == 4)
            && scaledSovs >= 0 && scaledSovs <= 255 && plan.nodes.size() == 2
            && plan.nodes[0].kind == RtgmcRetouchNodeKind::DetailBoost
            && plan.nodes[1].kind == RtgmcRetouchNodeKind::TemporalOvershootGuard && tileEnabled) {
            const auto shape = getPlane(pOutputFrame, RGY_PLANE_U);
            const auto usable = [&](const RGYFrameInfo &p) {
                return p.ptr[0] && p.width == shape.width && p.height == shape.height
                    && (((uintptr_t)p.ptr[0] | p.pitch[0]) & 3) == 0;
            };
            const auto prepare = [&](RGY_PLANE id, RtgmcRetouchTemporalPlane &plane) {
                const auto dst = getPlane(pOutputFrame, id);
                const auto src = getPlane(pInputFrame, id);
                const auto ref = getPlane(refFrame, id);
                const auto back = getPlane(motionBackFrame ? motionBackFrame : refFrame, id);
                const auto forw = getPlane(motionForwFrame ? motionForwFrame : refFrame, id);
                if (!usable(dst) || !usable(src) || !usable(ref) || !usable(back) || !usable(forw)) return false;
                plane = { dst.ptr[0], dst.pitch[0], src.ptr[0], src.pitch[0], ref.ptr[0], ref.pitch[0],
                    back.ptr[0], back.pitch[0], forw.ptr[0], forw.pitch[0] };
                return true;
            };
            RtgmcRetouchTemporalPlane u, v;
            if (prepare(RGY_PLANE_U, u) && prepare(RGY_PLANE_V, v)) {
                const char *name = "kernel_rtgmc_retouch_detail_boost_limit_temporal_uv_u8x4";
                auto err = launchCommon(name, iplane, waitHere);
                if (err != RGY_ERR_NONE) return err;
                const dim3 grid(divCeil(shape.width, 120), divCeil(shape.height, 16), 2);
                const dim3 block(32, 4);
                if (prm.rtgmc_retouch.precise) {
                    kernel_rtgmc_retouch_detail_boost_limit_temporal_uv_u8x4<true><<<grid, block, 0, stream>>>(
                        u, v, shape.width, shape.height, detailGain, scaledSovs);
                } else {
                    kernel_rtgmc_retouch_detail_boost_limit_temporal_uv_u8x4<false><<<grid, block, 0, stream>>>(
                        u, v, shape.width, shape.height, detailGain, scaledSovs);
                }
                err = checkLaunch(name, iplane);
                if (err != RGY_ERR_NONE) return err;
                err = rtgmcRetouchRecordEvent(stream, event);
                if (err != RGY_ERR_NONE) return err;
                break;
            }
        }

        const RGYFrameInfo *curFrame = pInputFrame;
        RGYFrameInfo *curDst = curA;
        RGYFrameInfo *altDst = curB;

        for (size_t inode = 0; inode < plan.nodes.size(); inode++) {
            const auto &node = plan.nodes[inode];
            // 最終段だけ出力先を差し替え、中間段とダンプの参照先は維持する。
            if (inode + 1 == plan.nodes.size()) {
                if (node.kind == RtgmcRetouchNodeKind::DetailBoost) curDst = pOutputFrame;
                else altDst = pOutputFrame;
            }
            switch (node.kind) {
            case RtgmcRetouchNodeKind::DetailBoost: {
            const bool mergeDetailLine = enableDetailLineMerge
                && !disableFusion
                && iplane == 0
                && detailGain > 0.0f
                && prm.rtgmc_retouch.svthin > 0.0f
                && prm.rtgmc_retouch.smode > 0
                && inode + 1 < plan.nodes.size()
                && plan.nodes[inode + 1].kind == RtgmcRetouchNodeKind::EdgeNarrowCorrection;
            if (mergeDetailLine) {
                if (inode + 2 == plan.nodes.size()) curDst = pOutputFrame;
                auto err = launchDetailBoostEdgeNarrowFused(curDst, pInputFrame, iplane, waitHere);
                if (err != RGY_ERR_NONE) {
                    return err;
                }
                curFrame = curDst;
                std::swap(curDst, altDst);
                inode++;
                break;
            }
            if (!disableFusion) {
                auto err = launchDetailBoostFused(curDst, pInputFrame, iplane, waitHere);
                if (err != RGY_ERR_NONE) {
                    return err;
                }
                curFrame = curDst;
                std::swap(curDst, altDst);
                break;
            }
            auto err = (prm.rtgmc_retouch.smode == 2)
                ? launchDetailBoostEdgeRef(work0, pInputFrame, iplane, waitHere)
                : RGY_ERR_NONE;
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0 && prm.rtgmc_retouch.smode == 2) {
                err = dumpStageFrame("detail_boost_edge_ref", work0, "retouch", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            const RGYFrameInfo *blurInput = pInputFrame;
            RGYFrameInfo *blurOutput = work1;
            if (prm.rtgmc_retouch.smode == 2) {
                blurInput = work0;
                if (prm.rtgmc_retouch.precise) {
                    err = launchPreciseClamp(work1, work0, pInputFrame, iplane);
                    if (err != RGY_ERR_NONE) {
                        return err;
                    }
                    if (iplane == 0) {
                        err = dumpStageFrame("detail_boost_regularized_ref", work1, "retouch", stream, {});
                        if (err != RGY_ERR_NONE) {
                            return err;
                        }
                    }
                    blurInput = work1;
                    blurOutput = work0; // 3x3 RemoveGrainは入出力に同じbufferを使用できない
                }
            }
            err = launchRemoveGrain(blurOutput, blurInput, iplane, smoothingMode);
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0) {
                err = dumpStageFrame("detail_boost_blur_ref", blurOutput, "retouch", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            err = launchDetailBoost(curDst, pInputFrame, blurOutput, iplane, prm.rtgmc_retouch.smode == 2 ? std::vector<RGYCudaEvent>() : waitHere);
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0) {
                err = dumpStageFrame("detail_boost", curDst, "retouch", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            curFrame = curDst;
            std::swap(curDst, altDst);
            break;
        }

            case RtgmcRetouchNodeKind::EdgeNarrowCorrection: {
            if (!disableFusion) {
                const auto &thinWait = (curFrame == pInputFrame) ? waitHere : std::vector<RGYCudaEvent>();
                auto err = launchEdgeNarrowFused(altDst, curFrame, pInputFrame, iplane, thinWait);
                if (err != RGY_ERR_NONE) {
                    return err;
                }
                curFrame = altDst;
                std::swap(curDst, altDst);
                break;
            }
            auto err = launchEdgeNarrowDelta(work0, pInputFrame, iplane, (curFrame == pInputFrame) ? waitHere : std::vector<RGYCudaEvent>());
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0) {
                err = dumpStageFrame("edge_narrow_delta", work0, "edge_narrow", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            err = launchBlurH(work1, work0, iplane);
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0) {
                err = dumpStageFrame("edge_narrow_blur_delta", work1, "edge_narrow", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            err = launchEdgeNarrowGuardDelta(work0, work1, iplane, smoothingMode);
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0) {
                err = dumpStageFrame("edge_narrow_guard_delta", work0, "edge_narrow", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            err = launchAddDiff(altDst, curFrame, work0, iplane);
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0) {
                err = dumpStageFrame("edge_narrow", altDst, "edge_narrow", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            curFrame = altDst;
            std::swap(curDst, altDst);
            break;
        }

            case RtgmcRetouchNodeKind::PreLimitRollback: {
            auto err = launchDetailRollback(altDst, work0, work1, curFrame, pInputFrame, iplane, node.dumpStage);
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0) {
                err = dumpStageFrame(node.dumpStage, altDst, "rollback", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            curFrame = altDst;
            std::swap(curDst, altDst);
            break;
        }

            case RtgmcRetouchNodeKind::SpatialOvershootGuard: {
            if (iplane == 0 && prm.rtgmc_retouch.slmode == 3) {
                auto err = dumpStageFrame("postlimit_spatial_guard_src", curFrame, "postlimit", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
                err = dumpStageFrame("postlimit_spatial_guard_ref", baseFrame, "postlimit", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            auto err = RGY_ERR_NONE;
            if (prm.rtgmc_retouch.slrad <= 1) {
                err = launchRepairMode1(altDst, curFrame, baseFrame, iplane);
            } else {
                err = launchRepairMode12(work0, curFrame, baseFrame, iplane);
                if (err == RGY_ERR_NONE) {
                    err = launchRepairMode1(altDst, curFrame, work0, iplane);
                }
            }
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0) {
                err = dumpStageFrame(node.dumpStage,
                    altDst, (prm.rtgmc_retouch.slmode == 3) ? "postlimit" : "retouch", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            curFrame = altDst;
            std::swap(curDst, altDst);
            break;
        }

            case RtgmcRetouchNodeKind::TemporalOvershootGuard: {
            if (iplane == 0 && (prm.rtgmc_retouch.slmode == 2 || prm.rtgmc_retouch.slmode == 4)) {
                const char *dumpTarget = (prm.rtgmc_retouch.slmode == 4) ? "postlimit" : "limitover";
                const char *srcStage = (prm.rtgmc_retouch.slmode == 4) ? "postlimit_temporal_guard_src" : "temporal_guard_src";
                const char *refStage = (prm.rtgmc_retouch.slmode == 4) ? "postlimit_temporal_guard_ref" : "temporal_guard_ref";
                const char *motionBackStage = (prm.rtgmc_retouch.slmode == 4) ? "postlimit_temporal_guard_motionback" : "temporal_guard_motionback";
                const char *motionForwStage = (prm.rtgmc_retouch.slmode == 4) ? "postlimit_temporal_guard_motionforw" : "temporal_guard_motionforw";
                auto err = dumpStageFrame(srcStage, curFrame, dumpTarget, stream, {});
                if (err != RGY_ERR_NONE) return err;
                err = dumpStageFrame(refStage, refFrame, dumpTarget, stream, {});
                if (err != RGY_ERR_NONE) return err;
                err = dumpStageFrame(motionBackStage, motionBackFrame, dumpTarget, stream, {});
                if (err != RGY_ERR_NONE) return err;
                err = dumpStageFrame(motionForwStage, motionForwFrame, dumpTarget, stream, {});
                if (err != RGY_ERR_NONE) return err;
            }
            RGY_ERR err;
            const bool useInlineCompForPlane = m_temporalLimitFrames.useInlineComp && (!chromaPlane || m_temporalLimitFrames.inlineCompChroma);
            if (useInlineCompForPlane) {
                err = launchLimitSinkInlineComp(altDst, curFrame, refFrame, iplane);
            } else {
                const auto motionBackForPlane = motionBackFrame ? motionBackFrame : refFrame;
                const auto motionForwForPlane = motionForwFrame ? motionForwFrame : refFrame;
                err = launchLimitSink(altDst, curFrame, baseFrame, refFrame, motionBackForPlane, motionForwForPlane, iplane);
            }
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0 && (prm.rtgmc_retouch.slmode == 2 || prm.rtgmc_retouch.slmode == 4)) {
                err = dumpStageFrame(node.dumpStage,
                    altDst, (prm.rtgmc_retouch.slmode == 4) ? "postlimit" : "limitover", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            curFrame = altDst;
            std::swap(curDst, altDst);
            break;
        }

            case RtgmcRetouchNodeKind::PostLimitRollback: {
            auto err = launchDetailRollback(altDst, work0, work1, curFrame, pInputFrame, iplane, node.dumpStage);
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (iplane == 0) {
                err = dumpStageFrame(node.dumpStage, altDst, "rollback", stream, {});
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            curFrame = altDst;
            std::swap(curDst, altDst);
            break;
        }
            default:
                AddMessage(RGY_LOG_ERROR, _T("unknown rtgmc retouch node kind.\n"));
                return RGY_ERR_INVALID_PARAM;
            }
        }

        if (iplane == planes - 1) {
            auto err = rtgmcRetouchRecordEvent(stream, event);
            if (err != RGY_ERR_NONE) return err;
        }
    }

#undef LAUNCH_RETOUCH_TYPED

    copyFramePropWithoutRes(pOutputFrame, pInputFrame);
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterRtgmcRetouch::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    *pOutputFrameNum = 0;
    ppOutputFrames[0] = nullptr;

    if (!pInputFrame || !pInputFrame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    if (m_useKernel && !m_frameBuf.size()) {
        AddMessage(RGY_LOG_ERROR, _T("failed to build/load rtgmc-retouch kernel (options: %s).\n"),
            char_to_tstring(m_buildOptions).c_str());
        return RGY_ERR_OPENCL_CRUSH;
    }

    auto pOutFrame = m_frameBuf[0].get();
    ppOutputFrames[0] = &pOutFrame->frame;
    *pOutputFrameNum = 1;

    auto prm = std::dynamic_pointer_cast<NVEncFilterParamRtgmcRetouch>(m_param);
    if (!prm || (prm->rtgmc_retouch.smode == 0
        && prm->rtgmc_retouch.slmode == 0
        && prm->rtgmc_retouch.limit <= 0.0f
        && prm->rtgmc_retouch.svthin <= 0.0f
        && prm->rtgmc_retouch.sbb == 0)) {
        auto sts = rtgmcRetouchWaitEvents(stream, wait_events);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        auto copyErr = pOutFrame->copyFrameAsync(pInputFrame, stream);
        if (copyErr != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to copy frame: %s.\n"), get_err_mes(copyErr));
            return copyErr;
        }
        copyFramePropWithoutRes(ppOutputFrames[0], pInputFrame);
        return rtgmcRetouchRecordEvent(stream, event);
    }

    if ((prm->rtgmc_retouch.slmode == 2 || prm->rtgmc_retouch.slmode == 4) && m_temporalLimitFrames.any() && !m_temporalLimitFrames.valid()) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-retouch slmode=%d temporal detail guard requires ref/motionBack/motionForw frames together.\n"), prm->rtgmc_retouch.slmode);
        return RGY_ERR_INVALID_PARAM;
    }
    const bool hasTemporalLimitFrames = temporalLimitFramesReady(pInputFrame);
    if ((prm->rtgmc_retouch.slmode == 2 || prm->rtgmc_retouch.slmode == 4) && m_temporalLimitFrames.valid() && !temporalLimitFramesCompatible(pInputFrame)) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-retouch slmode=%d temporal detail guard frames are not compatible with the current source frame.\n"), prm->rtgmc_retouch.slmode);
        return RGY_ERR_INVALID_PARAM;
    }
    if ((prm->rtgmc_retouch.slmode == 2 || prm->rtgmc_retouch.slmode == 4) && !hasTemporalLimitFrames && !m_loggedTemporalFallback) {
        AddMessage(RGY_LOG_DEBUG, _T("rtgmc-retouch slmode=%d temporal detail guard inputs are not wired; using spatial fallback.\n"), prm->rtgmc_retouch.slmode);
        m_loggedTemporalFallback = true;
    }

    if (m_useKernel) {
        const auto memcpyKind = getCudaMemcpyKind(pInputFrame->mem_type, m_frameBuf[0]->frame.mem_type);
        const auto baseMemcpyKind = m_spatialLimitBaseFrame ? getCudaMemcpyKind(m_spatialLimitBaseFrame->mem_type, m_frameBuf[0]->frame.mem_type) : cudaMemcpyDeviceToDevice;
        const auto refMemcpyKind = m_temporalLimitFrames.ref ? getCudaMemcpyKind(m_temporalLimitFrames.ref->mem_type, m_frameBuf[0]->frame.mem_type) : cudaMemcpyDeviceToDevice;
        const auto motionBackMemcpyKind = m_temporalLimitFrames.motionBack ? getCudaMemcpyKind(m_temporalLimitFrames.motionBack->mem_type, m_frameBuf[0]->frame.mem_type) : cudaMemcpyDeviceToDevice;
        const auto motionForwMemcpyKind = m_temporalLimitFrames.motionForw ? getCudaMemcpyKind(m_temporalLimitFrames.motionForw->mem_type, m_frameBuf[0]->frame.mem_type) : cudaMemcpyDeviceToDevice;
        if (memcpyKind == cudaMemcpyDeviceToDevice
            && baseMemcpyKind == cudaMemcpyDeviceToDevice
            && refMemcpyKind == cudaMemcpyDeviceToDevice
            && motionBackMemcpyKind == cudaMemcpyDeviceToDevice
            && motionForwMemcpyKind == cudaMemcpyDeviceToDevice) {
            return processFrame(ppOutputFrames[0], pInputFrame, *prm, stream, wait_events, event);
        }
    }

    AddMessage(RGY_LOG_ERROR, _T("rtgmc-retouch requires device-to-device CUDA frames.\n"));
    return RGY_ERR_UNSUPPORTED;
}

RGY_ERR NVEncFilterRtgmcRetouch::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    cudaStream_t stream) {
    return run_filter(pInputFrame, ppOutputFrames, pOutputFrameNum, stream, std::vector<RGYCudaEvent>(), nullptr);
}

void NVEncFilterRtgmcRetouch::resetTemporalState() {
    // Clear frame references that carry temporal context.
    // m_buildOptions and kernel objects are preserved.
    clearTemporalLimitFrames();
    clearSpatialLimitBaseFrame();
    // m_loggedTemporalFallback is already reset inside clearTemporalLimitFrames().
}

void NVEncFilterRtgmcRetouch::close() {
    m_buildOptions.clear();
    if (m_lumaDump.is_open()) {
        m_lumaDump.close();
    }
    m_lumaDumpPath.clear();
    m_lumaDumpStage = "edge_narrow_blur_delta";
    m_lumaDumpTarget.clear();
    m_lumaDumpMaxFrames = 0;
    m_lumaDumpFrameCount = 0;
    m_lumaDumpEnabled = false;
    m_lumaDumpHeaderWritten = false;
    m_lumaDumpChroma = false;
    m_useKernel = false;
    clearTemporalLimitFrames();
    clearSpatialLimitBaseFrame();
    m_frameBuf.clear();
}
