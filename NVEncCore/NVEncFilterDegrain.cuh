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

#pragma once

#include "NVEncFilterDegrain.h"

#include <cstdint>
#include <cstdlib>

#include "rgy_cuda_util.h"
#include "rgy_err.h"
#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)

static constexpr int DEGRAIN_BLOCK_X = 16;
static constexpr int DEGRAIN_BLOCK_Y = 16;
static constexpr float DEGRAIN_PI_F = 3.14159265358979323846f;
static constexpr int DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES = 3;
static constexpr int DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS = 8;
static constexpr int DEGRAIN_MOTION_SEARCH_MAX_BLOCK_SIZE = 32;
static constexpr int DEGRAIN_MOTION_SEARCH_SEARCH_LOCAL_SIZE_MAX = DEGRAIN_MOTION_SEARCH_MAX_BLOCK_SIZE * DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS;
static constexpr uint32_t DEGRAIN_MOTION_SEARCH_LARGE_COST = 0xffffffffu;
static constexpr int DEGRAIN_MOTION_SEARCH_COST_SHIFT = 10;
static constexpr int DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE = 1 << (DEGRAIN_MOTION_SEARCH_COST_SHIFT - 8);
static constexpr uint64_t DEGRAIN_MOTION_SEARCH_COST_ROUND = uint64_t(1) << (DEGRAIN_MOTION_SEARCH_COST_SHIFT - 1);

struct RGYDegrainMotionSearchVector {
    uint32_t score_primary;
    uint32_t sad_metric;
    int16_t pos_x;
    int16_t pos_y;
};

static_assert(sizeof(RGYDegrainMotionSearchVector) == RGYDegrainMotionSearchWorkspace::VECTOR_BYTES, "RGYDegrainMotionSearchVector size mismatch.");

struct RGYDegrainMotionSearchCandidate {
    uint32_t score_primary;
    uint32_t sad_metric;
    int16_t pos_x;
    int16_t pos_y;
};

struct RGYDegrainMotionSearchCandidateCost {
    uint32_t score_primary;
    uint32_t sad_metric;
    int16_t pos_x;
    int16_t pos_y;
};

struct RGYDegrainMotionSearchContext {
    int minX;
    int minY;
    int maxX;
    int maxY;
    int motionCostWeight;
};

__device__ __forceinline__ RGYDegrainMotionSearchVector degrainMotionSearchMakeVector(
    const int posX, const int posY, const uint32_t sadMetric, const uint32_t scorePrimary) {
    RGYDegrainMotionSearchVector vec;
    vec.score_primary = scorePrimary;
    vec.sad_metric = sadMetric;
    vec.pos_x = (int16_t)posX;
    vec.pos_y = (int16_t)posY;
    return vec;
}

__device__ __forceinline__ RGYDegrainMotionSearchCandidate degrainMotionSearchMakeCandidate(
    const int posX, const int posY, const uint32_t sadMetric, const uint32_t scorePrimary) {
    RGYDegrainMotionSearchCandidate candidate;
    candidate.score_primary = scorePrimary;
    candidate.sad_metric = sadMetric;
    candidate.pos_x = (int16_t)posX;
    candidate.pos_y = (int16_t)posY;
    return candidate;
}

__device__ __forceinline__ RGYDegrainMotionSearchCandidate degrainMotionSearchSavedVectorToCandidate(
    const RGYDegrainMotionSearchVector vec) {
    return degrainMotionSearchMakeCandidate(vec.pos_x, vec.pos_y, vec.sad_metric, vec.score_primary);
}

__device__ __forceinline__ RGYDegrainMotionSearchVector degrainMotionSearchCandidateToSavedVector(
    const RGYDegrainMotionSearchCandidate candidate) {
    return degrainMotionSearchMakeVector(candidate.pos_x, candidate.pos_y, candidate.sad_metric, candidate.score_primary);
}

__device__ __forceinline__ RGYDegrainMotionSearchVector degrainMotionSearchCandidateCostToSavedVector(
    const RGYDegrainMotionSearchCandidateCost candidateCost) {
    return degrainMotionSearchMakeVector(candidateCost.pos_x, candidateCost.pos_y, candidateCost.sad_metric, candidateCost.score_primary);
}

__device__ __forceinline__ RGYDegrainMotionSearchCandidateCost degrainMotionSearchMakeCandidateCost(
    const int posX, const int posY, const uint32_t sadMetric, const uint32_t scorePrimary) {
    RGYDegrainMotionSearchCandidateCost candidateCost;
    candidateCost.score_primary = scorePrimary;
    candidateCost.sad_metric = sadMetric;
    candidateCost.pos_x = (int16_t)posX;
    candidateCost.pos_y = (int16_t)posY;
    return candidateCost;
}

__device__ __forceinline__ int degrainMotionSearchVecZeroIndex(const int planeBase) {
    return planeBase;
}

__device__ __forceinline__ int degrainMotionSearchVecGlobalIndex(const int planeBase) {
    return planeBase + 1;
}

__device__ __forceinline__ int degrainMotionSearchVecCurrentIndex(const int planeBase, const int blockCount, const int block) {
    return planeBase + 2 + min(max(block, 0), max(blockCount - 1, 0));
}

__device__ __forceinline__ int degrainMotionSearchVecPrevIndex(const int planeBase, const int blockCount, const int block) {
    return planeBase + 2 + min(max(block, 0), max(blockCount - 1, 0));
}

__device__ __forceinline__ int degrainMotionSearchVecFinalIndex(const int finalBase, const int blockCount, const int block) {
    return finalBase + min(max(block, 0), max(blockCount - 1, 0));
}

template<typename TypePixel>
__device__ __forceinline__ int degrainPixelMax();
template<>
__device__ __forceinline__ int degrainPixelMax<uint8_t>() { return 255; }
template<>
__device__ __forceinline__ int degrainPixelMax<uint16_t>() { return 65535; }

__device__ __forceinline__ int degrainClampInt(const int value, const int minValue, const int maxValue) {
    return min(max(value, minValue), maxValue);
}

template<typename TypePixel>
__device__ __forceinline__ TypePixel degrainClampPixel(const int value) {
    return (TypePixel)degrainClampInt(value, 0, degrainPixelMax<TypePixel>());
}

template<typename TypePixel>
__device__ __forceinline__ int degrainPixelLoad(
    const uint8_t *src, const int pitch, const int width, const int height, const int x, const int y) {
    const int px = degrainClampInt(x, 0, width - 1);
    const int py = degrainClampInt(y, 0, height - 1);
    return (int)(*(const TypePixel *)(src + py * pitch + px * (int)sizeof(TypePixel)));
}

__device__ __forceinline__ int degrainMirrorCoord(const int value, const int size) {
    const int reflectedLow  = max(value, -value - 1);
    const int reflectedHigh = min(reflectedLow, 2 * size - 1 - value);
    return degrainClampInt(reflectedHigh, 0, size - 1);
}

template<typename TypePixel>
__device__ __forceinline__ int degrainPixelLoadMirror(
    const uint8_t *src, const int pitch, const int width, const int height, const int x, const int y) {
    const int px = degrainMirrorCoord(x, width);
    const int py = degrainMirrorCoord(y, height);
    return (int)(*(const TypePixel *)(src + py * pitch + px * (int)sizeof(TypePixel)));
}

__device__ __forceinline__ int degrainFloorRshiftSigned(const int value, const int rshift) {
    if (rshift <= 0) {
        return value;
    }
    return value >= 0
        ? value >> rshift
        : -(((-value) + (1 << rshift) - 1) >> rshift);
}

__device__ __forceinline__ int degrainRoundRshiftSigned(const int value, const int rshift) {
    if (rshift <= 0) {
        return value;
    }
    return value >= 0
        ? (value + (1 << (rshift - 1))) >> rshift
        : -(((-value) + (1 << (rshift - 1))) >> rshift);
}

__device__ __forceinline__ int degrainPelRshift(const int pel) {
    if (pel <= 1) {
        return 0;
    }
    if (pel == 2) {
        return 1;
    }
    if (pel == 4) {
        return 2;
    }
    return 0;
}

template<int pel>
__device__ __forceinline__ int degrainPelRshift() {
    if constexpr (pel <= 1) {
        return 0;
    } else if constexpr (pel == 2) {
        return 1;
    } else if constexpr (pel == 4) {
        return 2;
    } else {
        return 0;
    }
}

__device__ __forceinline__ int degrainFloorDivPel(const int value, const int pel) {
    return pel <= 1 ? value : degrainFloorRshiftSigned(value, degrainPelRshift(pel));
}

__device__ __forceinline__ int degrainFloorModPel(const int value, const int base, const int pel) {
    return value - (base << degrainPelRshift(pel));
}

template<int pel>
__device__ __forceinline__ int degrainFloorDivPel(const int value) {
    if constexpr (pel <= 1) {
        return value;
    } else {
        return degrainFloorRshiftSigned(value, degrainPelRshift<pel>());
    }
}

template<int pel>
__device__ __forceinline__ int degrainFloorModPel(const int value, const int base) {
    return value - (base << degrainPelRshift<pel>());
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpHalfpelWienerV(
    const uint8_t *src, const int pitch, const int width, const int height, const int baseX, const int baseY) {
    const int s0 = degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX, baseY - 2);
    const int s1 = degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX, baseY - 1);
    const int s2 = degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX, baseY);
    const int s3 = degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX, baseY + 1);
    const int s4 = degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX, baseY + 2);
    const int s5 = degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX, baseY + 3);
    const int sum = s0 + 5 * (-s1 + (s2 << 2) + (s3 << 2) - s4) + s5;
    return degrainClampPixel<TypePixel>((sum + 16) >> 5);
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpHalfpelWienerHFromSamples(
    const int s0, const int s1, const int s2, const int s3, const int s4, const int s5) {
    const int sum = s0 + 5 * (-s1 + (s2 << 2) + (s3 << 2) - s4) + s5;
    return degrainClampPixel<TypePixel>((sum + 16) >> 5);
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpHalfpelWienerH(
    const uint8_t *src, const int pitch, const int width, const int height, const int baseX, const int baseY) {
    return degrainInterpHalfpelWienerHFromSamples<TypePixel>(
        degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX - 2, baseY),
        degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX - 1, baseY),
        degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX, baseY),
        degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX + 1, baseY),
        degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX + 2, baseY),
        degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX + 3, baseY));
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpHalfpelWienerHV(
    const uint8_t *src, const int pitch, const int width, const int height, const int baseX, const int baseY) {
    return degrainInterpHalfpelWienerHFromSamples<TypePixel>(
        degrainInterpHalfpelWienerV<TypePixel>(src, pitch, width, height, baseX - 2, baseY),
        degrainInterpHalfpelWienerV<TypePixel>(src, pitch, width, height, baseX - 1, baseY),
        degrainInterpHalfpelWienerV<TypePixel>(src, pitch, width, height, baseX, baseY),
        degrainInterpHalfpelWienerV<TypePixel>(src, pitch, width, height, baseX + 1, baseY),
        degrainInterpHalfpelWienerV<TypePixel>(src, pitch, width, height, baseX + 2, baseY),
        degrainInterpHalfpelWienerV<TypePixel>(src, pitch, width, height, baseX + 3, baseY));
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpHalfpelWeighted(
    const uint8_t *src, const int pitch, const int width, const int height,
    const int baseX, const int baseY, const int fracX, const int fracY, const int interpMode) {
    if (interpMode == 2) {
        if (fracX != 0 && fracY != 0) {
            return degrainInterpHalfpelWienerHV<TypePixel>(src, pitch, width, height, baseX, baseY);
        }
        if (fracX != 0) {
            return degrainInterpHalfpelWienerH<TypePixel>(src, pitch, width, height, baseX, baseY);
        }
        if (fracY != 0) {
            return degrainInterpHalfpelWienerV<TypePixel>(src, pitch, width, height, baseX, baseY);
        }
    }

    const int offsets[4] = { -1, 0, 1, 2 };
    int weightsX[4] = { 0, 1, 0, 0 };
    int weightsY[4] = { 0, 1, 0, 0 };
    int denomXShift = 0;
    int denomYShift = 0;

    if (fracX != 0) {
        if (interpMode == 2) {
            weightsX[0] = -1; weightsX[1] = 9; weightsX[2] = 9; weightsX[3] = -1;
            denomXShift = 4;
        } else {
            weightsX[0] = 1; weightsX[1] = 3; weightsX[2] = 3; weightsX[3] = 1;
            denomXShift = 3;
        }
    }
    if (fracY != 0) {
        if (interpMode == 2) {
            weightsY[0] = -1; weightsY[1] = 9; weightsY[2] = 9; weightsY[3] = -1;
            denomYShift = 4;
        } else {
            weightsY[0] = 1; weightsY[1] = 3; weightsY[2] = 3; weightsY[3] = 1;
            denomYShift = 3;
        }
    }

    int sum = 0;
    for (int iy = 0; iy < 4; iy++) {
        if (weightsY[iy] == 0) {
            continue;
        }
        for (int ix = 0; ix < 4; ix++) {
            if (weightsX[ix] == 0) {
                continue;
            }
            const int sample = degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX + offsets[ix], baseY + offsets[iy]);
            sum += sample * weightsX[ix] * weightsY[iy];
        }
    }
    return degrainClampPixel<TypePixel>(degrainRoundRshiftSigned(sum, denomXShift + denomYShift));
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpHalfpelFromSamples(
    const int s0, const int s1, const int s2, const int s3, const int s4, const int s5, const int interpMode) {
    if (interpMode == 2) {
        return degrainInterpHalfpelWienerHFromSamples<TypePixel>(s0, s1, s2, s3, s4, s5);
    }
    const int sum = s1 + 3 * s2 + 3 * s3 + s4;
    return degrainClampPixel<TypePixel>((sum + 4) >> 3);
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpHalfpelWienerVMirror(
    const uint8_t *src, const int pitch, const int width, const int height, const int baseX, const int baseY) {
    const int sum =
        degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX, baseY - 2)
        - 5 *
            (degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX, baseY - 1)
            + 4 * degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX, baseY)
            + 4 * degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX, baseY + 1)
            - degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX, baseY + 2))
        + degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX, baseY + 3);
    return degrainClampPixel<TypePixel>((sum + 16) >> 5);
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpHalfpelWienerHMirror(
    const uint8_t *src, const int pitch, const int width, const int height, const int baseX, const int baseY) {
    return degrainInterpHalfpelWienerHFromSamples<TypePixel>(
        degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX - 2, baseY),
        degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX - 1, baseY),
        degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX, baseY),
        degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX + 1, baseY),
        degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX + 2, baseY),
        degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX + 3, baseY));
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpHalfpelWienerHVMirror(
    const uint8_t *src, const int pitch, const int width, const int height, const int baseX, const int baseY) {
    return degrainInterpHalfpelWienerHFromSamples<TypePixel>(
        degrainInterpHalfpelWienerVMirror<TypePixel>(src, pitch, width, height, baseX - 2, baseY),
        degrainInterpHalfpelWienerVMirror<TypePixel>(src, pitch, width, height, baseX - 1, baseY),
        degrainInterpHalfpelWienerVMirror<TypePixel>(src, pitch, width, height, baseX, baseY),
        degrainInterpHalfpelWienerVMirror<TypePixel>(src, pitch, width, height, baseX + 1, baseY),
        degrainInterpHalfpelWienerVMirror<TypePixel>(src, pitch, width, height, baseX + 2, baseY),
        degrainInterpHalfpelWienerVMirror<TypePixel>(src, pitch, width, height, baseX + 3, baseY));
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpHalfpelWeightedMirror(
    const uint8_t *src, const int pitch, const int width, const int height,
    const int baseX, const int baseY, const int fracX, const int fracY, const int interpMode) {
    if (interpMode == 2) {
        if (fracX != 0 && fracY != 0) {
            return degrainInterpHalfpelWienerHVMirror<TypePixel>(src, pitch, width, height, baseX, baseY);
        }
        if (fracX != 0) {
            return degrainInterpHalfpelWienerHMirror<TypePixel>(src, pitch, width, height, baseX, baseY);
        }
        if (fracY != 0) {
            return degrainInterpHalfpelWienerVMirror<TypePixel>(src, pitch, width, height, baseX, baseY);
        }
    }

    const int offsets[4] = { -1, 0, 1, 2 };
    int weightsX[4] = { 0, 1, 0, 0 };
    int weightsY[4] = { 0, 1, 0, 0 };
    int denomXShift = 0;
    int denomYShift = 0;

    if (fracX != 0) {
        if (interpMode == 2) {
            weightsX[0] = -1; weightsX[1] = 9; weightsX[2] = 9; weightsX[3] = -1;
            denomXShift = 4;
        } else {
            weightsX[0] = 1; weightsX[1] = 3; weightsX[2] = 3; weightsX[3] = 1;
            denomXShift = 3;
        }
    }
    if (fracY != 0) {
        if (interpMode == 2) {
            weightsY[0] = -1; weightsY[1] = 9; weightsY[2] = 9; weightsY[3] = -1;
            denomYShift = 4;
        } else {
            weightsY[0] = 1; weightsY[1] = 3; weightsY[2] = 3; weightsY[3] = 1;
            denomYShift = 3;
        }
    }

    int sum = 0;
    for (int iy = 0; iy < 4; iy++) {
        if (weightsY[iy] == 0) {
            continue;
        }
        for (int ix = 0; ix < 4; ix++) {
            if (weightsX[ix] == 0) {
                continue;
            }
            const int sample = degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX + offsets[ix], baseY + offsets[iy]);
            sum += sample * weightsX[ix] * weightsY[iy];
        }
    }
    return degrainClampPixel<TypePixel>(degrainRoundRshiftSigned(sum, denomXShift + denomYShift));
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpPel4H(
    const uint8_t *src, const int pitch, const int width, const int height,
    const int baseX, const int y, const int fracX, const int interpMode) {
    if (fracX == 0) {
        return degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX, y);
    }

    const int halfPix = (interpMode == 2)
        ? degrainInterpHalfpelWienerH<TypePixel>(src, pitch, width, height, baseX, y)
        : degrainInterpHalfpelFromSamples<TypePixel>(
            degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX - 2, y),
            degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX - 1, y),
            degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX, y),
            degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX + 1, y),
            degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX + 2, y),
            degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX + 3, y),
            interpMode);
    if (fracX == 2) {
        return halfPix;
    }

    const int side = degrainPixelLoad<TypePixel>(src, pitch, width, height, baseX + (fracX > 2 ? 1 : 0), y);
    return (side + halfPix + 1) >> 1;
}

template<typename TypePixel>
__device__ __forceinline__ int degrainInterpPel4(
    const uint8_t *src, const int pitch, const int width, const int height,
    const int baseX, const int baseY, const int fracX, const int fracY, const int interpMode) {
    if ((fracX & 1) == 0 && (fracY & 1) == 0) {
        return degrainInterpHalfpelWeighted<TypePixel>(src, pitch, width, height, baseX, baseY, fracX >> 1, fracY >> 1, interpMode);
    }
    if (fracY == 0) {
        return degrainInterpPel4H<TypePixel>(src, pitch, width, height, baseX, baseY, fracX, interpMode);
    }

    const int halfPix = degrainInterpHalfpelFromSamples<TypePixel>(
        degrainInterpPel4H<TypePixel>(src, pitch, width, height, baseX, baseY - 2, fracX, interpMode),
        degrainInterpPel4H<TypePixel>(src, pitch, width, height, baseX, baseY - 1, fracX, interpMode),
        degrainInterpPel4H<TypePixel>(src, pitch, width, height, baseX, baseY,     fracX, interpMode),
        degrainInterpPel4H<TypePixel>(src, pitch, width, height, baseX, baseY + 1, fracX, interpMode),
        degrainInterpPel4H<TypePixel>(src, pitch, width, height, baseX, baseY + 2, fracX, interpMode),
        degrainInterpPel4H<TypePixel>(src, pitch, width, height, baseX, baseY + 3, fracX, interpMode),
        interpMode);
    if (fracY == 2) {
        return halfPix;
    }

    const int side = degrainInterpPel4H<TypePixel>(src, pitch, width, height, baseX, baseY + (fracY > 2 ? 1 : 0), fracX, interpMode);
    return (side + halfPix + 1) >> 1;
}

template<typename TypePixel>
__device__ __forceinline__ int degrainPixelLoadPelMirror(
    const uint8_t *src, const int pitch, const int width, const int height,
    const int xPel, const int yPel, const int pel, const int subpelInterp) {
    if (pel <= 1) {
        return degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, xPel, yPel);
    }

    const int baseX = degrainFloorDivPel(xPel, pel);
    const int baseY = degrainFloorDivPel(yPel, pel);
    const int fracX = degrainFloorModPel(xPel, baseX, pel);
    const int fracY = degrainFloorModPel(yPel, baseY, pel);
    if (fracX == 0 && fracY == 0) {
        return degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX, baseY);
    }

    if (pel == 2 && subpelInterp >= 1) {
        return degrainInterpHalfpelWeightedMirror<TypePixel>(src, pitch, width, height, baseX, baseY, fracX, fracY, subpelInterp);
    }

    const int p00 = degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX,     baseY);
    const int p10 = degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX + 1, baseY);
    const int p01 = degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX,     baseY + 1);
    const int p11 = degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX + 1, baseY + 1);
    const int invX = pel - fracX;
    const int invY = pel - fracY;
    const int value = p00 * invX * invY
        + p10 * fracX * invY
        + p01 * invX * fracY
        + p11 * fracX * fracY;
    return degrainRoundRshiftSigned(value, degrainPelRshift(pel) << 1);
}

template<typename TypePixel, int pel, int subpelInterp>
__device__ __forceinline__ int degrainPixelLoadPelMirror(
    const uint8_t *src, const int pitch, const int width, const int height,
    const int xPel, const int yPel) {
    if constexpr (pel <= 1) {
        return degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, xPel, yPel);
    } else {
        const int baseX = degrainFloorDivPel<pel>(xPel);
        const int baseY = degrainFloorDivPel<pel>(yPel);
        const int fracX = degrainFloorModPel<pel>(xPel, baseX);
        const int fracY = degrainFloorModPel<pel>(yPel, baseY);
        if (fracX == 0 && fracY == 0) {
            return degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX, baseY);
        }

        if constexpr (pel == 2) {
            if constexpr (subpelInterp >= 1) {
                return degrainInterpHalfpelWeightedMirror<TypePixel>(src, pitch, width, height, baseX, baseY, fracX, fracY, subpelInterp);
            }
        }

        const int p00 = degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX,     baseY);
        const int p10 = degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX + 1, baseY);
        const int p01 = degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX,     baseY + 1);
        const int p11 = degrainPixelLoadMirror<TypePixel>(src, pitch, width, height, baseX + 1, baseY + 1);
        const int invX = pel - fracX;
        const int invY = pel - fracY;
        const int value = p00 * invX * invY
            + p10 * fracX * invY
            + p01 * invX * fracY
            + p11 * fracX * fracY;
        return degrainRoundRshiftSigned(value, degrainPelRshift<pel>() << 1);
    }
}

template<int pel>
__device__ __forceinline__ int degrainMotionSearchRefX(const int blockX, const int step, const int dx) {
    return blockX * step + degrainFloorDivPel<pel>(dx);
}

template<int pel>
__device__ __forceinline__ int degrainMotionSearchRefY(const int blockY, const int step, const int dy) {
    return blockY * step + degrainFloorDivPel<pel>(dy);
}

template<int pel>
__device__ __forceinline__ int degrainMotionSearchRefFracX(const int dx) {
    const int base = degrainFloorDivPel<pel>(dx);
    return degrainFloorModPel<pel>(dx, base);
}

template<int pel>
__device__ __forceinline__ int degrainMotionSearchRefFracY(const int dy) {
    const int base = degrainFloorDivPel<pel>(dy);
    return degrainFloorModPel<pel>(dy, base);
}

template<typename TypePixel, int pel, int subpelInterp>
__device__ __forceinline__ int degrainMotionSearchRefSample(
    const uint8_t *ref,
    const int refPitch,
    const int width,
    const int height,
    const int blockX,
    const int blockY,
    const int step,
    const int dx,
    const int dy,
    const int x,
    const int y) {
    if constexpr (pel <= 1) {
        return degrainPixelLoadMirror<TypePixel>(
            ref,
            refPitch,
            width,
            height,
            degrainMotionSearchRefX<pel>(blockX, step, dx) + x,
            degrainMotionSearchRefY<pel>(blockY, step, dy) + y);
    } else {
        return degrainPixelLoadPelMirror<TypePixel, pel, subpelInterp>(
            ref,
            refPitch,
            width,
            height,
            (blockX * step + x) * pel + dx,
            (blockY * step + y) * pel + dy);
    }
}

template<int pel>
__device__ __forceinline__ int degrainMotionSearchRefIsIntegerPel(const int dx, const int dy) {
    if constexpr (pel <= 1) {
        return 1;
    } else {
        return degrainMotionSearchRefFracX<pel>(dx) == 0 && degrainMotionSearchRefFracY<pel>(dy) == 0;
    }
}

__device__ __forceinline__ int degrainPlaneScaleRshift(const int planeScale) {
    return planeScale > 1 ? 1 : 0;
}

__device__ __forceinline__ int degrainPlaneScaleX(const int planeScaleX) {
    return max(planeScaleX, 1);
}

__device__ __forceinline__ int degrainPlaneScaleY(const int planeScaleY) {
    return max(planeScaleY, 1);
}

__device__ __forceinline__ int degrainPlaneScaleRshiftX(const int planeScaleX) {
    return degrainPlaneScaleRshift(degrainPlaneScaleX(planeScaleX));
}

__device__ __forceinline__ int degrainPlaneScaleRshiftY(const int planeScaleY) {
    return degrainPlaneScaleRshift(degrainPlaneScaleY(planeScaleY));
}

__device__ __forceinline__ uint32_t degrainMotionSearchReduceGroup(const uint32_t value) {
    return value;
}

__device__ __forceinline__ uint32_t degrainMotionSearchReduceCandidates(const uint32_t value) {
    return value;
}

__device__ __forceinline__ int degrainMotionSearchSquaredDistance(
    const int ax, const int ay, const int bx, const int by) {
    const int motionOffsetX = ax - bx;
    const int motionOffsetY = ay - by;
    return motionOffsetX * motionOffsetX + motionOffsetY * motionOffsetY;
}

__device__ __forceinline__ int degrainMotionSearchMedianOfThree(const int a, const int b, const int c) {
    const int lo = min(a, b);
    const int hi = max(a, b);
    return max(lo, min(hi, c));
}

__device__ __forceinline__ RGYDegrainMotionSearchCandidate degrainMotionSearchConstrainCandidate(
    RGYDegrainMotionSearchCandidate candidate,
    const RGYDegrainMotionSearchContext *context) {
    const int maxX = context->maxX;
    const int maxY = context->maxY;
    const int minX = context->minX;
    const int minY = context->minY;
    if (maxX > minX && maxY > minY) {
        candidate.pos_x = (int16_t)degrainClampInt((int)candidate.pos_x, minX, maxX - 1);
        candidate.pos_y = (int16_t)degrainClampInt((int)candidate.pos_y, minY, maxY - 1);
    }
    return candidate;
}

__device__ __forceinline__ int degrainMotionSearchMotionInsideSearchWindow(
    const int motionOffsetX,
    const int motionOffsetY,
    const RGYDegrainMotionSearchContext *context) {
    const int maxX = context->maxX;
    const int maxY = context->maxY;
    const int minX = context->minX;
    const int minY = context->minY;
    return maxX > minX && maxY > minY
        && motionOffsetX >= minX && motionOffsetX < maxX
        && motionOffsetY >= minY && motionOffsetY < maxY;
}

__device__ __forceinline__ uint32_t degrainMotionSearchCalcMotionCost(
    const RGYDegrainMotionSearchCandidate candidate,
    const int seedDx,
    const int seedDy,
    const RGYDegrainMotionSearchContext *context) {
    const uint64_t accum = (uint64_t)max(context->motionCostWeight, 0)
        * (uint64_t)degrainMotionSearchSquaredDistance((int)candidate.pos_x, (int)candidate.pos_y, seedDx, seedDy);
    return (uint32_t)((accum + DEGRAIN_MOTION_SEARCH_COST_ROUND) >> DEGRAIN_MOTION_SEARCH_COST_SHIFT);
}

__device__ __forceinline__ uint32_t degrainMotionSearchScaledSadPenalty(
    const uint32_t sad,
    const int penalty) {
    const uint64_t accum = (uint64_t)sad * (uint64_t)max(penalty, 0);
    return (uint32_t)((accum + DEGRAIN_MOTION_SEARCH_COST_ROUND) >> DEGRAIN_MOTION_SEARCH_COST_SHIFT);
}

__device__ __forceinline__ int degrainMotionSearchInitialCostScale(
    const int candidateGroupIndex,
    const int level,
    const int zeroCandidateCostScale,
    const int frameAverageCandidateCostScale,
    const int newCandidateCostScale) {
    return (candidateGroupIndex == 0) ? ((level == 0) ? 0 : zeroCandidateCostScale * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE)
        : (candidateGroupIndex == 1) ? frameAverageCandidateCostScale * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE
        : (candidateGroupIndex == 2) ? 0
        : newCandidateCostScale * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE;
}

__device__ __forceinline__ RGYDegrainMotionSearchContext degrainMotionSearchMakeSearchContext(
    const RGYDegrainMotionSearchVector seed,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    const int blockSize,
    const int pel,
    const int pad,
    const int lowSadWeightScale,
    const int motionCostScale) {
    const int sourceBaseX = blockGridX * step;
    const int sourceBaseY = blockGridY * step;
    RGYDegrainMotionSearchContext context;
    context.maxX = pel * (width + pad - sourceBaseX - blockSize);
    context.maxY = pel * (height + pad - sourceBaseY - blockSize);
    context.minX = -pel * (sourceBaseX + pad);
    context.minY = -pel * (sourceBaseY + pad);
    const int sadHalf = (int)(seed.sad_metric >> 1);
    context.motionCostWeight = 0;
    if (blockGridY > 0 && lowSadWeightScale > 0) {
        const int64_t denomLL = (int64_t)lowSadWeightScale + (int64_t)sadHalf;
        const int64_t denom2 = denomLL * denomLL;
        const int motionCostWeight = (denom2 > 0)
            ? (int)(((int64_t)motionCostScale * (int64_t)lowSadWeightScale * (int64_t)lowSadWeightScale) / denom2)
            : motionCostScale;
        context.motionCostWeight = motionCostWeight * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE;
    }
    return context;
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
__device__ __forceinline__ uint32_t degrainMotionSearchAccumulateLumaSadLane(
    const TypePixel *sourceBlockPixels,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    const int refPitch,
    const int width,
    const int height,
    const int blockX,
    const int blockY,
    const int step,
    const int motionOffsetX,
    const int motionOffsetY,
    const int sadLane) {
    const int referenceX = degrainMotionSearchRefX<pel>(blockX, step, motionOffsetX);
    const int referenceY = degrainMotionSearchRefY<pel>(blockY, step, motionOffsetY);
    const int lanesPerRow = blockSize / 4;
    const int x = (sadLane % lanesPerRow) * 4;
    const int rowsPerLane = blockSize / lanesPerRow;
    const int firstLaneRow = sadLane / lanesPerRow;
    uint32_t sad = 0u;
    if constexpr (sizeof(TypePixel) == 1) {
        const uint8_t *fastReferencePlane = referencePlane;
        int useFastPath = degrainMotionSearchRefIsIntegerPel<pel>(motionOffsetX, motionOffsetY)
            && referenceX >= 0 && referenceY >= 0
            && referenceX + blockSize <= width
            && referenceY + blockSize <= height;
        if constexpr (pel == 2) {
            if (subpelPlaneStride != 0) {
                const int subpelPhase = (motionOffsetX & 1) + ((motionOffsetY & 1) << 1);
                fastReferencePlane = subpelPlanes + (size_t)subpelPhase * (size_t)subpelPlaneStride;
                useFastPath = referenceX >= 0 && referenceY >= 0
                    && referenceX + blockSize <= width
                    && referenceY + blockSize <= height;
            }
        }
        if (useFastPath) {
            for (int y = firstLaneRow; y < blockSize; y += rowsPerLane) {
                const int sourceBase = y * blockSize + x;
                const uint8_t *referenceLine = fastReferencePlane + (referenceY + y) * refPitch + referenceX + x;
                const uint32_t sourcePacked = *reinterpret_cast<const uint32_t *>(sourceBlockPixels + sourceBase);
                const uint32_t referencePacked =
                    ((uint32_t)referenceLine[0] <<  0)
                  | ((uint32_t)referenceLine[1] <<  8)
                  | ((uint32_t)referenceLine[2] << 16)
                  | ((uint32_t)referenceLine[3] << 24);
                sad += __vsadu4(sourcePacked, referencePacked);
            }
            return sad;
        }
    }
    for (int y = firstLaneRow; y < blockSize; y += rowsPerLane) {
        const int sourceBase = y * blockSize + x;
        const int sourceValue0 = (int)sourceBlockPixels[sourceBase + 0];
        const int sourceValue1 = (int)sourceBlockPixels[sourceBase + 1];
        const int sourceValue2 = (int)sourceBlockPixels[sourceBase + 2];
        const int sourceValue3 = (int)sourceBlockPixels[sourceBase + 3];
        const int referenceValue0 = degrainMotionSearchRefSample<TypePixel, pel, subpelInterp>(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 0, y);
        const int referenceValue1 = degrainMotionSearchRefSample<TypePixel, pel, subpelInterp>(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 1, y);
        const int referenceValue2 = degrainMotionSearchRefSample<TypePixel, pel, subpelInterp>(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 2, y);
        const int referenceValue3 = degrainMotionSearchRefSample<TypePixel, pel, subpelInterp>(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 3, y);
        sad = __sad((uint32_t)sourceValue0, (uint32_t)referenceValue0, sad);
        sad = __sad((uint32_t)sourceValue1, (uint32_t)referenceValue1, sad);
        sad = __sad((uint32_t)sourceValue2, (uint32_t)referenceValue2, sad);
        sad = __sad((uint32_t)sourceValue3, (uint32_t)referenceValue3, sad);
    }
    return sad;
}

template<int blockSize>
__device__ __forceinline__ uint32_t degrainMotionSearchSumCandidateSadLanes(
    uint32_t *candidateLaneSums,
    const uint32_t sad,
    const int candidateIsValid,
    const int sadLane,
    const int candidateGroupIndex) {
    const int partialBase = candidateGroupIndex * blockSize;
    if (candidateIsValid) {
        candidateLaneSums[partialBase + sadLane] = sad;
    }
    __syncthreads();

    // 候補グループの先頭レーンで逐次加算し、木構造リダクションの同期を省く。
    // 呼び出し元は、共有領域へ再度書き込む前に全スレッドを同期すること。
    uint32_t totalSad = 0u;
    if (candidateIsValid && sadLane == 0) {
        for (int i = 0; i < blockSize; i++) {
            totalSad += candidateLaneSums[partialBase + i];
        }
    }
    return totalSad;
}

__device__ __forceinline__ int degrainMotionSearchCandidateCostMagnitude(
    const RGYDegrainMotionSearchCandidateCost &candidateCost) {
    return abs((int)candidateCost.pos_x) + abs((int)candidateCost.pos_y);
}

__device__ __forceinline__ int degrainMotionSearchCandidateCostPrefers(
    const RGYDegrainMotionSearchCandidateCost &lhs,
    const RGYDegrainMotionSearchCandidateCost &rhs) {
    if (lhs.score_primary != rhs.score_primary) {
        return lhs.score_primary < rhs.score_primary;
    }
    return degrainMotionSearchCandidateCostMagnitude(lhs) < degrainMotionSearchCandidateCostMagnitude(rhs);
}

__device__ __forceinline__ void degrainMotionSearchSelectLowestCandidateCost(
    RGYDegrainMotionSearchCandidateCost *candidateCosts,
    const int localThreadId,
    const int candidateCount) {
    if (localThreadId < 8 && localThreadId >= candidateCount) {
        candidateCosts[localThreadId] = degrainMotionSearchMakeCandidateCost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    }
    __syncthreads();

    for (int stride = 1; stride < 8; stride <<= 1) {
        if (localThreadId < 8
            && (localThreadId + stride) < 8
            && (localThreadId & ((stride << 1) - 1)) == 0
            && degrainMotionSearchCandidateCostPrefers(candidateCosts[localThreadId + stride], candidateCosts[localThreadId])) {
            candidateCosts[localThreadId] = candidateCosts[localThreadId + stride];
        }
        __syncthreads();
    }
}

__device__ __forceinline__ int degrainMotionSearchFindFirstMatchingCandidate(
    const RGYDegrainMotionSearchCandidate *candidate,
    const int candidateGroupIndex,
    const int candidateCount) {
    int canonical = candidateGroupIndex;
    if (candidateGroupIndex < candidateCount) {
        const RGYDegrainMotionSearchCandidate motionVector = candidate[candidateGroupIndex];
        for (int i = 0; i < candidateGroupIndex; i++) {
            if (candidate[i].pos_x == motionVector.pos_x && candidate[i].pos_y == motionVector.pos_y) {
                canonical = i;
                break;
            }
        }
    }
    return canonical;
}

__device__ __forceinline__ int2 degrainMotionSearchRefineWide6Offset(const int offsetIndex) {
    const int row = offsetIndex >> 1;
    const int side = offsetIndex & 1;
    const int y = (row - 1) * 2;
    const int x = (row == 1) ? (side * 4 - 2) : (side * 2 - 1);
    return make_int2(x, y);
}

__device__ __forceinline__ int2 degrainMotionSearchRefineSquareOffset(const int offsetIndex) {
    const int gridIndex = offsetIndex + ((offsetIndex >= 4) ? 1 : 0);
    return make_int2(gridIndex % 3 - 1, gridIndex / 3 - 1);
}

__device__ __forceinline__ void degrainMotionSearchRefineClearResults(
    RGYDegrainMotionSearchCandidateCost *candidateCosts,
    const int localThreadId) {
    if (localThreadId < 8) {
        candidateCosts[localThreadId] = degrainMotionSearchMakeCandidateCost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    }
}

__device__ __forceinline__ void degrainMotionSearchRefinePrepareOffsetCandidate(
    const RGYDegrainMotionSearchContext *context,
    RGYDegrainMotionSearchCandidateCost *candidateCosts,
    RGYDegrainMotionSearchCandidateCost *bestCandidateCost,
    const int localThreadId,
    const int candidateCount,
    const int baseX,
    const int baseY,
    const int2 offset) {
    if (localThreadId < candidateCount) {
        const int motionOffsetX = baseX + offset.x;
        const int motionOffsetY = baseY + offset.y;
        const RGYDegrainMotionSearchCandidate candidate = degrainMotionSearchMakeCandidate(motionOffsetX, motionOffsetY, 0u, 0u);
        const uint32_t motionCost = degrainMotionSearchCalcMotionCost(candidate, baseX, baseY, context);
        if (degrainMotionSearchMotionInsideSearchWindow(motionOffsetX, motionOffsetY, context) && motionCost < bestCandidateCost->score_primary) {
            candidateCosts[localThreadId].pos_x = (int16_t)motionOffsetX;
            candidateCosts[localThreadId].pos_y = (int16_t)motionOffsetY;
            candidateCosts[localThreadId].score_primary = motionCost;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void degrainMotionSearchRefinePrepareHexCandidates(
    const RGYDegrainMotionSearchContext *context,
    RGYDegrainMotionSearchCandidateCost *candidateCosts,
    RGYDegrainMotionSearchCandidateCost *bestCandidateCost,
    const int localThreadId,
    const int baseX,
    const int baseY) {
    degrainMotionSearchRefineClearResults(candidateCosts, localThreadId);
    degrainMotionSearchRefinePrepareOffsetCandidate(
        context, candidateCosts, bestCandidateCost, localThreadId, 6, baseX, baseY, degrainMotionSearchRefineWide6Offset(localThreadId));
}

__device__ __forceinline__ void degrainMotionSearchRefinePrepareSquareCandidates(
    const RGYDegrainMotionSearchContext *context,
    RGYDegrainMotionSearchCandidateCost *candidateCosts,
    RGYDegrainMotionSearchCandidateCost *bestCandidateCost,
    const int localThreadId,
    const int baseX,
    const int baseY) {
    degrainMotionSearchRefineClearResults(candidateCosts, localThreadId);
    degrainMotionSearchRefinePrepareOffsetCandidate(
        context, candidateCosts, bestCandidateCost, localThreadId, 8, baseX, baseY, degrainMotionSearchRefineSquareOffset(localThreadId));
}

__device__ __forceinline__ int degrainMotionSearchRefineHasValidCandidates(
    const RGYDegrainMotionSearchCandidateCost *candidateCosts,
    const int candidateCount) {
    int hasCandidateToEvaluate = 0;
    for (int i = 0; i < candidateCount; i++) {
        hasCandidateToEvaluate |= candidateCosts[i].score_primary != DEGRAIN_MOTION_SEARCH_LARGE_COST;
    }
    return hasCandidateToEvaluate;
}

__device__ __forceinline__ int degrainRoundFloatToInt(const float value) {
    return __float2int_rn(value);
}

__device__ __forceinline__ float degrainOverlapBlendCurve(const float phase) {
    const float c = cosf(DEGRAIN_PI_F * phase);
    return 0.5f + 0.5f * c;
}

__device__ __forceinline__ float degrainOverlapAxisGain(
    const int pos,
    const int blockSize,
    const int overlap,
    const int isFirst,
    const int isLast) {
    if (pos < 0 || pos >= blockSize) {
        return 0.0f;
    }
    if (overlap <= 0) {
        return 1.0f;
    }
    if (pos < overlap) {
        if (isFirst) {
            return 1.0f;
        }
        const float phase = ((float)pos + 0.5f) / (float)overlap;
        return degrainOverlapBlendCurve(phase);
    }
    if (pos >= blockSize - overlap) {
        if (isLast) {
            return 1.0f;
        }
        const float phase = ((float)(blockSize - pos) - 0.5f) / (float)overlap;
        return degrainOverlapBlendCurve(phase);
    }
    return 1.0f;
}

__device__ __forceinline__ float degrainWindowFactorRect2d(
    const int x,
    const int y,
    const int baseX,
    const int baseY,
    const int blockSizeX,
    const int blockSizeY,
    const int overlapX,
    const int overlapY,
    const int blockX,
    const int blockY,
    const int blocksX,
    const int blocksY) {
    const int localX = x - baseX;
    const int localY = y - baseY;
    if (localX < 0 || localX >= blockSizeX || localY < 0 || localY >= blockSizeY) {
        return 0.0f;
    }
    const float wx = degrainOverlapAxisGain(localX, blockSizeX, overlapX, blockX == 0, blockX == blocksX - 1);
    const float wy = degrainOverlapAxisGain(localY, blockSizeY, overlapY, blockY == 0, blockY == blocksY - 1);
    return wx * wy;
}

__device__ __forceinline__ int degrainRefIndex(const int block, const int refDirection, const int refs);

__device__ __forceinline__ int degrainReferenceIsValid(
    const RGYDegrainMV *mv,
    const RGYDegrainSAD *sad,
    const int block,
    const int refDirection,
    const uint32_t thsad,
    const int directionDisabled,
    const int refs) {
    if (directionDisabled) {
        return 0;
    }
    const int clampedRefDirection = degrainClampInt(refDirection, 0, refs - 1);
    const int index = degrainRefIndex(block, clampedRefDirection, refs);
    return ((int)mv[index].refdir == clampedRefDirection) && (sad[index].sad < thsad);
}

__device__ __forceinline__ float degrainReferenceAffinityFromSad(
    const int sadLimit,
    const int blockSad) {
    if (sadLimit <= blockSad) {
        return 0.0f;
    }
    const float sadRatio = (float)blockSad / (float)sadLimit;
    const float sadRatio2 = sadRatio * sadRatio;
    return (1.0f - sadRatio2) / (1.0f + sadRatio2);
}

__device__ __forceinline__ float degrainReferenceMixAffinity(
    const RGYDegrainMV *mv,
    const RGYDegrainSAD *sad,
    const int block,
    const int refDirection,
    const uint32_t thsad,
    const int directionDisabled,
    const int refs) {
    if (!degrainReferenceIsValid(mv, sad, block, refDirection, thsad, directionDisabled, refs)) {
        return 0.0f;
    }
    return degrainReferenceAffinityFromSad((int)thsad, (int)sad[degrainRefIndex(block, refDirection, refs)].sad);
}

__device__ __forceinline__ float degrainTemporalMixPriorCenter(const float *temporalMixPrior) {
    return temporalMixPrior[0];
}

__device__ __forceinline__ float degrainTemporalMixPriorRef(
    const float *temporalMixPrior,
    const int refDirection) {
    return temporalMixPrior[1 + refDirection];
}

__device__ __forceinline__ int degrainTraceFloatToQ8(const float value) {
    return degrainRoundFloatToInt(value * 256.0f);
}

__device__ __forceinline__ int degrainRefDirectionDisabled(const uint32_t disableMask, const int refDirection) {
    return ((disableMask >> refDirection) & 1u) != 0u;
}

template<typename TypePixel>
__device__ __forceinline__ int degrainCompensatedSample(
    const uint8_t *ref,
    const int refPitch,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const int block,
    const int refDirection,
    const int planeScaleX,
    const int planeScaleY,
    const int x,
    const int y,
    const int refs,
    const int pel,
    const int subpelInterp) {
    const int index = degrainRefIndex(block, refDirection, refs);
    const RGYDegrainMV motion = mv[index];
    const int scaledDx = degrainFloorRshiftSigned((int)motion.dx, degrainPlaneScaleRshiftX(planeScaleX));
    const int scaledDy = degrainFloorRshiftSigned((int)motion.dy, degrainPlaneScaleRshiftY(planeScaleY));
    if (pel <= 1) {
        const int sampleX = x + scaledDx;
        const int sampleY = y + scaledDy;
        if ((uint32_t)sampleX < (uint32_t)width && (uint32_t)sampleY < (uint32_t)height) {
            return (int)(*(const TypePixel *)(ref + sampleY * refPitch + sampleX * (int)sizeof(TypePixel)));
        }
        return degrainPixelLoadMirror<TypePixel>(ref, refPitch, width, height, sampleX, sampleY);
    }
    return degrainPixelLoadPelMirror<TypePixel>(
        ref, refPitch, width, height,
        x * pel + scaledDx,
        y * pel + scaledDy,
        pel,
        subpelInterp);
}

__device__ __forceinline__ const uint8_t *degrainRefPlanePtrSamePitch(
    const uint8_t *refBackward1,
    const uint8_t *refForward1,
    const uint8_t *refBackward2,
    const uint8_t *refForward2,
    const uint8_t *refBackward3,
    const uint8_t *refForward3,
    const uint8_t *refBackward4,
    const uint8_t *refForward4,
    const uint8_t *refBackward5,
    const uint8_t *refForward5,
    const int refDirection) {
    switch (refDirection) {
    case 0: return refBackward1;
    case 1: return refForward1;
    case 2: return refBackward2;
    case 3: return refForward2;
    case 4: return refBackward3;
    case 5: return refForward3;
    case 6: return refBackward4;
    case 7: return refForward4;
    case 8: return refBackward5;
    default: return refForward5;
    }
}

template<typename TypePixel>
__device__ __forceinline__ int degrainCompensateBlockSample(
    const uint8_t *ref0,
    const uint8_t *ref,
    const int pitch,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const RGYDegrainSAD *sad,
    const int block,
    const int refDirection,
    const uint32_t thsad,
    const int directionDisabled,
    const int planeScaleX,
    const int planeScaleY,
    const int x,
    const int y,
    const int refs,
    const int pel,
    const int subpelInterp) {
    const int useReference = degrainReferenceIsValid(mv, sad, block, refDirection, thsad, directionDisabled, refs);
    return useReference
        ? degrainCompensatedSample<TypePixel>(ref, pitch, width, height, mv, block, refDirection, planeScaleX, planeScaleY, x, y, refs, pel, subpelInterp)
        : degrainPixelLoad<TypePixel>(ref0, pitch, width, height, x, y);
}

template<typename TypePixel>
__device__ __forceinline__ int degrainDegrainBlockSample(
    const uint8_t *cur,
    const int pitch,
    const uint8_t *refBackward1,
    const uint8_t *refForward1,
    const uint8_t *refBackward2,
    const uint8_t *refForward2,
    const uint8_t *refBackward3,
    const uint8_t *refForward3,
    const uint8_t *refBackward4,
    const uint8_t *refForward4,
    const uint8_t *refBackward5,
    const uint8_t *refForward5,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const RGYDegrainSAD *sad,
    const int block,
    const uint32_t thsad,
    const uint32_t disableMask,
    const float *temporalMixPrior,
    const int planeScaleX,
    const int planeScaleY,
    const int x,
    const int y,
    const int refs,
    const int pel,
    const int subpelInterp) {
    const int currentSample = degrainPixelLoad<TypePixel>(cur, pitch, width, height, x, y);
    const float sourceConfidenceRaw = degrainTemporalMixPriorCenter(temporalMixPrior);
    float referenceConfidenceRaw[RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS];
    float confidenceTotal = sourceConfidenceRaw;
    for (int referenceDirection = 0; referenceDirection < refs; referenceDirection++) {
        const float temporalMixPriorRef = degrainTemporalMixPriorRef(temporalMixPrior, referenceDirection);
        referenceConfidenceRaw[referenceDirection] = degrainReferenceMixAffinity(
            mv, sad, block, referenceDirection, thsad, degrainRefDirectionDisabled(disableMask, referenceDirection), refs) * temporalMixPriorRef;
        confidenceTotal += referenceConfidenceRaw[referenceDirection];
    }
    const float invTotal = (confidenceTotal > 0.0f) ? (1.0f / confidenceTotal) : 0.0f;
    float mixedValue = (float)currentSample * (sourceConfidenceRaw * invTotal);
    for (int referenceDirection = 0; referenceDirection < refs; referenceDirection++) {
        if (referenceConfidenceRaw[referenceDirection] <= 0.0f) {
            continue;
        }
        const float referenceMixNorm = referenceConfidenceRaw[referenceDirection] * invTotal;
        const uint8_t *referencePlane = degrainRefPlanePtrSamePitch(
            refBackward1, refForward1,
            refBackward2, refForward2,
            refBackward3, refForward3,
            refBackward4, refForward4,
            refBackward5, refForward5,
            referenceDirection);
        const float referenceSample = (float)degrainCompensatedSample<TypePixel>(
            referencePlane, pitch, width, height, mv, block, referenceDirection, planeScaleX, planeScaleY, x, y, refs, pel, subpelInterp);
        mixedValue = __fmaf_rn(referenceSample, referenceMixNorm, mixedValue);
    }
    return degrainClampPixel<TypePixel>(degrainRoundFloatToInt(mixedValue));
}

__device__ __forceinline__ int degrainTemporalMixPlanOffset(const int block, const int refs) {
    return block * (refs + 1);
}

__device__ __forceinline__ float degrainTemporalMixPlanSrc(
    const float *temporalMixPlan,
    const int planOffset) {
    return temporalMixPlan[planOffset];
}

__device__ __forceinline__ float degrainTemporalMixPlanRef(
    const float *temporalMixPlan,
    const int planOffset,
    const int refDirection) {
    return temporalMixPlan[planOffset + 1 + refDirection];
}

template<typename TypePixel, int refs>
__device__ __forceinline__ int degrainApplyTemporalMixPlanSamePitch(
    const int srcSample,
    const int pitch,
    const uint8_t *refBackward1,
    const uint8_t *refForward1,
    const uint8_t *refBackward2,
    const uint8_t *refForward2,
    const uint8_t *refBackward3,
    const uint8_t *refForward3,
    const uint8_t *refBackward4,
    const uint8_t *refForward4,
    const uint8_t *refBackward5,
    const uint8_t *refForward5,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const int block,
    const float *temporalMixPlan,
    const int planeScaleX,
    const int planeScaleY,
    const int x,
    const int y,
    const int pel,
    const int subpelInterp) {
    const int planOffset = degrainTemporalMixPlanOffset(block, refs);
    float value = (float)srcSample * degrainTemporalMixPlanSrc(temporalMixPlan, planOffset);
    for (int refDirection = 0; refDirection < refs; refDirection++) {
        const float referenceMixNorm = degrainTemporalMixPlanRef(temporalMixPlan, planOffset, refDirection);
        if (referenceMixNorm <= 0.0f) {
            continue;
        }
        const uint8_t *ref = degrainRefPlanePtrSamePitch(
            refBackward1, refForward1,
            refBackward2, refForward2,
            refBackward3, refForward3,
            refBackward4, refForward4,
            refBackward5, refForward5,
            refDirection);
        const float refSample = (float)degrainCompensatedSample<TypePixel>(
            ref, pitch, width, height, mv, block, refDirection, planeScaleX, planeScaleY, x, y, refs, pel, subpelInterp);
        value = __fmaf_rn(refSample, referenceMixNorm, value);
    }
    return degrainClampPixel<TypePixel>(degrainRoundFloatToInt(value));
}

__device__ __forceinline__ int degrainWindowedSampleContribution(
    const int sample,
    const float windowWeight) {
    return degrainRoundFloatToInt((float)sample * windowWeight);
}

using RGYDegrainWindowAccum = float;

__device__ __forceinline__ RGYDegrainWindowAccum degrainWindowAccumZero() {
    return 0.0f;
}

__device__ __forceinline__ void degrainAccumulateWindowedSample(
    RGYDegrainWindowAccum *sampleSum,
    RGYDegrainWindowAccum *weightSum,
    const int sample,
    const float windowWeight) {
    if (windowWeight > 0.0f) {
        *sampleSum = __fmaf_rn((float)sample, windowWeight, *sampleSum);
        *weightSum += windowWeight;
    }
}

__device__ __forceinline__ int degrainFinalizeWindowedSample(
    const RGYDegrainWindowAccum sampleSum,
    const RGYDegrainWindowAccum weightSum,
    const int fallback) {
    return (weightSum > 0.0f) ? degrainRoundFloatToInt(sampleSum / weightSum) : fallback;
}

__device__ __forceinline__ int degrainTraceWindowAccum(const RGYDegrainWindowAccum sampleSum) {
    return degrainRoundFloatToInt(sampleSum);
}

__device__ __forceinline__ void degrainAccumulateWeightedSampleFp32(
    float *sampleSum,
    float *weightSum,
    const int sample,
    const float weight) {
    if (weight > 0.0f) {
        *sampleSum = __fmaf_rn((float)sample, weight, *sampleSum);
        *weightSum += weight;
    }
}

__device__ __forceinline__ int degrainFinalizeWeightedSampleFp32(
    const float sampleSum,
    const float weightSum,
    const int fallback) {
    return (weightSum > 0.0f) ? degrainRoundFloatToInt(sampleSum / weightSum) : fallback;
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
__device__ __forceinline__ void degrainMotionSearchRefineEvaluateCandidates(
    const TypePixel *sourceBlockPixels,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    const RGYDegrainMotionSearchContext *context,
    RGYDegrainMotionSearchCandidateCost *candidateCosts,
    uint32_t *candidateLaneSums,
    RGYDegrainMotionSearchCandidateCost *bestCandidateCost,
    const int localThreadId,
    const int sadLane,
    const int candidateGroupIndex,
    const int candidateCount,
    const int blockX,
    const int blockY,
    const int step,
    const int refPitch,
    const int width,
    const int height,
    const int newCandidateCostScale) {
    const int candidateIsValid = candidateGroupIndex < candidateCount
        && candidateCosts[candidateGroupIndex].score_primary != DEGRAIN_MOTION_SEARCH_LARGE_COST;
    uint32_t sad = 0u;
    if (candidateIsValid) {
        sad = degrainMotionSearchAccumulateLumaSadLane<TypePixel, blockSize, pel, subpelInterp>(
            sourceBlockPixels,
            referencePlane,
            subpelPlanes,
            subpelPlaneStride,
            refPitch,
            width,
            height,
            blockX,
            blockY,
            step,
            candidateCosts[candidateGroupIndex].pos_x,
            candidateCosts[candidateGroupIndex].pos_y,
            sadLane);
    }
    sad = degrainMotionSearchSumCandidateSadLanes<blockSize>(candidateLaneSums, sad, candidateIsValid, sadLane, candidateGroupIndex);

    if (candidateIsValid && sadLane == 0) {
        candidateCosts[candidateGroupIndex].sad_metric = sad;
        candidateCosts[candidateGroupIndex].score_primary += sad
            + degrainMotionSearchScaledSadPenalty(sad, newCandidateCostScale * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE);
    }
    __syncthreads();

    degrainMotionSearchSelectLowestCandidateCost(candidateCosts, localThreadId, candidateCount);

    if (localThreadId == 0 && degrainMotionSearchCandidateCostPrefers(candidateCosts[0], *bestCandidateCost)) {
        *bestCandidateCost = candidateCosts[0];
    }
    __syncthreads();
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
__device__ __forceinline__ void degrainMotionSearchRefinePreparedCandidates(
    const TypePixel *sourceBlockPixels,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    const RGYDegrainMotionSearchContext *context,
    RGYDegrainMotionSearchCandidateCost *candidateCosts,
    uint32_t *candidateLaneSums,
    RGYDegrainMotionSearchCandidateCost *bestCandidateCost,
    const int localThreadId,
    const int sadLane,
    const int candidateGroupIndex,
    const int blockX,
    const int blockY,
    const int step,
    const int refPitch,
    const int width,
    const int height,
    const int candidateCount,
    const int newCandidateCostScale) {
    degrainMotionSearchRefineEvaluateCandidates<TypePixel, blockSize, pel, subpelInterp>(
        sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, candidateCosts, candidateLaneSums, bestCandidateCost,
        localThreadId, sadLane, candidateGroupIndex, candidateCount, blockX, blockY, step, refPitch, width, height,
        newCandidateCostScale);
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
__device__ __forceinline__ void degrainMotionSearchRefineHex2(
    const TypePixel *sourceBlockPixels,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    const RGYDegrainMotionSearchContext *context,
    RGYDegrainMotionSearchCandidateCost *candidateCosts,
    uint32_t *candidateLaneSums,
    RGYDegrainMotionSearchCandidateCost *bestCandidateCost,
    const int localThreadId,
    const int sadLane,
    const int candidateGroupIndex,
    const int blockX,
    const int blockY,
    const int step,
    const int refPitch,
    const int width,
    const int height,
    const int newCandidateCostScale) {
    degrainMotionSearchRefinePrepareHexCandidates(context, candidateCosts, bestCandidateCost, localThreadId, bestCandidateCost->pos_x, bestCandidateCost->pos_y);
    degrainMotionSearchRefinePreparedCandidates<TypePixel, blockSize, pel, subpelInterp>(
        sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, candidateCosts, candidateLaneSums, bestCandidateCost,
        localThreadId, sadLane, candidateGroupIndex, blockX, blockY, step, refPitch, width, height, 6,
        newCandidateCostScale);
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
__device__ __forceinline__ void degrainMotionSearchRefineSquare8(
    const TypePixel *sourceBlockPixels,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    const RGYDegrainMotionSearchContext *context,
    RGYDegrainMotionSearchCandidateCost *candidateCosts,
    uint32_t *candidateLaneSums,
    RGYDegrainMotionSearchCandidateCost *bestCandidateCost,
    const int localThreadId,
    const int sadLane,
    const int candidateGroupIndex,
    const int blockX,
    const int blockY,
    const int step,
    const int refPitch,
    const int width,
    const int height,
    const int newCandidateCostScale) {
    degrainMotionSearchRefinePrepareSquareCandidates(context, candidateCosts, bestCandidateCost, localThreadId, bestCandidateCost->pos_x, bestCandidateCost->pos_y);
    degrainMotionSearchRefinePreparedCandidates<TypePixel, blockSize, pel, subpelInterp>(
        sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, candidateCosts, candidateLaneSums, bestCandidateCost,
        localThreadId, sadLane, candidateGroupIndex, blockX, blockY, step, refPitch, width, height, 8,
        newCandidateCostScale);
}

// ブロック全体でuint32の部分和を総和し、全スレッドへ同一の合計値を返す。
// 整数加算のみのため加算順序に依らず結果は一意。
// 内部で__syncthreads()を使うので、ブロック全スレッドから一様に呼び出すこと。
template<int blockSize>
__device__ __forceinline__ uint32_t degrainMotionSearchBlockReduceAdd(
    uint32_t *laneSums,
    const uint32_t value,
    const int localThreadId) {
    laneSums[localThreadId] = value;
    __syncthreads();
    for (int offset = (blockSize * DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS) >> 1; offset > 0; offset >>= 1) {
        if (localThreadId < offset) {
            laneSums[localThreadId] += laneSums[localThreadId + offset];
        }
        __syncthreads();
    }
    const uint32_t total = laneSums[0];
    __syncthreads();
    return total;
}

// source blockの分散をブロック並列で求める。
// 内部で__syncthreads()を使うので、ブロック全スレッドから一様に呼び出すこと。
template<typename TypePixel, int blockSize>
__device__ __forceinline__ uint32_t degrainMotionSearchSourceBlockVarianceParallel(
    const TypePixel *sourceBlockPixels,
    uint32_t *laneSums,
    const int localThreadId) {
    const int count = blockSize * blockSize;
    const int localSize = blockSize * DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS;
    int64_t sum = 0;
    int64_t sumSq = 0;
    if (sizeof(TypePixel) == 1) {
        // 8bitでは列ごとの和と2乗和が32bitに収まるため、2回の同期で集約する。
        if (localThreadId < blockSize) {
            uint32_t columnSum = 0u;
            uint32_t columnSumSq = 0u;
            for (int y = 0; y < blockSize; y++) {
                const uint32_t value = (uint32_t)sourceBlockPixels[y * blockSize + localThreadId];
                columnSum += value;
                columnSumSq += value * value;
            }
            laneSums[localThreadId] = columnSum;
            laneSums[blockSize + localThreadId] = columnSumSq;
        }
        __syncthreads();
        for (int i = 0; i < blockSize; i++) {
            sum += laneSums[i];
            sumSq += laneSums[blockSize + i];
        }
        // 呼び出し元で共有領域を再利用する前に読み出しを完了する。
        __syncthreads();
    } else {
        uint32_t partialSum = 0u;
        // 16bit画素は2乗和の合計が32bitを超えるため、v^2 (32bitに収まる) を上位/下位に分けて総和する
        uint32_t partialSumSqLo = 0u;
        uint32_t partialSumSqHi = 0u;
        for (int i = localThreadId; i < count; i += localSize) {
            const uint32_t value = (uint32_t)sourceBlockPixels[i];
            partialSum += value;
            const uint32_t valueSq = value * value;
            partialSumSqLo += valueSq & 0xffffu;
            partialSumSqHi += valueSq >> 16;
        }
        sum = (int64_t)degrainMotionSearchBlockReduceAdd<blockSize>(laneSums, partialSum, localThreadId);
        const int64_t sumSqLo = (int64_t)degrainMotionSearchBlockReduceAdd<blockSize>(laneSums, partialSumSqLo, localThreadId);
        const int64_t sumSqHi = (int64_t)degrainMotionSearchBlockReduceAdd<blockSize>(laneSums, partialSumSqHi, localThreadId);
        sumSq = (sumSqHi << 16) + sumSqLo;
    }
    const int64_t mean = sum / count;
    const int64_t varianceNumer = sumSq - mean * sum;
    return (varianceNumer <= 0) ? 0u : (uint32_t)(varianceNumer / count);
}

// full-block SADをブロック並列で求める。レーン分割は探索時のSAD計算と同一。
// 内部で__syncthreads()を使うので、ブロック全スレッドから一様に呼び出すこと。
template<typename TypePixel, int blockSize, int pel, int subpelInterp>
__device__ __forceinline__ uint32_t degrainMotionSearchFullBlockSadParallel(
    const TypePixel *sourceBlockPixels,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    uint32_t *laneSums,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    const int motionOffsetX,
    const int motionOffsetY,
    const int localThreadId) {
    uint32_t partialSad = 0u;
    if (localThreadId < blockSize) {
        partialSad = degrainMotionSearchAccumulateLumaSadLane<TypePixel, blockSize, pel, subpelInterp>(
            sourceBlockPixels,
            referencePlane,
            subpelPlanes,
            subpelPlaneStride,
            pitch,
            width,
            height,
            blockGridX,
            blockGridY,
            step,
            motionOffsetX,
            motionOffsetY,
            localThreadId);
    }
    return degrainMotionSearchBlockReduceAdd<blockSize>(laneSums, partialSad, localThreadId);
}

// 探索勝者のraw SAD確定とflat領域補正 (分散0のブロックはMVの信頼性がないためzero MVへ寄せる)。
// 分散はブロック内で同一値になるため、flat分岐は全スレッド一様で__syncthreads()安全。
// 内部で__syncthreads()を使うので、ブロック全スレッドから同一のbestを渡して一様に呼び出すこと。
template<typename TypePixel, int blockSize, int pel, int subpelInterp>
__device__ __forceinline__ RGYDegrainMotionSearchCandidateCost degrainMotionSearchFinalizeCandidateCostParallel(
    const TypePixel *sourceBlockPixels,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    uint32_t *laneSums,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    RGYDegrainMotionSearchCandidateCost best,
    const int localThreadId) {
    // 探索時に保持したraw SADを再利用し、勝者位置の同一SAD計算を省略する。
    best.score_primary = best.sad_metric;

    if (degrainMotionSearchSourceBlockVarianceParallel<TypePixel, blockSize>(sourceBlockPixels, laneSums, localThreadId) == 0u) {
        const uint32_t sadZero = degrainMotionSearchFullBlockSadParallel<TypePixel, blockSize, pel, subpelInterp>(
            sourceBlockPixels,
            referencePlane,
            subpelPlanes,
            subpelPlaneStride,
            laneSums,
            pitch,
            width,
            height,
            blockGridX,
            blockGridY,
            step,
            0,
            0,
            localThreadId);
        best.pos_x = 0;
        best.pos_y = 0;
        best.sad_metric = sadZero;
        best.score_primary = sadZero;
    }
    return best;
}

__device__ __forceinline__ RGYDegrainMotionSearchCandidate degrainMotionSearchLoadBaseCandidate(
    const RGYDegrainMotionSearchVector *vectors,
    const RGYDegrainMotionSearchContext *context,
    const int candidateSlot,
    const int planeBase,
    const int blockCount,
    const int block) {
    RGYDegrainMotionSearchVector motionVector = degrainMotionSearchMakeVector(0, 0, 0u, 0u);
    switch (candidateSlot) {
    case 0:
        motionVector = vectors[degrainMotionSearchVecZeroIndex(planeBase)];
        break;
    case 1:
        motionVector = vectors[degrainMotionSearchVecGlobalIndex(planeBase)];
        break;
    case 2:
        motionVector = vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block)];
        break;
    default:
        break;
    }
    return degrainMotionSearchConstrainCandidate(degrainMotionSearchSavedVectorToCandidate(motionVector), context);
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
__device__ __forceinline__ void degrainMotionSearchSearchOneBlock(
    const uint8_t *sourcePlane,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    RGYDegrainMotionSearchVector *vectors,
    const int pitch,
    const int width,
    const int height,
    const int contextWidth,
    const int contextHeight,
    const int planeBase,
    const int blockCount,
    const int step,
    const int block,
    const int blockGridX,
    const int blockGridY,
    const int localThreadId,
    const int sadLane,
    const int candidateGroupIndex,
    const int localSize,
    TypePixel *sourceBlockPixels,
    RGYDegrainMotionSearchContext *context,
    RGYDegrainMotionSearchCandidate *candidate,
    RGYDegrainMotionSearchCandidateCost *candidateCosts,
    RGYDegrainMotionSearchCandidateCost *bestCandidateCost,
    uint32_t *candidateLaneSums,
    const int pad,
    const int motionCostScale,
    const int lowSadWeightScale,
    const int zeroCandidateCostScale,
    const int frameAverageCandidateCostScale,
    const int newCandidateCostScale,
    const int searchParam,
    const int level,
    const int searchEarlySadThreshold) {
    const int sourceBaseX = blockGridX * step;
    const int sourceBaseY = blockGridY * step;
    for (int i = localThreadId; i < blockSize * blockSize; i += localSize) {
        const int x = i % blockSize;
        const int y = i / blockSize;
        sourceBlockPixels[i] = (TypePixel)degrainPixelLoad<TypePixel>(sourcePlane, pitch, width, height, sourceBaseX + x, sourceBaseY + y);
    }

    const RGYDegrainMotionSearchVector initialSeed = vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block)];
    if (localThreadId == 0) {
        *context = degrainMotionSearchMakeSearchContext(initialSeed, contextWidth, contextHeight, blockGridX, blockGridY, step,
            blockSize, pel, pad, lowSadWeightScale, motionCostScale);
    }
    __syncthreads();

    if (localThreadId < DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES) {
        candidate[localThreadId] = degrainMotionSearchLoadBaseCandidate(vectors, context, localThreadId, planeBase, blockCount, block);
    }
    if (localThreadId < DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS) {
        candidateCosts[localThreadId] = degrainMotionSearchMakeCandidateCost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    }
    __syncthreads();

    const int candidateIsValid = candidateGroupIndex < DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES;
    RGYDegrainMotionSearchCandidate motionVector = degrainMotionSearchMakeCandidate(0, 0, 0u, 0u);
    if (candidateIsValid) {
        motionVector = candidate[candidateGroupIndex];
    }
    const int firstMatchingCandidateIndex = degrainMotionSearchFindFirstMatchingCandidate(
        candidate, candidateGroupIndex, DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES);
    const int candidateNeedsEvaluation = candidateIsValid && firstMatchingCandidateIndex == candidateGroupIndex;
    uint32_t sad = 0u;
    if (candidateNeedsEvaluation) {
        sad = degrainMotionSearchAccumulateLumaSadLane<TypePixel, blockSize, pel, subpelInterp>(
            sourceBlockPixels,
            referencePlane,
            subpelPlanes,
            subpelPlaneStride,
            pitch,
            width,
            height,
            blockGridX,
            blockGridY,
            step,
            motionVector.pos_x,
            motionVector.pos_y,
            sadLane);
    }
    sad = degrainMotionSearchSumCandidateSadLanes<blockSize>(candidateLaneSums, sad, candidateNeedsEvaluation, sadLane, candidateGroupIndex);

    if (candidateNeedsEvaluation && sadLane == 0) {
        uint32_t cost = sad;
        if (candidateGroupIndex < 3) {
            cost += degrainMotionSearchScaledSadPenalty(
                sad,
                degrainMotionSearchInitialCostScale(candidateGroupIndex, level, zeroCandidateCostScale, frameAverageCandidateCostScale, newCandidateCostScale));
        } else {
            cost += degrainMotionSearchCalcMotionCost(motionVector, initialSeed.pos_x, initialSeed.pos_y, context);
        }
        candidateCosts[candidateGroupIndex].pos_x = motionVector.pos_x;
        candidateCosts[candidateGroupIndex].pos_y = motionVector.pos_y;
        candidateCosts[candidateGroupIndex].sad_metric = sad;
        candidateCosts[candidateGroupIndex].score_primary = cost;
    }
    __syncthreads();

    if (candidateIsValid && !candidateNeedsEvaluation && sadLane == 0) {
        sad = candidateCosts[firstMatchingCandidateIndex].sad_metric;
        uint32_t cost = sad;
        if (candidateGroupIndex < 3) {
            cost += degrainMotionSearchScaledSadPenalty(
                sad,
                degrainMotionSearchInitialCostScale(candidateGroupIndex, level, zeroCandidateCostScale, frameAverageCandidateCostScale, newCandidateCostScale));
        } else {
            cost += degrainMotionSearchCalcMotionCost(motionVector, initialSeed.pos_x, initialSeed.pos_y, context);
        }
        candidateCosts[candidateGroupIndex].pos_x = motionVector.pos_x;
        candidateCosts[candidateGroupIndex].pos_y = motionVector.pos_y;
        candidateCosts[candidateGroupIndex].sad_metric = sad;
        candidateCosts[candidateGroupIndex].score_primary = cost;
    }
    __syncthreads();

    degrainMotionSearchSelectLowestCandidateCost(candidateCosts, localThreadId, DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES);

    if (localThreadId == 0) {
        *bestCandidateCost = candidateCosts[0];
    }
    __syncthreads();

    // searchparam<=1はsquare8のみ、searchparam>=2はwide6+square8を実行する。
    // 初期候補のSADが閾値未満ならfine探索をスキップする (QSVEncのsearch_early_sadと同一仕様)。
    const bool skipFullSearch = (searchEarlySadThreshold >= 0) && ((searchEarlySadThreshold == 0)
        ? (bestCandidateCost->sad_metric == 0u)
        : (bestCandidateCost->sad_metric < (uint32_t)searchEarlySadThreshold));
    if (!skipFullSearch) {
        if (searchParam >= 2) {
            degrainMotionSearchRefineHex2<TypePixel, blockSize, pel, subpelInterp>(
                sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, candidateCosts, candidateLaneSums, bestCandidateCost,
                localThreadId, sadLane, candidateGroupIndex, blockGridX, blockGridY, step, pitch, width, height,
                newCandidateCostScale);
        }

        degrainMotionSearchRefineSquare8<TypePixel, blockSize, pel, subpelInterp>(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, candidateCosts, candidateLaneSums, bestCandidateCost,
            localThreadId, sadLane, candidateGroupIndex, blockGridX, blockGridY, step, pitch, width, height,
            newCandidateCostScale);
    }

    // bestCandidateCostは直前のsquare8 refine末尾の__syncthreads()により全スレッドから可視
    const RGYDegrainMotionSearchCandidateCost finalizedBest = degrainMotionSearchFinalizeCandidateCostParallel<TypePixel, blockSize, pel, subpelInterp>(
        sourceBlockPixels,
        referencePlane,
        subpelPlanes,
        subpelPlaneStride,
        candidateLaneSums,
        pitch,
        width,
        height,
        blockGridX,
        blockGridY,
        step,
        *bestCandidateCost,
        localThreadId);
    if (localThreadId == 0) {
        vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block)] =
            degrainMotionSearchCandidateCostToSavedVector(finalizedBest);
    }
}

// 1warpで1映像ブロックを処理し、CUDAブロック内のwarp間では同期しない。
static constexpr int DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE = 64;

template<typename T>
__device__ __forceinline__ T degrainMotionSearchWarpReduceAdd(T value) {
#if __CUDA_ARCH__ >= 800
    if constexpr (sizeof(T) == 4) {
        return __reduce_add_sync(0xffffffffu, value);
    } else
#endif
    {
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        return __shfl_sync(0xffffffffu, value, 0);
    }
}

template<typename TypePixel, int blockSize, int pel>
static constexpr bool degrainSpatialWarp = sizeof(TypePixel) == 1 && blockSize == 32 && pel == 1;

// 探索と空間再探索で同じ配置を使う。隣接2レーンで連続する2行を左右半分ずつ担当する。
__device__ __forceinline__ void degrainMotionSearchLoadSource32(
    uint4 (&rows)[2], const uint8_t *src, int pitch, int width, int height, int baseX, int baseY, int lane) {
    const int x = baseX + (lane & 1) * 16;
    const int y = baseY + (lane & ~1);
    if (baseX + 32 <= width && baseY + 32 <= height && (((uintptr_t)src | pitch | baseX) & 15) == 0) {
        rows[0] = *reinterpret_cast<const uint4 *>(src + y * pitch + x);
        rows[1] = *reinterpret_cast<const uint4 *>(src + (y + 1) * pitch + x);
    } else {
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            uint32_t words[4] = {};
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                words[j / 4] |= (uint32_t)degrainPixelLoad<uint8_t>(src, pitch, width, height, x + j, y + i) << (8 * (j % 4));
            }
            rows[i] = make_uint4(words[0], words[1], words[2], words[3]);
        }
    }
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
__device__ __forceinline__ uint32_t degrainMotionSearchSgblockSad(
    const TypePixel *sourceBlockPixels,
    const uint8_t *referencePlane, const uint8_t *subpelPlanes, const int subpelPlaneStride,
    const int pitch, const int width, const int height,
    const int blockGridX, const int blockGridY, const int step,
    const int motionOffsetX, const int motionOffsetY, const int lane, const int subgroupSize) {
    uint32_t sad = 0u;
    if constexpr (sizeof(TypePixel) == 1 && blockSize % 16 == 0) {
        const int referenceX = degrainMotionSearchRefX<pel>(blockGridX, step, motionOffsetX);
        const int referenceY = degrainMotionSearchRefY<pel>(blockGridY, step, motionOffsetY);
        const uint8_t *fastReferencePlane = referencePlane;
        bool readable = degrainMotionSearchRefIsIntegerPel<pel>(motionOffsetX, motionOffsetY);
        if constexpr (pel == 2) {
            if (subpelPlaneStride != 0) {
                const int phase = (motionOffsetX & 1) + ((motionOffsetY & 1) << 1);
                fastReferencePlane = subpelPlanes + (size_t)phase * (size_t)subpelPlaneStride;
                readable = true;
            }
        }
        if (readable && referenceX >= 0 && referenceY >= 0
            && referenceX + blockSize <= width && referenceY + blockSize <= height) {
            constexpr int loadsPerRow = blockSize / 16;
            const int x = (lane % loadsPerRow) * 16;
            constexpr bool reg = degrainSpatialWarp<TypePixel, blockSize, pel>;
            #pragma unroll
            for (int row = 0; row < (reg ? 2 : (blockSize * loadsPerRow + 31) / 32); row++) {
                const int y = reg ? (lane & ~1) + row : lane / loadsPerRow + row * (32 / loadsPerRow);
                if (!reg && y >= blockSize) break;
                const uint8_t *ref = fastReferencePlane + (referenceY + y) * pitch + referenceX + x;
                const auto *srcBytes = sourceBlockPixels + (reg ? row * 16 : y * blockSize + x);
                const uint32_t *src = reinterpret_cast<const uint32_t *>(srcBytes);
                const uint4 src4 = *reinterpret_cast<const uint4 *>(srcBytes);
                // 16byte整列の2区間が同じ行内に収まる場合だけ、参照ロードをまとめる。
                // 4byte単位の位置合わせは分岐で行い、可変添字の配列によるlocalメモリ化を避ける。
                if (pitch >= width && (pitch & 15) == 0
                    && ((referenceX + x) & ~15) <= pitch - 32
                    && (reinterpret_cast<uintptr_t>(fastReferencePlane) & 15) == 0) {
                    const uintptr_t refAddress = reinterpret_cast<uintptr_t>(ref);
                    const int byteOffset = (int)(refAddress & 15);
                    const uint4 *alignedRef = reinterpret_cast<const uint4 *>(refAddress & ~uintptr_t(15));
                    const uint4 first = alignedRef[0];
                    uint4 packed = first;
                    if (byteOffset != 0) {
                        const uint4 second = alignedRef[1];
                        uint32_t tail;
                        switch (byteOffset >> 2) {
                        case 0: tail = second.x; break;
                        case 1: packed = make_uint4(first.y, first.z, first.w, second.x); tail = second.y; break;
                        case 2: packed = make_uint4(first.z, first.w, second.x, second.y); tail = second.z; break;
                        default: packed = make_uint4(first.w, second.x, second.y, second.z); tail = second.w; break;
                        }
                        if ((byteOffset & 3) != 0) {
                            const uint32_t selector = 0x3210u + (byteOffset & 3) * 0x1111u;
                            packed = make_uint4(__byte_perm(packed.x, packed.y, selector),
                                __byte_perm(packed.y, packed.z, selector),
                                __byte_perm(packed.z, packed.w, selector),
                                __byte_perm(packed.w, tail, selector));
                        }
                    }
                    sad += __vsadu4(src4.x, packed.x);
                    sad += __vsadu4(src4.y, packed.y);
                    sad += __vsadu4(src4.z, packed.z);
                    sad += __vsadu4(src4.w, packed.w);
                    continue;
                }
                // 末尾wordの追加最大3byteも可視領域内に限定し、最終行でもpitch外を読まない。
                if (pitch >= width && (pitch & 3) == 0
                    && referenceX + blockSize <= width - 3
                    && (reinterpret_cast<uintptr_t>(fastReferencePlane) & 3) == 0) {
                    const uintptr_t refAddress = reinterpret_cast<uintptr_t>(ref);
                    const int byteOffset = (int)(refAddress & 3);
                    const uint32_t *alignedRef = reinterpret_cast<const uint32_t *>(refAddress & ~uintptr_t(3));
                    const uint32_t w0 = alignedRef[0];
                    const uint32_t w1 = alignedRef[1];
                    const uint32_t w2 = alignedRef[2];
                    const uint32_t w3 = alignedRef[3];
                    uint32_t p0 = w0, p1 = w1, p2 = w2, p3 = w3;
                    if (byteOffset != 0) {
                        const uint32_t w4 = alignedRef[4];
                        const uint32_t selector = 0x3210u + byteOffset * 0x1111u;
                        p0 = __byte_perm(w0, w1, selector);
                        p1 = __byte_perm(w1, w2, selector);
                        p2 = __byte_perm(w2, w3, selector);
                        p3 = __byte_perm(w3, w4, selector);
                    }
                    sad += __vsadu4(src4.x, p0);
                    sad += __vsadu4(src4.y, p1);
                    sad += __vsadu4(src4.z, p2);
                    sad += __vsadu4(src4.w, p3);
                    continue;
                }
                // 参照MVは非整列になり得るので、16画素を4画素ずつ安全に読み出す。
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    const uint8_t *r = ref + q * 4;
                    const uint32_t packed = (uint32_t)r[0] | ((uint32_t)r[1] << 8)
                        | ((uint32_t)r[2] << 16) | ((uint32_t)r[3] << 24);
                    sad += __vsadu4(src[q], packed);
                }
            }
            return degrainMotionSearchWarpReduceAdd(sad);
        }
    }
    if constexpr (degrainSpatialWarp<TypePixel, blockSize, pel>) {
        // 画面外の参照だけ従来と同じ鏡映処理を行う。
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            const int x = (lane & 1) * 16 + i % 16;
            const int y = (lane & ~1) + i / 16;
            const int value = degrainMotionSearchRefSample<TypePixel, pel, subpelInterp>(
                referencePlane, pitch, width, height, blockGridX, blockGridY, step, motionOffsetX, motionOffsetY, x, y);
            sad = __sad((int)sourceBlockPixels[i], value, sad);
        }
    } else {
        for (int sadLane = lane; sadLane < blockSize; sadLane += subgroupSize) {
            sad += degrainMotionSearchAccumulateLumaSadLane<TypePixel, blockSize, pel, subpelInterp>(
                sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, width, height,
                blockGridX, blockGridY, step, motionOffsetX, motionOffsetY, sadLane);
        }
    }
    return degrainMotionSearchWarpReduceAdd(sad);
}

static __device__ __forceinline__ uint32_t degrainMotionSearchSadU4(const uint4 a, const uint4 b) {
    return __vsadu4(a.x, b.x) + __vsadu4(a.y, b.y) + __vsadu4(a.z, b.z) + __vsadu4(a.w, b.w);
}

static __device__ __forceinline__ uint4 degrainMotionSearchShiftU4(
    const uint4 r0, const uint4 r1, const int wordOff, const int bitOff, const uint32_t selector) {
    uint4 w = r0;
    uint32_t tail = r1.x;
    switch (wordOff) {
    case 0: break;
    case 1: w = make_uint4(r0.y, r0.z, r0.w, r1.x); tail = r1.y; break;
    case 2: w = make_uint4(r0.z, r0.w, r1.x, r1.y); tail = r1.z; break;
    default: w = make_uint4(r0.w, r1.x, r1.y, r1.z); tail = r1.w; break;
    }
    if (bitOff != 0) {
        w = make_uint4(
            __byte_perm(w.x, w.y, selector),
            __byte_perm(w.y, w.z, selector),
            __byte_perm(w.z, w.w, selector),
            __byte_perm(w.w, tail, selector));
    }
    return w;
}

static __device__ __forceinline__ uint4 degrainMotionSearchShiftBytes(const uint4 w, const uint32_t tail, const uint32_t sel) {
    return make_uint4(
        __byte_perm(w.x, w.y, sel),
        __byte_perm(w.y, w.z, sel),
        __byte_perm(w.z, w.w, sel),
        __byte_perm(w.w, tail, sel));
}

// 1行分の参照画素20byte(half==0: +0..+19, half==1: +16..+35)を
// 2レーン合計64byteの16byte整列読込＋warp shuffleで取得する。
static __device__ __forceinline__ void degrainMotionSearchLoadRef20(
    const uint8_t *refRowAligned,
    const int baseOff,
    const int wordOff,
    const int bitOff,
    const uint32_t selector,
    const int half,
    uint4 &outW,
    uint32_t &outTail) {
    const uint4 *pRef = reinterpret_cast<const uint4 *>(refRowAligned);
    const uint4 a = (half == 0) ? pRef[0] : pRef[2];
    const uint4 b = (half == 0) ? pRef[1] : pRef[3];
    const uint4 p1 = make_uint4(
        __shfl_xor_sync(0xffffffffu, b.x, 1),
        __shfl_xor_sync(0xffffffffu, b.y, 1),
        __shfl_xor_sync(0xffffffffu, b.z, 1),
        __shfl_xor_sync(0xffffffffu, b.w, 1));
    const uint4 r0 = (half == 0) ? a : p1;
    const uint4 r1 = (half == 0) ? b : a;
    const uint4 w = (baseOff == 0) ? r0 : degrainMotionSearchShiftU4(r0, r1, wordOff, bitOff, selector);
    const uint32_t peerWx = __shfl_xor_sync(0xffffffffu, w.x, 1);
    uint32_t tail = peerWx;
    if (half != 0) {
        uint32_t t0, t1;
        switch (wordOff) {
        case 0: t0 = a.x; t1 = a.y; break;
        case 1: t0 = a.y; t1 = a.z; break;
        case 2: t0 = a.z; t1 = a.w; break;
        default: t0 = a.w; t1 = b.x; break;
        }
        tail = (bitOff == 0) ? t0 : __byte_perm(t0, t1, selector);
    }
    outW = w;
    outTail = tail;
}

template<int offsetCount>
__device__ __forceinline__ RGYDegrainMotionSearchCandidateCost degrainMotionSearchSgblockRefineFused32(
    const uint8_t *sourceBlockPixels,
    const uint8_t *referencePlane,
    const RGYDegrainMotionSearchContext *context,
    RGYDegrainMotionSearchCandidateCost best,
    const int pitch,
    const int refBaseX,
    const int refBaseY,
    const int lane,
    const int newCandidateCostScale) {
    const int baseX = best.pos_x;
    const int baseY = best.pos_y;
    const uint32_t mw = (uint32_t)max(context->motionCostWeight, 0);
    const uint32_t costA = (uint32_t)(((uint64_t)mw * (uint64_t)((offsetCount == 6) ? 5 : 2) + DEGRAIN_MOTION_SEARCH_COST_ROUND) >> DEGRAIN_MOTION_SEARCH_COST_SHIFT);
    const uint32_t costB = (uint32_t)(((uint64_t)mw * (uint64_t)((offsetCount == 6) ? 4 : 1) + DEGRAIN_MOTION_SEARCH_COST_ROUND) >> DEGRAIN_MOTION_SEARCH_COST_SHIFT);

    uint32_t validMask = 0u;
    #pragma unroll
    for (int i = 0; i < offsetCount; i++) {
        const int2 off = (offsetCount == 6) ? degrainMotionSearchRefineWide6Offset(i) : degrainMotionSearchRefineSquareOffset(i);
        const uint32_t mc = (offsetCount == 6)
            ? ((i == 2 || i == 3) ? costB : costA)
            : ((i == 0 || i == 2 || i == 5 || i == 7) ? costA : costB);
        if (degrainMotionSearchMotionInsideSearchWindow(baseX + off.x, baseY + off.y, context) && mc < best.score_primary) {
            validMask |= (1u << i);
        }
    }
    if (validMask == 0u) {
        return best;
    }

    const int half = lane & 1;
    const int y0 = (lane >> 1) * 2;
    constexpr int radius = (offsetCount == 6) ? 2 : 1;
    const int rowAlignedX = (refBaseX - radius) & ~15;
    const int baseOff = (refBaseX - radius) & 15;
    const int wordOff = baseOff >> 2;
    const int bitOff = baseOff & 3;
    const uint32_t selector = 0x3210u + (uint32_t)bitOff * 0x1111u;
    const uint8_t *refBaseAligned = referencePlane + rowAlignedX;

    // 1warp=32laneで32x32ブロックを処理するため、各laneのソースは2行(32byte)のみ。
    const uint4 src0 = reinterpret_cast<const uint4 *>(sourceBlockPixels)[0];
    const uint4 src1 = reinterpret_cast<const uint4 *>(sourceBlockPixels)[1];

    uint32_t sad[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    if constexpr (offsetCount == 6) {
        // hex6: 参照行 ry = refBaseY + y0 - 2 .. +3 の6行で全6候補を同時集計
        #pragma unroll
        for (int k = 0; k < 6; k++) {
            uint4 w;
            uint32_t tail;
            degrainMotionSearchLoadRef20(refBaseAligned + (refBaseY + y0 - 2 + k) * pitch, baseOff, wordOff, bitOff, selector, half, w, tail);
            const uint4 s = ((k & 1) == 0) ? src0 : src1;
            if (k < 2) {
                sad[0] += degrainMotionSearchSadU4(s, degrainMotionSearchShiftBytes(w, tail, 0x4321u));
                sad[1] += degrainMotionSearchSadU4(s, degrainMotionSearchShiftBytes(w, tail, 0x6543u));
            } else if (k < 4) {
                sad[2] += degrainMotionSearchSadU4(s, w);
                sad[3] += degrainMotionSearchSadU4(s, make_uint4(w.y, w.z, w.w, tail));
            } else {
                sad[4] += degrainMotionSearchSadU4(s, degrainMotionSearchShiftBytes(w, tail, 0x4321u));
                sad[5] += degrainMotionSearchSadU4(s, degrainMotionSearchShiftBytes(w, tail, 0x6543u));
            }
        }
    } else {
        // square8: 参照行 ry = refBaseY + y0 - 1 .. +2 の4行で全8候補を同時集計
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            uint4 w;
            uint32_t tail;
            degrainMotionSearchLoadRef20(refBaseAligned + (refBaseY + y0 - 1 + k) * pitch, baseOff, wordOff, bitOff, selector, half, w, tail);
            const uint4 r0 = degrainMotionSearchShiftBytes(w, tail, 0x4321u);
            const uint4 rP1 = degrainMotionSearchShiftBytes(w, tail, 0x5432u);
            if (k == 0) {
                sad[0] += degrainMotionSearchSadU4(src0, w);
                sad[1] += degrainMotionSearchSadU4(src0, r0);
                sad[2] += degrainMotionSearchSadU4(src0, rP1);
            } else if (k == 1) {
                sad[3] += degrainMotionSearchSadU4(src0, w);
                sad[4] += degrainMotionSearchSadU4(src0, rP1);
                sad[0] += degrainMotionSearchSadU4(src1, w);
                sad[1] += degrainMotionSearchSadU4(src1, r0);
                sad[2] += degrainMotionSearchSadU4(src1, rP1);
            } else if (k == 2) {
                sad[5] += degrainMotionSearchSadU4(src0, w);
                sad[6] += degrainMotionSearchSadU4(src0, r0);
                sad[7] += degrainMotionSearchSadU4(src0, rP1);
                sad[3] += degrainMotionSearchSadU4(src1, w);
                sad[4] += degrainMotionSearchSadU4(src1, rP1);
            } else {
                sad[5] += degrainMotionSearchSadU4(src1, w);
                sad[6] += degrainMotionSearchSadU4(src1, r0);
                sad[7] += degrainMotionSearchSadU4(src1, rP1);
            }
        }
    }

    auto lowest = degrainMotionSearchMakeCandidateCost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    #pragma unroll
    for (int i = 0; i < offsetCount; i++) {
        const uint32_t totalSad = degrainMotionSearchWarpReduceAdd(sad[i]);
        if ((validMask & (1u << i)) == 0u) {
            continue;
        }
        const int2 off = (offsetCount == 6) ? degrainMotionSearchRefineWide6Offset(i) : degrainMotionSearchRefineSquareOffset(i);
        const uint32_t mc = (offsetCount == 6)
            ? ((i == 2 || i == 3) ? costB : costA)
            : ((i == 0 || i == 2 || i == 5 || i == 7) ? costA : costB);
        const auto cand = degrainMotionSearchMakeCandidateCost(
            baseX + off.x, baseY + off.y, totalSad,
            mc + totalSad + degrainMotionSearchScaledSadPenalty(totalSad, newCandidateCostScale * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE));
        if (degrainMotionSearchCandidateCostPrefers(cand, lowest)) {
            lowest = cand;
        }
    }
    return degrainMotionSearchCandidateCostPrefers(lowest, best) ? lowest : best;
}

// wide6 (offsetCount=6) / square8 (offsetCount=8) のrefineを1回行う。
// refine_prepare_offset_candidate + refine_evaluate_candidates と同じ判定・コスト式。
template<typename TypePixel, int blockSize, int pel, int subpelInterp, int offsetCount>
__device__ __forceinline__ RGYDegrainMotionSearchCandidateCost degrainMotionSearchSgblockRefine(
    const TypePixel *sourceBlockPixels,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    const RGYDegrainMotionSearchContext *context,
    RGYDegrainMotionSearchCandidateCost best,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    const int lane,
    const int subgroupSize,
    const int newCandidateCostScale) {
    if constexpr (sizeof(TypePixel) == 1 && blockSize == 32 && pel == 1 && (offsetCount == 6 || offsetCount == 8)) {
        constexpr int radius = (offsetCount == 6) ? 2 : 1;
        const int refBaseX = degrainMotionSearchRefX<pel>(blockGridX, step, (int)best.pos_x);
        const int refBaseY = degrainMotionSearchRefY<pel>(blockGridY, step, (int)best.pos_y);
        const int rowAlignedX = (refBaseX - radius) & ~15;
        if (subgroupSize == 32 && pitch >= width && (pitch & 15) == 0
            && (reinterpret_cast<uintptr_t>(referencePlane) & 15) == 0
            && refBaseX >= radius && refBaseY >= radius
            && refBaseX + 32 + radius <= width && refBaseY + 32 + radius <= height
            && rowAlignedX + 64 <= pitch) {
            return degrainMotionSearchSgblockRefineFused32<offsetCount>(
                sourceBlockPixels, referencePlane, context, best, pitch, refBaseX, refBaseY, lane, newCandidateCostScale);
        }
    }
    const auto skipped = degrainMotionSearchMakeCandidateCost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    auto lowest = skipped;
    const int baseX = best.pos_x;
    const int baseY = best.pos_y;
    for (int i = 0; i < DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS; i++) {
        auto cost = skipped;
        if (i < offsetCount) {
            const int2 offset = (offsetCount == 6) ? degrainMotionSearchRefineWide6Offset(i) : degrainMotionSearchRefineSquareOffset(i);
            const int motionOffsetX = baseX + offset.x;
            const int motionOffsetY = baseY + offset.y;
            const auto candidate = degrainMotionSearchMakeCandidate(motionOffsetX, motionOffsetY, 0u, 0u);
            const uint32_t motionCost = degrainMotionSearchCalcMotionCost(candidate, baseX, baseY, context);
            // 探索窓と足切りにはこのrefineの開始時点の最良候補を使う。
            if (degrainMotionSearchMotionInsideSearchWindow(motionOffsetX, motionOffsetY, context) && motionCost < best.score_primary) {
                // 候補をまとめて評価する形 (候補ごとの参照ポインタを配列に持つ) も試したが、レジスタが溢れて遅くなったため、1候補ずつ評価する。
                const uint32_t sad = degrainMotionSearchSgblockSad<TypePixel, blockSize, pel, subpelInterp>(
                    sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, width, height,
                    blockGridX, blockGridY, step, motionOffsetX, motionOffsetY, lane, subgroupSize);
                cost = degrainMotionSearchMakeCandidateCost(motionOffsetX, motionOffsetY, sad,
                    motionCost + sad + degrainMotionSearchScaledSadPenalty(sad, newCandidateCostScale * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE));
            }
        }
        // 無効な候補も元の添字順で比較する。同点なら先の候補を維持する。
        if (i == 0 || degrainMotionSearchCandidateCostPrefers(cost, lowest)) {
            lowest = cost;
        }
    }
    return degrainMotionSearchCandidateCostPrefers(lowest, best) ? lowest : best;
}

// 8bitの32x32ブロックでも2乗和は最大66585600。4画素ずつ内積で集計できる。
template<int blockSize, bool reg>
__device__ __forceinline__ uint32_t degrainMotionSearchWarpVariance8(const uint8_t *src, int lane) {
    static_assert(blockSize <= 32 && blockSize % 4 == 0);
    constexpr int count = blockSize * blockSize;
    uint32_t sum = 0, sumSq = 0;
    #pragma unroll
    for (int j4 = 0; j4 < (reg ? 8 : count / 4); j4 += (reg ? 1 : 32)) {
        const int i = reg ? j4 : j4 + lane;
        if (!reg && i >= count / 4) break;
        const uint32_t v = reinterpret_cast<const uint32_t *>(src)[i];
#if __CUDA_ARCH__ >= 610
        sum = __dp4a(v, 0x01010101u, sum);
        sumSq = __dp4a(v, v, sumSq);
#else
        for (int j = 0; j < 4; j++) {
            const uint32_t pixel = (v >> (8 * j)) & 255;
            sum += pixel;
            sumSq += pixel * pixel;
        }
#endif
    }
    sum = degrainMotionSearchWarpReduceAdd(sum);
    sumSq = degrainMotionSearchWarpReduceAdd(sumSq);
    return (sumSq - (sum / count) * sum) / count;
}

// 分散ゼロなら最終結果は必ずゼロベクトルになるため、候補の探索前に判定する。
template<typename TypePixel, int blockSize, int pel>
__device__ __forceinline__ bool degrainMotionSearchSgblockFlat(
    const TypePixel *sourceBlockPixels, const int lane, const int subgroupSize) {
    const int count = blockSize * blockSize;
    uint32_t variance;
    if constexpr (sizeof(TypePixel) == 1) {
        variance = degrainMotionSearchWarpVariance8<blockSize, degrainSpatialWarp<TypePixel, blockSize, pel>>(sourceBlockPixels, lane);
    } else {
        unsigned long long partialSum = 0;
        unsigned long long partialSumSq = 0;
        for (int i = lane; i < count; i += subgroupSize) {
            const unsigned long long value = (unsigned long long)sourceBlockPixels[i];
            partialSum += value;
            partialSumSq += value * value;
        }
        const int64_t sum = (int64_t)degrainMotionSearchWarpReduceAdd(partialSum);
        const int64_t sumSq = (int64_t)degrainMotionSearchWarpReduceAdd(partialSumSq);
        const int64_t mean = sum / count;
        const int64_t varianceNumer = sumSq - mean * sum;
        variance = (varianceNumer <= 0) ? 0u : (uint32_t)(varianceNumer / count);
    }
    return variance == 0u;
}

// 引数はkernel_degrain_mv_search_parallelと同じ。global sizeは
// (blockCount / (local size / subgroup幅) の切り上げ) * local size とすること。
template<typename TypePixel, int blockSize, int pel, int subpelInterp>
static __global__ void kernel_degrain_mv_search_sgblock_cuda(
    const uint8_t *sourcePlane,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    RGYDegrainMotionSearchVector *vectors,
    const int pitch,
    const int width,
    const int height,
    const int planeBase,
    const int blockCount,
    const int blocksX,
    const int blocksY,
    const int step,
    const int pad,
    const int motionCostScale,
    const int lowSadWeightScale,
    const int zeroCandidateCostScale,
    const int frameAverageCandidateCostScale,
    const int newCandidateCostScale,
    const int searchParam,
    const int level,
    const int searchEarlySadThreshold) {
    __shared__ RGYDegrainMotionSearchContext contextAll[DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE / 32];

    const int subgroupId = (int)threadIdx.x / 32;
    const int lane = (int)threadIdx.x % 32;
    const int subgroupSize = 32;
    const int block = (int)blockIdx.x * ((int)blockDim.x / 32) + subgroupId;
    const int kernelWidth = width;
    const int kernelHeight = height;
    const int kernelBlocksX = blocksX;
    const int kernelBlocksY = blocksY;
    const int kernelStep = step;
    // subgroup単位で一様な条件なので、work-groupのbarrierを使わない本カーネルでは早期returnしてよい。
    if (sourcePlane == 0 || referencePlane == 0 || kernelBlocksX <= 0 || kernelBlocksY <= 0 || block >= blockCount
        || subgroupId >= DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE / 32) {
        return;
    }
    const int blockGridX = block % kernelBlocksX;
    const int blockGridY = block / kernelBlocksX;
    if (blockGridY >= kernelBlocksY) {
        return;
    }
    uint4 rows[2];
    TypePixel *sourceBlockPixels;
    RGYDegrainMotionSearchContext *context = &contextAll[subgroupId];

    const int sourceBaseX = blockGridX * kernelStep;
    const int sourceBaseY = blockGridY * kernelStep;
    if constexpr (degrainSpatialWarp<TypePixel, blockSize, pel>) {
        degrainMotionSearchLoadSource32(rows, sourcePlane, pitch, kernelWidth, kernelHeight, sourceBaseX, sourceBaseY, lane);
        sourceBlockPixels = reinterpret_cast<TypePixel *>(rows);
    } else {
        __shared__ __align__(16) TypePixel sourceBlockPixelsAll[DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE / 32][blockSize * blockSize];
        sourceBlockPixels = sourceBlockPixelsAll[subgroupId];
        // 整列した内側のブロックは16バイト単位で転送し、端のクランプだけ画素単位で行う。
        constexpr int rowBytes = blockSize * sizeof(TypePixel);
        if (rowBytes % 16 == 0 && sourceBaseX + blockSize <= kernelWidth && sourceBaseY + blockSize <= kernelHeight
            && ((uintptr_t)sourcePlane | pitch | (sourceBaseX * sizeof(TypePixel))) % 16 == 0) {
            for (int i = lane; i < blockSize * rowBytes / 16; i += subgroupSize) {
                const int y = i * 16 / rowBytes;
                const int x = i * 16 % rowBytes;
                const auto *src = sourcePlane + (sourceBaseY + y) * pitch + sourceBaseX * sizeof(TypePixel) + x;
                reinterpret_cast<uint4 *>(sourceBlockPixels)[i] = *reinterpret_cast<const uint4 *>(src);
            }
        } else {
            for (int i = lane; i < blockSize * blockSize; i += subgroupSize) {
                const int x = i % blockSize;
                const int y = i / blockSize;
                sourceBlockPixels[i] = (TypePixel)degrainPixelLoad<TypePixel>(sourcePlane, pitch, kernelWidth, kernelHeight, sourceBaseX + x, sourceBaseY + y);
            }
        }
    }
    const RGYDegrainMotionSearchVector initialSeed = vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block)];
    if (lane == 0) {
        *context = degrainMotionSearchMakeSearchContext(initialSeed, width, height, blockGridX, blockGridY, kernelStep,
            blockSize, pel, pad, lowSadWeightScale, motionCostScale);
    }
    __syncwarp();

    if (degrainMotionSearchSgblockFlat<TypePixel, blockSize, pel>(sourceBlockPixels, lane, subgroupSize)) {
        const uint32_t sadZero = degrainMotionSearchSgblockSad<TypePixel, blockSize, pel, subpelInterp>(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, 0, 0, lane, subgroupSize);
        if (lane == 0) {
            vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block)] =
                degrainMotionSearchMakeVector(0, 0, sadZero, sadZero);
        }
        return;
    }
    // 初期候補の位置とSADを保持し、重複時は最初に評価した候補のSADを再利用する。
    static_assert(DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES == 3);
    RGYDegrainMotionSearchCandidateCost first = {};
    RGYDegrainMotionSearchCandidateCost second = {};
    RGYDegrainMotionSearchCandidateCost best = {};
    #pragma unroll
    for (int c = 0; c < DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES; c++) {
        const auto candidate = degrainMotionSearchLoadBaseCandidate(vectors, context, c, planeBase, blockCount, block);
        uint32_t sad;
        if (c > 0 && candidate.pos_x == first.pos_x && candidate.pos_y == first.pos_y) {
            sad = first.sad_metric;
        } else if (c > 1 && candidate.pos_x == second.pos_x && candidate.pos_y == second.pos_y) {
            sad = second.sad_metric;
        } else {
            sad = degrainMotionSearchSgblockSad<TypePixel, blockSize, pel, subpelInterp>(
                sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, kernelWidth, kernelHeight,
                blockGridX, blockGridY, kernelStep, candidate.pos_x, candidate.pos_y, lane, subgroupSize);
        }
        const auto cost = degrainMotionSearchMakeCandidateCost(candidate.pos_x, candidate.pos_y, sad,
            sad + degrainMotionSearchScaledSadPenalty(sad, degrainMotionSearchInitialCostScale(c, level,
                zeroCandidateCostScale, frameAverageCandidateCostScale, newCandidateCostScale)));
        if (c == 0) first = cost;
        if (c == 1) second = cost;
        if (c == 0 || degrainMotionSearchCandidateCostPrefers(cost, best)) {
            best = cost;
        }
    }
    // 未使用の添字はすべて同じ無効候補なので、先頭の1件で同じ比較結果になる。
    const auto skipped = degrainMotionSearchMakeCandidateCost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    if (degrainMotionSearchCandidateCostPrefers(skipped, best)) {
        best = skipped;
    }

    const bool skipFullSearch = (searchEarlySadThreshold >= 0) && ((searchEarlySadThreshold == 0)
        ? (best.sad_metric == 0u)
        : (best.sad_metric < (uint32_t)searchEarlySadThreshold));
    if (!skipFullSearch) {
        if (searchParam >= 2) {
            best = degrainMotionSearchSgblockRefine<TypePixel, blockSize, pel, subpelInterp, 6>(
                sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, best, pitch, kernelWidth, kernelHeight,
                blockGridX, blockGridY, kernelStep, lane, subgroupSize, newCandidateCostScale);
        }
        best = degrainMotionSearchSgblockRefine<TypePixel, blockSize, pel, subpelInterp, 8>(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, best, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, lane, subgroupSize, newCandidateCostScale);
    }

    best.score_primary = best.sad_metric;
    if (lane == 0) {
        vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block)] =
            degrainMotionSearchCandidateCostToSavedVector(best);
    }
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
static __global__ void kernel_degrain_mv_search_parallel_cuda(
    const uint8_t *sourcePlane,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    RGYDegrainMotionSearchVector *vectors,
    const int pitch,
    const int width,
    const int height,
    const int planeBase,
    const int blockCount,
    const int blocksX,
    const int blocksY,
    const int step,
    const int pad,
    const int motionCostScale,
    const int lowSadWeightScale,
    const int zeroCandidateCostScale,
    const int frameAverageCandidateCostScale,
    const int newCandidateCostScale,
    const int searchParam,
    const int level,
    const int searchEarlySadThreshold) {
    const int localThreadId = (int)threadIdx.x;
    const int sadLane = localThreadId % blockSize;
    const int candidateGroupIndex = localThreadId / blockSize;
    const int localSize = (int)blockDim.x;
    const int block = (int)blockIdx.x;

    __shared__ __align__(4) TypePixel sourceBlockPixels[DEGRAIN_MOTION_SEARCH_MAX_BLOCK_SIZE * DEGRAIN_MOTION_SEARCH_MAX_BLOCK_SIZE];
    __shared__ RGYDegrainMotionSearchContext context;
    __shared__ RGYDegrainMotionSearchCandidate candidate[DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES];
    __shared__ RGYDegrainMotionSearchCandidateCost candidateCosts[DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS];
    __shared__ RGYDegrainMotionSearchCandidateCost bestCandidateCost;
    __shared__ uint32_t candidateLaneSums[DEGRAIN_MOTION_SEARCH_SEARCH_LOCAL_SIZE_MAX];

    if (sourcePlane == nullptr || referencePlane == nullptr || blocksX <= 0 || blocksY <= 0 || block >= blockCount) {
        return;
    }

    const int blockGridX = block % blocksX;
    const int blockGridY = block / blocksX;
    if (blockGridY >= blocksY) {
        return;
    }

    degrainMotionSearchSearchOneBlock<TypePixel, blockSize, pel, subpelInterp>(
        sourcePlane,
        referencePlane,
        subpelPlanes,
        subpelPlaneStride,
        vectors,
        pitch,
        width,
        height,
        width,
        height,
        planeBase,
        blockCount,
        step,
        block,
        blockGridX,
        blockGridY,
        localThreadId,
        sadLane,
        candidateGroupIndex,
        localSize,
        sourceBlockPixels,
        &context,
        candidate,
        candidateCosts,
        &bestCandidateCost,
        candidateLaneSums,
        pad,
        motionCostScale,
        lowSadWeightScale,
        zeroCandidateCostScale,
        frameAverageCandidateCostScale,
        newCandidateCostScale,
        searchParam,
        level,
        searchEarlySadThreshold);
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
static __global__ void kernel_degrain_mv_spatial_refine_cuda(
    const uint8_t *sourcePlane,
    const uint8_t *referencePlane,
    const uint8_t *subpelPlanes,
    const int subpelPlaneStride,
    RGYDegrainMotionSearchVector *vectors,
    const RGYDegrainMotionSearchVector *vectorsPrev,
    RGYDegrainMotionSearchVector *vectorsFinal,
    const int pitch,
    const int width,
    const int height,
    const int planeBase,
    const int finalBase,
    const int blockCount,
    const int blocksX,
    const int blocksY,
    const int step,
    const int pad,
    const int motionCostScale,
    const int lowSadWeightScale,
    const int newCandidateCostScale,
    const int spatialEarlySadThreshold) {
    const int localThreadId = (int)threadIdx.x;
    const int sadLane = localThreadId % blockSize;
    const int candidateGroupIndex = localThreadId / blockSize;
    const int localSize = (int)blockDim.x;
    const int block = (int)blockIdx.x;
    if (sourcePlane == nullptr || referencePlane == nullptr || block >= blockCount || blocksX <= 0 || blocksY <= 0) {
        return;
    }

    const int blockGridX = block % blocksX;
    const int blockGridY = block / blocksX;
    uint4 rows[2];
    TypePixel *sourceBlockPixels;
    __shared__ RGYDegrainMotionSearchContext context;
    __shared__ RGYDegrainMotionSearchCandidate candidate[5];
    __shared__ RGYDegrainMotionSearchCandidateCost candidateCosts[DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS];
    __shared__ RGYDegrainMotionSearchCandidateCost bestCandidateCost;
    __shared__ RGYDegrainMotionSearchVector baseVector;
    __shared__ int reusePreviousSad;
    __shared__ uint32_t candidateLaneSums[DEGRAIN_MOTION_SEARCH_SEARCH_LOCAL_SIZE_MAX];

    const int sourceBaseX = blockGridX * step;
    const int sourceBaseY = blockGridY * step;
    if constexpr (degrainSpatialWarp<TypePixel, blockSize, pel>) {
        degrainMotionSearchLoadSource32(rows, sourcePlane, pitch, width, height, sourceBaseX, sourceBaseY, localThreadId);
        sourceBlockPixels = reinterpret_cast<TypePixel *>(rows);
    } else {
        __shared__ __align__(16) TypePixel sharedPixels[DEGRAIN_MOTION_SEARCH_MAX_BLOCK_SIZE * DEGRAIN_MOTION_SEARCH_MAX_BLOCK_SIZE];
        sourceBlockPixels = sharedPixels;
        for (int i = localThreadId; i < blockSize * blockSize; i += localSize) {
            const int x = i % blockSize;
            const int y = i / blockSize;
            sourceBlockPixels[i] = (TypePixel)degrainPixelLoad<TypePixel>(sourcePlane, pitch, width, height, sourceBaseX + x, sourceBaseY + y);
        }
    }

    if (localThreadId == 0) {
        baseVector = vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block)];
    }
    __syncthreads();
    if (spatialEarlySadThreshold >= 0
        && ((spatialEarlySadThreshold == 0 && baseVector.sad_metric == 0u)
            || (spatialEarlySadThreshold > 0 && baseVector.sad_metric < (uint32_t)spatialEarlySadThreshold))) {
        if (localThreadId == 0) {
            vectorsFinal[degrainMotionSearchVecFinalIndex(finalBase, blockCount, block)] = baseVector;
        }
        return;
    }
    // 平坦ブロックは検索段階で zero MV と正しい SAD に確定済みなので、近傍 MV を使う再探索を省略する。
    uint32_t variance;
    if constexpr (degrainSpatialWarp<TypePixel, blockSize, pel>) {
        variance = degrainMotionSearchWarpVariance8<blockSize, true>(sourceBlockPixels, localThreadId);
    } else {
        variance = degrainMotionSearchSourceBlockVarianceParallel<TypePixel, blockSize>(sourceBlockPixels, candidateLaneSums, localThreadId);
    }
    if (variance == 0u) {
        if (localThreadId == 0) {
            vectorsFinal[degrainMotionSearchVecFinalIndex(finalBase, blockCount, block)] = baseVector;
        }
        return;
    }

    const RGYDegrainMotionSearchVector initialSeed = vectorsPrev[degrainMotionSearchVecPrevIndex(planeBase, blockCount, block)];
    if (localThreadId == 0) {
        context = degrainMotionSearchMakeSearchContext(initialSeed, width, height, blockGridX, blockGridY, step,
            blockSize, pel, pad, lowSadWeightScale, motionCostScale);
    }
    __syncthreads();

    if (localThreadId == 0) {
        const RGYDegrainMotionSearchVector base = baseVector;
        const RGYDegrainMotionSearchCandidate baseCandidate = degrainMotionSearchSavedVectorToCandidate(base);
        bestCandidateCost.pos_x = base.pos_x;
        bestCandidateCost.pos_y = base.pos_y;
        bestCandidateCost.sad_metric = base.sad_metric;
        bestCandidateCost.score_primary = base.score_primary;
        candidate[0] = degrainMotionSearchConstrainCandidate(baseCandidate, &context);
        reusePreviousSad = candidate[0].pos_x == base.pos_x && candidate[0].pos_y == base.pos_y;
        candidate[1] = (blockGridX > 0)
            ? degrainMotionSearchConstrainCandidate(degrainMotionSearchSavedVectorToCandidate(vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block - 1)]), &context)
            : candidate[0];
        candidate[2] = (blockGridY > 0)
            ? degrainMotionSearchConstrainCandidate(degrainMotionSearchSavedVectorToCandidate(vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block - blocksX)]), &context)
            : candidate[0];
        candidate[3] = (blockGridX + 1 < blocksX && blockGridY + 1 < blocksY)
            ? degrainMotionSearchConstrainCandidate(degrainMotionSearchSavedVectorToCandidate(vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block + blocksX + 1)]), &context)
            : candidate[0];
        candidate[4].pos_x = (int16_t)degrainMotionSearchMedianOfThree(candidate[1].pos_x, candidate[2].pos_x, candidate[3].pos_x);
        candidate[4].pos_y = (int16_t)degrainMotionSearchMedianOfThree(candidate[1].pos_y, candidate[2].pos_y, candidate[3].pos_y);
        candidate[4].sad_metric = 0u;
        candidate[4].score_primary = 0u;
    }
    if (localThreadId < 5) {
        candidateCosts[localThreadId] = degrainMotionSearchMakeCandidateCost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    }
    __syncthreads();

    const int candidateCount = 5;
    if constexpr (degrainSpatialWarp<TypePixel, blockSize, pel>) {
        // 探索と同じ1warpで候補を順に評価する。同じ位置のSADを再利用し、同点時の優先順を保つ。
        auto best = bestCandidateCost;
        uint32_t savedSad[candidateCount];
        #pragma unroll
        for (int i = 0; i < candidateCount; i++) {
            const auto mv = candidate[i];
            uint32_t sad = baseVector.sad_metric;
            bool reuse = i == 0 && reusePreviousSad;
            #pragma unroll
            for (int k = 0; k < i; k++) {
                if (mv.pos_x == candidate[k].pos_x && mv.pos_y == candidate[k].pos_y) {
                    sad = savedSad[k];
                    reuse = true;
                }
            }
            if (!reuse) {
                sad = degrainMotionSearchSgblockSad<TypePixel, blockSize, pel, subpelInterp>(
                    sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, width, height,
                    blockGridX, blockGridY, step, mv.pos_x, mv.pos_y, localThreadId, 32);
            }
            savedSad[i] = sad;
            const uint32_t score = (i == 0) ? min(baseVector.score_primary, sad)
                : sad + degrainMotionSearchCalcMotionCost(mv, initialSeed.pos_x, initialSeed.pos_y, &context);
            const auto cost = degrainMotionSearchMakeCandidateCost(mv.pos_x, mv.pos_y, sad, score);
            if (degrainMotionSearchCandidateCostPrefers(cost, best)) best = cost;
        }
        best = degrainMotionSearchSgblockRefine<TypePixel, blockSize, pel, subpelInterp, 8>(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, &context, best,
            pitch, width, height, blockGridX, blockGridY, step, localThreadId, 32, newCandidateCostScale);
        if (localThreadId == 0) {
            // 分散0のブロックは既に返したため、確定処理では勝者のSADだけを反映する。
            best.score_primary = best.sad_metric;
            vectorsFinal[degrainMotionSearchVecFinalIndex(finalBase, blockCount, block)] = degrainMotionSearchCandidateCostToSavedVector(best);
        }
        return;
    }
    const int candidateIsValid = candidateGroupIndex < candidateCount;
    const int firstMatchingCandidateIndex = degrainMotionSearchFindFirstMatchingCandidate(candidate, candidateGroupIndex, candidateCount);
    const int candidateNeedsEvaluation = candidateIsValid && firstMatchingCandidateIndex == candidateGroupIndex;
    uint32_t sad = 0u;
    if (candidateNeedsEvaluation) {
        if (candidateGroupIndex == 0 && reusePreviousSad) {
            sad = (sadLane == 0) ? bestCandidateCost.sad_metric : 0u;
        } else {
            const RGYDegrainMotionSearchCandidate motionVector = candidate[candidateGroupIndex];
            sad = degrainMotionSearchAccumulateLumaSadLane<TypePixel, blockSize, pel, subpelInterp>(
                sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, width, height, blockGridX, blockGridY, step,
                motionVector.pos_x, motionVector.pos_y, sadLane);
        }
    }
    sad = degrainMotionSearchSumCandidateSadLanes<blockSize>(candidateLaneSums, sad, candidateNeedsEvaluation, sadLane, candidateGroupIndex);

    if (candidateNeedsEvaluation && sadLane == 0) {
        const RGYDegrainMotionSearchCandidate motionVector = candidate[candidateGroupIndex];
        uint32_t cost = sad;
        if (candidateGroupIndex > 0) {
            cost += degrainMotionSearchCalcMotionCost(motionVector, initialSeed.pos_x, initialSeed.pos_y, &context);
        } else {
            cost = min(bestCandidateCost.score_primary, sad);
        }
        candidateCosts[candidateGroupIndex].pos_x = motionVector.pos_x;
        candidateCosts[candidateGroupIndex].pos_y = motionVector.pos_y;
        candidateCosts[candidateGroupIndex].sad_metric = sad;
        candidateCosts[candidateGroupIndex].score_primary = cost;
    }
    __syncthreads();

    if (candidateIsValid && !candidateNeedsEvaluation && sadLane == 0) {
        const RGYDegrainMotionSearchCandidate motionVector = candidate[candidateGroupIndex];
        sad = candidateCosts[firstMatchingCandidateIndex].sad_metric;
        uint32_t cost = sad;
        if (candidateGroupIndex > 0) {
            cost += degrainMotionSearchCalcMotionCost(motionVector, initialSeed.pos_x, initialSeed.pos_y, &context);
        } else {
            cost = min(bestCandidateCost.score_primary, sad);
        }
        candidateCosts[candidateGroupIndex].pos_x = motionVector.pos_x;
        candidateCosts[candidateGroupIndex].pos_y = motionVector.pos_y;
        candidateCosts[candidateGroupIndex].sad_metric = sad;
        candidateCosts[candidateGroupIndex].score_primary = cost;
    }
    __syncthreads();

    degrainMotionSearchSelectLowestCandidateCost(candidateCosts, localThreadId, candidateCount);

    if (localThreadId == 0 && degrainMotionSearchCandidateCostPrefers(candidateCosts[0], bestCandidateCost)) {
        bestCandidateCost = candidateCosts[0];
    }
    __syncthreads();

    degrainMotionSearchRefineSquare8<TypePixel, blockSize, pel, subpelInterp>(
        sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, &context, candidateCosts, candidateLaneSums, &bestCandidateCost,
        localThreadId, sadLane, candidateGroupIndex, blockGridX, blockGridY, step, pitch, width, height,
        newCandidateCostScale);

    // bestCandidateCostは直前のrefine末尾の__syncthreads()により全スレッドから可視
    const RGYDegrainMotionSearchCandidateCost finalizedBest = degrainMotionSearchFinalizeCandidateCostParallel<TypePixel, blockSize, pel, subpelInterp>(
        sourceBlockPixels,
        referencePlane,
        subpelPlanes,
        subpelPlaneStride,
        candidateLaneSums,
        pitch,
        width,
        height,
        blockGridX,
        blockGridY,
        step,
        bestCandidateCost,
        localThreadId);
    if (localThreadId == 0) {
        vectorsFinal[degrainMotionSearchVecFinalIndex(finalBase, blockCount, block)] =
            degrainMotionSearchCandidateCostToSavedVector(finalizedBest);
    }
}

template<typename TypePixel>
__device__ __forceinline__ int degrainAnalysisLumaToFullRange(const int value, const int tvRange) {
    if (!tvRange) {
        return value;
    }
    const int pixelMax = degrainPixelMax<TypePixel>();
    if (pixelMax <= 255) {
        const int converted = ((value - 16) * pixelMax + (219 >> 1)) / 219;
        return degrainClampInt(converted, 0, pixelMax);
    }
    const int limitedScale = max((pixelMax + 1) >> 8, 1);
    const int limitedOffset = 16 * limitedScale;
    const int limitedRange = 219 * limitedScale;
    const int delta = value - limitedOffset;
    const int converted = delta + (delta * (pixelMax - limitedRange) + (limitedRange >> 1)) / limitedRange;
    return degrainClampInt(converted, 0, pixelMax);
}

template<typename TypePixel>
__device__ __forceinline__ int degrainTemporalSmoothValue(
    const uint8_t *srcPrev2, const int srcPrev2Pitch,
    const uint8_t *srcPrev, const int srcPrevPitch,
    const uint8_t *srcCur, const int srcCurPitch,
    const uint8_t *srcNext, const int srcNextPitch,
    const uint8_t *srcNext2, const int srcNext2Pitch,
    const int srcWidth, const int srcHeight,
    const int px, const int py, const int smoothRadius) {
    int value = degrainPixelLoad<TypePixel>(srcCur, srcCurPitch, srcWidth, srcHeight, px, py);
    if (smoothRadius >= 2) {
        const int sum =
            degrainPixelLoad<TypePixel>(srcPrev2, srcPrev2Pitch, srcWidth, srcHeight, px, py)
          + 4 * degrainPixelLoad<TypePixel>(srcPrev, srcPrevPitch, srcWidth, srcHeight, px, py)
          + 6 * value
          + 4 * degrainPixelLoad<TypePixel>(srcNext, srcNextPitch, srcWidth, srcHeight, px, py)
          + degrainPixelLoad<TypePixel>(srcNext2, srcNext2Pitch, srcWidth, srcHeight, px, py);
        value = (sum + 8) >> 4;
    } else if (smoothRadius >= 1) {
        const int sum =
            degrainPixelLoad<TypePixel>(srcPrev, srcPrevPitch, srcWidth, srcHeight, px, py)
          + 2 * value
          + degrainPixelLoad<TypePixel>(srcNext, srcNextPitch, srcWidth, srcHeight, px, py);
        value = (sum + 2) >> 2;
    }
    return value;
}

__device__ __forceinline__ int degrainBlur3x3Weighted(
    const int p00, const int p10, const int p20,
    const int p01, const int p11, const int p21,
    const int p02, const int p12, const int p22) {
    const int sum =
        p00 + 2 * p10 + p20 +
        2 * p01 + 4 * p11 + 2 * p21 +
        p02 + 2 * p12 + p22;
    return (sum + 8) >> 4;
}

__device__ __forceinline__ int degrainEdgeSoftenCross(const int left, const int up, const int center, const int down, const int right) {
    return (left + up + 4 * center + down + right + 4) >> 3;
}

template<typename TypePixel>
__device__ __forceinline__ int degrainSearchRefine1Blend(
    const int center, const int blur, const int edgeSoft, const int left, const int up, const int right, const int down) {
    const int edgeScale = max((degrainPixelMax<TypePixel>() + 31) / 32, 1);
    const int edgeStrength = abs(left - right) + abs(up - down) + abs(center - blur);
    const int edgeWeight = degrainClampInt((edgeStrength + (edgeScale >> 1)) / edgeScale, 0, 4);
    return (blur * (4 - edgeWeight) + edgeSoft * edgeWeight + 2) >> 2;
}

template<typename TypePixel>
__device__ __forceinline__ int degrainSearchRefine1Value(
    const uint8_t *srcPrev2, const int srcPrev2Pitch,
    const uint8_t *srcPrev, const int srcPrevPitch,
    const uint8_t *srcCur, const int srcCurPitch,
    const uint8_t *srcNext, const int srcNextPitch,
    const uint8_t *srcNext2, const int srcNext2Pitch,
    const int srcWidth, const int srcHeight,
    const int px, const int py, const int smoothRadius) {
    const int p00 = degrainTemporalSmoothValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px - 1, py - 1, smoothRadius);
    const int p10 = degrainTemporalSmoothValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px,     py - 1, smoothRadius);
    const int p20 = degrainTemporalSmoothValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px + 1, py - 1, smoothRadius);
    const int p01 = degrainTemporalSmoothValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px - 1, py,     smoothRadius);
    const int p11 = degrainTemporalSmoothValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px,     py,     smoothRadius);
    const int p21 = degrainTemporalSmoothValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px + 1, py,     smoothRadius);
    const int p02 = degrainTemporalSmoothValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px - 1, py + 1, smoothRadius);
    const int p12 = degrainTemporalSmoothValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px,     py + 1, smoothRadius);
    const int p22 = degrainTemporalSmoothValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px + 1, py + 1, smoothRadius);
    const int blur = degrainBlur3x3Weighted(p00, p10, p20, p01, p11, p21, p02, p12, p22);
    const int edgeSoft = degrainEdgeSoftenCross(p01, p10, p11, p12, p21);
    return degrainSearchRefine1Blend<TypePixel>(p11, blur, edgeSoft, p01, p10, p21, p12);
}

template<typename TypePixel>
__device__ __forceinline__ int degrainAnalysisPrefilterValue(
    const uint8_t *srcPrev2, const int srcPrev2Pitch,
    const uint8_t *srcPrev, const int srcPrevPitch,
    const uint8_t *srcCur, const int srcCurPitch,
    const uint8_t *srcNext, const int srcNextPitch,
    const uint8_t *srcNext2, const int srcNext2Pitch,
    const int srcWidth, const int srcHeight,
    const int px, const int py, const int smoothRadius, const int searchRefine) {
    int value = degrainTemporalSmoothValue<TypePixel>(
        srcPrev2, srcPrev2Pitch,
        srcPrev, srcPrevPitch,
        srcCur, srcCurPitch,
        srcNext, srcNextPitch,
        srcNext2, srcNext2Pitch,
        srcWidth, srcHeight,
        px, py, smoothRadius);
    if (searchRefine >= 1) {
        value = degrainSearchRefine1Value<TypePixel>(
            srcPrev2, srcPrev2Pitch,
            srcPrev, srcPrevPitch,
            srcCur, srcCurPitch,
            srcNext, srcNextPitch,
            srcNext2, srcNext2Pitch,
            srcWidth, srcHeight,
            px, py, smoothRadius);
    }
    return value;
}

template<typename TypePixel>
__device__ __forceinline__ int degrainRep0RepairValue(
    const uint8_t *srcPrev2, const int srcPrev2Pitch,
    const uint8_t *srcPrev, const int srcPrevPitch,
    const uint8_t *srcCur, const int srcCurPitch,
    const uint8_t *srcNext, const int srcNextPitch,
    const uint8_t *srcNext2, const int srcNext2Pitch,
    const int srcWidth, const int srcHeight,
    const int px, const int py, const int smoothRadius, const int searchRefine) {
    const int p0 = degrainAnalysisPrefilterValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px, py, smoothRadius, searchRefine);
    const int p1u = degrainAnalysisPrefilterValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px, py - 1, smoothRadius, searchRefine);
    const int p1d = degrainAnalysisPrefilterValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px, py + 1, smoothRadius, searchRefine);
    const int p2u = degrainAnalysisPrefilterValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px, py - 2, smoothRadius, searchRefine);
    const int p2d = degrainAnalysisPrefilterValue<TypePixel>(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px, py + 2, smoothRadius, searchRefine);

    const int vertAvg = (p1u + p1d + 1) >> 1;
    const int nearDiff = abs(p1u - p1d);
    const int farDiff = abs(p2u - p2d);
    const int centerDiff = abs(p0 - vertAvg);
    const int flatness = nearDiff + (farDiff >> 1);
    const int threshold = max(flatness + max(degrainPixelMax<TypePixel>() / 64, 1), max(degrainPixelMax<TypePixel>() / 32, 1));
    if (centerDiff <= threshold) {
        return p0;
    }

    const int repair = (p0 + 3 * vertAvg + 2) >> 2;
    const int lo = min(min(p1u, p1d), min(p2u, p2d));
    const int hi = max(max(p1u, p1d), max(p2u, p2d));
    return degrainClampInt(repair, lo, hi);
}

template<typename TypePixel, bool refine, bool repair>
static __global__ void kernel_degrain_temporal_smooth_luma_cuda(
    const uint8_t *prev2, const uint8_t *prev, const uint8_t *cur, const uint8_t *next, const uint8_t *next2,
    const int srcPitch, uint8_t *dst, const int dstPitch, const int width, const int height,
    const int tr0, const int tvRange) {
    constexpr int tileWidth = DEGRAIN_BLOCK_X, tileHeight = DEGRAIN_BLOCK_Y;
    constexpr int halo = repair ? 2 : 0, preHeight = tileHeight + 2 * halo;
    const int lx = threadIdx.x, ly = threadIdx.y;
    const int index = ly * tileWidth + lx;
    const int originX = blockIdx.x * tileWidth, originY = blockIdx.y * tileHeight;
    const int x = originX + lx, y = originY + ly;
    int analysisValue = 0;
    if constexpr (!refine && !repair) {
        if (x >= width || y >= height) return;
        analysisValue = degrainTemporalSmoothValue<TypePixel>(prev2, srcPitch, prev, srcPitch, cur, srcPitch, next, srcPitch, next2, srcPitch, width, height, x, y, tr0);
    } else {
        // 画像外のスレッドも境界画素の生成と同期に参加する。
        __shared__ int temporal[refine ? preHeight + 2 : 1][refine ? tileWidth + 2 : 1];
        __shared__ int prefilter[repair ? preHeight : 1][repair ? tileWidth : 1];
        if constexpr (refine) {
            for (int i = index; i < (tileWidth + 2) * (preHeight + 2); i += tileWidth * tileHeight) {
                const int tx = i % (tileWidth + 2), ty = i / (tileWidth + 2);
                temporal[ty][tx] = degrainTemporalSmoothValue<TypePixel>(prev2, srcPitch, prev, srcPitch, cur, srcPitch, next, srcPitch, next2, srcPitch, width, height, originX + tx - 1, originY + ty - halo - 1, tr0);
            }
            __syncthreads();
        }
        for (int i = index; i < tileWidth * preHeight; i += tileWidth * tileHeight) {
            const int px = i % tileWidth, py = i / tileWidth;
            int value;
            if constexpr (refine) {
                const int p00 = temporal[py][px], p10 = temporal[py][px + 1], p20 = temporal[py][px + 2];
                const int p01 = temporal[py + 1][px], p11 = temporal[py + 1][px + 1], p21 = temporal[py + 1][px + 2];
                const int p02 = temporal[py + 2][px], p12 = temporal[py + 2][px + 1], p22 = temporal[py + 2][px + 2];
                value = degrainSearchRefine1Blend<TypePixel>(p11, degrainBlur3x3Weighted(p00, p10, p20, p01, p11, p21, p02, p12, p22), degrainEdgeSoftenCross(p01, p10, p11, p12, p21), p01, p10, p21, p12);
            } else {
                value = degrainTemporalSmoothValue<TypePixel>(prev2, srcPitch, prev, srcPitch, cur, srcPitch, next, srcPitch, next2, srcPitch, width, height, originX + px, originY + py - halo, tr0);
            }
            if constexpr (repair) prefilter[py][px] = value;
            else analysisValue = value;
        }
        if constexpr (repair) {
            __syncthreads();
            const int p0 = prefilter[ly + 2][lx], p1u = prefilter[ly + 1][lx], p1d = prefilter[ly + 3][lx];
            const int p2u = prefilter[ly][lx], p2d = prefilter[ly + 4][lx];
            const int vertAvg = (p1u + p1d + 1) >> 1;
            const int flatness = abs(p1u - p1d) + (abs(p2u - p2d) >> 1);
            const int threshold = max(flatness + max(degrainPixelMax<TypePixel>() / 64, 1), max(degrainPixelMax<TypePixel>() / 32, 1));
            analysisValue = p0;
            if (abs(p0 - vertAvg) > threshold) {
                const int lo = min(min(p1u, p1d), min(p2u, p2d));
                const int hi = max(max(p1u, p1d), max(p2u, p2d));
                analysisValue = degrainClampInt((p0 + 3 * vertAvg + 2) >> 2, lo, hi);
            }
        }
        if (x >= width || y >= height) return;
    }
    *(TypePixel *)(dst + y * dstPitch + x * (int)sizeof(TypePixel)) =
        degrainClampPixel<TypePixel>(degrainAnalysisLumaToFullRange<TypePixel>(analysisValue, tvRange));
}

template<typename TypePixel>
static void launchDegrainLumaVariant(dim3 grid, dim3 block, cudaStream_t stream,
    const uint8_t *prev2, const uint8_t *prev, const uint8_t *cur, const uint8_t *next, const uint8_t *next2,
    int srcPitch, uint8_t *dst, int dstPitch, int width, int height, int tr0, int searchRefine, int rep0, int tvRange) {
#define LAUNCH_DEGRAIN_LUMA(refine, repair) kernel_degrain_temporal_smooth_luma_cuda<TypePixel, refine, repair><<<grid, block, 0, stream>>>(prev2, prev, cur, next, next2, srcPitch, dst, dstPitch, width, height, tr0, tvRange)
    if (searchRefine >= 1) {
        if (rep0 >= 1) { LAUNCH_DEGRAIN_LUMA(true, true); }
        else { LAUNCH_DEGRAIN_LUMA(true, false); }
    } else {
        if (rep0 >= 1) { LAUNCH_DEGRAIN_LUMA(false, true); }
        else { LAUNCH_DEGRAIN_LUMA(false, false); }
    }
#undef LAUNCH_DEGRAIN_LUMA
}

// tr0=1の時間方向平滑化と3x3の参照を融合する。warp両端のlaneは隣接画素の供給だけを行う。
static __global__ void kernel_degrain_temporal_smooth_luma4(
    const uint8_t *prev, const uint8_t *cur, const uint8_t *next, int srcPitch,
    uint8_t *dst, int dstPitch, int width, int height, int tvRange) {
    const int lane = threadIdx.x;
    const int x = ((int)blockIdx.x * 30 + lane - 1) * 4;
    const int y = (blockIdx.y * blockDim.y + threadIdx.y) * 4;
    if (y >= height) return;
    int rows[6][6];
    #pragma unroll
    for (int r = 0; r < 6; r++) {
        const int offset = degrainClampInt(y + r - 1, 0, height - 1) * srcPitch + degrainClampInt(x, 0, width - 4);
        const auto a = *(const uchar4 *)(prev + offset);
        const auto b = *(const uchar4 *)(cur + offset);
        const auto c = *(const uchar4 *)(next + offset);
        rows[r][1] = (a.x + 2 * b.x + c.x + 2) >> 2;
        rows[r][2] = (a.y + 2 * b.y + c.y + 2) >> 2;
        rows[r][3] = (a.z + 2 * b.z + c.z + 2) >> 2;
        rows[r][4] = (a.w + 2 * b.w + c.w + 2) >> 2;
        const int left = __shfl_up_sync(0xffffffff, rows[r][4], 1);
        const int right = __shfl_down_sync(0xffffffff, rows[r][1], 1);
        rows[r][0] = x == 0 ? rows[r][1] : left;
        rows[r][5] = x + 4 == width ? rows[r][4] : right;
    }
    if (lane == 0 || lane == 31 || x >= width) return;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        if (y + r >= height) break;
        uint8_t out[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int *a = &rows[r][i], *b = &rows[r + 1][i], *c = &rows[r + 2][i];
            const int blur = degrainBlur3x3Weighted(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
            const int edge = degrainEdgeSoftenCross(b[0], a[1], b[1], c[1], b[2]);
            const int value = degrainSearchRefine1Blend<uint8_t>(b[1], blur, edge, b[0], a[1], b[2], c[1]);
            out[i] = (uint8_t)degrainAnalysisLumaToFullRange<uint8_t>(value, tvRange);
        }
        *(uchar4 *)(dst + (y + r) * dstPitch + x) = make_uchar4(out[0], out[1], out[2], out[3]);
    }
}

static RGY_ERR launchNVEncDegrainTemporalSmoothLumaImpl(
    const RGYFrameInfo &prev2, const RGYFrameInfo &prev, const RGYFrameInfo &cur, const RGYFrameInfo &next, const RGYFrameInfo &next2,
    const RGYFrameInfo &dst, const int tr0, const int searchRefine, const int rep0, const int tvRange, cudaStream_t stream) {
    const auto block = dim3(DEGRAIN_BLOCK_X, DEGRAIN_BLOCK_Y);
    const auto grid = dim3(divCeil(dst.width, DEGRAIN_BLOCK_X), divCeil(dst.height, DEGRAIN_BLOCK_Y));
    if (RGY_CSP_BIT_DEPTH[cur.csp] > 8) {
        launchDegrainLumaVariant<uint16_t>(grid, block, stream,
            prev2.ptr[0], prev.ptr[0], cur.ptr[0], next.ptr[0], next2.ptr[0], cur.pitch[0], dst.ptr[0], dst.pitch[0],
            dst.width, dst.height, tr0, searchRefine, rep0, tvRange);
    } else if (tr0 == 1 && searchRefine >= 1 && rep0 == 0
        && (((uintptr_t)prev.ptr[0] | (uintptr_t)cur.ptr[0] | (uintptr_t)next.ptr[0] | (uintptr_t)dst.ptr[0]
            | dst.width | cur.pitch[0] | dst.pitch[0]) & 3) == 0) {
        const dim3 block4(32, 4);
        const dim3 grid4(divCeil(dst.width, 30 * 4), divCeil(dst.height, block4.y * 4));
        kernel_degrain_temporal_smooth_luma4<<<grid4, block4, 0, stream>>>(
            prev.ptr[0], cur.ptr[0], next.ptr[0], cur.pitch[0], dst.ptr[0], dst.pitch[0], dst.width, dst.height, tvRange);
    } else {
        launchDegrainLumaVariant<uint8_t>(grid, block, stream,
            prev2.ptr[0], prev.ptr[0], cur.ptr[0], next.ptr[0], next2.ptr[0], cur.pitch[0], dst.ptr[0], dst.pitch[0],
            dst.width, dst.height, tr0, searchRefine, rep0, tvRange);
    }
    return err_to_rgy(cudaGetLastError());
}

template<typename TypePixel>
static __global__ void kernel_degrain_downsample_luma2x_cuda(
    const uint8_t *src,
    const int srcPitch,
    uint8_t *dst,
    const int dstPitch,
    const int srcWidth,
    const int srcHeight,
    const int dstWidth,
    const int dstHeight) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= dstWidth || y >= dstHeight) {
        return;
    }

    const int sx = x * 2;
    const int sy = y * 2;
    const int wx[4] = { 1, 3, 3, 1 };
    const int wy[4] = { 1, 3, 3, 1 };

    int sum = 0;
    for (int ky = 0; ky < 4; ++ky) {
        const int py = sy + ky - 1;
        for (int kx = 0; kx < 4; ++kx) {
            const int px = sx + kx - 1;
            const int pix = degrainPixelLoad<TypePixel>(src, srcPitch, srcWidth, srcHeight, px, py);
            sum += pix * wy[ky] * wx[kx];
        }
    }
    *(TypePixel *)(dst + y * dstPitch + x * (int)sizeof(TypePixel)) = degrainClampPixel<TypePixel>((sum + 32) >> 6);
}

// 4出力画素に必要な10画素のうち中央8画素を整列ロードする。左右端は元の端画素を複製する。
static __global__ void kernel_degrain_downsample_luma2x_4(
    const uint8_t *src, int srcPitch, uint8_t *dst, int dstPitch, int width, int height, int dstHeight) {
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= dstHeight) return;
    int sum[4] = {};
    #pragma unroll
    for (int ky = 0; ky < 4; ky++) {
        const auto row = src + degrainClampInt(2 * y + ky - 1, 0, height - 1) * srcPitch;
        const auto a = *(const uchar4 *)(row + x);
        const auto b = *(const uchar4 *)(row + x + 4);
        const int w = (ky == 0 || ky == 3) ? 1 : 3;
        sum[0] += (row[max(0, x - 1)] + 3 * (a.x + a.y) + a.z) * w;
        sum[1] += (a.y + 3 * (a.z + a.w) + b.x) * w;
        sum[2] += (a.w + 3 * (b.x + b.y) + b.z) * w;
        sum[3] += (b.y + 3 * (b.z + b.w) + row[min(x + 8, width - 1)]) * w;
    }
    *(uchar4 *)(dst + y * dstPitch + x / 2) = make_uchar4(
        (sum[0] + 32) >> 6, (sum[1] + 32) >> 6, (sum[2] + 32) >> 6, (sum[3] + 32) >> 6);
}

static RGY_ERR launchNVEncDegrainDownsampleLuma2xImpl(
    const RGYFrameInfo &src, const CUMemBuf &dst, const int dstPitch, const int dstWidth, const int dstHeight, cudaStream_t stream) {
    const auto block = dim3(DEGRAIN_BLOCK_X, DEGRAIN_BLOCK_Y);
    const auto grid = dim3(divCeil(dstWidth, DEGRAIN_BLOCK_X), divCeil(dstHeight, DEGRAIN_BLOCK_Y));
    if (RGY_CSP_BIT_DEPTH[src.csp] > 8) {
        kernel_degrain_downsample_luma2x_cuda<uint16_t><<<grid, block, 0, stream>>>(
            src.ptr[0], src.pitch[0], reinterpret_cast<uint8_t *>(dst.ptr), dstPitch,
            src.width, src.height, dstWidth, dstHeight);
    } else if (dstWidth * 2 == src.width && (src.width & 7) == 0
        && (((uintptr_t)src.ptr[0] | (uintptr_t)dst.ptr | src.pitch[0] | dstPitch) & 3) == 0) {
        const dim3 block4(32, 8);
        const dim3 grid4(divCeil(dstWidth, 4 * block4.x), divCeil(dstHeight, block4.y));
        kernel_degrain_downsample_luma2x_4<<<grid4, block4, 0, stream>>>(
            src.ptr[0], src.pitch[0], reinterpret_cast<uint8_t *>(dst.ptr), dstPitch, src.width, src.height, dstHeight);
    } else {
        kernel_degrain_downsample_luma2x_cuda<uint8_t><<<grid, block, 0, stream>>>(
            src.ptr[0], src.pitch[0], reinterpret_cast<uint8_t *>(dst.ptr), dstPitch,
            src.width, src.height, dstWidth, dstHeight);
    }
    return err_to_rgy(cudaGetLastError());
}

template<int subpelInterp>
static __global__ void kernel_degrain_mv_build_subpel_planes_cuda(
    const uint8_t *src,
    const int pitch,
    uint8_t *dst,
    const int planeStride,
    const int width,
    const int height) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) {
        return;
    }
    const int xPel = x * 2;
    const int yPel = y * 2;
    const int p0 = degrainPixelLoadPelMirror<uint8_t, 2, subpelInterp>(src, pitch, width, height, xPel + 0, yPel + 0);
    const int p1 = degrainPixelLoadPelMirror<uint8_t, 2, subpelInterp>(src, pitch, width, height, xPel + 1, yPel + 0);
    const int p2 = degrainPixelLoadPelMirror<uint8_t, 2, subpelInterp>(src, pitch, width, height, xPel + 0, yPel + 1);
    const int p3 = degrainPixelLoadPelMirror<uint8_t, 2, subpelInterp>(src, pitch, width, height, xPel + 1, yPel + 1);
    const int idx = y * pitch + x;
    dst[idx] = (uint8_t)degrainClampInt(p0, 0, 255);
    dst[(size_t)planeStride + idx] = (uint8_t)degrainClampInt(p1, 0, 255);
    dst[(size_t)planeStride * 2 + idx] = (uint8_t)degrainClampInt(p2, 0, 255);
    dst[(size_t)planeStride * 3 + idx] = (uint8_t)degrainClampInt(p3, 0, 255);
}

template<int subpelInterp>
static RGY_ERR launchNVEncDegrainBuildSubpelPlanesFixed(
    const uint8_t *src, const int pitch, CUMemBuf &dst, const int planeStride,
    const int width, const int height, cudaStream_t stream) {
    const auto block = dim3(DEGRAIN_BLOCK_X, DEGRAIN_BLOCK_Y);
    const auto grid = dim3(divCeil(width, DEGRAIN_BLOCK_X), divCeil(height, DEGRAIN_BLOCK_Y));
    kernel_degrain_mv_build_subpel_planes_cuda<subpelInterp><<<grid, block, 0, stream>>>(
        src, pitch, reinterpret_cast<uint8_t *>(dst.ptr), planeStride, width, height);
    return err_to_rgy(cudaGetLastError());
}

static RGY_ERR launchNVEncDegrainBuildSubpelPlanesImpl(
    const uint8_t *src, const int pitch, CUMemBuf &dst, const int planeStride,
    const int width, const int height, const int subpelInterp, cudaStream_t stream) {
    switch (subpelInterp) {
    case 0: return launchNVEncDegrainBuildSubpelPlanesFixed<0>(src, pitch, dst, planeStride, width, height, stream);
    case 1: return launchNVEncDegrainBuildSubpelPlanesFixed<1>(src, pitch, dst, planeStride, width, height, stream);
    case 2: return launchNVEncDegrainBuildSubpelPlanesFixed<2>(src, pitch, dst, planeStride, width, height, stream);
    default: return RGY_ERR_INVALID_PARAM;
    }
}

__device__ __forceinline__ int degrainPrimaryBlockIndex(const int x, const int y, const int blocksX, const int blocksY, const int step) {
    const int clampedStep = max(step, 1);
    const int blockX = min(x / clampedStep, blocksX - 1);
    const int blockY = min(y / clampedStep, blocksY - 1);
    return blockY * blocksX + blockX;
}

__device__ __forceinline__ int degrainDebugBorder(const int x, const int y, const int step) {
    const int clampedStep = max(step, 1);
    return (x % clampedStep) == 0 || (y % clampedStep) == 0;
}

__device__ __forceinline__ int degrainBlockOrigin(const int block, const int step) {
    return block * max(step, 1);
}

__device__ __forceinline__ int degrainIsCoveredPixel(const int x, const int y, const int coveredWidth, const int coveredHeight) {
    return x < coveredWidth && y < coveredHeight;
}

__device__ __forceinline__ int degrainRefIndex(const int block, const int refDirection, const int refs) {
    const int clampedRefDirection = degrainClampInt(refDirection, 0, refs - 1);
    return block * refs + clampedRefDirection;
}

__device__ __forceinline__ int degrainRenderConstBlockSize(const int blockSize) {
    return blockSize;
}

__device__ __forceinline__ int degrainRenderConstOverlap(const int overlap) {
    return overlap;
}

__device__ __forceinline__ int degrainRenderConstStep(const int step) {
    return step;
}

__device__ __forceinline__ int degrainRenderConstBlocksX(const int blocksX) {
    return blocksX;
}

__device__ __forceinline__ int degrainRenderConstBlocksY(const int blocksY) {
    return blocksY;
}

__device__ __forceinline__ int degrainRenderScaleCovered(const int covered, const int scale) {
    const int rshift = degrainPlaneScaleRshift(scale);
    return (covered + ((1 << rshift) - 1)) >> rshift;
}

__device__ __forceinline__ int degrainRenderScaleFloor(const int value, const int scale) {
    return value >> degrainPlaneScaleRshift(scale);
}

__device__ __forceinline__ int degrainRenderConstCoveredWidth(const int coveredWidth, const int scaleX) {
    return coveredWidth;
}

__device__ __forceinline__ int degrainRenderConstCoveredHeight(const int coveredHeight, const int scaleY) {
    return coveredHeight;
}

template<int refs>
static __global__ void kernel_degrain_build_temporal_mix_plan_cuda(
    float *temporalMixPlan,
    const RGYDegrainMV *mv,
    const RGYDegrainSAD *sad,
    const float *temporalMixPrior,
    const int blockCount,
    const uint32_t thsad,
    const uint32_t disableMask) {
    const int block = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= blockCount) {
        return;
    }

    const float sourceConfidenceRaw = degrainTemporalMixPriorCenter(temporalMixPrior);
    float referenceConfidenceRaw[refs];
    float confidenceTotal = sourceConfidenceRaw;
    for (int referenceDirection = 0; referenceDirection < refs; referenceDirection++) {
        const float temporalMixPriorRef = degrainTemporalMixPriorRef(temporalMixPrior, referenceDirection);
        referenceConfidenceRaw[referenceDirection] = degrainReferenceMixAffinity(mv, sad, block, referenceDirection, thsad, degrainRefDirectionDisabled(disableMask, referenceDirection), refs) * temporalMixPriorRef;
        confidenceTotal += referenceConfidenceRaw[referenceDirection];
    }

    float referenceMixTotal = 0.0f;
    const float invTotal = (confidenceTotal > 0.0f) ? (1.0f / confidenceTotal) : 0.0f;
    const int planOffset = degrainTemporalMixPlanOffset(block, refs);
    for (int referenceDirection = 0; referenceDirection < refs; referenceDirection++) {
        float referenceMixNorm = 0.0f;
        if (referenceConfidenceRaw[referenceDirection] > 0.0f) {
            referenceMixNorm = referenceConfidenceRaw[referenceDirection] * invTotal;
            referenceMixTotal += referenceMixNorm;
        }
        temporalMixPlan[planOffset + 1 + referenceDirection] = referenceMixNorm;
    }
    const float sourceMixNorm = max(1.0f - referenceMixTotal, 0.0f);
    temporalMixPlan[planOffset] = sourceMixNorm;
}

// 画素ごとの旧経路と同じ中心重みを使い、最後の整数丸めまで一致させる。
template<int refs>
static __global__ void kernel_degrain_build_mix_plan_exact_cuda(
    float *temporalMixPlan,
    const RGYDegrainMV *mv,
    const RGYDegrainSAD *sad,
    const float *temporalMixPrior,
    const int blockCount,
    const uint32_t thsad,
    const uint32_t disableMask) {
    const int block = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= blockCount) {
        return;
    }

    const float sourceConfidenceRaw = degrainTemporalMixPriorCenter(temporalMixPrior);
    float referenceConfidenceRaw[refs];
    float confidenceTotal = sourceConfidenceRaw;
    for (int referenceDirection = 0; referenceDirection < refs; referenceDirection++) {
        const float temporalMixPriorRef = degrainTemporalMixPriorRef(temporalMixPrior, referenceDirection);
        referenceConfidenceRaw[referenceDirection] = degrainReferenceMixAffinity(mv, sad, block, referenceDirection, thsad, degrainRefDirectionDisabled(disableMask, referenceDirection), refs) * temporalMixPriorRef;
        confidenceTotal += referenceConfidenceRaw[referenceDirection];
    }

    const float invTotal = (confidenceTotal > 0.0f) ? (1.0f / confidenceTotal) : 0.0f;
    const int planOffset = degrainTemporalMixPlanOffset(block, refs);
    for (int referenceDirection = 0; referenceDirection < refs; referenceDirection++) {
        float referenceMixNorm = 0.0f;
        if (referenceConfidenceRaw[referenceDirection] > 0.0f) {
            referenceMixNorm = referenceConfidenceRaw[referenceDirection] * invTotal;
        }
        temporalMixPlan[planOffset + 1 + referenceDirection] = referenceMixNorm;
    }
    const float sourceMixNorm = sourceConfidenceRaw * invTotal;
    temporalMixPlan[planOffset] = sourceMixNorm;
}

template<typename TypePixel>
static __global__ void kernel_degrain_overlap_plane_cuda(
    TypePixel *dst,
    const int dst_pitch,
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *ref0,
    const uint8_t *refBackward1,
    const uint8_t *refForward1,
    const uint8_t *refBackward2,
    const uint8_t *refForward2,
    const uint8_t *refBackward3,
    const uint8_t *refForward3,
    const uint8_t *refBackward4,
    const uint8_t *refForward4,
    const uint8_t *refBackward5,
    const uint8_t *refForward5,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const RGYDegrainSAD *sad,
    const float *temporalMixPrior,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const int modeType,
    const int refDirection,
    const uint32_t thsad,
    const uint32_t disableMask,
    const int refs,
    const int pel,
    const int subpelInterp) {
    const int x = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int y = (int)blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const int dstPitch = dst_pitch / (int)sizeof(TypePixel);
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
        dst[y * dstPitch + x] = degrainClampPixel<TypePixel>(fallback);
        return;
    }

    const int planeBlockSizeX = max(degrainRenderScaleFloor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(degrainRenderScaleFloor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(degrainRenderScaleFloor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(degrainRenderScaleFloor(renderOverlap, scaleY), 0);
    const int planeStepX = max(degrainRenderScaleFloor(renderStep, scaleX), 1);
    const int planeStepY = max(degrainRenderScaleFloor(renderStep, scaleY), 1);
    const int primaryBlockX = min(x / planeStepX, renderBlocksX - 1);
    const int primaryBlockY = min(y / planeStepY, renderBlocksY - 1);
    const int usePrevBlockX = planeOverlapX > 0 && primaryBlockX > 0 && x < degrainBlockOrigin(primaryBlockX, planeStepX) + planeOverlapX;
    const int usePrevBlockY = planeOverlapY > 0 && primaryBlockY > 0 && y < degrainBlockOrigin(primaryBlockY, planeStepY) + planeOverlapY;
    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;

    RGYDegrainWindowAccum sampleSum = degrainWindowAccumZero();
    RGYDegrainWindowAccum weightSum = degrainWindowAccumZero();
    int sampleCount = 0;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int baseY = degrainBlockOrigin(blockY, planeStepY);
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int baseX = degrainBlockOrigin(blockX, planeStepX);
            const int localX = x - baseX;
            const int localY = y - baseY;
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY) {
                continue;
            }
            const float windowWeight = degrainWindowFactorRect2d(
                x, y,
                baseX, baseY,
                planeBlockSizeX, planeBlockSizeY,
                planeOverlapX, planeOverlapY,
                blockX, blockY,
                renderBlocksX, renderBlocksY);

            const int block = blockY * renderBlocksX + blockX;
            int sample = degrainPixelLoad<TypePixel>(cur, cur_pitch, width, height, x, y);
            if (modeType == 0 || modeType == 1) {
                if (refDirection < refs
                    && (((modeType == 0) && ((refDirection & 1) == 0))
                        || ((modeType == 1) && ((refDirection & 1) == 1)))) {
                    const uint8_t *ref = degrainRefPlanePtrSamePitch(
                        refBackward1, refForward1,
                        refBackward2, refForward2,
                        refBackward3, refForward3,
                        refBackward4, refForward4,
                        refBackward5, refForward5,
                        refDirection);
                    sample = degrainCompensateBlockSample<TypePixel>(
                        ref0, ref, cur_pitch,
                        width, height,
                        mv, sad,
                        block, refDirection, thsad, degrainRefDirectionDisabled(disableMask, refDirection),
                        planeScaleX, planeScaleY,
                        x, y,
                        refs, pel, subpelInterp);
                }
            } else {
                sample = degrainDegrainBlockSample<TypePixel>(
                    cur, cur_pitch,
                    refBackward1, refForward1,
                    refBackward2, refForward2,
                    refBackward3, refForward3,
                    refBackward4, refForward4,
                    refBackward5, refForward5,
                    width, height,
                    mv, sad,
                    block, thsad,
                    disableMask,
                    temporalMixPrior,
                    planeScaleX, planeScaleY,
                    x, y,
                    refs, pel, subpelInterp);
            }
            degrainAccumulateWindowedSample(&sampleSum, &weightSum, sample, windowWeight);
            sampleCount++;
        }
    }

    const int result = (sampleCount > 0) ? degrainFinalizeWindowedSample(sampleSum, weightSum, fallback) : fallback;
    dst[y * dstPitch + x] = degrainClampPixel<TypePixel>(result);
}

static RGY_ERR launchNVEncDegrainBuildTemporalMixPlanImpl(
    CUMemBuf &temporalMixPlan, const CUMemBuf &mv, const CUMemBuf &sad, const CUMemBuf &temporalMixPrior,
    const int blockCount, const uint32_t thsad, const uint32_t disableMask, const int refs, cudaStream_t stream) {
    const int block = 256;
    const int grid = divCeil(blockCount, block);
#define LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(REFS) do { \
    kernel_degrain_build_temporal_mix_plan_cuda<REFS><<<grid, block, 0, stream>>>( \
        reinterpret_cast<float *>(temporalMixPlan.ptr), \
        reinterpret_cast<const RGYDegrainMV *>(mv.ptr), \
        reinterpret_cast<const RGYDegrainSAD *>(sad.ptr), \
        reinterpret_cast<const float *>(temporalMixPrior.ptr), \
        blockCount, thsad, disableMask); \
} while (0)
    switch (refs) {
    case 2: LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(2); break;
    case 4: LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(4); break;
    case 6: LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(6); break;
    case 8: LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(8); break;
    case 10: LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(10); break;
    default:
        return RGY_ERR_UNSUPPORTED;
    }
#undef LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN
    return err_to_rgy(cudaGetLastError());
}

static RGY_ERR launchNVEncDegrainBuildMixPlanExactImpl(
    CUMemBuf &temporalMixPlan, const CUMemBuf &mv, const CUMemBuf &sad, const CUMemBuf &temporalMixPrior,
    const int blockCount, const uint32_t thsad, const uint32_t disableMask, const int refs, cudaStream_t stream) {
    const int block = 256;
    const int grid = divCeil(blockCount, block);
#define LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(REFS) do { \
    kernel_degrain_build_mix_plan_exact_cuda<REFS><<<grid, block, 0, stream>>>( \
        reinterpret_cast<float *>(temporalMixPlan.ptr), \
        reinterpret_cast<const RGYDegrainMV *>(mv.ptr), \
        reinterpret_cast<const RGYDegrainSAD *>(sad.ptr), \
        reinterpret_cast<const float *>(temporalMixPrior.ptr), \
        blockCount, thsad, disableMask); \
} while (0)
    switch (refs) {
    case 2: LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(2); break;
    case 4: LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(4); break;
    case 6: LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(6); break;
    case 8: LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(8); break;
    case 10: LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN(10); break;
    default:
        return RGY_ERR_UNSUPPORTED;
    }
#undef LAUNCH_DEGRAIN_BUILD_TEMPORAL_MIX_PLAN
    return err_to_rgy(cudaGetLastError());
}

static RGY_ERR launchNVEncDegrainOverlapPlaneImpl(
    uint8_t *dst, const int dstPitch, const int pixelBytes,
    const uint8_t *cur, const int curPitch,
    const uint8_t *ref0,
    const uint8_t *refBackward1, const uint8_t *refForward1,
    const uint8_t *refBackward2, const uint8_t *refForward2,
    const uint8_t *refBackward3, const uint8_t *refForward3,
    const uint8_t *refBackward4, const uint8_t *refForward4,
    const uint8_t *refBackward5, const uint8_t *refForward5,
    const int width, const int height,
    const CUMemBuf &mv, const CUMemBuf &sad, const CUMemBuf &temporalMixPrior,
    const RGYDegrainBlockLayout &layout,
    const int coveredWidth, const int coveredHeight,
    const int planeScaleX, const int planeScaleY,
    const VppDegrainMode mode, const int refDirection,
    const uint32_t thsad, const uint32_t disableMask,
    const int refs, const int pel, const int subpelInterp, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
    if (pixelBytes > 1) {
        kernel_degrain_overlap_plane_cuda<uint16_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<uint16_t *>(dst), dstPitch,
            cur, curPitch, ref0,
            refBackward1, refForward1,
            refBackward2, refForward2,
            refBackward3, refForward3,
            refBackward4, refForward4,
            refBackward5, refForward5,
            width, height,
            reinterpret_cast<const RGYDegrainMV *>(mv.ptr),
            reinterpret_cast<const RGYDegrainSAD *>(sad.ptr),
            reinterpret_cast<const float *>(temporalMixPrior.ptr),
            layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
            coveredWidth, coveredHeight, planeScaleX, planeScaleY,
            (mode == VppDegrainMode::MotionBack || mode == VppDegrainMode::MotionBack2) ? 0 : 1, refDirection, thsad, disableMask, refs, pel, subpelInterp);
    } else {
        kernel_degrain_overlap_plane_cuda<uint8_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<uint8_t *>(dst), dstPitch,
            cur, curPitch, ref0,
            refBackward1, refForward1,
            refBackward2, refForward2,
            refBackward3, refForward3,
            refBackward4, refForward4,
            refBackward5, refForward5,
            width, height,
            reinterpret_cast<const RGYDegrainMV *>(mv.ptr),
            reinterpret_cast<const RGYDegrainSAD *>(sad.ptr),
            reinterpret_cast<const float *>(temporalMixPrior.ptr),
            layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
            coveredWidth, coveredHeight, planeScaleX, planeScaleY,
            (mode == VppDegrainMode::MotionBack || mode == VppDegrainMode::MotionBack2) ? 0 : 1, refDirection, thsad, disableMask, refs, pel, subpelInterp);
    }
    return err_to_rgy(cudaGetLastError());
}

template<typename TypePixel>
__device__ __forceinline__ int degrainCompensateOverlapPixelValue(
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *ref0,
    const uint8_t *ref,
    const int refDirection,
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
        return fallback;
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
    const float wx[2] = { 1.0f - wxPrev, wxPrev };
    const float wy[2] = { 1.0f - wyPrev, wyPrev };

    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int localXs[2] = { primaryLocalX, primaryLocalX + planeStepX };
    const int localYs[2] = { primaryLocalY, primaryLocalY + planeStepY };
    const int blockRows[2] = { primaryBlock, primaryBlock - renderBlocksX };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;
    const int directionDisabled = degrainRefDirectionDisabled(disableMask, refDirection);

    float sampleSum = 0.0f;
    float weightSum = 0.0f;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int localY = localYs[byIndex];
        const int blockRow = blockRows[byIndex];
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int localX = localXs[bxIndex];
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY
                || blockX < 0 || blockX >= renderBlocksX || blockY < 0 || blockY >= renderBlocksY) {
                continue;
            }
            const int block = blockRow - bxIndex;
            const int sample = degrainCompensateBlockSample<TypePixel>(
                ref0, ref, cur_pitch,
                width, height,
                mv, sad,
                block, refDirection, thsad, directionDisabled,
                planeScaleX, planeScaleY,
                x, y,
                refs, pel, subpelInterp);
            degrainAccumulateWeightedSampleFp32(&sampleSum, &weightSum, sample, wx[bxIndex] * wy[byIndex]);
        }
    }

    return degrainFinalizeWeightedSampleFp32(sampleSum, weightSum, fallback);
}

template<typename TypePixel>
__device__ __forceinline__ void degrainCompensateOverlapPlaneRampGeneric(
    TypePixel *dst,
    const int dst_pitch,
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *ref0,
    const uint8_t *ref,
    const int refDirection,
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
    const int originX,
    const int originY,
    const int compactTopLeftBorder,
    const int globalX,
    const int globalY,
    const int refs,
    const int pel,
    const int subpelInterp) {
    int x = originX + globalX;
    int y = originY + globalY;
    if (compactTopLeftBorder) {
        if (originX <= 0 || originY <= 0) {
            return;
        }
        const int compactScaleX = degrainPlaneScaleX(planeScaleX);
        const int compactScaleY = degrainPlaneScaleY(planeScaleY);
        const int compactStep = degrainRenderConstStep(step);
        const int compactBlocksX = degrainRenderConstBlocksX(blocksX);
        const int compactBlocksY = degrainRenderConstBlocksY(blocksY);
        const int compactPlaneStepX = max(degrainRenderScaleFloor(compactStep, compactScaleX), 1);
        const int compactPlaneStepY = max(degrainRenderScaleFloor(compactStep, compactScaleY), 1);
        const int interiorEndX = min(width, compactBlocksX * compactPlaneStepX);
        const int interiorEndY = min(height, compactBlocksY * compactPlaneStepY);
        const int lowerHeight = max(height - originY, 0);
        const int rightBorderWidth = max(width - interiorEndX, 0);
        const int bottomBorderWidth = max(interiorEndX - originX, 0);
        const int borderIndex = globalX;
        const int topBorderPixels = width * originY;
        const int leftBorderPixels = originX * lowerHeight;
        const int rightBorderPixels = rightBorderWidth * lowerHeight;
        if (borderIndex < topBorderPixels) {
            x = borderIndex % width;
            y = borderIndex / width;
        } else if (borderIndex < topBorderPixels + leftBorderPixels) {
            const int leftBorderIndex = borderIndex - topBorderPixels;
            x = leftBorderIndex % originX;
            y = originY + leftBorderIndex / originX;
        } else if (borderIndex < topBorderPixels + leftBorderPixels + rightBorderPixels) {
            const int rightBorderIndex = borderIndex - topBorderPixels - leftBorderPixels;
            x = interiorEndX + rightBorderIndex % rightBorderWidth;
            y = originY + rightBorderIndex / rightBorderWidth;
        } else {
            const int bottomBorderIndex = borderIndex - topBorderPixels - leftBorderPixels - rightBorderPixels;
            if (bottomBorderWidth <= 0) {
                return;
            }
            x = originX + bottomBorderIndex % bottomBorderWidth;
            y = interiorEndY + bottomBorderIndex / bottomBorderWidth;
        }
    }
    if (x >= width || y >= height) {
        return;
    }

    const int dstPitch = dst_pitch / (int)sizeof(TypePixel);
    const int result = degrainCompensateOverlapPixelValue<TypePixel>(
        cur, cur_pitch, ref0, ref, refDirection,
        width, height, mv, sad,
        blocksX, blocksY, blockSize, overlap, step,
        coveredWidth, coveredHeight,
        planeScaleX, planeScaleY,
        thsad, disableMask, windowRamp,
        x, y, refs, pel, subpelInterp);
    dst[y * dstPitch + x] = degrainClampPixel<TypePixel>(result);
}

template<typename TypePixel>
static __global__ void kernel_degrain_compensate_overlap_plane_ramp_cuda(
    TypePixel *dst,
    const int dst_pitch,
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *ref0,
    const uint8_t *ref,
    const int refDirection,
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
    const int refs,
    const int pel,
    const int subpelInterp) {
    const int globalX = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int globalY = (int)blockIdx.y * blockDim.y + threadIdx.y;
    degrainCompensateOverlapPlaneRampGeneric<TypePixel>(
        dst, dst_pitch,
        cur, cur_pitch,
        ref0, ref, refDirection,
        width, height,
        mv, sad,
        blocksX, blocksY,
        blockSize, overlap, step,
        coveredWidth, coveredHeight,
        planeScaleX, planeScaleY,
        thsad, disableMask,
        windowRamp,
        0, 0, 0,
        globalX, globalY,
        refs, pel, subpelInterp);
}

static RGY_ERR launchNVEncDegrainCompensateOverlapPlaneRampImpl(
    uint8_t *dst, const int dstPitch, const int pixelBytes,
    const uint8_t *cur, const int curPitch,
    const uint8_t *ref0, const uint8_t *ref,
    const int refDirection, const int width, const int height,
    const CUMemBuf &mv, const CUMemBuf &sad,
    const RGYDegrainBlockLayout &layout,
    const int coveredWidth, const int coveredHeight,
    const int planeScaleX, const int planeScaleY,
    const uint32_t thsad, const uint32_t disableMask,
    const CUMemBuf &windowRamp,
    const int refs, const int pel, const int subpelInterp, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
    if (pixelBytes > 1) {
        kernel_degrain_compensate_overlap_plane_ramp_cuda<uint16_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<uint16_t *>(dst), dstPitch,
            cur, curPitch, ref0, ref, refDirection,
            width, height,
            reinterpret_cast<const RGYDegrainMV *>(mv.ptr),
            reinterpret_cast<const RGYDegrainSAD *>(sad.ptr),
            layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
            coveredWidth, coveredHeight, planeScaleX, planeScaleY,
            thsad, disableMask,
            reinterpret_cast<const float *>(windowRamp.ptr),
            refs, pel, subpelInterp);
    } else {
        kernel_degrain_compensate_overlap_plane_ramp_cuda<uint8_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<uint8_t *>(dst), dstPitch,
            cur, curPitch, ref0, ref, refDirection,
            width, height,
            reinterpret_cast<const RGYDegrainMV *>(mv.ptr),
            reinterpret_cast<const RGYDegrainSAD *>(sad.ptr),
            layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
            coveredWidth, coveredHeight, planeScaleX, planeScaleY,
            thsad, disableMask,
            reinterpret_cast<const float *>(windowRamp.ptr),
            refs, pel, subpelInterp);
    }
    return err_to_rgy(cudaGetLastError());
}

template<typename TypePixel>
static __global__ void kernel_degrain_degrain_overlap_plane_cuda(
    TypePixel *dst,
    const int dst_pitch,
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *refBackward1,
    const uint8_t *refForward1,
    const uint8_t *refBackward2,
    const uint8_t *refForward2,
    const uint8_t *refBackward3,
    const uint8_t *refForward3,
    const uint8_t *refBackward4,
    const uint8_t *refForward4,
    const uint8_t *refBackward5,
    const uint8_t *refForward5,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const RGYDegrainSAD *sad,
    const float *temporalMixPrior,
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
    const int refs,
    const int pel,
    const int subpelInterp) {
    const int x = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int y = (int)blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const int dstPitch = dst_pitch / (int)sizeof(TypePixel);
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
        dst[y * dstPitch + x] = degrainClampPixel<TypePixel>(fallback);
        return;
    }

    const int planeBlockSizeX = max(degrainRenderScaleFloor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(degrainRenderScaleFloor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(degrainRenderScaleFloor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(degrainRenderScaleFloor(renderOverlap, scaleY), 0);
    const int planeStepX = max(degrainRenderScaleFloor(renderStep, scaleX), 1);
    const int planeStepY = max(degrainRenderScaleFloor(renderStep, scaleY), 1);
    const int primaryBlockX = min(x / planeStepX, renderBlocksX - 1);
    const int primaryBlockY = min(y / planeStepY, renderBlocksY - 1);
    const int usePrevBlockX = planeOverlapX > 0 && primaryBlockX > 0 && x < degrainBlockOrigin(primaryBlockX, planeStepX) + planeOverlapX;
    const int usePrevBlockY = planeOverlapY > 0 && primaryBlockY > 0 && y < degrainBlockOrigin(primaryBlockY, planeStepY) + planeOverlapY;
    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;

    RGYDegrainWindowAccum sampleSum = degrainWindowAccumZero();
    RGYDegrainWindowAccum weightSum = degrainWindowAccumZero();
    int sampleCount = 0;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int baseY = degrainBlockOrigin(blockY, planeStepY);
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int baseX = degrainBlockOrigin(blockX, planeStepX);
            const int localX = x - baseX;
            const int localY = y - baseY;
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY) {
                continue;
            }
            const float windowWeight = degrainWindowFactorRect2d(
                x, y,
                baseX, baseY,
                planeBlockSizeX, planeBlockSizeY,
                planeOverlapX, planeOverlapY,
                blockX, blockY,
                renderBlocksX, renderBlocksY);

            const int block = blockY * renderBlocksX + blockX;
            int sample = degrainPixelLoad<TypePixel>(cur, cur_pitch, width, height, x, y);
            sample = degrainDegrainBlockSample<TypePixel>(
                cur, cur_pitch,
                refBackward1, refForward1,
                refBackward2, refForward2,
                refBackward3, refForward3,
                refBackward4, refForward4,
                refBackward5, refForward5,
                width, height,
                mv, sad,
                block, thsad,
                disableMask,
                temporalMixPrior,
                planeScaleX, planeScaleY,
                x, y,
                refs, pel, subpelInterp);
            degrainAccumulateWindowedSample(&sampleSum, &weightSum, sample, windowWeight);
            sampleCount++;
        }
    }

    const int result = (sampleCount > 0) ? degrainFinalizeWindowedSample(sampleSum, weightSum, fallback) : fallback;
    dst[y * dstPitch + x] = degrainClampPixel<TypePixel>(result);
}

template<typename TypePixel, int refs>
__device__ __forceinline__ void degrainDegrainOverlapPlanePreweightedRampGeneric(
    TypePixel *dst,
    const int dst_pitch,
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *refBackward1,
    const uint8_t *refForward1,
    const uint8_t *refBackward2,
    const uint8_t *refForward2,
    const uint8_t *refBackward3,
    const uint8_t *refForward3,
    const uint8_t *refBackward4,
    const uint8_t *refForward4,
    const uint8_t *refBackward5,
    const uint8_t *refForward5,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const float *windowRamp,
    const float *temporalMixPlan,
    const int originX,
    const int originY,
    const int compactTopLeftBorder,
    const int globalX,
    const int globalY,
    const int pel,
    const int subpelInterp) {
    int x = originX + globalX;
    int y = originY + globalY;
    if (compactTopLeftBorder) {
        if (originX <= 0 || originY <= 0) {
            return;
        }
        const int compactScaleX = degrainPlaneScaleX(planeScaleX);
        const int compactScaleY = degrainPlaneScaleY(planeScaleY);
        const int compactStep = degrainRenderConstStep(step);
        const int compactBlocksX = degrainRenderConstBlocksX(blocksX);
        const int compactBlocksY = degrainRenderConstBlocksY(blocksY);
        const int compactPlaneStepX = max(degrainRenderScaleFloor(compactStep, compactScaleX), 1);
        const int compactPlaneStepY = max(degrainRenderScaleFloor(compactStep, compactScaleY), 1);
        const int interiorEndX = min(width, compactBlocksX * compactPlaneStepX);
        const int interiorEndY = min(height, compactBlocksY * compactPlaneStepY);
        const int lowerHeight = max(height - originY, 0);
        const int rightBorderWidth = max(width - interiorEndX, 0);
        const int bottomBorderWidth = max(interiorEndX - originX, 0);
        const int borderIndex = globalX;
        const int topBorderPixels = width * originY;
        const int leftBorderPixels = originX * lowerHeight;
        const int rightBorderPixels = rightBorderWidth * lowerHeight;
        if (borderIndex < topBorderPixels) {
            x = borderIndex % width;
            y = borderIndex / width;
        } else if (borderIndex < topBorderPixels + leftBorderPixels) {
            const int leftBorderIndex = borderIndex - topBorderPixels;
            x = leftBorderIndex % originX;
            y = originY + leftBorderIndex / originX;
        } else if (borderIndex < topBorderPixels + leftBorderPixels + rightBorderPixels) {
            const int rightBorderIndex = borderIndex - topBorderPixels - leftBorderPixels;
            x = interiorEndX + rightBorderIndex % rightBorderWidth;
            y = originY + rightBorderIndex / rightBorderWidth;
        } else {
            const int bottomBorderIndex = borderIndex - topBorderPixels - leftBorderPixels - rightBorderPixels;
            if (bottomBorderWidth <= 0) {
                return;
            }
            x = originX + bottomBorderIndex % bottomBorderWidth;
            y = interiorEndY + bottomBorderIndex / bottomBorderWidth;
        }
    }
    if (x >= width || y >= height) {
        return;
    }

    const int dstPitch = dst_pitch / (int)sizeof(TypePixel);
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
        dst[y * dstPitch + x] = degrainClampPixel<TypePixel>(fallback);
        return;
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
    const float wx[2] = { 1.0f - wxPrev, wxPrev };
    const float wy[2] = { 1.0f - wyPrev, wyPrev };

    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int localXs[2] = { primaryLocalX, primaryLocalX + planeStepX };
    const int localYs[2] = { primaryLocalY, primaryLocalY + planeStepY };
    const int blockRows[2] = { primaryBlock, primaryBlock - renderBlocksX };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;

    float sampleSum = 0.0f;
    float weightSum = 0.0f;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int localY = localYs[byIndex];
        const int blockRow = blockRows[byIndex];
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int localX = localXs[bxIndex];
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY
                || blockX < 0 || blockX >= renderBlocksX || blockY < 0 || blockY >= renderBlocksY) {
                continue;
            }
            const int block = blockRow - bxIndex;
            const int sample = degrainApplyTemporalMixPlanSamePitch<TypePixel, refs>(
                fallback, cur_pitch,
                refBackward1, refForward1,
                refBackward2, refForward2,
                refBackward3, refForward3,
                refBackward4, refForward4,
                refBackward5, refForward5,
                width, height,
                mv, block, temporalMixPlan,
                planeScaleX, planeScaleY,
                x, y,
                pel, subpelInterp);
            degrainAccumulateWeightedSampleFp32(&sampleSum, &weightSum, sample, wx[bxIndex] * wy[byIndex]);
        }
    }

    const int result = degrainFinalizeWeightedSampleFp32(sampleSum, weightSum, fallback);
    dst[y * dstPitch + x] = degrainClampPixel<TypePixel>(result);
}

template<typename TypePixel, int refs>
static __global__ void kernel_degrain_degrain_overlap_plane_preweighted_ramp_cuda(
    TypePixel *dst,
    const int dst_pitch,
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *refBackward1,
    const uint8_t *refForward1,
    const uint8_t *refBackward2,
    const uint8_t *refForward2,
    const uint8_t *refBackward3,
    const uint8_t *refForward3,
    const uint8_t *refBackward4,
    const uint8_t *refForward4,
    const uint8_t *refBackward5,
    const uint8_t *refForward5,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const float *windowRamp,
    const float *temporalMixPlan,
    const int pel,
    const int subpelInterp) {
    const int globalX = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int globalY = (int)blockIdx.y * blockDim.y + threadIdx.y;
    degrainDegrainOverlapPlanePreweightedRampGeneric<TypePixel, refs>(
        dst, dst_pitch,
        cur, cur_pitch,
        refBackward1, refForward1,
        refBackward2, refForward2,
        refBackward3, refForward3,
        refBackward4, refForward4,
        refBackward5, refForward5,
        width, height,
        mv,
        blocksX, blocksY,
        blockSize, overlap, step,
        coveredWidth, coveredHeight,
        planeScaleX, planeScaleY,
        windowRamp, temporalMixPlan,
        0, 0, 0,
        globalX, globalY,
        pel, subpelInterp);
}

static RGY_ERR launchNVEncDegrainDegrainOverlapPlaneImpl(
    uint8_t *dst, const int dstPitch, const int pixelBytes,
    const uint8_t *cur, const int curPitch,
    const uint8_t *refBackward1, const uint8_t *refForward1,
    const uint8_t *refBackward2, const uint8_t *refForward2,
    const uint8_t *refBackward3, const uint8_t *refForward3,
    const uint8_t *refBackward4, const uint8_t *refForward4,
    const uint8_t *refBackward5, const uint8_t *refForward5,
    const int width, const int height,
    const CUMemBuf &mv, const CUMemBuf &sad, const CUMemBuf &temporalMixPrior,
    const RGYDegrainBlockLayout &layout,
    const int coveredWidth, const int coveredHeight,
    const int planeScaleX, const int planeScaleY,
    const uint32_t thsad, const uint32_t disableMask,
    const int refs, const int pel, const int subpelInterp, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
    if (pixelBytes > 1) {
        kernel_degrain_degrain_overlap_plane_cuda<uint16_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<uint16_t *>(dst), dstPitch,
            cur, curPitch,
            refBackward1, refForward1,
            refBackward2, refForward2,
            refBackward3, refForward3,
            refBackward4, refForward4,
            refBackward5, refForward5,
            width, height,
            reinterpret_cast<const RGYDegrainMV *>(mv.ptr),
            reinterpret_cast<const RGYDegrainSAD *>(sad.ptr),
            reinterpret_cast<const float *>(temporalMixPrior.ptr),
            layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
            coveredWidth, coveredHeight, planeScaleX, planeScaleY,
            thsad, disableMask, refs, pel, subpelInterp);
    } else {
        kernel_degrain_degrain_overlap_plane_cuda<uint8_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<uint8_t *>(dst), dstPitch,
            cur, curPitch,
            refBackward1, refForward1,
            refBackward2, refForward2,
            refBackward3, refForward3,
            refBackward4, refForward4,
            refBackward5, refForward5,
            width, height,
            reinterpret_cast<const RGYDegrainMV *>(mv.ptr),
            reinterpret_cast<const RGYDegrainSAD *>(sad.ptr),
            reinterpret_cast<const float *>(temporalMixPrior.ptr),
            layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
            coveredWidth, coveredHeight, planeScaleX, planeScaleY,
            thsad, disableMask, refs, pel, subpelInterp);
    }
    return err_to_rgy(cudaGetLastError());
}

static RGY_ERR launchNVEncDegrainDegrainOverlapPlanePreweightedRampImpl(
    uint8_t *dst, const int dstPitch, const int pixelBytes,
    const uint8_t *cur, const int curPitch,
    const uint8_t *refBackward1, const uint8_t *refForward1,
    const uint8_t *refBackward2, const uint8_t *refForward2,
    const uint8_t *refBackward3, const uint8_t *refForward3,
    const uint8_t *refBackward4, const uint8_t *refForward4,
    const uint8_t *refBackward5, const uint8_t *refForward5,
    const int width, const int height,
    const CUMemBuf &mv,
    const RGYDegrainBlockLayout &layout,
    const int coveredWidth, const int coveredHeight,
    const int planeScaleX, const int planeScaleY,
    const CUMemBuf &windowRamp, const CUMemBuf &temporalMixPlan,
    const int refs, const int pel, const int subpelInterp, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
#define LAUNCH_DEGRAIN_PREWEIGHTED_RAMP(TYPE, REFS) do { \
    kernel_degrain_degrain_overlap_plane_preweighted_ramp_cuda<TYPE, REFS><<<grid, block, 0, stream>>>( \
        reinterpret_cast<TYPE *>(dst), dstPitch, \
        cur, curPitch, \
        refBackward1, refForward1, \
        refBackward2, refForward2, \
        refBackward3, refForward3, \
        refBackward4, refForward4, \
        refBackward5, refForward5, \
        width, height, \
        reinterpret_cast<const RGYDegrainMV *>(mv.ptr), \
        layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step, \
        coveredWidth, coveredHeight, planeScaleX, planeScaleY, \
        reinterpret_cast<const float *>(windowRamp.ptr), \
        reinterpret_cast<const float *>(temporalMixPlan.ptr), \
        pel, subpelInterp); \
} while (0)
#define SWITCH_DEGRAIN_PREWEIGHTED_RAMP(TYPE) \
    switch (refs) { \
    case 2: LAUNCH_DEGRAIN_PREWEIGHTED_RAMP(TYPE, 2); break; \
    case 4: LAUNCH_DEGRAIN_PREWEIGHTED_RAMP(TYPE, 4); break; \
    case 6: LAUNCH_DEGRAIN_PREWEIGHTED_RAMP(TYPE, 6); break; \
    case 8: LAUNCH_DEGRAIN_PREWEIGHTED_RAMP(TYPE, 8); break; \
    case 10: LAUNCH_DEGRAIN_PREWEIGHTED_RAMP(TYPE, 10); break; \
    default: return RGY_ERR_UNSUPPORTED; \
    }
    if (pixelBytes > 1) {
        SWITCH_DEGRAIN_PREWEIGHTED_RAMP(uint16_t);
    } else {
        SWITCH_DEGRAIN_PREWEIGHTED_RAMP(uint8_t);
    }
#undef SWITCH_DEGRAIN_PREWEIGHTED_RAMP
#undef LAUNCH_DEGRAIN_PREWEIGHTED_RAMP
    return err_to_rgy(cudaGetLastError());
}

template<typename TypePixel, int refs, bool useMixPlan>
__device__ __forceinline__ void degrainDegrainOverlapPlaneRampGeneric(
    TypePixel *dst,
    const int dst_pitch,
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *refBackward1,
    const uint8_t *refForward1,
    const uint8_t *refBackward2,
    const uint8_t *refForward2,
    const uint8_t *refBackward3,
    const uint8_t *refForward3,
    const uint8_t *refBackward4,
    const uint8_t *refForward4,
    const uint8_t *refBackward5,
    const uint8_t *refForward5,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const float *windowRamp,
    const RGYDegrainSAD *sad,
    const float *temporalMixPrior,
    const uint32_t thsad,
    const uint32_t disableMask,
    const int originX,
    const int originY,
    const int compactTopLeftBorder,
    const int globalX,
    const int globalY,
    const int pel,
    const int subpelInterp,
    const float *mixPlan) {
    int x = originX + globalX;
    int y = originY + globalY;
    if (compactTopLeftBorder) {
        if (originX <= 0 || originY <= 0) {
            return;
        }
        const int compactScaleX = degrainPlaneScaleX(planeScaleX);
        const int compactScaleY = degrainPlaneScaleY(planeScaleY);
        const int compactStep = degrainRenderConstStep(step);
        const int compactBlocksX = degrainRenderConstBlocksX(blocksX);
        const int compactBlocksY = degrainRenderConstBlocksY(blocksY);
        const int compactPlaneStepX = max(degrainRenderScaleFloor(compactStep, compactScaleX), 1);
        const int compactPlaneStepY = max(degrainRenderScaleFloor(compactStep, compactScaleY), 1);
        const int interiorEndX = min(width, compactBlocksX * compactPlaneStepX);
        const int interiorEndY = min(height, compactBlocksY * compactPlaneStepY);
        const int lowerHeight = max(height - originY, 0);
        const int rightBorderWidth = max(width - interiorEndX, 0);
        const int bottomBorderWidth = max(interiorEndX - originX, 0);
        const int borderIndex = globalX;
        const int topBorderPixels = width * originY;
        const int leftBorderPixels = originX * lowerHeight;
        const int rightBorderPixels = rightBorderWidth * lowerHeight;
        if (borderIndex < topBorderPixels) {
            x = borderIndex % width;
            y = borderIndex / width;
        } else if (borderIndex < topBorderPixels + leftBorderPixels) {
            const int leftBorderIndex = borderIndex - topBorderPixels;
            x = leftBorderIndex % originX;
            y = originY + leftBorderIndex / originX;
        } else if (borderIndex < topBorderPixels + leftBorderPixels + rightBorderPixels) {
            const int rightBorderIndex = borderIndex - topBorderPixels - leftBorderPixels;
            x = interiorEndX + rightBorderIndex % rightBorderWidth;
            y = originY + rightBorderIndex / rightBorderWidth;
        } else {
            const int bottomBorderIndex = borderIndex - topBorderPixels - leftBorderPixels - rightBorderPixels;
            if (bottomBorderWidth <= 0) {
                return;
            }
            x = originX + bottomBorderIndex % bottomBorderWidth;
            y = interiorEndY + bottomBorderIndex / bottomBorderWidth;
        }
    }
    if (x >= width || y >= height) {
        return;
    }

    const int dstPitch = dst_pitch / (int)sizeof(TypePixel);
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
        dst[y * dstPitch + x] = degrainClampPixel<TypePixel>(fallback);
        return;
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
    const float wx[2] = { 1.0f - wxPrev, wxPrev };
    const float wy[2] = { 1.0f - wyPrev, wyPrev };

    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int localXs[2] = { primaryLocalX, primaryLocalX + planeStepX };
    const int localYs[2] = { primaryLocalY, primaryLocalY + planeStepY };
    const int blockRows[2] = { primaryBlock, primaryBlock - renderBlocksX };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;

    float sampleSum = 0.0f;
    float weightSum = 0.0f;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int localY = localYs[byIndex];
        const int blockRow = blockRows[byIndex];
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int localX = localXs[bxIndex];
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY
                || blockX < 0 || blockX >= renderBlocksX || blockY < 0 || blockY >= renderBlocksY) {
                continue;
            }
            const int block = blockRow - bxIndex;
            // 参照の合成順と整数丸めは旧経路のまま、ブロック単位の重みだけ前計算する。
            const int sample = useMixPlan
                ? degrainApplyTemporalMixPlanSamePitch<TypePixel, refs>(
                    fallback, cur_pitch,
                    refBackward1, refForward1,
                    refBackward2, refForward2,
                    refBackward3, refForward3,
                    refBackward4, refForward4,
                    refBackward5, refForward5,
                    width, height,
                    mv, block, mixPlan,
                    planeScaleX, planeScaleY,
                    x, y, pel, subpelInterp)
                : degrainDegrainBlockSample<TypePixel>(
                    cur, cur_pitch,
                    refBackward1, refForward1,
                    refBackward2, refForward2,
                    refBackward3, refForward3,
                    refBackward4, refForward4,
                    refBackward5, refForward5,
                    width, height,
                    mv, sad, block, thsad, disableMask,
                    temporalMixPrior,
                    planeScaleX, planeScaleY,
                    x, y,
                    refs, pel, subpelInterp);
            degrainAccumulateWeightedSampleFp32(&sampleSum, &weightSum, sample, wx[bxIndex] * wy[byIndex]);
        }
    }

    const int result = degrainFinalizeWeightedSampleFp32(sampleSum, weightSum, fallback);
    dst[y * dstPitch + x] = degrainClampPixel<TypePixel>(result);
}

// 行内に収まる4画素は、ポインタが整列している場合にまとめて読み書きする。
__device__ __forceinline__ uint32_t degrainLoadFourU8(const uint8_t *src) {
    if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
        return *reinterpret_cast<const uint32_t *>(src);
    }
    return (uint32_t)src[0] | ((uint32_t)src[1] << 8)
        | ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
}

__device__ __forceinline__ void degrainDegrainOverlapPlaneRampFixedU8x4(
    uint8_t *dst, const int dstPitch,
    const uint8_t *cur, const int pitch,
    const uint8_t *refBackward, const uint8_t *refForward,
    const int width, const int height, const int x, const int y,
    const RGYDegrainMV *mv, const int blocksX, const int blocksY,
    const float *windowRamp, const float *mixPlan) {
    constexpr int step = 16;
    constexpr int refs = 2;
    // 4x16スレッド(16x16出力タイル)は最大4重複ブロックを共有するため、
    // mixPlan / MV / windowRamp をブロックで1回だけ共有メモリへキャッシュし、
    // 全有効重複ブロックの重みとMVが一致する場合は単一ブロック評価へ畳み込む (出力完全一致)。
    struct DegrainRampBlockPlan {
        float srcW;
        float refW[2];
        int dx[2];
        int dy[2];
    };
    __shared__ DegrainRampBlockPlan sPlan[4];
    __shared__ float sRampX[16];
    __shared__ float sRampY[16];

    const int primaryX = (int)blockIdx.x;
    const int primaryY = (int)blockIdx.y;
    const bool usePrevX = primaryX > 0;
    const bool usePrevY = primaryY > 0;
    const int cntX = usePrevX ? 2 : 1;
    const int cntY = usePrevY ? 2 : 1;
    const int lid = (int)threadIdx.y * 4 + (int)threadIdx.x;

    if (lid < 4) {
        const int bx = lid & 1;
        const int by = lid >> 1;
        DegrainRampBlockPlan bp = {};
        if (bx < cntX && by < cntY) {
            const int block = (primaryY - by) * blocksX + (primaryX - bx);
            const int planOffset = degrainTemporalMixPlanOffset(block, refs);
            bp.srcW = degrainTemporalMixPlanSrc(mixPlan, planOffset);
            bp.refW[0] = degrainTemporalMixPlanRef(mixPlan, planOffset, 0);
            bp.refW[1] = degrainTemporalMixPlanRef(mixPlan, planOffset, 1);
            if (bp.refW[0] > 0.0f) {
                const auto m0 = mv[degrainRefIndex(block, 0, refs)];
                bp.dx[0] = (int)m0.dx;
                bp.dy[0] = (int)m0.dy;
            }
            if (bp.refW[1] > 0.0f) {
                const auto m1 = mv[degrainRefIndex(block, 1, refs)];
                bp.dx[1] = (int)m1.dx;
                bp.dy[1] = (int)m1.dy;
            }
        }
        sPlan[lid] = bp;
    }
    if (lid < 16) {
        sRampX[lid] = windowRamp[lid];
        sRampY[lid] = windowRamp[step + lid];
    }
    __syncthreads();

    const DegrainRampBlockPlan p0 = sPlan[0];
    bool allSame = true;
    auto planEqual = [](const DegrainRampBlockPlan &a, const DegrainRampBlockPlan &b) {
        return a.srcW == b.srcW
            && a.refW[0] == b.refW[0] && a.refW[1] == b.refW[1]
            && a.dx[0] == b.dx[0] && a.dy[0] == b.dy[0]
            && a.dx[1] == b.dx[1] && a.dy[1] == b.dy[1];
    };
    if (usePrevX && !planEqual(sPlan[1], p0)) allSame = false;
    if (usePrevY && !planEqual(sPlan[2], p0)) allSame = false;
    if (usePrevX && usePrevY && !planEqual(sPlan[3], p0)) allSame = false;

    const uint32_t src = degrainLoadFourU8(cur + y * pitch + x);
    int srcSample[4];
    #pragma unroll
    for (int px = 0; px < 4; ++px) {
        srcSample[px] = (int)((src >> (px * 8)) & 0xffu);
    }

    auto evalBlock = [&](const DegrainRampBlockPlan &bp, int outSample[4]) {
        float value[4];
        #pragma unroll
        for (int px = 0; px < 4; ++px) {
            value[px] = (float)srcSample[px] * bp.srcW;
        }
        #pragma unroll
        for (int refDirection = 0; refDirection < refs; ++refDirection) {
            const float refWeight = bp.refW[refDirection];
            if (refWeight <= 0.0f) continue;
            const auto *ref = refDirection == 0 ? refBackward : refForward;
            const int refX = x + bp.dx[refDirection];
            const int refY = degrainMirrorCoord(y + bp.dy[refDirection], height);
            const auto *refRow = ref + refY * pitch;
            const bool rowInBounds = refX >= 0 && refX <= width - 4;
            #pragma unroll
            for (int px = 0; px < 4; ++px) {
                const int sampleX = rowInBounds ? refX + px : degrainMirrorCoord(refX + px, width);
                value[px] = __fmaf_rn((float)refRow[sampleX], refWeight, value[px]);
            }
        }
        #pragma unroll
        for (int px = 0; px < 4; ++px) {
            outSample[px] = degrainClampPixel<uint8_t>(degrainRoundFloatToInt(value[px]));
        }
    };

    uint32_t packed = 0;
    if (allSame) {
        int outSample[4];
        evalBlock(p0, outSample);
        #pragma unroll
        for (int px = 0; px < 4; ++px) {
            packed |= (uint32_t)outSample[px] << (px * 8);
        }
    } else {
        const int localX = (int)threadIdx.x * 4;
        const int localY = (int)threadIdx.y;
        const float wyPrev = usePrevY ? sRampY[localY] : 0.0f;
        float wxPrev[4];
        float sampleSum[4] = {};
        float weightSum[4] = {};
        #pragma unroll
        for (int px = 0; px < 4; ++px) {
            wxPrev[px] = usePrevX ? sRampX[localX + px] : 0.0f;
        }
        for (int by = 0; by < cntY; ++by) {
            const float wy = by == 0 ? 1.0f - wyPrev : wyPrev;
            for (int bx = 0; bx < cntX; ++bx) {
                int blkSample[4];
                evalBlock(sPlan[by * 2 + bx], blkSample);
                #pragma unroll
                for (int px = 0; px < 4; ++px) {
                    const float wx = bx == 0 ? 1.0f - wxPrev[px] : wxPrev[px];
                    degrainAccumulateWeightedSampleFp32(&sampleSum[px], &weightSum[px], blkSample[px], wx * wy);
                }
            }
        }
        #pragma unroll
        for (int px = 0; px < 4; ++px) {
            const int result = degrainFinalizeWeightedSampleFp32(sampleSum[px], weightSum[px], srcSample[px]);
            packed |= (uint32_t)degrainClampPixel<uint8_t>(result) << (px * 8);
        }
    }
    auto *dstRow = dst + y * dstPitch + x;
    if ((reinterpret_cast<uintptr_t>(dstRow) & 3u) == 0u) {
        *reinterpret_cast<uint32_t *>(dstRow) = packed;
    } else {
        #pragma unroll
        for (int px = 0; px < 4; ++px) {
            dstRow[px] = (uint8_t)(packed >> (px * 8));
        }
    }
}

template<typename TypePixel, int refs, bool useMixPlan, bool fixedLayout = false>
static __global__ void kernel_degrain_degrain_overlap_plane_ramp_cuda(
    TypePixel *dst,
    const int dst_pitch,
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *refBackward1,
    const uint8_t *refForward1,
    const uint8_t *refBackward2,
    const uint8_t *refForward2,
    const uint8_t *refBackward3,
    const uint8_t *refForward3,
    const uint8_t *refBackward4,
    const uint8_t *refForward4,
    const uint8_t *refBackward5,
    const uint8_t *refForward5,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const float *windowRamp,
    const RGYDegrainSAD *sad,
    const float *temporalMixPrior,
    const uint32_t thsad,
    const uint32_t disableMask,
    const int pel,
    const int subpelInterp,
    const float *mixPlan) {
    constexpr bool useFourPixels = fixedLayout && sizeof(TypePixel) == 1 && refs == 2 && useMixPlan;
    constexpr int pixelsPerThread = useFourPixels ? 4 : 1;
    const int globalX = ((int)blockIdx.x * blockDim.x + threadIdx.x) * pixelsPerThread;
    const int globalY = (int)blockIdx.y * blockDim.y + threadIdx.y;
    if constexpr (useFourPixels) {
        // ブロック内で均一な条件で分岐し、__syncthreads() に全64スレッドが必ず到達するようにする。
        const bool fullTile = ((int)blockIdx.x < blocksX) && ((int)blockIdx.y < blocksY)
            && (((int)blockIdx.x * 16 + 16) <= min(width, coveredWidth))
            && (((int)blockIdx.y * 16 + 16) <= min(height, coveredHeight))
            && blocksX > 0 && blocksY > 0;
        if (fullTile) {
            degrainDegrainOverlapPlaneRampFixedU8x4(reinterpret_cast<uint8_t *>(dst), dst_pitch, cur, cur_pitch,
                refBackward1, refForward1, width, height, globalX, globalY, mv, blocksX, blocksY, windowRamp, mixPlan);
            return;
        }
        if (globalX >= width || globalY >= height) return;
    }
    // 右端や合成範囲外のグループは画素ごとに従来の処理を行う。
    #pragma unroll 1
    for (int px = 0; px < pixelsPerThread; ++px) {
        degrainDegrainOverlapPlaneRampGeneric<TypePixel, refs, useMixPlan>(
            dst, dst_pitch,
            cur, cur_pitch,
            refBackward1, refForward1,
            refBackward2, refForward2,
            refBackward3, refForward3,
            refBackward4, refForward4,
            refBackward5, refForward5,
            width, height,
            mv,
            blocksX, blocksY,
            fixedLayout ? 32 : blockSize, fixedLayout ? 16 : overlap, fixedLayout ? 16 : step,
            coveredWidth, coveredHeight,
            fixedLayout ? 1 : planeScaleX, fixedLayout ? 1 : planeScaleY,
            windowRamp, sad, temporalMixPrior, thsad, disableMask,
            0, 0, 0,
            globalX + px, globalY,
            fixedLayout ? 1 : pel, subpelInterp, mixPlan);
    }
}

static RGY_ERR launchNVEncDegrainDegrainOverlapPlaneRampImpl(
    uint8_t *dst, const int dstPitch, const int pixelBytes,
    const uint8_t *cur, const int curPitch,
    const uint8_t *refBackward1, const uint8_t *refForward1,
    const uint8_t *refBackward2, const uint8_t *refForward2,
    const uint8_t *refBackward3, const uint8_t *refForward3,
    const uint8_t *refBackward4, const uint8_t *refForward4,
    const uint8_t *refBackward5, const uint8_t *refForward5,
    const int width, const int height,
    const CUMemBuf &mv, const CUMemBuf &sad, const CUMemBuf &temporalMixPrior,
    const RGYDegrainBlockLayout &layout,
    const int coveredWidth, const int coveredHeight,
    const int planeScaleX, const int planeScaleY,
    const CUMemBuf &windowRamp, const CUMemBuf *mixPlan,
    const uint32_t thsad, const uint32_t disableMask,
    const int refs, const int pel, const int subpelInterp, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
    // カーネル側のuseFourPixelsと同じ条件のときだけ、1スレッド4画素のgridにする。
    const dim3 block4(4, 16);
    const dim3 grid4(divCeil(width, (int)block4.x * 4), divCeil(height, (int)block4.y));
#define LAUNCH_DEGRAIN_RAMP(TYPE, REFS, USE_PLAN, FIXED_LAYOUT) do { \
    kernel_degrain_degrain_overlap_plane_ramp_cuda<TYPE, REFS, USE_PLAN, FIXED_LAYOUT><<<FIXED_LAYOUT ? grid4 : grid, FIXED_LAYOUT ? block4 : block, 0, stream>>>( \
        reinterpret_cast<TYPE *>(dst), dstPitch, \
        cur, curPitch, \
        refBackward1, refForward1, \
        refBackward2, refForward2, \
        refBackward3, refForward3, \
        refBackward4, refForward4, \
        refBackward5, refForward5, \
        width, height, \
        reinterpret_cast<const RGYDegrainMV *>(mv.ptr), \
        layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step, \
        coveredWidth, coveredHeight, planeScaleX, planeScaleY, \
        reinterpret_cast<const float *>(windowRamp.ptr), \
        reinterpret_cast<const RGYDegrainSAD *>(sad.ptr), \
        reinterpret_cast<const float *>(temporalMixPrior.ptr), \
        thsad, disableMask, \
        pel, subpelInterp, mixPlan ? reinterpret_cast<const float *>(mixPlan->ptr) : nullptr); \
} while (0)
#define SWITCH_DEGRAIN_RAMP(TYPE, USE_PLAN) \
    switch (refs) { \
    case 2: LAUNCH_DEGRAIN_RAMP(TYPE, 2, USE_PLAN, false); break; \
    case 4: LAUNCH_DEGRAIN_RAMP(TYPE, 4, USE_PLAN, false); break; \
    case 6: LAUNCH_DEGRAIN_RAMP(TYPE, 6, USE_PLAN, false); break; \
    case 8: LAUNCH_DEGRAIN_RAMP(TYPE, 8, USE_PLAN, false); break; \
    case 10: LAUNCH_DEGRAIN_RAMP(TYPE, 10, USE_PLAN, false); break; \
    default: return RGY_ERR_UNSUPPORTED; \
    }
    // 既定KFMの輝度だけを特殊化し、幾何とpelを定数伝播させる。
    if (pixelBytes == 1 && refs == 2 && mixPlan && pel == 1
        && layout.blockSize == 32 && layout.overlap == 16 && layout.step == 16
        && planeScaleX == 1 && planeScaleY == 1) {
        LAUNCH_DEGRAIN_RAMP(uint8_t, 2, true, true);
        return err_to_rgy(cudaGetLastError());
    }
    if (pixelBytes > 1) {
        if (mixPlan) {
            SWITCH_DEGRAIN_RAMP(uint16_t, true);
        } else {
            SWITCH_DEGRAIN_RAMP(uint16_t, false);
        }
    } else {
        if (mixPlan) {
            SWITCH_DEGRAIN_RAMP(uint8_t, true);
        } else {
            SWITCH_DEGRAIN_RAMP(uint8_t, false);
        }
    }
#undef SWITCH_DEGRAIN_RAMP
#undef LAUNCH_DEGRAIN_RAMP
    return err_to_rgy(cudaGetLastError());
}

template<typename TypePixel>
static __global__ void kernel_degrain_pixel_trace_cuda(
    const uint8_t *cur,
    const int cur_pitch,
    const uint8_t *refBackward1,
    const uint8_t *refForward1,
    const uint8_t *refBackward2,
    const uint8_t *refForward2,
    const uint8_t *refBackward3,
    const uint8_t *refForward3,
    const uint8_t *refBackward4,
    const uint8_t *refForward4,
    const uint8_t *refBackward5,
    const uint8_t *refForward5,
    const int width,
    const int height,
    const RGYDegrainMV *mv,
    const RGYDegrainSAD *sad,
    const float *temporalMixPrior,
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
    const int targetX,
    const int targetY,
    int *trace,
    const int refs,
    const int pel,
    const int subpelInterp) {
    const int x = degrainClampInt(targetX, 0, max(width - 1, 0));
    const int y = degrainClampInt(targetY, 0, max(height - 1, 0));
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
    const int covered = degrainIsCoveredPixel(x, y, renderCoveredWidth, renderCoveredHeight);

    const int planeBlockSizeX = max(degrainRenderScaleFloor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(degrainRenderScaleFloor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(degrainRenderScaleFloor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(degrainRenderScaleFloor(renderOverlap, scaleY), 0);
    const int planeStepX = max(degrainRenderScaleFloor(renderStep, scaleX), 1);
    const int planeStepY = max(degrainRenderScaleFloor(renderStep, scaleY), 1);
    const int primaryBlockX = min(x / planeStepX, renderBlocksX - 1);
    const int primaryBlockY = min(y / planeStepY, renderBlocksY - 1);
    const int usePrevBlockX = planeOverlapX > 0 && primaryBlockX > 0 && x < degrainBlockOrigin(primaryBlockX, planeStepX) + planeOverlapX;
    const int usePrevBlockY = planeOverlapY > 0 && primaryBlockY > 0 && y < degrainBlockOrigin(primaryBlockY, planeStepY) + planeOverlapY;
    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;

    RGYDegrainWindowAccum sampleSum = degrainWindowAccumZero();
    RGYDegrainWindowAccum weightSum = degrainWindowAccumZero();
    int sampleCount = 0;
    int record = 0;
    for (int i = 0; i < 256; i++) {
        trace[i] = 0;
    }

    if (covered) {
        for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
            const int blockY = blockYs[byIndex];
            const int baseY = degrainBlockOrigin(blockY, planeStepY);
            for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
                const int blockX = blockXs[bxIndex];
                const int baseX = degrainBlockOrigin(blockX, planeStepX);
                const int localX = x - baseX;
                const int localY = y - baseY;
                if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY) {
                    continue;
                }
                const float windowWeight = degrainWindowFactorRect2d(
                    x, y,
                    baseX, baseY,
                    planeBlockSizeX, planeBlockSizeY,
                    planeOverlapX, planeOverlapY,
                    blockX, blockY,
                    renderBlocksX, renderBlocksY);

                const int block = blockY * renderBlocksX + blockX;
                const int srcSample = fallback;
                const float sourceConfidenceRaw = degrainTemporalMixPriorCenter(temporalMixPrior);
                float referenceConfidenceRaw[RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS];
                int referenceSample[RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS];
                int referenceValid[RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS];
                float confidenceTotal = sourceConfidenceRaw;
                for (int referenceDirection = 0; referenceDirection < refs; referenceDirection++) {
                    const float temporalMixPriorRef = degrainTemporalMixPriorRef(temporalMixPrior, referenceDirection);
                    referenceValid[referenceDirection] = degrainReferenceIsValid(mv, sad, block, referenceDirection, thsad, degrainRefDirectionDisabled(disableMask, referenceDirection), refs);
                    referenceConfidenceRaw[referenceDirection] = degrainReferenceMixAffinity(mv, sad, block, referenceDirection, thsad, degrainRefDirectionDisabled(disableMask, referenceDirection), refs) * temporalMixPriorRef;
                    confidenceTotal += referenceConfidenceRaw[referenceDirection];
                    referenceSample[referenceDirection] = 0;
                }
                const float invTotal = (confidenceTotal > 0.0f) ? (1.0f / confidenceTotal) : 0.0f;
                float mixedValue = (float)srcSample * (sourceConfidenceRaw * invTotal);
                float referenceMixTotal = 0.0f;
                float referenceMixNorm[RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS];
                for (int referenceDirection = 0; referenceDirection < refs; referenceDirection++) {
                    referenceMixNorm[referenceDirection] = (referenceConfidenceRaw[referenceDirection] > 0.0f) ? (referenceConfidenceRaw[referenceDirection] * invTotal) : 0.0f;
                    referenceMixTotal += referenceMixNorm[referenceDirection];
                    if (referenceMixNorm[referenceDirection] <= 0.0f) {
                        continue;
                    }
                    const uint8_t *referencePlane = degrainRefPlanePtrSamePitch(
                        refBackward1, refForward1,
                        refBackward2, refForward2,
                        refBackward3, refForward3,
                        refBackward4, refForward4,
                        refBackward5, refForward5,
                        referenceDirection);
                    referenceSample[referenceDirection] = degrainCompensatedSample<TypePixel>(referencePlane, cur_pitch, width, height, mv, block, referenceDirection, planeScaleX, planeScaleY, x, y, refs, pel, subpelInterp);
                    mixedValue = __fmaf_rn((float)referenceSample[referenceDirection], referenceMixNorm[referenceDirection], mixedValue);
                }
                const float sourceMixNorm = sourceConfidenceRaw * invTotal;
                const int sample = degrainClampPixel<TypePixel>(degrainRoundFloatToInt(mixedValue));
                const int contribution = degrainWindowedSampleContribution(sample, windowWeight);
                degrainAccumulateWindowedSample(&sampleSum, &weightSum, sample, windowWeight);
                sampleCount++;

                if (record < 4) {
                    const int out = 32 + record * 48;
                    trace[out + 0] = blockX;
                    trace[out + 1] = blockY;
                    trace[out + 2] = block;
                    trace[out + 3] = baseX;
                    trace[out + 4] = baseY;
                    trace[out + 5] = x - baseX;
                    trace[out + 6] = y - baseY;
                    trace[out + 7] = degrainTraceFloatToQ8(windowWeight);
                    trace[out + 8] = srcSample;
                    trace[out + 9] = sample;
                    trace[out + 10] = contribution;
                    trace[out + 11] = degrainTraceFloatToQ8(sourceMixNorm);
                    trace[out + 12] = degrainTraceFloatToQ8(referenceMixTotal);
                    trace[out + 13] = degrainTraceFloatToQ8(confidenceTotal);
                    trace[out + 14] = degrainTraceFloatToQ8(degrainTemporalMixPriorCenter(temporalMixPrior));
                    for (int refDirection = 0; refDirection < min(refs, 4); refDirection++) {
                        const int traceOffset = out + 15 + refDirection * 6;
                        const int motionIndex = degrainRefIndex(block, refDirection, refs);
                        trace[traceOffset + 0] = degrainTraceFloatToQ8(referenceMixNorm[refDirection]);
                        trace[traceOffset + 1] = referenceSample[refDirection];
                        trace[traceOffset + 2] = (int)mv[motionIndex].dx;
                        trace[traceOffset + 3] = (int)mv[motionIndex].dy;
                        trace[traceOffset + 4] = (int)sad[motionIndex].sad;
                        trace[traceOffset + 5] = referenceValid[refDirection];
                    }
                    record++;
                }
            }
        }
    }

    const int result = (covered && sampleCount > 0) ? degrainFinalizeWindowedSample(sampleSum, weightSum, fallback) : fallback;
    trace[0] = 0x4d435054;
    trace[1] = x;
    trace[2] = y;
    trace[3] = width;
    trace[4] = height;
    trace[5] = fallback;
    trace[6] = covered;
    trace[7] = scaleX;
    trace[8] = scaleY;
    trace[9] = planeBlockSizeX;
    trace[10] = planeBlockSizeY;
    trace[11] = planeOverlapX;
    trace[12] = planeOverlapY;
    trace[13] = planeStepX;
    trace[14] = primaryBlockX;
    trace[15] = primaryBlockY;
    trace[16] = blockCountX;
    trace[17] = blockCountY;
    trace[18] = degrainTraceWindowAccum(sampleSum);
    trace[19] = sampleCount;
    trace[20] = result;
    trace[21] = (int)thsad;
    trace[22] = (int)disableMask;
    trace[23] = renderBlocksX;
    trace[24] = renderBlocksY;
    trace[25] = record;
}

static RGY_ERR launchNVEncDegrainPixelTraceImpl(
    const uint8_t *cur, const int curPitch, const int pixelBytes,
    const uint8_t *refBackward1, const uint8_t *refForward1,
    const uint8_t *refBackward2, const uint8_t *refForward2,
    const uint8_t *refBackward3, const uint8_t *refForward3,
    const uint8_t *refBackward4, const uint8_t *refForward4,
    const uint8_t *refBackward5, const uint8_t *refForward5,
    const int width, const int height,
    const CUMemBuf &mv, const CUMemBuf &sad, const CUMemBuf &temporalMixPrior,
    const RGYDegrainBlockLayout &layout,
    const int coveredWidth, const int coveredHeight,
    const int planeScaleX, const int planeScaleY,
    const uint32_t thsad, const uint32_t disableMask,
    const int targetX, const int targetY,
    CUMemBuf &trace,
    const int refs, const int pel, const int subpelInterp, cudaStream_t stream) {
    if (pixelBytes > 1) {
        kernel_degrain_pixel_trace_cuda<uint16_t><<<1, 1, 0, stream>>>(
            cur, curPitch,
            refBackward1, refForward1,
            refBackward2, refForward2,
            refBackward3, refForward3,
            refBackward4, refForward4,
            refBackward5, refForward5,
            width, height,
            reinterpret_cast<const RGYDegrainMV *>(mv.ptr),
            reinterpret_cast<const RGYDegrainSAD *>(sad.ptr),
            reinterpret_cast<const float *>(temporalMixPrior.ptr),
            layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
            coveredWidth, coveredHeight, planeScaleX, planeScaleY,
            thsad, disableMask, targetX, targetY,
            reinterpret_cast<int *>(trace.ptr),
            refs, pel, subpelInterp);
    } else {
        kernel_degrain_pixel_trace_cuda<uint8_t><<<1, 1, 0, stream>>>(
            cur, curPitch,
            refBackward1, refForward1,
            refBackward2, refForward2,
            refBackward3, refForward3,
            refBackward4, refForward4,
            refBackward5, refForward5,
            width, height,
            reinterpret_cast<const RGYDegrainMV *>(mv.ptr),
            reinterpret_cast<const RGYDegrainSAD *>(sad.ptr),
            reinterpret_cast<const float *>(temporalMixPrior.ptr),
            layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
            coveredWidth, coveredHeight, planeScaleX, planeScaleY,
            thsad, disableMask, targetX, targetY,
            reinterpret_cast<int *>(trace.ptr),
            refs, pel, subpelInterp);
    }
    return err_to_rgy(cudaGetLastError());
}

template<typename TypePixel>
__device__ __forceinline__ int degrainCenteredSignedValue(const int value, const int search, const int pel) {
    const int searchRange = max(search * pel, 1);
    const int clampedValue = degrainClampInt(value, -searchRange, searchRange);
    const int center = (degrainPixelMax<TypePixel>() + 1) >> 1;
    const int range = max(center - 1, 1);
    return degrainClampInt(center + (clampedValue * range) / searchRange, 0, degrainPixelMax<TypePixel>());
}

template<typename TypePixel>
static __global__ void kernel_degrain_debug_mv_cuda(
    uint8_t *dst, const int dstPitch, const int width, const int height,
    const RGYDegrainMV *mv, const RGYDegrainSAD *sad,
    const int blocksX, const int blocksY, const int blockSize, const int overlap, const int step,
    const int coveredWidth, const int coveredHeight, const int refs, const int search, const int pel) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height || !degrainIsCoveredPixel(x, y, coveredWidth, coveredHeight)) {
        return;
    }

    const int block = degrainPrimaryBlockIndex(x, y, blocksX, blocksY, step);
    const int blockX = block % blocksX;
    const int blockY = block / blocksX;
    const int localX = degrainClampInt(x - degrainBlockOrigin(blockX, step), 0, blockSize - 1);
    const int localY = degrainClampInt(y - degrainBlockOrigin(blockY, step), 0, blockSize - 1);
    int refDirection = 0;
    int showDy = 0;
    if (refs <= 2) {
        refDirection = ((localY * 2) >= blockSize) ? min(1, refs - 1) : 0;
        showDy = (localX * 2) >= blockSize;
    } else {
        const int halfX = max(blockSize / 2, 1);
        const int halfY = max(blockSize / 2, 1);
        const int quadrantX = (localX >= halfX);
        const int quadrantY = (localY >= halfY);
        const int quadrantWidth = max(quadrantX ? (blockSize - halfX) : halfX, 1);
        const int localQuadrantX = quadrantX ? (localX - halfX) : localX;
        refDirection = degrainClampInt(quadrantY * 2 + quadrantX, 0, refs - 1);
        showDy = (localQuadrantX * 2) >= quadrantWidth;
    }
    (void)sad;
    (void)overlap;
    const RGYDegrainMV motion = mv[degrainRefIndex(block, refDirection, refs)];
    const int signedComponent = showDy ? (int)motion.dy : (int)motion.dx;
    const int value = degrainDebugBorder(x, y, step)
        ? degrainPixelMax<TypePixel>()
        : degrainCenteredSignedValue<TypePixel>(signedComponent, search, pel);
    *(TypePixel *)(dst + y * dstPitch + x * (int)sizeof(TypePixel)) = degrainClampPixel<TypePixel>(value);
}

template<typename TypePixel>
static __global__ void kernel_degrain_debug_sad_cuda(
    uint8_t *dst, const int dstPitch, const int width, const int height,
    const RGYDegrainMV *mv, const RGYDegrainSAD *sad,
    const int blocksX, const int blocksY, const int blockSize, const int overlap, const int step,
    const int coveredWidth, const int coveredHeight, const int refs, const int search, const int pel) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height || !degrainIsCoveredPixel(x, y, coveredWidth, coveredHeight)) {
        return;
    }

    const int block = degrainPrimaryBlockIndex(x, y, blocksX, blocksY, step);
    const int blockX = block % blocksX;
    const int blockY = block / blocksX;
    const int localX = degrainClampInt(x - degrainBlockOrigin(blockX, step), 0, blockSize - 1);
    const int localY = degrainClampInt(y - degrainBlockOrigin(blockY, step), 0, blockSize - 1);
    int refDirection = 0;
    if (refs <= 2) {
        refDirection = ((localY * 2) >= blockSize) ? min(1, refs - 1) : 0;
    } else {
        const int halfX = max(blockSize / 2, 1);
        const int halfY = max(blockSize / 2, 1);
        refDirection = degrainClampInt((localY >= halfY) * 2 + (localX >= halfX), 0, refs - 1);
    }
    (void)overlap;
    (void)search;
    (void)pel;
    const int sadIndex = degrainRefIndex(block, refDirection, refs);
    const uint32_t sadMix = sad[sadIndex].sad + mv[sadIndex].sad;
    const int value = degrainDebugBorder(x, y, step)
        ? degrainPixelMax<TypePixel>()
        : min(degrainPixelMax<TypePixel>(), (int)(sadMix >> 4));
    *(TypePixel *)(dst + y * dstPitch + x * (int)sizeof(TypePixel)) = degrainClampPixel<TypePixel>(value);
}

static RGY_ERR launchNVEncDegrainDebugImpl(
    const RGYFrameInfo &dst, const VppDegrainMode mode, const CUMemBuf &mv, const CUMemBuf &sad,
    const RGYDegrainBlockLayout &layout, const int pel, cudaStream_t stream) {
    const auto block = dim3(DEGRAIN_BLOCK_X, DEGRAIN_BLOCK_Y);
    const auto grid = dim3(divCeil(dst.width, DEGRAIN_BLOCK_X), divCeil(dst.height, DEGRAIN_BLOCK_Y));
    const auto *mvPtr = reinterpret_cast<const RGYDegrainMV *>(mv.ptr);
    const auto *sadPtr = reinterpret_cast<const RGYDegrainSAD *>(sad.ptr);
    if (RGY_CSP_BIT_DEPTH[dst.csp] > 8) {
        if (mode == VppDegrainMode::MV) {
            kernel_degrain_debug_mv_cuda<uint16_t><<<grid, block, 0, stream>>>(
                dst.ptr[0], dst.pitch[0], dst.width, dst.height, mvPtr, sadPtr,
                layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
                layout.coveredWidth, layout.coveredHeight, layout.temporalDirections, layout.search, pel);
        } else {
            kernel_degrain_debug_sad_cuda<uint16_t><<<grid, block, 0, stream>>>(
                dst.ptr[0], dst.pitch[0], dst.width, dst.height, mvPtr, sadPtr,
                layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
                layout.coveredWidth, layout.coveredHeight, layout.temporalDirections, layout.search, pel);
        }
    } else {
        if (mode == VppDegrainMode::MV) {
            kernel_degrain_debug_mv_cuda<uint8_t><<<grid, block, 0, stream>>>(
                dst.ptr[0], dst.pitch[0], dst.width, dst.height, mvPtr, sadPtr,
                layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
                layout.coveredWidth, layout.coveredHeight, layout.temporalDirections, layout.search, pel);
        } else {
            kernel_degrain_debug_sad_cuda<uint8_t><<<grid, block, 0, stream>>>(
                dst.ptr[0], dst.pitch[0], dst.width, dst.height, mvPtr, sadPtr,
                layout.blocksX, layout.blocksY, layout.blockSize, layout.overlap, layout.step,
                layout.coveredWidth, layout.coveredHeight, layout.temporalDirections, layout.search, pel);
        }
    }
    return err_to_rgy(cudaGetLastError());
}

static __global__ void kernel_degrain_mv_seed_anchor_vectors_cuda(
    RGYDegrainMotionSearchVector *vectors,
    const int2 *frameAverageMV,
    const int planeBase,
    const int planeStride,
    const int planeCount,
    const int pel) {
    const int plane = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (plane >= planeCount) {
        return;
    }
    const int base = planeBase + plane * planeStride;
    vectors[degrainMotionSearchVecZeroIndex(base)] = degrainMotionSearchMakeVector(0, 0, 0u, 0u);
    const int2 frameAverageVec = frameAverageMV ? frameAverageMV[plane] : make_int2(0, 0);
    vectors[degrainMotionSearchVecGlobalIndex(base)] = degrainMotionSearchMakeVector(
        frameAverageVec.x * pel,
        frameAverageVec.y * pel,
        0u,
        0u);
}

static constexpr int DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE = 256;

// level1(coarse)の最終ベクトルの平均をlevel0のGLOBALアンカーに書き込む。
// 平均はcoarse→fineのスケール(x2)を適用してlevel0の内部単位に揃える。
static __global__ void kernel_degrain_mv_seed_global_from_coarse_cuda(
    RGYDegrainMotionSearchVector *dstVectors,
    const RGYDegrainMotionSearchVector *srcVectorsFinal,
    const int dstPlaneBase,
    const int srcFinalBase,
    const int srcBlockCount) {
    __shared__ int64_t sumX[DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE];
    __shared__ int64_t sumY[DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE];
    const int tid = (int)threadIdx.x;
    int64_t sx = 0, sy = 0;
    for (int i = tid; i < srcBlockCount; i += DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE) {
        const auto vec = srcVectorsFinal[degrainMotionSearchVecFinalIndex(srcFinalBase, srcBlockCount, i)];
        sx += vec.pos_x;
        sy += vec.pos_y;
    }
    sumX[tid] = sx;
    sumY[tid] = sy;
    __syncthreads();
    for (int stride = DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sumX[tid] += sumX[tid + stride];
            sumY[tid] += sumY[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0 && srcBlockCount > 0) {
        // coarse→fineの2倍を除算前に適用し、0.5 coarse pixel相当の精度を保持する。
        const int64_t roundHalf = (int64_t)srcBlockCount >> 1;
        const int64_t scaledSumX = sumX[0] * 2;
        const int64_t scaledSumY = sumY[0] * 2;
        const int64_t avgX = (scaledSumX >= 0) ? (scaledSumX + roundHalf) / srcBlockCount : -((-scaledSumX + roundHalf) / srcBlockCount);
        const int64_t avgY = (scaledSumY >= 0) ? (scaledSumY + roundHalf) / srcBlockCount : -((-scaledSumY + roundHalf) / srcBlockCount);
        const int globalX = (int)((avgX < -32768) ? -32768 : (avgX > 32767) ? 32767 : avgX);
        const int globalY = (int)((avgY < -32768) ? -32768 : (avgY > 32767) ? 32767 : avgY);
        dstVectors[degrainMotionSearchVecGlobalIndex(dstPlaneBase)] = degrainMotionSearchMakeVector(
            globalX,
            globalY,
            0u,
            0u);
    }
}

static __global__ void kernel_degrain_mv_seed_zero_vectors_cuda(
    RGYDegrainMotionSearchVector *vectors,
    RGYDegrainMotionSearchVector *vectorsPrev,
    uint32_t *sads,
    const int planeBase,
    const int sadBase,
    const int blockCount) {
    const int block = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (block >= blockCount) {
        return;
    }
    const auto zero = vectors[degrainMotionSearchVecZeroIndex(planeBase)];
    vectors[degrainMotionSearchVecCurrentIndex(planeBase, blockCount, block)] = zero;
    vectorsPrev[degrainMotionSearchVecPrevIndex(planeBase, blockCount, block)] = zero;
    sads[sadBase + block] = zero.sad_metric;
}

static __global__ void kernel_degrain_mv_expand_coarse_vectors_cuda(
    const RGYDegrainMotionSearchVector *srcVectorsFinal,
    RGYDegrainMotionSearchVector *dstVectors,
    RGYDegrainMotionSearchVector *dstVectorsPrev,
    uint32_t *dstSads,
    const int srcFinalBase,
    const int dstPlaneBase,
    const int dstSadBase,
    const int srcBlockCount,
    const int dstBlockCount,
    const int srcBlocksX,
    const int srcBlocksY,
    const int dstBlocksX) {
    const int block = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (block >= dstBlockCount) {
        return;
    }
    const int dstX = block % dstBlocksX;
    const int dstY = block / dstBlocksX;
    const int srcX = min(dstX >> 1, srcBlocksX - 1);
    const int srcY = min(dstY >> 1, srcBlocksY - 1);
    const int srcBlock = srcY * srcBlocksX + srcX;
    auto vec = srcVectorsFinal[degrainMotionSearchVecFinalIndex(srcFinalBase, srcBlockCount, srcBlock)];
    vec.pos_x <<= 1;
    vec.pos_y <<= 1;
    dstVectors[degrainMotionSearchVecCurrentIndex(dstPlaneBase, dstBlockCount, block)] = vec;
    dstVectorsPrev[degrainMotionSearchVecPrevIndex(dstPlaneBase, dstBlockCount, block)] = vec;
    dstSads[dstSadBase + block] = vec.sad_metric;
}

static __global__ void kernel_degrain_mv_export_sad_cuda(
    RGYDegrainMotionSearchVector *vectorsFinal,
    uint32_t *sadsInternal,
    RGYDegrainMV *outputMotion,
    RGYDegrainSAD *outputSad,
    const int finalBase,
    const int sadBase,
    const int blockCount,
    const int outOffset,
    const int referenceDirection,
    const int refs) {
    const int block = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (block >= blockCount) {
        return;
    }

    auto finalVector = vectorsFinal[degrainMotionSearchVecFinalIndex(finalBase, blockCount, block)];
    const uint32_t finalSad = finalVector.sad_metric;
    finalVector.sad_metric = finalSad;
    finalVector.score_primary = finalSad;
    vectorsFinal[degrainMotionSearchVecFinalIndex(finalBase, blockCount, block)] = finalVector;
    sadsInternal[sadBase + block] = finalSad;

    const int outputIndex = outOffset + degrainRefIndex(block, referenceDirection, refs);
    if (outputMotion) {
        RGYDegrainMV exportedMotion;
        exportedMotion.dx = finalVector.pos_x;
        exportedMotion.dy = finalVector.pos_y;
        exportedMotion.sad = (uint16_t)min(finalSad, 65535u);
        exportedMotion.refdir = (uint16_t)referenceDirection;
        exportedMotion.flags = 0u;
        exportedMotion.reserved = finalSad;
        outputMotion[outputIndex] = exportedMotion;
    }
    if (outputSad) {
        RGYDegrainSAD exportedSad;
        exportedSad.sad = finalSad;
        exportedSad.srcAvg = 0u;
        exportedSad.refAvg = 0u;
        exportedSad.reserved = finalSad;
        outputSad[outputIndex] = exportedSad;
    }
}

template<typename TypePixel>
static __global__ void kernel_degrain_mv_add_chroma_sad_cuda(
    const uint8_t *curU, const uint8_t *curV, const int curPitch,
    const uint8_t *refU, const uint8_t *refV, const int refPitch,
    const int width, const int height,
    RGYDegrainMV *mv, RGYDegrainSAD *sad,
    const int blocksX, const int blockCount, const int blockSize, const int step,
    const int planeScaleX, const int planeScaleY,
    const int referenceDirection, const int refs,
    const int pel, const int subpelInterp) {
    const int block = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (block >= blockCount) {
        return;
    }
    const int blockX = block % blocksX;
    const int blockY = block / blocksX;
    const int scaleX = max(planeScaleX, 1);
    const int scaleY = max(planeScaleY, 1);
    const int originX = (blockX * step) / scaleX;
    const int originY = (blockY * step) / scaleY;
    const int sizeX = max(blockSize / scaleX, 1);
    const int sizeY = max(blockSize / scaleY, 1);
    uint32_t chromaSad = 0u;
    for (int y = originY; y < min(originY + sizeY, height); y++) {
        for (int x = originX; x < min(originX + sizeX, width); x++) {
            const int curSampleU = degrainPixelLoad<TypePixel>(curU, curPitch, width, height, x, y);
            const int curSampleV = degrainPixelLoad<TypePixel>(curV, curPitch, width, height, x, y);
            const int refSampleU = degrainCompensatedSample<TypePixel>(
                refU, refPitch, width, height, mv, block, referenceDirection,
                planeScaleX, planeScaleY, x, y, refs, pel, subpelInterp);
            const int refSampleV = degrainCompensatedSample<TypePixel>(
                refV, refPitch, width, height, mv, block, referenceDirection,
                planeScaleX, planeScaleY, x, y, refs, pel, subpelInterp);
            chromaSad += (uint32_t)(abs(curSampleU - refSampleU) + abs(curSampleV - refSampleV));
        }
    }
    const int index = degrainRefIndex(block, referenceDirection, refs);
    const uint32_t combinedSad = sad[index].sad + chromaSad;
    sad[index].sad = combinedSad;
    sad[index].reserved = combinedSad;
    mv[index].sad = (uint16_t)min(combinedSad, 65535u);
    mv[index].reserved = combinedSad;
}

static RGY_ERR launchNVEncDegrainAddChromaSadImpl(
    const RGYFrameInfo &curU, const RGYFrameInfo &curV,
    const RGYFrameInfo &refU, const RGYFrameInfo &refV,
    CUMemBuf &mv, CUMemBuf &sad, const RGYDegrainBlockLayout &layout,
    const int planeScaleX, const int planeScaleY, const int referenceDirection,
    const int refs, const int pel, const int subpelInterp, cudaStream_t stream) {
    const int block = 128;
    const int grid = divCeil((int)layout.blockCount(), block);
    if (RGY_CSP_BIT_DEPTH[curU.csp] > 8) {
        kernel_degrain_mv_add_chroma_sad_cuda<uint16_t><<<grid, block, 0, stream>>>(
            curU.ptr[0], curV.ptr[0], curU.pitch[0], refU.ptr[0], refV.ptr[0], refU.pitch[0],
            curU.width, curU.height,
            reinterpret_cast<RGYDegrainMV *>(mv.ptr), reinterpret_cast<RGYDegrainSAD *>(sad.ptr),
            layout.blocksX, (int)layout.blockCount(), layout.blockSize, layout.step,
            planeScaleX, planeScaleY, referenceDirection, refs, pel, subpelInterp);
    } else {
        kernel_degrain_mv_add_chroma_sad_cuda<uint8_t><<<grid, block, 0, stream>>>(
            curU.ptr[0], curV.ptr[0], curU.pitch[0], refU.ptr[0], refV.ptr[0], refU.pitch[0],
            curU.width, curU.height,
            reinterpret_cast<RGYDegrainMV *>(mv.ptr), reinterpret_cast<RGYDegrainSAD *>(sad.ptr),
            layout.blocksX, (int)layout.blockCount(), layout.blockSize, layout.step,
            planeScaleX, planeScaleY, referenceDirection, refs, pel, subpelInterp);
    }
    return err_to_rgy(cudaGetLastError());
}

static RGY_ERR launchNVEncDegrainMotionSearchSeedAnchorVectorsImpl(
    CUMemBuf &vectors, const CUMemBuf &frameAverageMV, const int planeBase, const int planeStride,
    const int planeCount, const int pel, cudaStream_t stream) {
    const int block = 64;
    const int grid = divCeil(planeCount, block);
    kernel_degrain_mv_seed_anchor_vectors_cuda<<<grid, block, 0, stream>>>(
        reinterpret_cast<RGYDegrainMotionSearchVector *>(vectors.ptr),
        reinterpret_cast<const int2 *>(frameAverageMV.ptr),
        planeBase, planeStride, planeCount, pel);
    return err_to_rgy(cudaGetLastError());
}

static RGY_ERR launchNVEncDegrainMotionSearchSeedGlobalFromCoarseImpl(
    CUMemBuf &dstVectors, const CUMemBuf &srcVectorsFinal,
    const int dstPlaneBase, const int srcFinalBase, const int srcBlockCount, cudaStream_t stream) {
    kernel_degrain_mv_seed_global_from_coarse_cuda<<<1, DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE, 0, stream>>>(
        reinterpret_cast<RGYDegrainMotionSearchVector *>(dstVectors.ptr),
        reinterpret_cast<const RGYDegrainMotionSearchVector *>(srcVectorsFinal.ptr),
        dstPlaneBase, srcFinalBase, srcBlockCount);
    return err_to_rgy(cudaGetLastError());
}

static RGY_ERR launchNVEncDegrainMotionSearchSeedZeroVectorsImpl(
    CUMemBuf &vectors, CUMemBuf &vectorsPrev, CUMemBuf &sads, const int planeBase,
    const int sadBase, const int blockCount, cudaStream_t stream) {
    const int block = 256;
    const int grid = divCeil(blockCount, block);
    kernel_degrain_mv_seed_zero_vectors_cuda<<<grid, block, 0, stream>>>(
        reinterpret_cast<RGYDegrainMotionSearchVector *>(vectors.ptr),
        reinterpret_cast<RGYDegrainMotionSearchVector *>(vectorsPrev.ptr),
        reinterpret_cast<uint32_t *>(sads.ptr),
        planeBase, sadBase, blockCount);
    return err_to_rgy(cudaGetLastError());
}

static RGY_ERR launchNVEncDegrainMotionSearchExpandCoarseVectorsImpl(
    const CUMemBuf &srcVectorsFinal, CUMemBuf &dstVectors, CUMemBuf &dstVectorsPrev, CUMemBuf &dstSads,
    const int srcFinalBase, const int dstPlaneBase, const int dstSadBase, const int srcBlockCount,
    const int dstBlockCount, const int srcBlocksX, const int srcBlocksY, const int dstBlocksX, cudaStream_t stream) {
    const int block = 256;
    const int grid = divCeil(dstBlockCount, block);
    kernel_degrain_mv_expand_coarse_vectors_cuda<<<grid, block, 0, stream>>>(
        reinterpret_cast<const RGYDegrainMotionSearchVector *>(srcVectorsFinal.ptr),
        reinterpret_cast<RGYDegrainMotionSearchVector *>(dstVectors.ptr),
        reinterpret_cast<RGYDegrainMotionSearchVector *>(dstVectorsPrev.ptr),
        reinterpret_cast<uint32_t *>(dstSads.ptr),
        srcFinalBase, dstPlaneBase, dstSadBase, srcBlockCount, dstBlockCount, srcBlocksX, srcBlocksY, dstBlocksX);
    return err_to_rgy(cudaGetLastError());
}

static RGY_ERR launchNVEncDegrainMotionSearchExportSadImpl(
    CUMemBuf &vectorsFinal, CUMemBuf &sadsInternal, CUMemBuf *outputMotion, CUMemBuf *outputSad,
    const int finalBase, const int sadBase, const int blockCount, const int outOffset,
    const int referenceDirection, const int refs, cudaStream_t stream) {
    const int block = 256;
    const int grid = divCeil(blockCount, block);
    kernel_degrain_mv_export_sad_cuda<<<grid, block, 0, stream>>>(
        reinterpret_cast<RGYDegrainMotionSearchVector *>(vectorsFinal.ptr),
        reinterpret_cast<uint32_t *>(sadsInternal.ptr),
        outputMotion ? reinterpret_cast<RGYDegrainMV *>(outputMotion->ptr) : nullptr,
        outputSad ? reinterpret_cast<RGYDegrainSAD *>(outputSad->ptr) : nullptr,
        finalBase, sadBase, blockCount, outOffset, referenceDirection, refs);
    return err_to_rgy(cudaGetLastError());
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
static RGY_ERR launchNVEncDegrainMotionSearchSearchParallelFixed(
    const uint8_t *sourcePlane, const uint8_t *referencePlane,
    const uint8_t *subpelPlanes, const int subpelPlaneStride, CUMemBuf &vectors,
    const int pitch, const int width, const int height, const int planeBase, const int blockCount,
    const RGYDegrainBlockLayout &layout,
    const int pad, const int motionCostScale, const int lowSadWeightScale,
    const int zeroCandidateCostScale, const int frameAverageCandidateCostScale,
    const int newCandidateCostScale, const int searchParam,
    const int level, const int searchEarlySadThreshold, cudaStream_t stream) {
    static const bool sgblockEnabled = []() {
        const char *value = std::getenv("NVENC_DEGRAIN_MOTION_SEARCH_SGBLOCK");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    if (sgblockEnabled) {
        const int block = DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE;
        const int grid = divCeil(blockCount, block / 32);
        kernel_degrain_mv_search_sgblock_cuda<TypePixel, blockSize, pel, subpelInterp><<<grid, block, 0, stream>>>(
            sourcePlane, referencePlane, subpelPlanes, subpelPlaneStride, reinterpret_cast<RGYDegrainMotionSearchVector *>(vectors.ptr),
            pitch, width, height, planeBase, blockCount, layout.blocksX, layout.blocksY, layout.step,
            pad, motionCostScale, lowSadWeightScale,
            zeroCandidateCostScale, frameAverageCandidateCostScale, newCandidateCostScale,
            searchParam, level, searchEarlySadThreshold);
        return err_to_rgy(cudaGetLastError());
    }
    const int block = blockSize * DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS;
    const int grid = blockCount;
    kernel_degrain_mv_search_parallel_cuda<TypePixel, blockSize, pel, subpelInterp><<<grid, block, 0, stream>>>(
        sourcePlane, referencePlane, subpelPlanes, subpelPlaneStride, reinterpret_cast<RGYDegrainMotionSearchVector *>(vectors.ptr),
        pitch, width, height, planeBase, blockCount, layout.blocksX, layout.blocksY, layout.step,
        pad, motionCostScale, lowSadWeightScale,
        zeroCandidateCostScale, frameAverageCandidateCostScale, newCandidateCostScale,
        searchParam, level, searchEarlySadThreshold);
    return err_to_rgy(cudaGetLastError());
}

template<typename TypePixel, int blockSize, int pel, int subpelInterp>
static RGY_ERR launchNVEncDegrainMotionSearchSpatialRefineFixed(
    const uint8_t *sourcePlane, const uint8_t *referencePlane,
    const uint8_t *subpelPlanes, const int subpelPlaneStride,
    CUMemBuf &vectors, const CUMemBuf &vectorsPrev, CUMemBuf &vectorsFinal,
    const int pitch, const int width, const int height, const int planeBase, const int finalBase,
    const int blockCount, const RGYDegrainBlockLayout &layout,
    const int pad, const int motionCostScale,
    const int lowSadWeightScale, const int newCandidateCostScale, const int spatialEarlySadThreshold, cudaStream_t stream) {
    const int block = degrainSpatialWarp<TypePixel, blockSize, pel> ? 32 : blockSize * DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS;
    const int grid = blockCount;
    kernel_degrain_mv_spatial_refine_cuda<TypePixel, blockSize, pel, subpelInterp><<<grid, block, 0, stream>>>(
        sourcePlane, referencePlane, subpelPlanes, subpelPlaneStride,
        reinterpret_cast<RGYDegrainMotionSearchVector *>(vectors.ptr),
        reinterpret_cast<const RGYDegrainMotionSearchVector *>(vectorsPrev.ptr),
        reinterpret_cast<RGYDegrainMotionSearchVector *>(vectorsFinal.ptr),
        pitch, width, height, planeBase, finalBase, blockCount, layout.blocksX, layout.blocksY, layout.step,
        pad, motionCostScale, lowSadWeightScale, newCandidateCostScale, spatialEarlySadThreshold);
    return err_to_rgy(cudaGetLastError());
}

template<typename TypePixel, int blockSize>
static RGY_ERR launchNVEncDegrainMotionSearchSearchParallelBlock(
    const uint8_t *sourcePlane, const uint8_t *referencePlane,
    const uint8_t *subpelPlanes, const int subpelPlaneStride, CUMemBuf &vectors,
    const int pitch, const int width, const int height, const int planeBase, const int blockCount,
    const RGYDegrainBlockLayout &layout, const int pel, const int subpelInterp,
    const int pad, const int motionCostScale, const int lowSadWeightScale,
    const int zeroCandidateCostScale, const int frameAverageCandidateCostScale,
    const int newCandidateCostScale, const int searchParam,
    const int level, const int searchEarlySadThreshold, cudaStream_t stream) {
    if (layout.blockSize != blockSize) {
        return RGY_ERR_INVALID_PARAM;
    }
#define NVENC_DEGRAIN_LAUNCH_SEARCH(PEL, SUBPEL) \
    return launchNVEncDegrainMotionSearchSearchParallelFixed<TypePixel, blockSize, PEL, SUBPEL>( \
        sourcePlane, referencePlane, subpelPlanes, subpelPlaneStride, vectors, pitch, width, height, planeBase, blockCount, layout, \
        pad, motionCostScale, lowSadWeightScale, zeroCandidateCostScale, frameAverageCandidateCostScale, \
        newCandidateCostScale, searchParam, level, searchEarlySadThreshold, stream)
    switch (pel) {
    case 1:
        NVENC_DEGRAIN_LAUNCH_SEARCH(1, 0);
        break;
    case 2:
        switch (subpelInterp) {
        case 0: NVENC_DEGRAIN_LAUNCH_SEARCH(2, 0); break;
        case 1: NVENC_DEGRAIN_LAUNCH_SEARCH(2, 1); break;
        case 2: NVENC_DEGRAIN_LAUNCH_SEARCH(2, 2); break;
        default: return RGY_ERR_INVALID_PARAM;
        }
        break;
    case 4:
        switch (subpelInterp) {
        case 0: NVENC_DEGRAIN_LAUNCH_SEARCH(4, 0); break;
        case 1: NVENC_DEGRAIN_LAUNCH_SEARCH(4, 1); break;
        case 2: NVENC_DEGRAIN_LAUNCH_SEARCH(4, 2); break;
        default: return RGY_ERR_INVALID_PARAM;
        }
        break;
    default:
        break;
    }
#undef NVENC_DEGRAIN_LAUNCH_SEARCH
    return RGY_ERR_INVALID_PARAM;
}

template<typename TypePixel, int blockSize>
static RGY_ERR launchNVEncDegrainMotionSearchSpatialRefineBlock(
    const uint8_t *sourcePlane, const uint8_t *referencePlane,
    const uint8_t *subpelPlanes, const int subpelPlaneStride,
    CUMemBuf &vectors, const CUMemBuf &vectorsPrev, CUMemBuf &vectorsFinal,
    const int pitch, const int width, const int height, const int planeBase, const int finalBase,
    const int blockCount, const RGYDegrainBlockLayout &layout,
    const int pel, const int subpelInterp, const int pad, const int motionCostScale,
    const int lowSadWeightScale, const int newCandidateCostScale, const int spatialEarlySadThreshold, cudaStream_t stream) {
    if (layout.blockSize != blockSize) {
        return RGY_ERR_INVALID_PARAM;
    }
#define NVENC_DEGRAIN_LAUNCH_REFINE(PEL, SUBPEL) \
    return launchNVEncDegrainMotionSearchSpatialRefineFixed<TypePixel, blockSize, PEL, SUBPEL>( \
        sourcePlane, referencePlane, subpelPlanes, subpelPlaneStride, vectors, vectorsPrev, vectorsFinal, pitch, width, height, planeBase, finalBase, \
        blockCount, layout, pad, motionCostScale, lowSadWeightScale, newCandidateCostScale, spatialEarlySadThreshold, stream)
    switch (pel) {
    case 1:
        NVENC_DEGRAIN_LAUNCH_REFINE(1, 0);
        break;
    case 2:
        switch (subpelInterp) {
        case 0: NVENC_DEGRAIN_LAUNCH_REFINE(2, 0); break;
        case 1: NVENC_DEGRAIN_LAUNCH_REFINE(2, 1); break;
        case 2: NVENC_DEGRAIN_LAUNCH_REFINE(2, 2); break;
        default: return RGY_ERR_INVALID_PARAM;
        }
        break;
    case 4:
        switch (subpelInterp) {
        case 0: NVENC_DEGRAIN_LAUNCH_REFINE(4, 0); break;
        case 1: NVENC_DEGRAIN_LAUNCH_REFINE(4, 1); break;
        case 2: NVENC_DEGRAIN_LAUNCH_REFINE(4, 2); break;
        default: return RGY_ERR_INVALID_PARAM;
        }
        break;
    default:
        return RGY_ERR_INVALID_PARAM;
    }
#undef NVENC_DEGRAIN_LAUNCH_REFINE
    return RGY_ERR_INVALID_PARAM;
}
