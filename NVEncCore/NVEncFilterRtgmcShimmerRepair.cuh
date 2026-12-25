#pragma once

#include "NVEncFilterRtgmcShimmerRepair.h"
#include <cstdlib>
#include "rgy_cuda_util_kernel.h"

#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)

#ifndef clamp
#define clamp(x, low, high) (((x) <= (high)) ? (((x) >= (low)) ? (x) : (low)) : (high))
#endif

template<typename Type>
__device__ int rtgmc_read_pix(
    const uint8_t *src, int x, int y,
    const int pitch, const int width, const int height
) {
    x = clamp(x, 0, width - 1);
    y = clamp(y, 0, height - 1);
    return (int)(*(const Type *)(src + y * pitch + x * sizeof(Type)));
}

template<typename Type>
__device__ void rtgmc_write_pix(
    uint8_t *dst, int x, int y, const int pitch, const int value
) {
    Type *dstPix = (Type *)(dst + y * pitch + x * sizeof(Type));
    dstPix[0] = (Type)clamp(value, 0, (int)((sizeof(Type) == 2) ? 0xffff : 0xff));
}

template<typename Type>
__device__ int rtgmcShimmerRepairSignedToDiff(const int signedValue, const int rangeHalf, const int maxVal) {
    return clamp(signedValue + rangeHalf, 0, maxVal);
}

template<typename Type>
__device__ int rtgmcRepairDeltaCentered(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    return clamp(
        rtgmc_read_pix<Type>(reference, x, y, referencePitch, width, height)
            - rtgmc_read_pix<Type>(input, x, y, inputPitch, width, height)
            + rangeHalf,
        0,
        maxVal);
}

template<typename Type>
__device__ int rtgmcRepairVerticalWindow(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal,
    const int useMax
) {
    int value = rtgmcRepairDeltaCentered<Type>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    for (int dy = -2; dy <= 2; dy++) {
        const int sample = rtgmcRepairDeltaCentered<Type>(input, inputPitch, reference, referencePitch, x, y + dy, width, height, rangeHalf, maxVal);
        value = useMax ? max(value, sample) : min(value, sample);
    }
    return value;
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairPosVerticalContract(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int value = rtgmcRepairVerticalWindow<Type>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal, 0);
    if constexpr (THIN_LEVEL > 5) {
        for (int dy = -1; dy <= 1; dy++) {
            value = min(value, rtgmcRepairVerticalWindow<Type>(input, inputPitch, reference, referencePitch, x, y + dy, width, height, rangeHalf, maxVal, 0));
        }
    }
    return value;
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairNegVerticalExpand(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int value = rtgmcRepairVerticalWindow<Type>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal, 1);
    if constexpr (THIN_LEVEL > 5) {
        for (int dy = -1; dy <= 1; dy++) {
            value = max(value, rtgmcRepairVerticalWindow<Type>(input, inputPitch, reference, referencePitch, x, y + dy, width, height, rangeHalf, maxVal, 1));
        }
    }
    return value;
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairPosLocalContract(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int center = rtgmcRepairPosVerticalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if constexpr ((THIN_LEVEL % 3) == 0) {
        return center;
    }
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmcRepairPosVerticalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height, rangeHalf, maxVal);
        }
    }
    return min(center, (sum + 4) / 9);
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairNegLocalExpand(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int center = rtgmcRepairNegVerticalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if constexpr ((THIN_LEVEL % 3) == 0) {
        return center;
    }
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmcRepairNegVerticalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height, rangeHalf, maxVal);
        }
    }
    return max(center, (sum + 4) / 9);
}

static __device__ __forceinline__ void rtgmcRepairSort2(int *a, int *b) {
    const int lo = min(*a, *b);
    const int hi = max(*a, *b);
    *a = lo;
    *b = hi;
}

static __device__ __forceinline__ void rtgmcRepairSort2Desc(int *a, int *b) {
    const int lo = min(*a, *b);
    const int hi = max(*a, *b);
    *a = hi;
    *b = lo;
}

static __device__ __forceinline__ void rtgmcRepairSort8(int *v) {
    rtgmcRepairSort2    (&v[0], &v[1]); rtgmcRepairSort2Desc(&v[2], &v[3]); rtgmcRepairSort2    (&v[4], &v[5]); rtgmcRepairSort2Desc(&v[6], &v[7]);
    rtgmcRepairSort2    (&v[0], &v[2]); rtgmcRepairSort2    (&v[1], &v[3]); rtgmcRepairSort2Desc(&v[4], &v[6]); rtgmcRepairSort2Desc(&v[5], &v[7]);
    rtgmcRepairSort2    (&v[0], &v[1]); rtgmcRepairSort2    (&v[2], &v[3]); rtgmcRepairSort2Desc(&v[4], &v[5]); rtgmcRepairSort2Desc(&v[6], &v[7]);
    rtgmcRepairSort2    (&v[0], &v[4]); rtgmcRepairSort2    (&v[1], &v[5]); rtgmcRepairSort2    (&v[2], &v[6]); rtgmcRepairSort2    (&v[3], &v[7]);
    rtgmcRepairSort2    (&v[0], &v[2]); rtgmcRepairSort2    (&v[1], &v[3]); rtgmcRepairSort2    (&v[4], &v[6]); rtgmcRepairSort2    (&v[5], &v[7]);
    rtgmcRepairSort2    (&v[0], &v[1]); rtgmcRepairSort2    (&v[2], &v[3]); rtgmcRepairSort2    (&v[4], &v[5]); rtgmcRepairSort2    (&v[6], &v[7]);
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairPosRankLimit(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int center = rtgmcRepairPosLocalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if constexpr (THIN_LEVEL != 2 && THIN_LEVEL != 5) {
        return center;
    }
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int v[8] = {
        rtgmcRepairPosLocalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x - 1, y - 1, width, height, rangeHalf, maxVal),
        rtgmcRepairPosLocalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x    , y - 1, width, height, rangeHalf, maxVal),
        rtgmcRepairPosLocalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + 1, y - 1, width, height, rangeHalf, maxVal),
        rtgmcRepairPosLocalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x - 1, y    , width, height, rangeHalf, maxVal),
        rtgmcRepairPosLocalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + 1, y    , width, height, rangeHalf, maxVal),
        rtgmcRepairPosLocalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x - 1, y + 1, width, height, rangeHalf, maxVal),
        rtgmcRepairPosLocalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x    , y + 1, width, height, rangeHalf, maxVal),
        rtgmcRepairPosLocalContract<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + 1, y + 1, width, height, rangeHalf, maxVal)
    };
    rtgmcRepairSort8(v);
    return clamp(center, v[3], v[4]);
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairNegRankLimit(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int center = rtgmcRepairNegLocalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if constexpr (THIN_LEVEL != 2 && THIN_LEVEL != 5) {
        return center;
    }
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int v[8] = {
        rtgmcRepairNegLocalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x - 1, y - 1, width, height, rangeHalf, maxVal),
        rtgmcRepairNegLocalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x    , y - 1, width, height, rangeHalf, maxVal),
        rtgmcRepairNegLocalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + 1, y - 1, width, height, rangeHalf, maxVal),
        rtgmcRepairNegLocalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x - 1, y    , width, height, rangeHalf, maxVal),
        rtgmcRepairNegLocalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + 1, y    , width, height, rangeHalf, maxVal),
        rtgmcRepairNegLocalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x - 1, y + 1, width, height, rangeHalf, maxVal),
        rtgmcRepairNegLocalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x    , y + 1, width, height, rangeHalf, maxVal),
        rtgmcRepairNegLocalExpand<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + 1, y + 1, width, height, rangeHalf, maxVal)
    };
    rtgmcRepairSort8(v);
    return clamp(center, v[3], v[4]);
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairPosVerticalRestore(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int value = rtgmcRepairPosRankLimit<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    for (int dy = -2; dy <= 2; dy++) {
        value = max(value, rtgmcRepairPosRankLimit<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y + dy, width, height, rangeHalf, maxVal));
    }
    return value;
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairNegVerticalRestore(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int value = rtgmcRepairNegRankLimit<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    for (int dy = -2; dy <= 2; dy++) {
        value = min(value, rtgmcRepairNegRankLimit<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y + dy, width, height, rangeHalf, maxVal));
    }
    return value;
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairPosRestoreWide(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int value = rtgmcRepairPosVerticalRestore<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if constexpr (THIN_LEVEL > 4) {
        for (int dy = -1; dy <= 1; dy++) {
            value = max(value, rtgmcRepairPosVerticalRestore<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y + dy, width, height, rangeHalf, maxVal));
        }
    }
    return value;
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairNegRestoreWide(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int value = rtgmcRepairNegVerticalRestore<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if constexpr (THIN_LEVEL > 4) {
        for (int dy = -1; dy <= 1; dy++) {
            value = min(value, rtgmcRepairNegVerticalRestore<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y + dy, width, height, rangeHalf, maxVal));
        }
    }
    return value;
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairPosRestoreSoftOnce(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int center = rtgmcRepairPosRestoreWide<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmcRepairPosRestoreWide<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height, rangeHalf, maxVal);
        }
    }
    return max(center, (sum + 4) / 9);
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairNegRestoreSoftOnce(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int center = rtgmcRepairNegRestoreWide<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmcRepairNegRestoreWide<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height, rangeHalf, maxVal);
        }
    }
    return min(center, (sum + 4) / 9);
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairPosRestoreSoftTwice(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int center = rtgmcRepairPosRestoreSoftOnce<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmcRepairPosRestoreSoftOnce<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height, rangeHalf, maxVal);
        }
    }
    return max(center, (sum + 4) / 9);
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairNegRestoreSoftTwice(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int center = rtgmcRepairNegRestoreSoftOnce<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmcRepairNegRestoreSoftOnce<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height, rangeHalf, maxVal);
        }
    }
    return min(center, (sum + 4) / 9);
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairPosRestoreArea(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int value = rtgmcRepairPosRestoreWide<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            value = max(value, rtgmcRepairPosRestoreWide<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height, rangeHalf, maxVal));
        }
    }
    return value;
}

template<typename Type, int THIN_LEVEL>
__device__ int rtgmcRepairNegRestoreArea(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int value = rtgmcRepairNegRestoreWide<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            value = min(value, rtgmcRepairNegRestoreWide<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height, rangeHalf, maxVal));
        }
    }
    return value;
}

template<typename Type, int THIN_LEVEL, int PAD_LEVEL>
__device__ int rtgmcRepairPosLimit(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int value = rtgmcRepairPosRestoreWide<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if constexpr (PAD_LEVEL == 1 || PAD_LEVEL == 2) {
        value = (PAD_LEVEL == 1)
            ? rtgmcRepairPosRestoreSoftOnce<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal)
            : rtgmcRepairPosRestoreSoftTwice<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    } else if constexpr (PAD_LEVEL >= 3) {
        value = rtgmcRepairPosRestoreArea<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    }
    return value;
}

template<typename Type, int THIN_LEVEL, int PAD_LEVEL>
__device__ int rtgmcRepairNegLimit(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int value = rtgmcRepairNegRestoreWide<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if constexpr (PAD_LEVEL == 1 || PAD_LEVEL == 2) {
        value = (PAD_LEVEL == 1)
            ? rtgmcRepairNegRestoreSoftOnce<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal)
            : rtgmcRepairNegRestoreSoftTwice<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    } else if constexpr (PAD_LEVEL >= 3) {
        value = rtgmcRepairNegRestoreArea<Type, THIN_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    }
    return value;
}

template<typename Type, int THIN_LEVEL, int PAD_LEVEL>
__device__ int rtgmcRepairLimitedDelta(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int rangeHalf,
    const int maxVal
) {
    int diff = rtgmcRepairDeltaCentered<Type>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    if (diff >= rangeHalf + 1) {
        const int upperEnvelope = rtgmcRepairPosLimit<Type, THIN_LEVEL, PAD_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
        diff = max(upperEnvelope, rangeHalf);
    } else if (diff <= rangeHalf - 1) {
        const int lowerEnvelope = rtgmcRepairNegLimit<Type, THIN_LEVEL, PAD_LEVEL>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
        diff = min(lowerEnvelope, rangeHalf);
    }
    return clamp(diff, 0, maxVal);
}

template<typename Type>
__device__ int rtgmcRepairStageRead(
    const uint8_t *src, const int pitch, const int x, const int bufferY
) {
    return (int)(*(const Type *)(src + bufferY * pitch + x * sizeof(Type)));
}

template<typename Type>
__device__ void rtgmcRepairStageWrite(
    uint8_t *dst, const int pitch, const int x, const int bufferY, const int value
) {
    *(Type *)(dst + bufferY * pitch + x * sizeof(Type)) = (Type)value;
}

template<typename Type>
__global__ void kernel_rtgmc_shimmer_repair_stage_vertical(
    uint8_t *pVerticalContractPositive,
    uint8_t *pVerticalExpandNegative,
    const int stagePitch,
    const uint8_t *pInput, const int inputPitch,
    const uint8_t *pReference, const int referencePitch,
    const int width,
    const int height,
    const int stageYOffset,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int bufferY = blockIdx.y * blockDim.y + threadIdx.y;
    const int stagedHeight = height + stageYOffset * 2;
    if (ix >= width || bufferY >= stagedHeight) return;

    const int logicalY = bufferY - stageYOffset;
    int positive = maxVal;
    int negative = 0;
    for (int dy = -2; dy <= 2; dy++) {
        const int sample = rtgmcRepairDeltaCentered<Type>(
            pInput, inputPitch, pReference, referencePitch,
            ix, logicalY + dy, width, height, rangeHalf, maxVal);
        positive = min(positive, sample);
        negative = max(negative, sample);
    }
    rtgmcRepairStageWrite<Type>(pVerticalContractPositive, stagePitch, ix, bufferY, positive);
    rtgmcRepairStageWrite<Type>(pVerticalExpandNegative, stagePitch, ix, bufferY, negative);
}

template<typename Type>
__global__ void kernel_rtgmc_shimmer_repair_stage_local(
    uint8_t *pLocalContractPositive,
    uint8_t *pLocalExpandNegative,
    const uint8_t *pVerticalContractPositive,
    const uint8_t *pVerticalExpandNegative,
    const int stagePitch,
    const int width,
    const int height,
    const int stageYOffset
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int bufferY = blockIdx.y * blockDim.y + threadIdx.y;
    const int stagedHeight = height + stageYOffset * 2;
    if (ix >= width || bufferY >= stagedHeight) return;

    const int logicalY = bufferY - stageYOffset;
    const int centerPositive = rtgmcRepairStageRead<Type>(pVerticalContractPositive, stagePitch, ix, bufferY);
    const int centerNegative = rtgmcRepairStageRead<Type>(pVerticalExpandNegative, stagePitch, ix, bufferY);
    int positive = centerPositive;
    int negative = centerNegative;
    if (ix > 0 && ix < width - 1 && logicalY > 0 && logicalY < height - 1) {
        int sumPositive = 0;
        int sumNegative = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                sumPositive += rtgmcRepairStageRead<Type>(
                    pVerticalContractPositive, stagePitch, ix + dx, bufferY + dy);
                sumNegative += rtgmcRepairStageRead<Type>(
                    pVerticalExpandNegative, stagePitch, ix + dx, bufferY + dy);
            }
        }
        positive = min(centerPositive, (sumPositive + 4) / 9);
        negative = max(centerNegative, (sumNegative + 4) / 9);
    }
    rtgmcRepairStageWrite<Type>(pLocalContractPositive, stagePitch, ix, bufferY, positive);
    rtgmcRepairStageWrite<Type>(pLocalExpandNegative, stagePitch, ix, bufferY, negative);
}

template<typename Type>
__device__ int rtgmcRepairStagedLimitedDelta(
    const uint8_t *input, const int inputPitch,
    const uint8_t *reference, const int referencePitch,
    const uint8_t *localContractPositive,
    const uint8_t *localExpandNegative,
    const int stagePitch,
    const int x,
    const int y,
    const int width,
    const int height,
    const int stageYOffset,
    const int rangeHalf,
    const int maxVal
) {
    int diff = rtgmcRepairDeltaCentered<Type>(
        input, inputPitch, reference, referencePitch,
        x, y, width, height, rangeHalf, maxVal);
    if (diff >= rangeHalf + 1) {
        int upperEnvelope = rtgmcRepairStageRead<Type>(
            localContractPositive, stagePitch, x, y - 2 + stageYOffset);
        for (int dy = -1; dy <= 2; dy++) {
            upperEnvelope = max(upperEnvelope, rtgmcRepairStageRead<Type>(
                localContractPositive, stagePitch, x, y + dy + stageYOffset));
        }
        diff = max(upperEnvelope, rangeHalf);
    } else if (diff <= rangeHalf - 1) {
        int lowerEnvelope = rtgmcRepairStageRead<Type>(
            localExpandNegative, stagePitch, x, y - 2 + stageYOffset);
        for (int dy = -1; dy <= 2; dy++) {
            lowerEnvelope = min(lowerEnvelope, rtgmcRepairStageRead<Type>(
                localExpandNegative, stagePitch, x, y + dy + stageYOffset));
        }
        diff = min(lowerEnvelope, rangeHalf);
    }
    return clamp(diff, 0, maxVal);
}

template<typename Type>
__global__ void kernel_rtgmc_shimmer_repair_apply_staged(
    uint8_t *pDst, const int dstPitch,
    const uint8_t *pInput, const int inputPitch,
    const uint8_t *pReference, const int referencePitch,
    const uint8_t *pLocalContractPositive,
    const uint8_t *pLocalExpandNegative,
    const int stagePitch,
    const int width,
    const int height,
    const int stageYOffset,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;

    const int inputValue = rtgmc_read_pix<Type>(pInput, ix, iy, inputPitch, width, height);
    const int mergedDiff = rtgmcRepairStagedLimitedDelta<Type>(
        pInput, inputPitch, pReference, referencePitch,
        pLocalContractPositive, pLocalExpandNegative, stagePitch,
        ix, iy, width, height, stageYOffset, rangeHalf, maxVal);
    rtgmc_write_pix<Type>(pDst, ix, iy, dstPitch,
        clamp(inputValue + mergedDiff - rangeHalf, 0, maxVal));
}

// 縦5画素の収縮・膨張、3x3平均、縦5画素の制限を共有メモリ上で融合する。
#define RTGMC_SHIMMER_REPAIR_TILE_W 64
#define RTGMC_SHIMMER_REPAIR_TILE_H 16
// work-groupは64x4。x方向はタイル幅と同じにして、各段のループで除算・剰余を使わないようにする。
#define RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y 4
// 最小値と最大値はそれぞれ16bitに収まるので、共有メモリでは1組を32bitで保持する。
#define RTGMC_SHIMMER_REPAIR_TILE_DELTA_W (RTGMC_SHIMMER_REPAIR_TILE_W + 2)
// 縦5tap min/max: 出力行の上下3行、左右1列
#define RTGMC_SHIMMER_REPAIR_TILE_V_H (RTGMC_SHIMMER_REPAIR_TILE_H + 6)
// 3x3平均: 出力行の上下2行
#define RTGMC_SHIMMER_REPAIR_TILE_L_H (RTGMC_SHIMMER_REPAIR_TILE_H + 4)

template<typename Type>
__global__ void kernel_rtgmc_shimmer_repair_staged_tile(
    uint8_t *pDst, const int dstPitch,
    const uint8_t *pInput, const int inputPitch,
    const uint8_t *pReference, const int referencePitch,
    const int width,
    const int height,
    const int rangeHalf, const int maxVal
) {
    __shared__ uint32_t vertical[RTGMC_SHIMMER_REPAIR_TILE_V_H][RTGMC_SHIMMER_REPAIR_TILE_DELTA_W];
    __shared__ uint32_t local[RTGMC_SHIMMER_REPAIR_TILE_L_H][RTGMC_SHIMMER_REPAIR_TILE_W + 1];

    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int x0 = blockIdx.x * RTGMC_SHIMMER_REPAIR_TILE_W;
    const int y0 = blockIdx.y * RTGMC_SHIMMER_REPAIR_TILE_H;
    const uint8_t *input = (const uint8_t *)pInput;
    const uint8_t *reference = (const uint8_t *)pReference;

    if constexpr (sizeof(Type) == 1) {
        // 8bit内側タイルでは境界clampを排除し、Stage 1+2で読んだ(input, diff)を共有メモリへ保持して
        // Stage 4のグローバル再読込を完全に撤去する。Stage 4は連続4行の縦スライディング窓でshared読込も削減する。
        __shared__ uint16_t origInDiff[RTGMC_SHIMMER_REPAIR_TILE_H][RTGMC_SHIMMER_REPAIR_TILE_W + 1];
        const bool fastInterior = (x0 >= 1) && (x0 + RTGMC_SHIMMER_REPAIR_TILE_W < width)
            && (y0 >= 5) && (y0 + RTGMC_SHIMMER_REPAIR_TILE_H + 5 <= height);
        constexpr int rows = (RTGMC_SHIMMER_REPAIR_TILE_V_H + RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y - 1) / RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y;
        const int iyBegin = ly * rows;
        const int iyEnd = min(iyBegin + rows, RTGMC_SHIMMER_REPAIR_TILE_V_H);
        if (fastInterior) {
            for (int ix = lx; ix < RTGMC_SHIMMER_REPAIR_TILE_DELTA_W; ix += RTGMC_SHIMMER_REPAIR_TILE_W) {
                const int px = x0 - 1 + ix;
                const uint8_t *inCol = input + px;
                const uint8_t *refCol = reference + px;
                const int base = y0 - 5 + iyBegin;
                int a = clamp((int)refCol[(base + 0) * referencePitch] - (int)inCol[(base + 0) * inputPitch] + rangeHalf, 0, maxVal);
                int b = clamp((int)refCol[(base + 1) * referencePitch] - (int)inCol[(base + 1) * inputPitch] + rangeHalf, 0, maxVal);
                int c = clamp((int)refCol[(base + 2) * referencePitch] - (int)inCol[(base + 2) * inputPitch] + rangeHalf, 0, maxVal);
                int d = clamp((int)refCol[(base + 3) * referencePitch] - (int)inCol[(base + 3) * inputPitch] + rangeHalf, 0, maxVal);
                const bool saveCol = (ix >= 1 && ix <= RTGMC_SHIMMER_REPAIR_TILE_W);
                for (int iy = iyBegin; iy < iyEnd; iy++) {
                    const int curY = y0 - 1 + iy;
                    const int inVal = (int)inCol[curY * inputPitch];
                    const int refVal = (int)refCol[curY * referencePitch];
                    const int e = clamp(refVal - inVal + rangeHalf, 0, maxVal);
                    if (saveCol) {
                        const int oy = iy - 1;
                        if ((unsigned int)oy < (unsigned int)RTGMC_SHIMMER_REPAIR_TILE_H) {
                            origInDiff[oy][ix - 1] = (uint16_t)(((uint32_t)inVal << 8) | (uint32_t)e);
                        }
                    }
                    const int positive = min(min(min(a, b), min(c, d)), e);
                    const int negative = max(max(max(a, b), max(c, d)), e);
                    vertical[iy][ix] = ((uint32_t)negative << 16) | (uint32_t)positive;
                    a = b; b = c; c = d; d = e;
                }
            }
            __syncthreads();
            constexpr int localRows = RTGMC_SHIMMER_REPAIR_TILE_L_H / RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y;
            auto h3 = [&](int r) {
                return vertical[r][lx] + vertical[r][lx + 1] + vertical[r][lx + 2];
            };
            uint32_t h0 = h3(ly * localRows), h1 = h3(ly * localRows + 1);
            for (int iy = ly * localRows; iy < (ly + 1) * localRows; iy++) {
                const uint32_t h2 = h3(iy + 2);
                const uint32_t center = vertical[iy + 1][lx + 1];
                uint32_t positive = center & 0xffffu, negative = center >> 16;
                const uint32_t sum = h0 + h1 + h2;
                positive = min(positive, (((sum & 0xffffu) + 4u) * 7282u) >> 16);
                negative = max(negative, (((sum >> 16) + 4u) * 7282u) >> 16);
                local[iy][lx] = (negative << 16) | positive;
                h0 = h1; h1 = h2;
            }
            __syncthreads();
            const int x = x0 + lx;
            const int iyBase = ly * 4;
            uint32_t w0 = local[iyBase + 0][lx];
            uint32_t w1 = local[iyBase + 1][lx];
            uint32_t w2 = local[iyBase + 2][lx];
            uint32_t w3 = local[iyBase + 3][lx];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int iy = iyBase + k;
                const uint32_t w4 = local[iy + 4][lx];
                const uint32_t packed = (uint32_t)origInDiff[iy][lx];
                const int inputValue = (int)(packed >> 8);
                int diff = (int)(packed & 0xffu);
                if (diff >= rangeHalf + 1) {
                    uint32_t upper = max(max(w0 & 0xffffu, w1 & 0xffffu), max(max(w2 & 0xffffu, w3 & 0xffffu), w4 & 0xffffu));
                    diff = max((int)upper, rangeHalf);
                } else if (diff <= rangeHalf - 1) {
                    uint32_t lower = min(min(w0 >> 16, w1 >> 16), min(min(w2 >> 16, w3 >> 16), w4 >> 16));
                    diff = min((int)lower, rangeHalf);
                }
                diff = clamp(diff, 0, maxVal);
                pDst[(y0 + iy) * dstPitch + x] = (uint8_t)clamp(inputValue + diff - rangeHalf, 0, maxVal);
                w0 = w1; w1 = w2; w2 = w3; w3 = w4;
            }
            return;
        }
    }

    // 連続行の差分をレジスタに残し、窓を1行ずつ進めて縦5画素の最小値と最大値を求める。
    const auto delta = [&](int x, int y) {
        return rtgmcRepairDeltaCentered<Type>(input, inputPitch, reference, referencePitch, x, y, width, height, rangeHalf, maxVal);
    };
    constexpr int rows = (RTGMC_SHIMMER_REPAIR_TILE_V_H + RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y - 1) / RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y;
    for (int ix = lx; ix < RTGMC_SHIMMER_REPAIR_TILE_DELTA_W; ix += RTGMC_SHIMMER_REPAIR_TILE_W) {
        const int px = x0 - 1 + ix;
        const int base = y0 - 5 + ly * rows;
        int a = delta(px, base), b = delta(px, base + 1), c = delta(px, base + 2), d = delta(px, base + 3);
        for (int iy = ly * rows; iy < min((ly + 1) * rows, RTGMC_SHIMMER_REPAIR_TILE_V_H); iy++) {
            const int e = delta(px, y0 - 1 + iy);
            const int positive = min(min(min(a, b), min(c, d)), e);
            const int negative = max(max(max(a, b), max(c, d)), e);
            vertical[iy][ix] = ((uint32_t)negative << 16) | positive;
            a = b; b = c; c = d; d = e;
        }
    }
    __syncthreads();

    // 8bitの9画素和は最大2295なので、上下16bitをまとめて加算できる。
    // 16bit入力では桁上がりを避けるため、加算時だけ各32bitに広げる。
    using Sum = typename std::conditional<sizeof(Type) == 1, uint32_t, uint64_t>::type;
    const auto expand = [](uint32_t v) -> Sum {
        if constexpr (sizeof(Type) == 1) return v;
        return ((uint64_t)(v >> 16) << 32) | (v & 0xffffu);
    };
    const auto horizontal = [&](int r) {
        return expand(vertical[r][lx]) + expand(vertical[r][lx + 1]) + expand(vertical[r][lx + 2]);
    };
    constexpr int localRows = RTGMC_SHIMMER_REPAIR_TILE_L_H / RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y;
    static_assert(localRows * RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y == RTGMC_SHIMMER_REPAIR_TILE_L_H);
    Sum h0 = horizontal(ly * localRows), h1 = horizontal(ly * localRows + 1);
    for (int iy = ly * localRows; iy < (ly + 1) * localRows; iy++) {
        const Sum h2 = horizontal(iy + 2);
        const int logicalY = y0 - 2 + iy;
        const uint32_t center = vertical[iy + 1][lx + 1];
        uint32_t positive = center & 0xffffu, negative = center >> 16;
        if (x0 + lx > 0 && x0 + lx < width - 1 && logicalY > 0 && logicalY < height - 1) {
            const Sum sum = h0 + h1 + h2;
            constexpr int shift = sizeof(Sum) * 4;
            positive = min(positive, ((uint32_t)(sum & ((Sum(1) << shift) - 1)) + 4u) / 9u);
            negative = max(negative, ((uint32_t)(sum >> shift) + 4u) / 9u);
        }
        local[iy][lx] = (negative << 16) | positive;
        h0 = h1; h1 = h2;
    }
    __syncthreads();

    // 縦5tap envelopeで制限して適用 (apply_staged): logical (x0+lx, y0+iy)、local行 iy..iy+4
    const int x = x0 + lx;
    if (x >= width) {
        return;
    }
    for (int iy = ly; iy < RTGMC_SHIMMER_REPAIR_TILE_H; iy += RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y) {
        const int y = y0 + iy;
        if (y >= height) {
            break;
        }
        int diff = delta(x, y);
        if (diff >= rangeHalf + 1) {
            int upperEnvelope = (local[iy][lx] & 0xffffu);
            for (int dy = 1; dy < 5; dy++) {
                upperEnvelope = max(upperEnvelope, (int)(local[iy + dy][lx] & 0xffffu));
            }
            diff = max(upperEnvelope, rangeHalf);
        } else if (diff <= rangeHalf - 1) {
            int lowerEnvelope = (local[iy][lx] >> 16);
            for (int dy = 1; dy < 5; dy++) {
                lowerEnvelope = min(lowerEnvelope, (int)(local[iy + dy][lx] >> 16));
            }
            diff = min(lowerEnvelope, rangeHalf);
        }
        diff = clamp(diff, 0, maxVal);
        const int inputValue = rtgmc_read_pix<Type>(input, x, y, inputPitch, width, height);
        rtgmc_write_pix<Type>((uint8_t *)pDst, x, y, dstPitch, clamp(inputValue + diff - rangeHalf, 0, maxVal));
    }
}

template<typename Type>
__global__ void kernel_rtgmc_shimmer_repair_apply_fused_staged(
    uint8_t *pDst, const int dstPitch,
    uint8_t *pCorrectionDelta, const int correctionDeltaPitch,
    uint8_t *pPositiveCorrectionGate, const int positiveCorrectionGatePitch,
    uint8_t *pNegativeCorrectionGate, const int negativeCorrectionGatePitch,
    const uint8_t *pInput, const int inputPitch,
    const uint8_t *pReference, const int referencePitch,
    const uint8_t *pLocalContractPositive,
    const uint8_t *pLocalExpandNegative,
    const int stagePitch,
    const int width,
    const int height,
    const int stageYOffset,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;

    const int inputValue = rtgmc_read_pix<Type>(pInput, ix, iy, inputPitch, width, height);
    const int referenceValue = rtgmc_read_pix<Type>(pReference, ix, iy, referencePitch, width, height);
    const int signedDelta = referenceValue - inputValue;
    const int mergedDiff = rtgmcRepairStagedLimitedDelta<Type>(
        pInput, inputPitch, pReference, referencePitch,
        pLocalContractPositive, pLocalExpandNegative, stagePitch,
        ix, iy, width, height, stageYOffset, rangeHalf, maxVal);
    const int selectedSigned = mergedDiff - rangeHalf;
    const int positiveGateSigned = (signedDelta > 0 && selectedSigned > 0) ? selectedSigned : 0;
    const int negativeGateSigned = (signedDelta < 0 && selectedSigned < 0) ? selectedSigned : 0;

    rtgmc_write_pix<Type>(pCorrectionDelta, ix, iy, correctionDeltaPitch,
        rtgmcShimmerRepairSignedToDiff<Type>(signedDelta, rangeHalf, maxVal));
    rtgmc_write_pix<Type>(pPositiveCorrectionGate, ix, iy, positiveCorrectionGatePitch,
        rtgmcShimmerRepairSignedToDiff<Type>(positiveGateSigned, rangeHalf, maxVal));
    rtgmc_write_pix<Type>(pNegativeCorrectionGate, ix, iy, negativeCorrectionGatePitch,
        rtgmcShimmerRepairSignedToDiff<Type>(negativeGateSigned, rangeHalf, maxVal));
    rtgmc_write_pix<Type>(pDst, ix, iy, dstPitch,
        clamp(inputValue + selectedSigned, 0, maxVal));
}

template<typename Type>
__global__ void kernel_rtgmc_shimmer_repair_copy(
    uint8_t *pDst, const int dstPitch,
    const uint8_t *pSrc, const int srcPitch,
    const int width,
    const int height,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;
    const int value = rtgmc_read_pix<Type>(pSrc, ix, iy, srcPitch, width, height);
    rtgmc_write_pix<Type>(pDst, ix, iy, dstPitch, value);
    (void)maxVal;
}

template<typename Type, int THIN_LEVEL, int PAD_LEVEL>
__global__ void kernel_rtgmc_shimmer_repair_apply(
    uint8_t *pDst, const int dstPitch,
    const uint8_t *pInput, const int inputPitch,
    const uint8_t *pReference, const int referencePitch,
    const int width,
    const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;

    const int inputValue = rtgmc_read_pix<Type>(pInput, ix, iy, inputPitch, width, height);
    const int mergedDiff = rtgmcRepairLimitedDelta<Type, THIN_LEVEL, PAD_LEVEL>(
        pInput, inputPitch, pReference, referencePitch, ix, iy, width, height, rangeHalf, maxVal);

    rtgmc_write_pix<Type>(pDst, ix, iy, dstPitch,
        clamp(inputValue + mergedDiff - rangeHalf, 0, maxVal));
}

template<typename Type, int THIN_LEVEL, int PAD_LEVEL>
__global__ void kernel_rtgmc_shimmer_repair_apply_fused(
    uint8_t *pDst, const int dstPitch,
    uint8_t *pCorrectionDelta, const int correctionDeltaPitch,
    uint8_t *pPositiveCorrectionGate, const int positiveCorrectionGatePitch,
    uint8_t *pNegativeCorrectionGate, const int negativeCorrectionGatePitch,
    const uint8_t *pInput, const int inputPitch,
    const uint8_t *pReference, const int referencePitch,
    const int width,
    const int height,
    const int rangeHalf,
    const int maxVal
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;

    const int inputValue = rtgmc_read_pix<Type>(pInput, ix, iy, inputPitch, width, height);
    const int referenceValue = rtgmc_read_pix<Type>(pReference, ix, iy, referencePitch, width, height);
    const int signedDelta = referenceValue - inputValue;
    const int mergedDiff = rtgmcRepairLimitedDelta<Type, THIN_LEVEL, PAD_LEVEL>(
        pInput, inputPitch, pReference, referencePitch, ix, iy, width, height, rangeHalf, maxVal);
    const int selectedSigned = mergedDiff - rangeHalf;
    const int positiveGateSigned = (signedDelta > 0 && selectedSigned > 0) ? selectedSigned : 0;
    const int negativeGateSigned = (signedDelta < 0 && selectedSigned < 0) ? selectedSigned : 0;

    rtgmc_write_pix<Type>(pCorrectionDelta, ix, iy, correctionDeltaPitch,
        rtgmcShimmerRepairSignedToDiff<Type>(signedDelta, rangeHalf, maxVal));
    rtgmc_write_pix<Type>(pPositiveCorrectionGate, ix, iy, positiveCorrectionGatePitch,
        rtgmcShimmerRepairSignedToDiff<Type>(positiveGateSigned, rangeHalf, maxVal));
    rtgmc_write_pix<Type>(pNegativeCorrectionGate, ix, iy, negativeCorrectionGatePitch,
        rtgmcShimmerRepairSignedToDiff<Type>(negativeGateSigned, rangeHalf, maxVal));
    rtgmc_write_pix<Type>(pDst, ix, iy, dstPitch,
        clamp(inputValue + selectedSigned, 0, maxVal));
}

#if !defined(NVENC_RTGMC_SHIMMER_REPAIR_BUILD_FUSED)
// 同じ座標の4画素がすべて一致すれば補正を省略する。端数は有効画素だけを扱う。
template<int THIN_LEVEL, int PAD_LEVEL>
__global__ void kernel_rtgmc_shimmer_repair_apply_uv_u8x4(
    RtgmcRepairChromaPlane u, RtgmcRepairChromaPlane v, int width, int height) {
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const auto p = blockIdx.z ? v : u;
    auto dst = p.dst + y * p.dstPitch + x;
    const auto in = p.input + y * p.inputPitch + x;
    const auto ref = p.reference + y * p.referencePitch + x;
    const bool full = x + 4 <= width;
    const uint32_t a = full ? *reinterpret_cast<const uint32_t *>(in) : 0;
    const uint32_t b = full ? *reinterpret_cast<const uint32_t *>(ref) : 0;
    uint32_t out = a;
    if (!full || a != b) {
        #pragma unroll 1
        for (int i = 0; i < min(4, width - x); i++) {
            const int shift = i * 8;
            const int src = full ? ((a >> shift) & 255u) : in[i];
            const int val = full ? ((b >> shift) & 255u) : ref[i];
            int result = src;
            if (src != val) {
                const int diff = rtgmcRepairLimitedDelta<uint8_t, THIN_LEVEL, PAD_LEVEL>(
                    p.input, p.inputPitch, p.reference, p.referencePitch, x + i, y, width, height, 128, 255);
                result = clamp(src + diff - 128, 0, 255);
            }
            if (full) out = (out & ~(255u << shift)) | ((uint32_t)result << shift);
            else dst[i] = (uint8_t)result;
        }
    }
    if (full) *reinterpret_cast<uint32_t *>(dst) = out;
}

template<typename Type, int THIN_LEVEL, int PAD_LEVEL>
static bool launchRtgmcShimmerRepairApplyByProfile(
    const int thinLevel, const int padLevel,
    const dim3 gridSize, const dim3 blockSize, cudaStream_t stream,
    uint8_t *pDst, const int dstPitch,
    const uint8_t *pInput, const int inputPitch,
    const uint8_t *pReference, const int referencePitch,
    const int width, const int height,
    const int rangeHalf, const int maxVal, RtgmcRepairChromaPlane planeV) {
    if (thinLevel == THIN_LEVEL && padLevel == PAD_LEVEL) {
        if constexpr (sizeof(Type) == 1) {
            if (planeV.dst) {
                const RtgmcRepairChromaPlane planeU = { pDst, dstPitch, pInput, inputPitch, pReference, referencePitch };
                kernel_rtgmc_shimmer_repair_apply_uv_u8x4<THIN_LEVEL, PAD_LEVEL><<<gridSize, blockSize, 0, stream>>>(
                    planeU, planeV, width, height);
                return true;
            }
        }
        kernel_rtgmc_shimmer_repair_apply<Type, THIN_LEVEL, PAD_LEVEL><<<gridSize, blockSize, 0, stream>>>(
            pDst, dstPitch,
            pInput, inputPitch,
            pReference, referencePitch,
            width, height,
            rangeHalf, maxVal);
        return true;
    }
    if constexpr (PAD_LEVEL < RGY_RTGMC_REPAIR_MAX_RESTORE_PADDING_LEVEL) {
        return launchRtgmcShimmerRepairApplyByProfile<Type, THIN_LEVEL, PAD_LEVEL + 1>(
            thinLevel, padLevel, gridSize, blockSize, stream,
            pDst, dstPitch, pInput, inputPitch, pReference, referencePitch,
            width, height, rangeHalf, maxVal, planeV);
    } else if constexpr (THIN_LEVEL < RGY_RTGMC_REPAIR_MAX_THIN_REJECT_LEVEL) {
        return launchRtgmcShimmerRepairApplyByProfile<Type, THIN_LEVEL + 1, RGY_RTGMC_REPAIR_MIN_RESTORE_PADDING_LEVEL>(
            thinLevel, padLevel, gridSize, blockSize, stream,
            pDst, dstPitch, pInput, inputPitch, pReference, referencePitch,
            width, height, rangeHalf, maxVal, planeV);
    } else {
        return false;
    }
}
#endif

#if !defined(NVENC_RTGMC_SHIMMER_REPAIR_BUILD_APPLY)
template<typename Type, int THIN_LEVEL, int PAD_LEVEL>
static bool launchRtgmcShimmerRepairFusedByProfile(
    const int thinLevel, const int padLevel,
    const dim3 gridSize, const dim3 blockSize, cudaStream_t stream,
    uint8_t *pDst, const int dstPitch,
    uint8_t *pCorrectionDelta, const int correctionDeltaPitch,
    uint8_t *pPositiveCorrectionGate, const int positiveCorrectionGatePitch,
    uint8_t *pNegativeCorrectionGate, const int negativeCorrectionGatePitch,
    const uint8_t *pInput, const int inputPitch,
    const uint8_t *pReference, const int referencePitch,
    const int width, const int height,
    const int rangeHalf, const int maxVal) {
    if (thinLevel == THIN_LEVEL && padLevel == PAD_LEVEL) {
        kernel_rtgmc_shimmer_repair_apply_fused<Type, THIN_LEVEL, PAD_LEVEL><<<gridSize, blockSize, 0, stream>>>(
            pDst, dstPitch,
            pCorrectionDelta, correctionDeltaPitch,
            pPositiveCorrectionGate, positiveCorrectionGatePitch,
            pNegativeCorrectionGate, negativeCorrectionGatePitch,
            pInput, inputPitch,
            pReference, referencePitch,
            width, height,
            rangeHalf, maxVal);
        return true;
    }
    if constexpr (PAD_LEVEL < RGY_RTGMC_REPAIR_MAX_RESTORE_PADDING_LEVEL) {
        return launchRtgmcShimmerRepairFusedByProfile<Type, THIN_LEVEL, PAD_LEVEL + 1>(
            thinLevel, padLevel, gridSize, blockSize, stream,
            pDst, dstPitch,
            pCorrectionDelta, correctionDeltaPitch,
            pPositiveCorrectionGate, positiveCorrectionGatePitch,
            pNegativeCorrectionGate, negativeCorrectionGatePitch,
            pInput, inputPitch, pReference, referencePitch,
            width, height, rangeHalf, maxVal);
    } else if constexpr (THIN_LEVEL < RGY_RTGMC_REPAIR_MAX_THIN_REJECT_LEVEL) {
        return launchRtgmcShimmerRepairFusedByProfile<Type, THIN_LEVEL + 1, RGY_RTGMC_REPAIR_MIN_RESTORE_PADDING_LEVEL>(
            thinLevel, padLevel, gridSize, blockSize, stream,
            pDst, dstPitch,
            pCorrectionDelta, correctionDeltaPitch,
            pPositiveCorrectionGate, positiveCorrectionGatePitch,
            pNegativeCorrectionGate, negativeCorrectionGatePitch,
            pInput, inputPitch, pReference, referencePitch,
            width, height, rangeHalf, maxVal);
    } else {
        return false;
    }
}

#endif

#if defined(NVENC_RTGMC_SHIMMER_REPAIR_KERNEL_ONLY)
#if defined(NVENC_RTGMC_SHIMMER_REPAIR_BUILD_APPLY)
// 32レーンで左右4画素ずつを含む128画素を読み、中央120画素を出力する。
static __global__ void kernel_rtgmc_shimmer_repair_staged_tile_u8x4(
    uint8_t *dst, int dstPitch, const uint8_t *input, int inputPitch,
    const uint8_t *reference, int referencePitch, int width, int height) {
    __shared__ uint32_t pos[22][32], neg[22][32];
    __shared__ uint32_t upper[20][30], lower[20][30];
    __shared__ uint32_t original[16][30], delta[16][30];
    constexpr uint32_t bias = 0x80808080u;
    const int lx = threadIdx.x, ly = threadIdx.y;
    const int x = (int)blockIdx.x * 120 + (lx - 1) * 4;
    const int y0 = blockIdx.y * 16;
    const auto load = [&](const uint8_t *src, int pitch, int y) {
        const auto row = src + clamp(y, 0, height - 1) * pitch;
        if (x >= 0 && x + 4 <= width) return *reinterpret_cast<const uint32_t *>(row + x);
        uint32_t v = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) v |= (uint32_t)row[clamp(x + i, 0, width - 1)] << (8 * i);
        return v;
    };
    // 符号ビットを反転して符号付き飽和減算を行い、差分を128中心に戻す。
    uint32_t a = 0, b = 0, c = 0, d = 0;
    for (int r = ly * 6 - 4; r < min(ly * 6 + 6, 22); r++) {
        const uint32_t in = load(input, inputPitch, y0 + r - 1);
        const uint32_t ref = load(reference, referencePitch, y0 + r - 1);
        const uint32_t e = __vsubss4(ref ^ bias, in ^ bias) ^ bias;
        if (r >= ly * 6) {
            pos[r][lx] = __vminu4(__vminu4(a, b), __vminu4(__vminu4(c, d), e));
            neg[r][lx] = __vmaxu4(__vmaxu4(a, b), __vmaxu4(__vmaxu4(c, d), e));
            if (lx > 0 && lx < 31 && r >= 1 && r <= 16) {
                original[r - 1][lx - 1] = in;
                delta[r - 1][lx - 1] = e;
            }
        }
        a = b; b = c; c = d; d = e;
    }
    __syncthreads();

    const int col = lx - 1;
    if (lx > 0 && lx < 31) {
        // 偶数列と奇数列を各16bitに広げて加算し、3行の合計後に丸める。
        const auto horizontal = [&](const uint32_t *row) {
            const uint32_t mid = row[lx];
            const uint32_t left = __byte_perm(row[lx - 1], mid, 0x6543);
            const uint32_t right = __byte_perm(mid, row[lx + 1], 0x4321);
            constexpr uint32_t mask = 0x00ff00ffu;
            return make_uint2((left & mask) + (mid & mask) + (right & mask),
                ((left >> 8) & mask) + ((mid >> 8) & mask) + ((right >> 8) & mask));
        };
        const auto filter = [&](const uint32_t tile[][32], uint32_t out[][30], bool positive) {
            uint2 h0 = horizontal(tile[ly * 5]), h1 = horizontal(tile[ly * 5 + 1]);
            #pragma unroll
            for (int r = ly * 5; r < ly * 5 + 5; r++) {
                const uint2 h2 = horizontal(tile[r + 2]);
                const uint32_t even = h0.x + h1.x + h2.x, odd = h0.y + h1.y + h2.y;
                const int y = y0 + r - 2;
                uint32_t mean = 0;
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const uint32_t sum = (((i & 1) ? odd : even) >> (16 * (i / 2))) & 65535u;
                    const bool inside = x + i > 0 && x + i < width - 1 && y > 0 && y < height - 1;
                    mean |= (inside ? (sum + 4) / 9 : (positive ? 255u : 0u)) << (8 * i);
                }
                const uint32_t center = tile[r + 1][lx];
                out[r][col] = positive ? __vminu4(center, mean) : __vmaxu4(center, mean);
                h0 = h1; h1 = h2;
            }
        };
        filter(pos, upper, true);
        filter(neg, lower, false);
    }
    __syncthreads();
    if (lx == 0 || lx == 31 || x >= width) return;
    #pragma unroll
    for (int r = ly * 4; r < ly * 4 + 4; r++) {
        if (y0 + r >= height) break;
        uint32_t hi = bias, lo = bias;
        #pragma unroll
        for (int j = 0; j < 5; j++) {
            hi = __vmaxu4(hi, upper[r + j][col]);
            lo = __vminu4(lo, lower[r + j][col]);
        }
        const uint32_t diff = delta[r][col];
        const uint32_t correction = (__vcmpgtu4(diff, bias) & (hi ^ bias)) | (__vcmpltu4(diff, bias) & (lo ^ bias));
        const uint32_t result = __vaddss4(original[r][col] ^ bias, correction) ^ bias;
        auto p = dst + (y0 + r) * dstPitch + x;
        if (x + 4 <= width) *reinterpret_cast<uint32_t *>(p) = result;
        else for (int i = 0; i < width - x; i++) p[i] = (uint8_t)(result >> (8 * i));
    }
}

bool NVENC_RTGMC_SHIMMER_REPAIR_STAGED_LAUNCH_NAME(
    const dim3 gridSize, const dim3 stagedGridSize, const dim3 blockSize, cudaStream_t stream,
    uint8_t *pDst, const int dstPitch,
    uint8_t *pCorrectionDelta, const int correctionDeltaPitch,
    uint8_t *pPositiveCorrectionGate, const int positiveCorrectionGatePitch,
    uint8_t *pNegativeCorrectionGate, const int negativeCorrectionGatePitch,
    const uint8_t *pInput, const int inputPitch,
    const uint8_t *pReference, const int referencePitch,
    uint8_t *pVerticalContractPositive,
    uint8_t *pVerticalExpandNegative,
    uint8_t *pLocalContractPositive,
    uint8_t *pLocalExpandNegative,
    const int stagePitch,
    const int width, const int height, const int stageYOffset,
    const int rangeHalf, const int maxVal) {
    const bool fused = pCorrectionDelta != nullptr
        && pPositiveCorrectionGate != nullptr
        && pNegativeCorrectionGate != nullptr;
    // 中間段のダンプ時は3段版を維持し、環境変数が0のときも従来経路へ戻す。
    static const bool tileEnabled = []() {
        const auto value = std::getenv("NVENC_RTGMC_SHIMMER_REPAIR_TILE");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    if (!fused && tileEnabled) {
        if constexpr (sizeof(NVENC_RTGMC_SHIMMER_REPAIR_TYPE) == 1) {
            if (maxVal == 255 && (((uintptr_t)pDst | (uintptr_t)pInput | (uintptr_t)pReference
                | dstPitch | inputPitch | referencePitch) & 3) == 0) {
                const dim3 grid((width + 119) / 120, (height + 15) / 16);
                kernel_rtgmc_shimmer_repair_staged_tile_u8x4<<<grid, dim3(32, 4), 0, stream>>>(
                    pDst, dstPitch, pInput, inputPitch, pReference, referencePitch, width, height);
                return true;
            }
        }
        const dim3 tileBlock(RTGMC_SHIMMER_REPAIR_TILE_W, RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y);
        const dim3 tileGrid((width + RTGMC_SHIMMER_REPAIR_TILE_W - 1) / RTGMC_SHIMMER_REPAIR_TILE_W,
            (height + RTGMC_SHIMMER_REPAIR_TILE_H - 1) / RTGMC_SHIMMER_REPAIR_TILE_H);
        kernel_rtgmc_shimmer_repair_staged_tile<NVENC_RTGMC_SHIMMER_REPAIR_TYPE><<<tileGrid, tileBlock, 0, stream>>>(
            pDst, dstPitch, pInput, inputPitch, pReference, referencePitch,
            width, height, rangeHalf, maxVal);
        return true;
    }
    kernel_rtgmc_shimmer_repair_stage_vertical<NVENC_RTGMC_SHIMMER_REPAIR_TYPE><<<stagedGridSize, blockSize, 0, stream>>>(
        pVerticalContractPositive, pVerticalExpandNegative, stagePitch,
        pInput, inputPitch, pReference, referencePitch,
        width, height, stageYOffset, rangeHalf, maxVal);
    kernel_rtgmc_shimmer_repair_stage_local<NVENC_RTGMC_SHIMMER_REPAIR_TYPE><<<stagedGridSize, blockSize, 0, stream>>>(
        pLocalContractPositive, pLocalExpandNegative,
        pVerticalContractPositive, pVerticalExpandNegative, stagePitch,
        width, height, stageYOffset);
    if (fused) {
        kernel_rtgmc_shimmer_repair_apply_fused_staged<NVENC_RTGMC_SHIMMER_REPAIR_TYPE><<<gridSize, blockSize, 0, stream>>>(
            pDst, dstPitch,
            pCorrectionDelta, correctionDeltaPitch,
            pPositiveCorrectionGate, positiveCorrectionGatePitch,
            pNegativeCorrectionGate, negativeCorrectionGatePitch,
            pInput, inputPitch, pReference, referencePitch,
            pLocalContractPositive, pLocalExpandNegative, stagePitch,
            width, height, stageYOffset, rangeHalf, maxVal);
    } else {
        kernel_rtgmc_shimmer_repair_apply_staged<NVENC_RTGMC_SHIMMER_REPAIR_TYPE><<<gridSize, blockSize, 0, stream>>>(
            pDst, dstPitch,
            pInput, inputPitch, pReference, referencePitch,
            pLocalContractPositive, pLocalExpandNegative, stagePitch,
            width, height, stageYOffset, rangeHalf, maxVal);
    }
    return true;
}

bool NVENC_RTGMC_SHIMMER_REPAIR_COPY_LAUNCH_NAME(
    const dim3 gridSize, const dim3 blockSize, cudaStream_t stream,
    uint8_t *pDst, const int dstPitch, const uint8_t *pSrc, const int srcPitch,
    const int width, const int height, const int maxVal) {
    kernel_rtgmc_shimmer_repair_copy<NVENC_RTGMC_SHIMMER_REPAIR_TYPE><<<gridSize, blockSize, 0, stream>>>(
        pDst, dstPitch, pSrc, srcPitch, width, height, maxVal);
    return true;
}

bool NVENC_RTGMC_SHIMMER_REPAIR_LAUNCH_NAME(
    const int thinLevel, const int padLevel, const dim3 gridSize, const dim3 blockSize, cudaStream_t stream,
    uint8_t *pDst, const int dstPitch, const uint8_t *pInput, const int inputPitch, const uint8_t *pReference, const int referencePitch,
    const int width, const int height, const int rangeHalf, const int maxVal, RtgmcRepairChromaPlane planeV) {
    return launchRtgmcShimmerRepairApplyByProfile<NVENC_RTGMC_SHIMMER_REPAIR_TYPE, RGY_RTGMC_REPAIR_MIN_THIN_REJECT_LEVEL, RGY_RTGMC_REPAIR_MIN_RESTORE_PADDING_LEVEL>(
        thinLevel, padLevel, gridSize, blockSize, stream, pDst, dstPitch, pInput, inputPitch, pReference, referencePitch, width, height, rangeHalf, maxVal, planeV);
}
#else
bool NVENC_RTGMC_SHIMMER_REPAIR_LAUNCH_NAME(
    const int thinLevel, const int padLevel, const dim3 gridSize, const dim3 blockSize, cudaStream_t stream,
    uint8_t *pDst, const int dstPitch, uint8_t *pCorrectionDelta, const int correctionDeltaPitch,
    uint8_t *pPositiveCorrectionGate, const int positiveCorrectionGatePitch, uint8_t *pNegativeCorrectionGate, const int negativeCorrectionGatePitch,
    const uint8_t *pInput, const int inputPitch, const uint8_t *pReference, const int referencePitch,
    const int width, const int height, const int rangeHalf, const int maxVal) {
    return launchRtgmcShimmerRepairFusedByProfile<NVENC_RTGMC_SHIMMER_REPAIR_TYPE, RGY_RTGMC_REPAIR_MIN_THIN_REJECT_LEVEL, RGY_RTGMC_REPAIR_MIN_RESTORE_PADDING_LEVEL>(
        thinLevel, padLevel, gridSize, blockSize, stream, pDst, dstPitch, pCorrectionDelta, correctionDeltaPitch,
        pPositiveCorrectionGate, positiveCorrectionGatePitch, pNegativeCorrectionGate, negativeCorrectionGatePitch,
        pInput, inputPitch, pReference, referencePitch, width, height, rangeHalf, maxVal);
}
#endif
#endif

