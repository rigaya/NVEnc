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

#include "NVEncFilterKfm.h"
#include "rgy_cuda_util_kernel.h"
#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)

static const int KFM_PAD_BLOCK_X = 32;
static const int KFM_PAD_BLOCK_Y = 8;

// 16byte整列のYV12ではUとVを横に並べた仮想行とし、3プレーンを1回で転送する。
struct KfmCopyPlanes {
    uint8_t *ptr[3];
    int pitch[3];
};

template<bool pad>
__global__ void kernel_kfm_copy_frame(KfmCopyPlanes dst, KfmCopyPlanes src, int width16, int height, int vpad) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width16 || y >= height + height / 2) return;
    const auto copy = [&](int plane, int column, int row) {
        const auto value = ((const uint4 *)(src.ptr[plane] + row * src.pitch[plane]))[column];
        ((uint4 *)(dst.ptr[plane] + row * dst.pitch[plane]))[column] = value;
        if constexpr (pad) {
            // コピー先は余白を除いたビュー。端の行だけ同じ値を親フレームの余白にも書く。
            const int rows = height >> (plane != 0);
            const int margin = vpad >> (plane != 0);
            if (row < margin) {
                ((uint4 *)(dst.ptr[plane] + (-1 - row) * dst.pitch[plane]))[column] = value;
            }
            if (row >= rows - margin) {
                ((uint4 *)(dst.ptr[plane] + (2 * rows - 1 - row) * dst.pitch[plane]))[column] = value;
            }
        }
    };
    if (y < height) {
        copy(0, x, y);
    } else if (x < width16 / 2) {
        copy(1, x, y - height);
    } else {
        copy(2, x - width16 / 2, y - height);
    }
}

RGY_ERR run_kfm_copy_frame(RGYFrameInfo *dst, const RGYFrameInfo *src, cudaStream_t stream, RGYFrameInfo *padded) {
    const auto fallback = [&]() {
        auto sts = copyFrameAsync(dst, src, stream);
        if (padded && sts == RGY_ERR_NONE) {
            for (int i = 0; i < RGY_CSP_PLANES[dst->csp]; i++) {
                auto plane = getPlane(padded, (RGY_PLANE)i);
                const int height = getPlane(dst, (RGY_PLANE)i).height;
                sts = run_kfm_padv_inplace_plane(&plane, height, (plane.height - height) / 2, stream);
                if (sts != RGY_ERR_NONE) break;
            }
        }
        return sts;
    };
    if (dst->csp != RGY_CSP_YV12 || src->csp != dst->csp || dst->width != src->width || dst->height != src->height
        || dst->mem_type != RGY_MEM_TYPE_GPU || src->mem_type != RGY_MEM_TYPE_GPU || dst->singleAlloc || src->singleAlloc
        || (dst->width & 31) || (dst->height & 1)) {
        return fallback();
    }
    KfmCopyPlanes in, out;
    for (int i = 0; i < 3; i++) {
        const int width = dst->width >> (i > 0);
        if (!dst->ptr[i] || !src->ptr[i] || dst->pitch[i] < width || src->pitch[i] < width
            || (((uintptr_t)dst->ptr[i] | (uintptr_t)src->ptr[i] | dst->pitch[i] | src->pitch[i]) & 15)) {
            return fallback();
        }
        in.ptr[i] = src->ptr[i];
        in.pitch[i] = src->pitch[i];
        out.ptr[i] = dst->ptr[i];
        out.pitch[i] = dst->pitch[i];
    }
    const dim3 block(32, 8);
    const dim3 grid(divCeil(dst->width / 16, block.x), divCeil(dst->height * 3 / 2, block.y));
    if (padded) {
        const int vpad = (padded->height - dst->height) / 2;
        kernel_kfm_copy_frame<true><<<grid, block, 0, stream>>>(out, in, dst->width / 16, dst->height, vpad);
    } else {
        kernel_kfm_copy_frame<false><<<grid, block, 0, stream>>>(out, in, dst->width / 16, dst->height, 0);
    }
    return err_to_rgy(cudaGetLastError());
}

__device__ int kfm_mirror_index(const int pos, const int size) {
    if (pos < 0) {
        return -pos - 1;
    }
    if (pos >= size) {
        return size - (pos - size) - 1;
    }
    return pos;
}

template<typename Type>
__global__ void kernel_kfm_pad(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width,
    const int height,
    const int vpad) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int paddedHeight = height + vpad * 2;
    if (x >= width || y >= paddedHeight) return;

    const int srcY = kfm_mirror_index(y - vpad, height);
    const Type *pSrc = (const Type *)(src + srcY * srcPitch + x * (int)sizeof(Type));
    Type *pDst = (Type *)(dst + y * dstPitch + x * (int)sizeof(Type));
    pDst[0] = pSrc[0];
}

template<typename Type>
__global__ void kernel_kfm_padv_inplace(
    uint8_t *dst,
    const int dstPitch,
    const int width,
    const int height,
    const int vpad) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= vpad * 2) return;

    const bool bottom = y >= vpad;
    const int dstY = bottom ? height + vpad + (y - vpad) : y;
    const int srcY = bottom ? height + vpad - 1 - (y - vpad) : vpad + (vpad - 1 - y);
    const Type *pSrc = (const Type *)(dst + srcY * dstPitch + x * (int)sizeof(Type));
    Type *pDst = (Type *)(dst + dstY * dstPitch + x * (int)sizeof(Type));
    pDst[0] = pSrc[0];
}

template<typename Type>
static RGY_ERR launch_kfm_pad_plane_t(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, int vpad, cudaStream_t stream) {
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(pOutputFrame->width, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
    kernel_kfm_pad<Type><<<grid, block, 0, stream>>>(
        (uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
        (const uint8_t *)pInputFrame->ptr[0], pInputFrame->pitch[0],
        pOutputFrame->width, pInputFrame->height, vpad);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR launch_kfm_padv_inplace_plane_t(RGYFrameInfo *pFrame, int srcHeight, int vpad, cudaStream_t stream) {
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(pFrame->width, (int)block.x), divCeil(vpad * 2, (int)block.y));
    kernel_kfm_padv_inplace<Type><<<grid, block, 0, stream>>>(
        (uint8_t *)pFrame->ptr[0], pFrame->pitch[0],
        pFrame->width, srcHeight, vpad);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_pad_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, int vpad, cudaStream_t stream) {
    if (!pOutputFrame || !pInputFrame || !pOutputFrame->ptr[0] || !pInputFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    if (RGY_CSP_BIT_DEPTH[pOutputFrame->csp] > 8) {
        return launch_kfm_pad_plane_t<uint16_t>(pOutputFrame, pInputFrame, vpad, stream);
    }
    return launch_kfm_pad_plane_t<uint8_t>(pOutputFrame, pInputFrame, vpad, stream);
}

RGY_ERR run_kfm_padv_inplace_plane(RGYFrameInfo *pFrame, int srcHeight, int vpad, cudaStream_t stream) {
    if (!pFrame || !pFrame->ptr[0] || srcHeight <= 0 || vpad <= 0 || pFrame->height != srcHeight + vpad * 2) {
        return RGY_ERR_INVALID_CALL;
    }
    if (RGY_CSP_BIT_DEPTH[pFrame->csp] > 8) {
        return launch_kfm_padv_inplace_plane_t<uint16_t>(pFrame, srcHeight, vpad, stream);
    }
    return launch_kfm_padv_inplace_plane_t<uint8_t>(pFrame, srcHeight, vpad, stream);
}

template<typename Type>
__device__ int kfm_absdiff(const Type a, const Type b) {
    if constexpr (sizeof(Type) == 4) {
        return __vsadu4(a, b);
    }
    return abs((int)a - (int)b);
}

template<typename Type>
__device__ int kfm_calc_combe(
    const Type L0, const Type L1, const Type L2, const Type L3,
    const Type L4, const Type L5, const Type L6, const Type L7) {
    const int diff8 = kfm_absdiff(L0, L7);
    const int diffT =
        kfm_absdiff(L0, L1) + kfm_absdiff(L1, L2) + kfm_absdiff(L2, L3) + kfm_absdiff(L3, L4) +
        kfm_absdiff(L4, L5) + kfm_absdiff(L5, L6) + kfm_absdiff(L6, L7) - diff8;
    const int diffE =
        kfm_absdiff(L0, L2) + kfm_absdiff(L2, L4) + kfm_absdiff(L4, L6) + kfm_absdiff(L6, L7) - diff8;
    const int diffO =
        kfm_absdiff(L0, L1) + kfm_absdiff(L1, L3) + kfm_absdiff(L3, L5) + kfm_absdiff(L5, L7) - diff8;
    return diffT - diffE - diffO;
}

template<typename Type>
__device__ int kfm_calc_diff(
    const Type L00, const Type L10, const Type L01, const Type L11,
    const Type L02, const Type L12, const Type L03, const Type L13) {
    return kfm_absdiff(L00, L10) + kfm_absdiff(L01, L11) + kfm_absdiff(L02, L12) + kfm_absdiff(L03, L13);
}

template<typename Type>
__device__ Type kfm_load_pixel(
    const uint8_t *src,
    const int pitch,
    const int x,
    const int y) {
    return ((const Type *)(src + y * pitch))[x];
}

template<typename Type>
__device__ void kfm_store_pixel(
    uint8_t *dst,
    const int pitch,
    const int x,
    const int y,
    const Type v) {
    ((Type *)(dst + y * pitch))[x] = v;
}

__device__ int kfm_clamp_u8(const int v) {
    return clamp(v, 0, 255);
}

__device__ int kfm_div_floor_pow2_cuda(const int v, const int shift) {
    const int div = 1 << shift;
    const int q = v / div;
    return q - ((v < 0 && q * div != v) ? 1 : 0);
}

__device__ int kfm_temporal_avg3_cuda(const int a, const int b, const int c) {
    return (a + b + c) / 3;
}

__device__ uint8_t kfm_load_u8_max_extend_rb_cuda(const uint8_t *src, const int pitch, const int width, const int height, const int x, const int y) {
    const int hx0 = (x == 0 && width > 1) ? 1 : x;
    const int hx1 = (x > 0 && x < width - 1) ? x + 1 : hx0;
    const int hy0 = (y == 0 && height > 1) ? 1 : y;
    const int hy1 = (y > 0 && y < height - 1) ? y + 1 : hy0;
    const uint8_t v00 = src[hy0 * pitch + hx0];
    const uint8_t v10 = src[hy0 * pitch + hx1];
    const uint8_t v01 = src[hy1 * pitch + hx0];
    const uint8_t v11 = src[hy1 * pitch + hx1];
    return max(max(v00, v10), max(v01, v11));
}

template<typename Type>
__device__ Type kfm_to_type_sat(const int v);

template<>
__device__ uint8_t kfm_to_type_sat<uint8_t>(const int v) {
    return (uint8_t)clamp(v, 0, 255);
}

template<>
__device__ uint16_t kfm_to_type_sat<uint16_t>(const int v) {
    return (uint16_t)clamp(v, 0, 65535);
}

// 8bitの連続した4画素はSADをまとめて計算する。シフトと飽和は8列の総和に対して行う。
template<typename Type, bool move1Only>
__device__ __forceinline__ uchar4 kfm_analyze_columns(
    const uint8_t *src0, const uint8_t *src1, int pitch, int shift, int parity,
    int pixelStep, int pixelOffset, int bx, int by) {
    constexpr int step = sizeof(Type) == 4 ? 4 : 1;
    int sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
    #pragma unroll 1
    for (int tx = 0; tx < 8; tx += step) {
        const int x = (bx * 4 + tx) / step * pixelStep + pixelOffset;
        const Type *a = (const Type *)(src0 + by * 4 * pitch) + x;
        const Type *b = (const Type *)(src1 + by * 4 * pitch) + x;
        const int p = pitch / sizeof(Type);
        sum3 += kfm_calc_diff(a[p], b[p], a[3*p], b[3*p], a[5*p], b[5*p], a[7*p], b[7*p]);
        if constexpr (!move1Only) {
            sum1 += kfm_calc_diff(a[0], b[0], a[2*p], b[2*p], a[4*p], b[4*p], a[6*p], b[6*p]);
            const Type *odd = parity ? a : b;
            const Type *even = parity ? b : a;
            sum0 += kfm_calc_combe(a[0], odd[p], a[2*p], odd[3*p], a[4*p], odd[5*p], a[6*p], odd[7*p]);
            sum2 += kfm_calc_combe(even[0], a[p], even[2*p], a[3*p], even[4*p], a[5*p], even[6*p], a[7*p]);
        }
    }
    return make_uchar4(kfm_clamp_u8(sum0 >> shift), kfm_clamp_u8(sum1 >> shift),
        kfm_clamp_u8(sum2 >> shift), kfm_clamp_u8(sum3 >> shift));
}

template<typename Type, bool move1Only = false>
__device__ __forceinline__ uchar4 kfm_analyze_block(
    const uint8_t *src0, const uint8_t *src1, int pitch, int bitDepth, int parity,
    int pixelStep, int pixelOffset, int bx, int by) {
    const int shift = bitDepth - 8 + 4;
    if constexpr (sizeof(Type) == 1) {
        if (pixelStep == 1 && pixelOffset == 0 && ((pitch | (uintptr_t)src0 | (uintptr_t)src1) & 3) == 0) {
            return kfm_analyze_columns<uint32_t, move1Only>(src0, src1, pitch, shift, parity, 1, 0, bx, by);
        }
    }
    return kfm_analyze_columns<Type, move1Only>(src0, src1, pitch, shift, parity, pixelStep, pixelOffset, bx, by);
}

template<typename Type>
__device__ Type kfm_telecine_weave_pixel_cuda(
    const uint8_t *src0,
    const int src0Pitch,
    const uint8_t *src1,
    const int src1Pitch,
    const uint8_t *src2,
    const int src2Pitch,
    const int x,
    const int y,
    const int srcYOffset,
    const int fieldStart,
    const int fieldCount,
    const int parity) {
    const int srcOutY = y + srcYOffset;
    const int outField = ((srcOutY & 1) == (parity & 1)) ? 1 : 0;
    const int fieldBase = fieldStart & ~1;
    const int fieldEnd = fieldStart + fieldCount;
    Type sum = (Type)0;
    int count = 0;
    for (int field = fieldStart; field < fieldEnd; field++) {
        if ((field & 1) != outField) {
            continue;
        }
        const int frameOffset = (field - fieldBase) >> 1;
        const int srcY = (field & 1) + ((srcOutY >> 1) << 1);
        Type v = (Type)0;
        if (frameOffset == 0) {
            v = kfm_load_pixel<Type>(src0, src0Pitch, x, srcY);
        } else if (frameOffset == 1) {
            v = kfm_load_pixel<Type>(src1, src1Pitch, x, srcY);
        } else {
            v = kfm_load_pixel<Type>(src2, src2Pitch, x, srcY);
        }
        if (count == 0) {
            sum = v;
        } else {
            if constexpr (sizeof(Type) == 4) {
                // uint32_tでは横4画素を扱い、byte間の桁上がりを避けて切り捨て平均する。
                sum = (sum & v) + (((sum ^ v) & 0xfefefefeU) >> 1);
            } else {
                sum = (Type)(((int)sum + (int)v) >> 1);
            }
        }
        count++;
    }
    return sum;
}

__global__ void kernel_kfm_init_fmcount(RGYKFM::FMCount *dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2) return;
    dst[idx].move = 0;
    dst[idx].shima = 0;
    dst[idx].lshima = 0;
}

template<typename Type>
__device__ __forceinline__ void kfm_count_plane(
    RGYKFM::FMCount *dst,
    const int dstOffset,
    const uint8_t *prevSrc0,
    const uint8_t *prevSrc1,
    const uint8_t *curSrc0,
    const uint8_t *curSrc1,
    const int prevSrcPitch,
    const int curSrcPitch,
    const int bitDepth,
    const int width,
    const int height,
    const int prevParity,
    const int curParity,
    const int countParity,
    const int pixelStep,
    const int pixelOffset,
    const int threshM,
    const int threshS,
    const int threshLS,
    const int cleanThresh, uchar4 *clean) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    dst += dstOffset;

    const uchar4 curBlock = kfm_analyze_block<Type>(curSrc0, curSrc1, curSrcPitch, bitDepth, curParity, pixelStep, pixelOffset, x, y);

    const uchar2 curField0 = make_uchar2(curBlock.x, curBlock.y);
    const uchar2 curField1 = make_uchar2(curBlock.z, curBlock.w);
    uchar2 vals[2];
    vals[0] = curField0;
    if (curField0.y <= cleanThresh && curField0.x != 0) {
        const int prevMove = kfm_analyze_block<Type, true>(prevSrc0, prevSrc1, prevSrcPitch, bitDepth, prevParity, pixelStep, pixelOffset, x, y).w;
        if (prevMove <= cleanThresh) vals[0].x = 0;
    }
    vals[1] = curField1;
    if (curField0.y <= cleanThresh && vals[1].y <= cleanThresh) {
        vals[1].x = 0;
    }

    if (clean) {
        clean[y * (width + 1) + x] = make_uchar4(vals[0].x, vals[0].y, vals[1].x, vals[1].y);
    }

    for (int i = 0; i < 2; ++i) {
        const uchar2 v = vals[i];
        const int dstIdx = i ^ (countParity == 0);
        // 右端の不完全なwarpを含め、有効なlaneの判定数をまとめて加算する。
        const unsigned mask = __activemask();
        const int move = __popc(__ballot_sync(mask, v.y >= threshM));
        const int shima = __popc(__ballot_sync(mask, v.x >= threshS));
        const int lshima = __popc(__ballot_sync(mask, v.x >= threshLS));
        if (threadIdx.x == __ffs(mask) - 1) {
            if (move) atomicAdd(&dst[dstIdx].move, move);
            if (shima) atomicAdd(&dst[dstIdx].shima, shima);
            if (lshima) atomicAdd(&dst[dstIdx].lshima, lshima);
        }
    }
}

template<typename Type>
__global__ void kernel_kfm_analyze_count_cmflags_clean(
    RGYKFM::FMCount *dst,
    const int dstOffset,
    const uint8_t *prevSrc0,
    const uint8_t *prevSrc1,
    const uint8_t *curSrc0,
    const uint8_t *curSrc1,
    const int prevSrcPitch,
    const int curSrcPitch,
    const int bitDepth,
    const int width,
    const int height,
    const int prevParity,
    const int curParity,
    const int countParity,
    const int pixelStep,
    const int pixelOffset,
    const int threshM,
    const int threshS,
    const int threshLS,
    const int cleanThresh, uchar4 *clean) {
    kfm_count_plane<Type>(dst, dstOffset, prevSrc0, prevSrc1, curSrc0, curSrc1, prevSrcPitch, curSrcPitch, bitDepth,
        width, height, prevParity, curParity, countParity, pixelStep, pixelOffset, threshM, threshS, threshLS, cleanThresh, clean);
}

struct KfmCount420 {
    struct Plane {
        const uint8_t *prev, *cur, *next;
        int pitch, width, height, move, shima, threshold;
        uchar4 *clean;
    } planes[3];
};

__global__ void kernel_kfm_analyze_420(RGYKFM::FMCount *dst, KfmCount420 args, int prevParity, int curParity, int countParity) {
    const auto& p = args.planes[blockIdx.z];
    kfm_count_plane<uint8_t>(dst, 0, p.prev, p.cur, p.cur, p.next, p.pitch, p.pitch, 8, p.width, p.height,
        prevParity, curParity, countParity, 1, 0, p.move, p.shima, 3 * p.shima, p.threshold, p.clean);
}

RGY_ERR run_kfm_analyze_420(RGYKFM::FMCount *dst, const RGYFrameInfo *prev, const RGYFrameInfo *cur, const RGYFrameInfo *next,
    int prevParity, int curParity, int countParity, int moveY, int moveC, int shimaY, int shimaC, int cleanY, int cleanC,
    uchar4 *clean, cudaStream_t stream) {
    KfmCount420 args = {};
    for (int i = 0; i < 3; i++) {
        const auto a = getPlane(prev, (RGY_PLANE)i);
        const auto b = getPlane(cur, (RGY_PLANE)i);
        const auto c = getPlane(next, (RGY_PLANE)i);
        if (!a.ptr[0] || !b.ptr[0] || !c.ptr[0] || a.pitch[0] != b.pitch[0] || b.pitch[0] != c.pitch[0]
            || a.width != b.width || b.width != c.width || a.height != b.height || b.height != c.height
            || b.width < 8 || b.height < 8) return RGY_ERR_UNSUPPORTED;
        args.planes[i] = { a.ptr[0], b.ptr[0], c.ptr[0], b.pitch[0], b.width / 4 - 1, b.height / 4 - 1,
            i ? moveC : moveY, i ? shimaC : shimaY, i ? cleanC : cleanY, clean };
        if (clean) clean += (b.width / 4) * (b.height / 4);
    }
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(args.planes[0].width, (int)block.x), divCeil(args.planes[0].height, (int)block.y), 3);
    kernel_kfm_analyze_420<<<grid, block, 0, stream>>>(dst, args, prevParity, curParity, countParity);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_init_fmcount(RGYKFM::FMCount *dst, cudaStream_t stream) {
    if (!dst) {
        return RGY_ERR_INVALID_CALL;
    }
    kernel_kfm_init_fmcount<<<1, 2, 0, stream>>>(dst);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR launch_kfm_analyze_count_cmflags_clean_t(
    RGYKFM::FMCount *dst,
    int dstOffset,
    const RGYFrameInfo *prevSrc0,
    const RGYFrameInfo *prevSrc1,
    const RGYFrameInfo *curSrc0,
    const RGYFrameInfo *curSrc1,
    int width,
    int height,
    int prevParity,
    int curParity,
    int countParity,
    int pixelStep,
    int pixelOffset,
    int threshM,
    int threshS,
    int threshLS,
    int cleanThresh,
    uchar4 *clean, cudaStream_t stream) {
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
    kernel_kfm_analyze_count_cmflags_clean<Type><<<grid, block, 0, stream>>>(
        dst,
        dstOffset,
        (const uint8_t *)prevSrc0->ptr[0],
        (const uint8_t *)prevSrc1->ptr[0],
        (const uint8_t *)curSrc0->ptr[0],
        (const uint8_t *)curSrc1->ptr[0],
        prevSrc0->pitch[0],
        curSrc0->pitch[0],
        RGY_CSP_BIT_DEPTH[prevSrc0->csp],
        width,
        height,
        prevParity,
        curParity,
        countParity,
        pixelStep,
        pixelOffset,
        threshM,
        threshS,
        threshLS,
        cleanThresh, clean);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_analyze_count_cmflags_clean(
    RGYKFM::FMCount *dst,
    int dstOffset,
    const RGYFrameInfo *prevSrc0,
    const RGYFrameInfo *prevSrc1,
    const RGYFrameInfo *curSrc0,
    const RGYFrameInfo *curSrc1,
    int width,
    int height,
    int prevParity,
    int curParity,
    int countParity,
    int pixelStep,
    int pixelOffset,
    int threshM,
    int threshS,
    int threshLS,
    int cleanThresh,
    uchar4 *clean, cudaStream_t stream) {
    if (!dst || !prevSrc0 || !prevSrc1 || !curSrc0 || !curSrc1) {
        return RGY_ERR_INVALID_CALL;
    }
    if (RGY_CSP_BIT_DEPTH[prevSrc0->csp] > 8) {
        return launch_kfm_analyze_count_cmflags_clean_t<uint16_t>(dst, dstOffset, prevSrc0, prevSrc1, curSrc0, curSrc1, width, height,
            prevParity, curParity, countParity, pixelStep, pixelOffset, threshM, threshS, threshLS, cleanThresh, clean, stream);
    }
    return launch_kfm_analyze_count_cmflags_clean_t<uint8_t>(dst, dstOffset, prevSrc0, prevSrc1, curSrc0, curSrc1, width, height,
        prevParity, curParity, countParity, pixelStep, pixelOffset, threshM, threshS, threshLS, cleanThresh, clean, stream);
}

// FMCountでクリーニング済みの偶数・奇数フィールドを、そのままスーパー画像へ展開する。
// Yの後ろにU、Vの順で格納し、先頭行と先頭列は直接計算時と同じくゼロにする。
__global__ void kernel_kfm_clean_super_cached(KfmCopyPlanes dst, const uchar4 *first, const uchar4 *second,
    int parity, int widthPairs, int height) {
    const int tx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= widthPairs || ty >= height + height / 2) return;
    const int plane = ty < height ? 0 : (tx < widthPairs / 2 ? 1 : 2);
    const int x = plane == 2 ? tx - widthPairs / 2 : tx;
    const int y = plane ? ty - height : ty;
    const int sizeY = widthPairs * height;
    const int base = plane ? sizeY + (plane - 1) * (sizeY / 4) : 0;
    uchar2 v = make_uchar2(0, 0);
    if (x && y) {
        const int pos = base + (y - 1) * (widthPairs >> (plane != 0)) + x - 1;
        const uchar4 a = first[pos];
        v = parity ? make_uchar2(a.z, a.w) : make_uchar2(a.x, a.y);
        if (second) {
            const uchar4 b = second[pos];
            v.x = max(v.x, parity ? b.x : b.z);
            v.y = max(v.y, parity ? b.y : b.w);
        }
    }
    auto *out = dst.ptr[plane] + y * dst.pitch[plane] + 2 * x;
    out[0] = v.x;
    out[1] = v.y;
}

RGY_ERR run_kfm_clean_super_cached(RGYFrameInfo *dst, const uchar4 *first, const uchar4 *second, int parity, cudaStream_t stream) {
    KfmCopyPlanes out;
    for (int i = 0; i < 3; i++) {
        const auto plane = getPlane(dst, (RGY_PLANE)i);
        if (!plane.ptr[0]) return RGY_ERR_INVALID_CALL;
        out.ptr[i] = plane.ptr[0];
        out.pitch[i] = plane.pitch[0];
    }
    const dim3 block(32, 8);
    const dim3 grid(divCeil(dst->width / 2, 32), divCeil(dst->height * 3 / 2, 8));
    kernel_kfm_clean_super_cached<<<grid, block, 0, stream>>>(out, first, second, parity, dst->width / 2, dst->height);
    return err_to_rgy(cudaGetLastError());
}

__device__ int4 kfm_i4_add(const int4 a, const int4 b) {
    return make_int4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ int4 kfm_i4_sub(const int4 a, const int4 b) {
    return make_int4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

__device__ int4 kfm_i4_mul(const int4 a, const int v) {
    return make_int4(a.x * v, a.y * v, a.z * v, a.w * v);
}

__device__ int4 kfm_i4_shr(const int4 a, const int v) {
    return make_int4(a.x >> v, a.y >> v, a.z >> v, a.w >> v);
}

__device__ int4 kfm_i4_min(const int4 a, const int4 b) {
    return make_int4(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z), min(a.w, b.w));
}

__device__ int4 kfm_i4_max(const int4 a, const int4 b) {
    return make_int4(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z), max(a.w, b.w));
}

__device__ int4 kfm_i4_abs(const int4 a) {
    return make_int4(abs(a.x), abs(a.y), abs(a.z), abs(a.w));
}

__device__ int4 kfm_i4_clamp(const int4 a, const int lo, const int hi) {
    return make_int4(clamp(a.x, lo, hi), clamp(a.y, lo, hi), clamp(a.z, lo, hi), clamp(a.w, lo, hi));
}

template<typename Type> struct KfmVec4Traits;

template<> struct KfmVec4Traits<uint8_t> {
    using Type4 = uchar4;
    __device__ static int4 to_int4(const Type4 v) {
        return make_int4(v.x, v.y, v.z, v.w);
    }
    __device__ static Type4 to_type4(const int4 v) {
        return make_uchar4(
            (uint8_t)clamp(v.x, 0, 255),
            (uint8_t)clamp(v.y, 0, 255),
            (uint8_t)clamp(v.z, 0, 255),
            (uint8_t)clamp(v.w, 0, 255));
    }
    __device__ static Type4 to_type4_float(const float4 v) {
        return make_uchar4(
            (uint8_t)clamp((int)v.x, 0, 255),
            (uint8_t)clamp((int)v.y, 0, 255),
            (uint8_t)clamp((int)v.z, 0, 255),
            (uint8_t)clamp((int)v.w, 0, 255));
    }
};

template<> struct KfmVec4Traits<uint16_t> {
    using Type4 = ushort4;
    __device__ static int4 to_int4(const Type4 v) {
        return make_int4(v.x, v.y, v.z, v.w);
    }
    __device__ static Type4 to_type4(const int4 v) {
        return make_ushort4(
            (uint16_t)clamp(v.x, 0, 65535),
            (uint16_t)clamp(v.y, 0, 65535),
            (uint16_t)clamp(v.z, 0, 65535),
            (uint16_t)clamp(v.w, 0, 65535));
    }
    __device__ static Type4 to_type4_float(const float4 v) {
        return make_ushort4(
            (uint16_t)clamp((int)v.x, 0, 65535),
            (uint16_t)clamp((int)v.y, 0, 65535),
            (uint16_t)clamp((int)v.z, 0, 65535),
            (uint16_t)clamp((int)v.w, 0, 65535));
    }
};

template<typename Type>
__device__ int4 kfm_static_calc_combe4(
    const typename KfmVec4Traits<Type>::Type4 a,
    const typename KfmVec4Traits<Type>::Type4 b,
    const typename KfmVec4Traits<Type>::Type4 c,
    const typename KfmVec4Traits<Type>::Type4 d,
    const typename KfmVec4Traits<Type>::Type4 e) {
    const int4 diff = kfm_i4_sub(
        kfm_i4_add(kfm_i4_add(KfmVec4Traits<Type>::to_int4(a), kfm_i4_mul(KfmVec4Traits<Type>::to_int4(c), 4)), KfmVec4Traits<Type>::to_int4(e)),
        kfm_i4_mul(kfm_i4_add(KfmVec4Traits<Type>::to_int4(b), KfmVec4Traits<Type>::to_int4(d)), 3));
    return kfm_i4_abs(diff);
}

static bool kfm_static_planes(KfmCopyPlanes& out, const RGYFrameInfo *frame, int width, int height, int alignment) {
    if (frame->csp != RGY_CSP_YV12 || frame->width != width || frame->height != height) return false;
    for (int i = 0; i < 3; i++) {
        const auto p = getPlane(frame, (RGY_PLANE)i);
        if (!p.ptr[0] || p.pitch[0] < p.width || (((uintptr_t)p.ptr[0] | p.pitch[0]) & (alignment - 1))) return false;
        out.ptr[i] = p.ptr[0];
        out.pitch[i] = p.pitch[0];
    }
    return true;
}

struct KfmStaticSources {
    KfmCopyPlanes frame[7];
};

struct alignas(8) KfmStaticY {
    uchar4 v[2];
};

struct KfmStaticRow {
    KfmStaticY combe, diff;
};

using KfmStaticVec = KfmVec4Traits<uint8_t>;

__device__ __forceinline__ int4 kfm_static_diff4(uchar4 a, uchar4 b, uchar4 c, uchar4 d, uchar4 e, uchar4 f, uchar4 g) {
    const int4 v0 = KfmStaticVec::to_int4(a);
    const int4 v1 = KfmStaticVec::to_int4(b);
    const int4 v2 = KfmStaticVec::to_int4(c);
    const int4 v3 = KfmStaticVec::to_int4(d);
    const int4 v4 = KfmStaticVec::to_int4(e);
    const int4 v5 = KfmStaticVec::to_int4(f);
    const int4 v6 = KfmStaticVec::to_int4(g);
    const int4 lo = kfm_i4_min(v2, kfm_i4_min(v3, v4));
    const int4 hi = kfm_i4_max(v2, kfm_i4_max(v3, v4));
    const auto range = [&](int4 p, int4 q) {
        return kfm_i4_sub(kfm_i4_max(hi, kfm_i4_max(p, q)), kfm_i4_min(lo, kfm_i4_min(p, q)));
    };
    return kfm_i4_min(range(v0, v1), kfm_i4_min(range(v1, v5), range(v5, v6)));
}

__device__ __forceinline__ int4 kfm_static_combe8(uchar4 a, uchar4 b, uchar4 c, uchar4 d, uchar4 e) {
    return kfm_i4_shr(kfm_static_calc_combe4<uint8_t>(a, b, c, d, e), 2);
}

// 1スレッドで色差4画素と対応する輝度8×2画素を処理し、現フレームの読み込みを共有する。
__device__ __forceinline__ void kfm_static_rows(const KfmStaticSources& src, int x, int y, int h, KfmStaticRow& top, KfmStaticRow& bottom) {
    int4 uc = make_int4(0, 0, 0, 0), ud = uc;
    #pragma unroll
    for (int p = 1; p <= 2; p++) {
        const auto load = [&](int i, int row) {
            const auto& s = src.frame[i];
            return ((const uchar4 *)(s.ptr[p] + row * s.pitch[p]))[x];
        };
        const auto cur = load(3, y);
        uc = kfm_i4_max(uc, kfm_static_combe8(load(3, kfm_mirror_index(y - 2, h)), load(3, kfm_mirror_index(y - 1, h)),
            cur, load(3, kfm_mirror_index(y + 1, h)), load(3, kfm_mirror_index(y + 2, h))));
        ud = kfm_i4_max(ud, kfm_static_diff4(load(0, y), load(1, y), load(2, y), cur, load(4, y), load(5, y), load(6, y)));
    }
    const auto loadY = [&](int i, int row) {
        const auto& s = src.frame[i];
        return ((const KfmStaticY *)(s.ptr[0] + row * s.pitch[0]))[x];
    };
    KfmStaticY cur[6];
    #pragma unroll
    for (int j = 0; j < 6; j++) {
        cur[j] = loadY(3, kfm_mirror_index(2 * y + j - 2, 2 * h));
    }
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        if ((j == 0 && threadIdx.y == 0) || (j == 1 && threadIdx.y == 15)) continue;
        auto& out = j ? bottom : top;
        const int row = 2 * y + j;
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const auto expand = [&](int4 v) { return k ? make_int4(v.z, v.z, v.w, v.w) : make_int4(v.x, v.x, v.y, v.y); };
            const auto c = kfm_static_combe8(cur[j].v[k], cur[j+1].v[k], cur[j+2].v[k], cur[j+3].v[k], cur[j+4].v[k]);
            const auto d = kfm_static_diff4(loadY(0, row).v[k], loadY(1, row).v[k], loadY(2, row).v[k], cur[j+2].v[k],
                loadY(4, row).v[k], loadY(5, row).v[k], loadY(6, row).v[k]);
            out.combe.v[k] = KfmStaticVec::to_type4(kfm_i4_max(c, expand(uc)));
            out.diff.v[k] = KfmStaticVec::to_type4(kfm_i4_max(d, expand(ud)));
        }
    }
}

__device__ __forceinline__ void kfm_static_apply(KfmCopyPlanes flag, int x, int y,
    KfmStaticRow prev, KfmStaticRow top, KfmStaticRow bottom, KfmStaticRow next) {
    KfmStaticY a, b;
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        const int4 c = kfm_i4_max(KfmStaticVec::to_int4(top.combe.v[k]), KfmStaticVec::to_int4(bottom.combe.v[k]));
        const int4 d = kfm_i4_max(KfmStaticVec::to_int4(top.diff.v[k]), KfmStaticVec::to_int4(bottom.diff.v[k]));
        const auto apply = [&](KfmStaticRow neighbor) {
            const int4 ec = kfm_i4_max(c, KfmStaticVec::to_int4(neighbor.combe.v[k]));
            const int4 ed = kfm_i4_max(d, KfmStaticVec::to_int4(neighbor.diff.v[k]));
            const auto coef = [](int cv, int dv) {
                const float cf = clamp(cv * (1.0f / 30.0f) - 1.0f, -0.5f, 0.5f);
                const float df = clamp(dv * (-1.0f / 15.0f) + 1.0f, -0.5f, 0.5f);
                return (uint8_t)(max(cf + df, 0.0f) * 128.0f + 0.5f);
            };
            return make_uchar4(coef(ec.x, ed.x), coef(ec.y, ed.y), coef(ec.z, ed.z), coef(ec.w, ed.w));
        };
        a.v[k] = apply(prev);
        b.v[k] = apply(next);
    }
    ((KfmStaticY *)(flag.ptr[0] + (2 * y) * flag.pitch[0]))[x] = a;
    ((KfmStaticY *)(flag.ptr[0] + (2 * y + 1) * flag.pitch[0]))[x] = b;
    const auto avg = [](uchar4 t, uchar4 u) {
        return make_uchar2((t.x + t.y + u.x + u.y + 2) >> 2, (t.z + t.w + u.z + u.w + 2) >> 2);
    };
    const auto lo = avg(a.v[0], b.v[0]);
    const auto hi = avg(a.v[1], b.v[1]);
    const auto uv = make_uchar4(lo.x, lo.y, hi.x, hi.y);
    ((uchar4 *)(flag.ptr[1] + y * flag.pitch[1]))[x] = uv;
    if (flag.ptr[2]) ((uchar4 *)(flag.ptr[2] + y * flag.pitch[2]))[x] = uv;
}

// 上下各1行の色差に対応する判定値を共有し、中央14行だけを出力する。
__global__ void kernel_kfm_static_all_420(KfmCopyPlanes flag, KfmStaticSources src, int w, int h) {
    // 自分の2行はレジスタに残し、隣のスレッドが参照する行だけを共有する。
    __shared__ KfmStaticRow above[14][16], below[14][16];
    const int lx = threadIdx.x, ly = threadIdx.y;
    const int x = blockIdx.x * 16 + lx;
    const int y = (int)blockIdx.y * 14 + ly - 1;
    KfmStaticRow top, bottom;
    if (x < w) {
        kfm_static_rows(src, x, clamp(y, 0, h - 1), h, top, bottom);
        if (ly < 14) above[ly][lx] = bottom;
        if (ly >= 2) below[ly - 2][lx] = top;
    }
    __syncthreads();
    if (x >= w || ly == 0 || ly == 15 || y >= h) return;
    kfm_static_apply(flag, x, y, y == 0 ? top : above[ly - 1][lx], top, bottom,
        y == h - 1 ? bottom : below[ly - 1][lx]);
}

RGY_ERR run_kfm_static_420(RGYFrameInfo *flag, const RGYFrameInfo *const *frames, bool skipV, cudaStream_t stream) {
    const int w = flag->width, h = flag->height;
    KfmCopyPlanes out;
    KfmStaticSources src;
    if (w < 8 || (w & 7) || h < 4 || (h & 1) || !kfm_static_planes(out, flag, w, h, 8)) return RGY_ERR_UNSUPPORTED;
    for (int i = 0; i < 7; i++) {
        if (!kfm_static_planes(src.frame[i], frames[i], w, h, 8)) return RGY_ERR_UNSUPPORTED;
    }
    const dim3 block(16, 16), grid(divCeil(w / 8, 16), divCeil(h / 2, 14));
    if (skipV) out.ptr[2] = nullptr;
    kernel_kfm_static_all_420<<<grid, block, 0, stream>>>(out, src, w / 8, h / 2);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
__global__ void kernel_kfm_zero(
    uint8_t *dst,
    const int dstPitch,
    const int width,
    const int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    Type *pDst = (Type *)(dst + y * dstPitch + x * (int)sizeof(Type));
    pDst[0] = (Type)0;
}

template<typename Type>
__global__ void kernel_kfm_calc_combe(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width4,
    const int height,
    const int srcYOffset,
    const int bitDepth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width4 || y >= height) return;

    using Type4 = typename KfmVec4Traits<Type>::Type4;
    const int srcPitch4 = srcPitch / (int)sizeof(Type4);
    const int dstPitch4 = dstPitch / (int)sizeof(Type4);
    const Type4 *s = (const Type4 *)src;
    const int yy = y + srcYOffset;
    const int4 combe = kfm_static_calc_combe4<Type>(
        s[x + (yy - 2) * srcPitch4],
        s[x + (yy - 1) * srcPitch4],
        s[x + yy * srcPitch4],
        s[x + (yy + 1) * srcPitch4],
        s[x + (yy + 2) * srcPitch4]);
    ((Type4 *)dst)[x + y * dstPitch4] = KfmVec4Traits<Type>::to_type4(kfm_i4_clamp(kfm_i4_shr(combe, 2), 0, (1 << bitDepth) - 1));
}

template<typename Type>
__global__ void kernel_kfm_temporal_min_diff5_3(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src0,
    const uint8_t *src1,
    const uint8_t *src2,
    const uint8_t *src3,
    const uint8_t *src4,
    const uint8_t *src5,
    const uint8_t *src6,
    const int srcPitch,
    const int width4,
    const int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width4 || y >= height) return;

    using Type4 = typename KfmVec4Traits<Type>::Type4;
    const int off = y * (srcPitch / (int)sizeof(Type4)) + x;
    const int4 v0 = KfmVec4Traits<Type>::to_int4(((const Type4 *)src0)[off]);
    const int4 v1 = KfmVec4Traits<Type>::to_int4(((const Type4 *)src1)[off]);
    const int4 v2 = KfmVec4Traits<Type>::to_int4(((const Type4 *)src2)[off]);
    const int4 v3 = KfmVec4Traits<Type>::to_int4(((const Type4 *)src3)[off]);
    const int4 v4 = KfmVec4Traits<Type>::to_int4(((const Type4 *)src4)[off]);
    const int4 v5 = KfmVec4Traits<Type>::to_int4(((const Type4 *)src5)[off]);
    const int4 v6 = KfmVec4Traits<Type>::to_int4(((const Type4 *)src6)[off]);

    if constexpr (sizeof(Type) == 1) {
        const int4 min234 = kfm_i4_min(v2, kfm_i4_min(v3, v4));
        const int4 max234 = kfm_i4_max(v2, kfm_i4_max(v3, v4));
        const int4 diff0 = kfm_i4_sub(kfm_i4_max(kfm_i4_max(v0, v1), max234), kfm_i4_min(kfm_i4_min(v0, v1), min234));
        const int4 diff1 = kfm_i4_sub(kfm_i4_max(kfm_i4_max(v1, v5), max234), kfm_i4_min(kfm_i4_min(v1, v5), min234));
        const int4 diff2 = kfm_i4_sub(kfm_i4_max(kfm_i4_max(v5, v6), max234), kfm_i4_min(kfm_i4_min(v5, v6), min234));
    ((Type4 *)dst)[y * (dstPitch / (int)sizeof(Type4)) + x] = KfmVec4Traits<Type>::to_type4(kfm_i4_min(diff0, kfm_i4_min(diff1, diff2)));
    } else {
    const int4 min0 = kfm_i4_min(kfm_i4_min(v0, v1), kfm_i4_min(v2, kfm_i4_min(v3, v4)));
    const int4 max0 = kfm_i4_max(kfm_i4_max(v0, v1), kfm_i4_max(v2, kfm_i4_max(v3, v4)));
    const int4 diff0 = kfm_i4_sub(max0, min0);

    const int4 min1 = kfm_i4_min(kfm_i4_min(v1, v2), kfm_i4_min(v3, kfm_i4_min(v4, v5)));
    const int4 max1 = kfm_i4_max(kfm_i4_max(v1, v2), kfm_i4_max(v3, kfm_i4_max(v4, v5)));
    const int4 diff1 = kfm_i4_sub(max1, min1);

    const int4 min2 = kfm_i4_min(kfm_i4_min(v2, v3), kfm_i4_min(v4, kfm_i4_min(v5, v6)));
    const int4 max2 = kfm_i4_max(kfm_i4_max(v2, v3), kfm_i4_max(v4, kfm_i4_max(v5, v6)));
    const int4 diff2 = kfm_i4_sub(max2, min2);

    ((Type4 *)dst)[y * (dstPitch / (int)sizeof(Type4)) + x] = KfmVec4Traits<Type>::to_type4(kfm_i4_min(diff0, kfm_i4_min(diff1, diff2)));
    }
}

template<typename Type>
__global__ void kernel_kfm_merge_uv_coefs(
    uint8_t *flagY,
    const int pitchY,
    const uint8_t *flagU,
    const uint8_t *flagV,
    const int pitchUV,
    const int widthUV,
    const int heightUV) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= widthUV || y >= heightUV) return;

    const Type *fu = (const Type *)(flagU + y * pitchUV);
    const Type *fv = (const Type *)(flagV + y * pitchUV);
    const Type uv = max(fu[x], fv[x]);
    Type *fy0 = (Type *)(flagY + (y * 2 + 0) * pitchY);
    Type *fy1 = (Type *)(flagY + (y * 2 + 1) * pitchY);
    fy0[x * 2 + 0] = max(fy0[x * 2 + 0], uv);
    fy0[x * 2 + 1] = max(fy0[x * 2 + 1], uv);
    fy1[x * 2 + 0] = max(fy1[x * 2 + 0], uv);
    fy1[x * 2 + 1] = max(fy1[x * 2 + 1], uv);
}

template<typename Type>
__global__ void kernel_kfm_extend_coefs(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width4,
    const int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width4 || y >= height) return;

    using Type4 = typename KfmVec4Traits<Type>::Type4;
    const int srcPitch4 = srcPitch / (int)sizeof(Type4);
    const int dstPitch4 = dstPitch / (int)sizeof(Type4);
    const int y0 = max(y - 1, 0);
    const int y1 = min(y + 1, height - 1);
    const Type4 *s = (const Type4 *)src;
    const int4 v = kfm_i4_max(KfmVec4Traits<Type>::to_int4(s[x + y0 * srcPitch4]),
        kfm_i4_max(KfmVec4Traits<Type>::to_int4(s[x + y * srcPitch4]), KfmVec4Traits<Type>::to_int4(s[x + y1 * srcPitch4])));
    ((Type4 *)dst)[x + y * dstPitch4] = KfmVec4Traits<Type>::to_type4(v);
}

template<typename Type>
__global__ void kernel_kfm_and_coefs(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *diff,
    const int diffPitch,
    const int width4,
    const int height,
    const float invcombe,
    const float invdiff) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width4 || y >= height) return;

    using Type4 = typename KfmVec4Traits<Type>::Type4;
    const int dstPitch4 = dstPitch / (int)sizeof(Type4);
    const int diffPitch4 = diffPitch / (int)sizeof(Type4);
    const int4 combeI = KfmVec4Traits<Type>::to_int4(((Type4 *)dst)[x + y * dstPitch4]);
    const int4 diffI = KfmVec4Traits<Type>::to_int4(((const Type4 *)diff)[x + y * diffPitch4]);
    const float4 outv = make_float4(
        max(clamp((float)combeI.x * invcombe - 1.0f, -0.5f, 0.5f) + clamp((float)diffI.x * (-invdiff) + 1.0f, -0.5f, 0.5f), 0.0f) * 128.0f + 0.5f,
        max(clamp((float)combeI.y * invcombe - 1.0f, -0.5f, 0.5f) + clamp((float)diffI.y * (-invdiff) + 1.0f, -0.5f, 0.5f), 0.0f) * 128.0f + 0.5f,
        max(clamp((float)combeI.z * invcombe - 1.0f, -0.5f, 0.5f) + clamp((float)diffI.z * (-invdiff) + 1.0f, -0.5f, 0.5f), 0.0f) * 128.0f + 0.5f,
        max(clamp((float)combeI.w * invcombe - 1.0f, -0.5f, 0.5f) + clamp((float)diffI.w * (-invdiff) + 1.0f, -0.5f, 0.5f), 0.0f) * 128.0f + 0.5f);
    ((Type4 *)dst)[x + y * dstPitch4] = KfmVec4Traits<Type>::to_type4_float(outv);
}

template<typename Type>
__global__ void kernel_kfm_apply_uv_coefs_420(
    const uint8_t *flagY,
    const int pitchY,
    uint8_t *flagU,
    uint8_t *flagV,
    const int pitchUV,
    const int widthUV,
    const int heightUV) {
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= widthUV || y >= heightUV) return;

    const Type *fy = (const Type *)flagY;
    const int pitchYt = pitchY / (int)sizeof(Type);
    const int pitchUVt = pitchUV / (int)sizeof(Type);
    const int v = fy[(x * 2 + 0) + (y * 2 + 0) * pitchYt]
        + fy[(x * 2 + 1) + (y * 2 + 0) * pitchYt]
        + fy[(x * 2 + 0) + (y * 2 + 1) * pitchYt]
        + fy[(x * 2 + 1) + (y * 2 + 1) * pitchYt];
    const Type outv = (Type)((v + 2) >> 2);
    ((Type *)flagU)[x + y * pitchUVt] = outv;
    ((Type *)flagV)[x + y * pitchUVt] = outv;
    if (x + 1 < widthUV) {
        const int v1 = fy[(x * 2 + 2) + (y * 2 + 0) * pitchYt]
            + fy[(x * 2 + 3) + (y * 2 + 0) * pitchYt]
            + fy[(x * 2 + 2) + (y * 2 + 1) * pitchYt]
            + fy[(x * 2 + 3) + (y * 2 + 1) * pitchYt];
        const Type outv1 = (Type)((v1 + 2) >> 2);
        ((Type *)flagU)[x + 1 + y * pitchUVt] = outv1;
        ((Type *)flagV)[x + 1 + y * pitchUVt] = outv1;
    }
}

template<typename Type>
__global__ void kernel_kfm_merge_static(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src60,
    const int src60Pitch,
    const uint8_t *src30,
    const int src30Pitch,
    const uint8_t *flag,
    const int flagPitch,
    const int width4,
    const int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width4 || y >= height) return;

    using Type4 = typename KfmVec4Traits<Type>::Type4;
    const int dstPitch4 = dstPitch / (int)sizeof(Type4);
    // 原画キャッシュとRTGMC出力は独立したピッチを持つ。
    const int src60Pitch4 = src60Pitch / (int)sizeof(Type4);
    const int src30Pitch4 = src30Pitch / (int)sizeof(Type4);
    const int flagPitch4 = flagPitch / (int)sizeof(Type4);
    const int4 coef = KfmVec4Traits<Type>::to_int4(((const Type4 *)flag)[x + y * flagPitch4]);
    const int4 v30 = KfmVec4Traits<Type>::to_int4(((const Type4 *)src30)[x + y * src30Pitch4]);
    const int4 v60 = KfmVec4Traits<Type>::to_int4(((const Type4 *)src60)[x + y * src60Pitch4]);
    const int4 outv = make_int4(
        (coef.x * v30.x + (128 - coef.x) * v60.x + 64) >> 7,
        (coef.y * v30.y + (128 - coef.y) * v60.y + 64) >> 7,
        (coef.z * v30.z + (128 - coef.z) * v60.z + 64) >> 7,
        (coef.w * v30.w + (128 - coef.w) * v60.w + 64) >> 7);
    ((Type4 *)dst)[x + y * dstPitch4] = KfmVec4Traits<Type>::to_type4(outv);
}

template<typename Type>
__global__ void kernel_kfm_telecine_weave(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src0,
    const int src0Pitch,
    const uint8_t *src1,
    const int src1Pitch,
    const uint8_t *src2,
    const int src2Pitch,
    const int width,
    const int height,
    const int srcYOffset,
    const int fieldStart,
    const int fieldCount,
    const int parity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const Type v = kfm_telecine_weave_pixel_cuda<Type>(
        src0, src0Pitch, src1, src1Pitch, src2, src2Pitch,
        x, y, srcYOffset, fieldStart, fieldCount, parity);
    kfm_store_pixel<Type>(dst, dstPitch, x, y, v);
}

template<typename Type>
__global__ void kernel_kfm_analyze(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src0,
    const uint8_t *src1,
    const int srcPitch,
    const int bitDepth,
    const int width,
    const int height,
    const int parity,
    const int pixelStep,
    const int pixelOffset) {
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= width - 1 || by >= height - 1) return;

    const int dstPitchT = dstPitch / (int)sizeof(uchar2);
    uchar2 *flag = (uchar2 *)dst;
    const uchar4 v = kfm_analyze_block<Type>(src0, src1, srcPitch, bitDepth, parity, pixelStep, pixelOffset, bx, by);
    const int dstX = bx + 1;
    const int dstY = (by + 1) * 2;
    flag[dstX + (dstY + 0) * dstPitchT] = make_uchar2(v.x, v.y);
    flag[dstX + (dstY + 1) * dstPitchT] = make_uchar2(v.z, v.w);
}

template<typename Type>
__global__ void kernel_kfm_clean_super_direct_max(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *prevSrc0,
    const uint8_t *prevSrc1,
    const int prevSrcPitch,
    const int prevParity,
    const uint8_t *curSrc0,
    const uint8_t *curSrc1,
    const int curSrcPitch,
    const int curParity,
    const int bitDepth,
    const int widthPairs,
    const int height,
    const int field,
    const int cleanThresh,
    const int maxMode,
    const int dstStep,
    const int dstOffset,
    const int pixelStep,
    const int pixelOffset) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= widthPairs || y >= height) return;

    uchar2 v = make_uchar2(0, 0);
    if (x > 0 && y > 0) {
        const uchar4 cur = kfm_analyze_block<Type>(curSrc0, curSrc1, curSrcPitch, bitDepth, curParity,
            pixelStep, pixelOffset, x - 1, y - 1);
        if (field & 1) {
            v = make_uchar2(cur.z, cur.w);
            if (cur.y <= cleanThresh && v.y <= cleanThresh) v.x = 0;
        } else {
            v = make_uchar2(cur.x, cur.y);
            // 前のブロックは縞を消せる場合だけ奇数4行の動きを調べる。
            if (v.y <= cleanThresh && v.x != 0) {
                const int prevMove = kfm_analyze_block<Type, true>(prevSrc0, prevSrc1, prevSrcPitch, bitDepth, prevParity,
                    pixelStep, pixelOffset, x - 1, y - 1).w;
                if (prevMove <= cleanThresh) v.x = 0;
            }
        }
    }
    uint8_t *p0 = dst + y * dstPitch + (x * 2 + 0) * dstStep + dstOffset;
    uint8_t *p1 = dst + y * dstPitch + (x * 2 + 1) * dstStep + dstOffset;
    if (maxMode) {
        p0[0] = max(p0[0], v.x);
        p1[0] = max(p1[0], v.y);
    } else {
        p0[0] = v.x;
        p1[0] = v.y;
    }
}

__global__ void kernel_kfm_clean_separated_super_max(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *prevSuper,
    const uint8_t *curSuper,
    const int superPitch,
    const int widthPairs,
    const int height,
    const int field,
    const int cleanThresh,
    const int maxMode,
    const int dstStep,
    const int dstOffset) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= widthPairs || y >= height) return;

    const int pitchT = superPitch / (int)sizeof(uchar2);
    const int srcField = field & 1;
    const int curRow = y * 2 + srcField;
    const int prevRow = (srcField == 0) ? (y * 2 + 1) : (y * 2);
    const uchar2 *prev = (const uchar2 *)((srcField == 0) ? prevSuper : curSuper);
    const uchar2 *cur = (const uchar2 *)curSuper;

    uchar2 v = cur[x + curRow * pitchT];
    const uchar2 pv = prev[x + prevRow * pitchT];
    if (pv.y <= cleanThresh && v.y <= cleanThresh) {
        v.x = 0;
    }

    uint8_t *p0 = dst + y * dstPitch + (x * 2 + 0) * dstStep + dstOffset;
    uint8_t *p1 = dst + y * dstPitch + (x * 2 + 1) * dstStep + dstOffset;
    if (maxMode) {
        p0[0] = max(p0[0], v.x);
        p1[0] = max(p1[0], v.y);
    } else {
        p0[0] = v.x;
        p1[0] = v.y;
    }
}

template<typename Type>
__global__ void kernel_kfm_remove_combe_binomial(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const uint8_t *combe,
    const int combePitch,
    const uint8_t *teleSrc0,
    const int teleSrc0Pitch,
    const uint8_t *teleSrc1,
    const int teleSrc1Pitch,
    const uint8_t *teleSrc2,
    const int teleSrc2Pitch,
    const int width,
    const int height,
    const int threshold,
    const int srcStep,
    const int srcOffset,
    const int combeStep,
    const int combeOffset,
    const int teleSrcYOffset,
    const int teleFieldStart,
    const int teleFieldCount,
    const int teleParity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int sx = x * srcStep + srcOffset;
    const int cx = (x >> 2) * 2 * combeStep + combeOffset;
    const int cy = y >> 2;
    const int score = (int)combe[cy * combePitch + cx];
    Type v = kfm_load_pixel<Type>(src, srcPitch, sx, y);
    if (score >= threshold) {
        const int prevY = max(y - 1, 0);
        const int nextY = min(y + 1, height - 1);
        const int prev = (int)((y > 0)
            ? kfm_load_pixel<Type>(src, srcPitch, sx, prevY)
            : kfm_telecine_weave_pixel_cuda<Type>(teleSrc0, teleSrc0Pitch, teleSrc1, teleSrc1Pitch, teleSrc2, teleSrc2Pitch, sx, y - 1, teleSrcYOffset, teleFieldStart, teleFieldCount, teleParity));
        const int cur = (int)v;
        const int next = (int)((y + 1 < height)
            ? kfm_load_pixel<Type>(src, srcPitch, sx, nextY)
            : kfm_telecine_weave_pixel_cuda<Type>(teleSrc0, teleSrc0Pitch, teleSrc1, teleSrc1Pitch, teleSrc2, teleSrc2Pitch, sx, y + 1, teleSrcYOffset, teleFieldStart, teleFieldCount, teleParity));
        v = (Type)((prev + 2 * cur + next + 2) >> 2);
    }
    kfm_store_pixel<Type>(dst, dstPitch, sx, y, v);
}

template<typename Type>
__global__ void kernel_kfm_patch_combe(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *base,
    const int basePitch,
    const uint8_t *patch,
    const int patchPitch,
    const uint8_t *mask,
    const int maskPitch,
    const int width,
    const int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const Type m = kfm_load_pixel<Type>(mask, maskPitch, x, y);
    const Type b = kfm_load_pixel<Type>(base, basePitch, x, y);
    const Type p = kfm_load_pixel<Type>(patch, patchPitch, x, y);
    const int coef = clamp((int)m, 0, 128);
    const int invcoef = 128 - coef;
    const Type v = (Type)((coef * (int)p + invcoef * (int)b + 64) >> 7);
    kfm_store_pixel<Type>(dst, dstPitch, x, y, v);
}

__global__ void kernel_kfm_switch_flag_from_super(
    uint8_t *dstY,
    const int dstYPitch,
    uint8_t *dstC,
    const int dstCPitch,
    const uint8_t *superPrevY,
    const uint8_t *superY,
    const uint8_t *superNextY,
    const int superYPitch,
    const uint8_t *superPrevUV,
    const uint8_t *superUV,
    const uint8_t *superNextUV,
    const int superUVPitch,
    const uint8_t *superPrevV,
    const uint8_t *superV,
    const uint8_t *superNextV,
    const int superVPitch,
    const int combeWidth,
    const int combeHeight,
    const int combeCWidth,
    const int combeCHeight,
    const int width, const int height,
    const int hasUV,
    const int interleavedUV) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int ix = x - 4, iy = y - 2;
    int sum = 0, cmax = 0;
    if (ix > 0 && iy > 0 && ix < width - 8 && iy < height - 4) {
        // 隣り合う4個の最大値を3×3の時間平均から直接求め、中間画像を省く。
        int v[3][3];
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            const int row = min(2 * iy - 1 + j, combeHeight - 1) * superYPitch;
            if ((((uintptr_t)superPrevY | (uintptr_t)superY | (uintptr_t)superNextY | superYPitch) & 3) == 0) {
                // 横3点のうち中央と右は同じ整列ワードに入る。各列の和は最大765。
                const auto pair = [&](const uint8_t *src) {
                    return ((const unsigned *)(src + row))[ix] & 0x00ff00ffu;
                };
                const auto left = [&](const uint8_t *src) {
                    return (((const unsigned *)(src + row))[ix - 1] >> 16) & 255u;
                };
                const unsigned s0 = left(superPrevY) + left(superY) + left(superNextY);
                const unsigned s12 = pair(superPrevY) + pair(superY) + pair(superNextY);
                v[j][0] = (s0 * 21846u) >> 16;
                v[j][1] = ((s12 & 65535u) * 21846u) >> 16;
                v[j][2] = ((s12 >> 16) * 21846u) >> 16;
            } else {
                #pragma unroll
                for (int i = 0; i < 3; i++) {
                    const int p = row + 2 * min(2 * ix - 1 + i, combeWidth - 1);
                    v[j][i] = kfm_temporal_avg3_cuda(superPrevY[p], superY[p], superNextY[p]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                sum += max(max(v[j][i], v[j][i+1]), max(v[j+1][i], v[j+1][i+1]));
            }
        }
        if (hasUV && ix < combeCWidth && iy < combeCHeight) {
            const int ux = interleavedUV ? ix * 4 : ix * 2;
            const int pu = iy * superUVPitch + ux;
            const int pv = iy * superVPitch + ux + interleavedUV;
            cmax = max(kfm_temporal_avg3_cuda(superPrevUV[pu], superUV[pu], superNextUV[pu]),
                kfm_temporal_avg3_cuda(superPrevV[pv], superV[pv], superNextV[pv]));
        }
    }
    dstY[y * dstYPitch + x] = (sum + 2) >> 2;
    dstC[y * dstCPitch + x] = cmax;
}

// 出力32×8に平滑化2段と右下方向の拡張に必要な周辺画素を加える。
__global__ void kernel_kfm_switch_flag_box2(uint8_t *dst, int pitch, const uint8_t *srcY, const uint8_t *srcC,
    int width, int height, int thY, int thC) {
    constexpr int stride = 37, rows = 13;
    // YとCを16ビットずつ保持する。9画素の和は最大2295なので桁上がりしない。
    __shared__ unsigned tile[2][stride * rows];
    const int bx = blockIdx.x * 32, by = blockIdx.y * 8;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    for (int p = tid; p < stride * rows; p += 256) {
        const int x = bx + p % stride - 2, y = by + p / stride - 2;
        const int idx = y * width + x;
        tile[0][p] = x >= 0 && x < width && y >= 0 && y < height ? (unsigned)srcY[idx] | ((unsigned)srcC[idx] << 16) : 0u;
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        const int w = 35 - pass * 2, h = 11 - pass * 2;
        for (int i = tid; i < w * h; i += 256) {
            const int u = i % w + 1 + pass, v = i / w + 1 + pass;
            const int x = bx + u - 2, y = by + v - 2;
            const int p = v * stride + u;
            unsigned sum = 0;
            #pragma unroll
            for (int j = -1; j <= 1; j++) {
                #pragma unroll
                for (int k = -1; k <= 1; k++) {
                    const auto val = tile[pass][p + j * stride + k];
                    sum += val;
                }
            }
            tile[1-pass][p] = x >= 4 && x < width-4 && y >= 2 && y < height-2
                ? min((sum & 0xffffu) >> 2, 255u) | (min(sum >> 18, 255u) << 16) : 0u;
        }
        __syncthreads();
    }
    const int x = bx + threadIdx.x, y = by + threadIdx.y;
    if (x >= width || y >= height) return;
    bool hit = false;
    if (x >= 4 && x < width-4 && y >= 2 && y < height-2) {
        const int p = (threadIdx.y + 2) * stride + threadIdx.x + 2;
        #pragma unroll
        for (int j = 0; j <= 1; j++) {
            #pragma unroll
            for (int i = 0; i <= 1; i++) {
                const auto val = tile[0][p + (y == 2 && height > 5 ? 1 : y < height-3 ? j : 0) * stride
                    + (x == 4 && width > 9 ? 1 : x < width-5 ? i : 0)];
                hit |= (int)(val & 0xffffu) >= thY || (int)(val >> 16) >= thC;
            }
        }
    }
    dst[y * pitch + x] = hit ? 128 : 0;
}

__global__ void kernel_kfm_switch_flag_combe_min(
    uint8_t *dstY,
    const int dstYPitch,
    uint8_t *dstC,
    const int dstCPitch,
    const uint8_t *superPrevY,
    const uint8_t *superY,
    const uint8_t *superNextY,
    const int superYPitch,
    const uint8_t *superPrevUV,
    const uint8_t *superUV,
    const uint8_t *superNextUV,
    const int superUVPitch,
    const uint8_t *superPrevV,
    const uint8_t *superV,
    const uint8_t *superNextV,
    const int superVPitch,
    const int combeWidth,
    const int combeHeight,
    const int combeCWidth,
    const int combeCHeight,
    const int hasUV,
    const int interleavedUV) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < combeWidth && y < combeHeight) {
        const int sx = x << 1;
        dstY[y * dstYPitch + x] = (uint8_t)kfm_temporal_avg3_cuda(
            (int)superPrevY[y * superYPitch + sx],
            (int)superY[y * superYPitch + sx],
            (int)superNextY[y * superYPitch + sx]);
    }
    if (x < combeCWidth && y < combeCHeight) {
        int cmax = 0;
        if (hasUV) {
            const int ux = interleavedUV ? (x << 2) : (x << 1);
            const int uy = y;
            const int u = kfm_temporal_avg3_cuda(
                (int)superPrevUV[uy * superUVPitch + ux],
                (int)superUV[uy * superUVPitch + ux],
                (int)superNextUV[uy * superUVPitch + ux]);
            const int v = kfm_temporal_avg3_cuda(
                (int)superPrevV[uy * superVPitch + (interleavedUV ? (ux + 1) : ux)],
                (int)superV[uy * superVPitch + (interleavedUV ? (ux + 1) : ux)],
                (int)superNextV[uy * superVPitch + (interleavedUV ? (ux + 1) : ux)]);
            cmax = max(u, v);
        }
        dstC[y * dstCPitch + x] = (uint8_t)cmax;
    }
}

__global__ void kernel_kfm_switch_flag_from_combe_min(
    uint8_t *dstY,
    const int dstYPitch,
    uint8_t *dstC,
    const int dstCPitch,
    const uint8_t *combeY,
    const int combeYPitch,
    const uint8_t *combeC,
    const int combeCPitch,
    const int flagWidth,
    const int flagHeight,
    const int innerWidth,
    const int innerHeight,
    const int combeWidth,
    const int combeHeight,
    const int combeCWidth,
    const int combeCHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= flagWidth || y >= flagHeight) return;

    const int ix = x - 4;
    const int iy = y - 2;
    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2 || ix == 0 || iy == 0) {
        dstY[y * dstYPitch + x] = 0;
        dstC[y * dstCPitch + x] = 0;
        return;
    }
    const int cx0 = (ix << 1) - 1;
    const int cx1 = ix << 1;
    const int cy0 = (iy << 1) - 1;
    const int cy1 = iy << 1;
    const int ysum =
        ((cx0 < 0 || cy0 < 0 || cx0 >= combeWidth || cy0 >= combeHeight) ? 0 : (int)kfm_load_u8_max_extend_rb_cuda(combeY, combeYPitch, combeWidth, combeHeight, cx0, cy0))
      + ((cx1 < 0 || cy0 < 0 || cx1 >= combeWidth || cy0 >= combeHeight) ? 0 : (int)kfm_load_u8_max_extend_rb_cuda(combeY, combeYPitch, combeWidth, combeHeight, cx1, cy0))
      + ((cx0 < 0 || cy1 < 0 || cx0 >= combeWidth || cy1 >= combeHeight) ? 0 : (int)kfm_load_u8_max_extend_rb_cuda(combeY, combeYPitch, combeWidth, combeHeight, cx0, cy1))
      + ((cx1 < 0 || cy1 < 0 || cx1 >= combeWidth || cy1 >= combeHeight) ? 0 : (int)kfm_load_u8_max_extend_rb_cuda(combeY, combeYPitch, combeWidth, combeHeight, cx1, cy1));
    dstY[y * dstYPitch + x] = (uint8_t)((ysum + 2) >> 2);
    dstC[y * dstCPitch + x] = (ix < combeCWidth && iy < combeCHeight) ? combeC[iy * combeCPitch + ix] : 0;
}

__global__ void kernel_kfm_switch_flag_box3x3_min(
    uint8_t *dstY, uint8_t *dstC, const uint8_t *srcY, const uint8_t *srcC, const int pitch,
    const int width,
    const int height,
    const int innerWidth,
    const int innerHeight) {
    auto *dst = blockIdx.z == 0 ? dstY : dstC;
    const auto *src = blockIdx.z == 0 ? srcY : srcC;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2) {
        dst[y * pitch + x] = 0;
        return;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        const int sy = y + dy;
        for (int dx = -1; dx <= 1; dx++) {
            const int sx = x + dx;
            sum += (sx < 0 || sy < 0 || sx >= width || sy >= height) ? 0 : (int)src[sy * pitch + sx];
        }
    }
    dst[y * pitch + x] = (uint8_t)min(sum >> 2, 255);
}

__global__ void kernel_kfm_switch_flag_binary_min(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *srcY,
    const int srcYPitch,
    const uint8_t *srcC,
    const int srcCPitch,
    const int width,
    const int height,
    const int innerWidth,
    const int innerHeight,
    const int thY,
    const int thC) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2) {
        dst[y * dstPitch + x] = 0;
        return;
    }
    const int yv = (int)srcY[y * srcYPitch + x];
    const int cv = (int)srcC[y * srcCPitch + x];
    dst[y * dstPitch + x] = (yv >= thY || cv >= thC) ? 128 : 0;
}

__global__ void kernel_kfm_switch_flag_binary_extend_hv_min(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *srcY,
    const int srcYPitch,
    const uint8_t *srcC,
    const int srcCPitch,
    const int width,
    const int height,
    const int innerWidth,
    const int innerHeight,
    const int thY,
    const int thC) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2) {
        dst[y * dstPitch + x] = 0;
        return;
    }
    const int ix = x - 4;
    const int iy = y - 2;
    const int hx0 = (ix == 0 && innerWidth > 1) ? 1 : ix;
    const int hx1 = (ix > 0 && ix < innerWidth - 1) ? ix + 1 : hx0;
    const int hy0 = (iy == 0 && innerHeight > 1) ? 1 : iy;
    const int hy1 = (iy > 0 && iy < innerHeight - 1) ? iy + 1 : hy0;
    const int px0 = hx0 + 4;
    const int px1 = hx1 + 4;
    const int py0 = hy0 + 2;
    const int py1 = hy1 + 2;
    const int ymax = max(max((int)srcY[py0 * srcYPitch + px0], (int)srcY[py0 * srcYPitch + px1]),
        max((int)srcY[py1 * srcYPitch + px0], (int)srcY[py1 * srcYPitch + px1]));
    const int cmax = max(max((int)srcC[py0 * srcCPitch + px0], (int)srcC[py0 * srcCPitch + px1]),
        max((int)srcC[py1 * srcCPitch + px0], (int)srcC[py1 * srcCPitch + px1]));
    dst[y * dstPitch + x] = (ymax >= thY || cmax >= thC) ? 128 : 0;
}

__global__ void kernel_kfm_switch_flag_extend_h_min(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width,
    const int height,
    const int offsetX,
    const int offsetY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int px = x + offsetX;
    const int py = y + offsetY;
    uint8_t v;
    if (x == width - 1) {
        v = src[py * srcPitch + px];
    } else if (x == 0) {
        v = src[py * srcPitch + px + 1];
    } else {
        v = max(src[py * srcPitch + px], src[py * srcPitch + px + 1]);
    }
    dst[py * dstPitch + px] = v;
}

__global__ void kernel_kfm_switch_flag_extend_v_min(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width,
    const int height,
    const int offsetX,
    const int offsetY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int px = x + offsetX;
    const int py = y + offsetY;
    uint8_t v;
    if (y == height - 1) {
        v = src[py * srcPitch + px];
    } else if (y == 0) {
        v = src[(py + 1) * srcPitch + px];
    } else {
        v = max(src[py * srcPitch + px], src[(py + 1) * srcPitch + px]);
    }
    dst[py * dstPitch + px] = v;
}

// 縮小済みの切替マスクは1ブロックで集計し、件数と有無を同時に書き出す。
__global__ void __launch_bounds__(1024) kernel_kfm_contains_combe(const uint8_t *mask, int pitch, int width, int height,
    uint32_t *count, uint8_t *dst) {
    const int tid = threadIdx.y * 64 + threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    unsigned sum = 0;
    // 閾値128以上の画素は最上位ビットが立つ。整列時は16画素ずつまとめて読み込む。
    constexpr unsigned high = 0x80808080u;
    const int x0 = (tid % 16) * 16;
    if ((((uintptr_t)mask | pitch) & 15) == 0) {
        for (int x = x0; x < width; x += 256) {
            for (int y = 6 + tid / 16; y < height - 6; y += 64) {
                const auto *p = mask + y * pitch + x;
                if (x + 15 < width) {
                    const auto v = *(const uint4 *)p;
                    sum += __popc(v.x & high) + __popc(v.y & high) + __popc(v.z & high) + __popc(v.w & high);
                } else {
                    const int n = width - x;
                    #pragma unroll
                    for (int i = 0; i < 3; i++) {
                        if (4 * i + 3 < n) sum += __popc(((const uint32_t *)p)[i] & high);
                    }
                    for (int i = n & ~3; i < n; i++) sum += p[i] >> 7;
                }
            }
        }
    } else {
        for (int x = threadIdx.x; x < width; x += 64) {
            for (int y = 6 + threadIdx.y; y < height - 6; y += 16) sum += mask[y * pitch + x] >> 7;
        }
    }
    __shared__ unsigned partial[32];
    const auto reduce = [](unsigned value) {
#if __CUDA_ARCH__ >= 800
        return __reduce_add_sync(0xffffffffu, value);
#else
        for (int step = 16; step > 0; step >>= 1) value += __shfl_down_sync(0xffffffffu, value, step);
        return value;
#endif
    };
    sum = reduce(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = reduce(partial[lane]);
        if (lane == 0) {
            *count = sum;
            for (int i = 0; i < 4; i++) dst[i] = sum ? 255 : 0;
        }
    }
}

template<typename Type>
__global__ void kernel_kfm_combe_mask_resize_bilinear_min(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *flag,
    const int flagPitch,
    const int width,
    const int height,
    const int srcStep,
    const int srcOffset,
    const int scaleX,
    const int shiftX,
    const int scaleY,
    const int shiftY,
    const int innerWidth,
    const int innerHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int halfX = scaleX >> 1;
    const int halfY = scaleY >> 1;
    const int x0 = kfm_div_floor_pow2_cuda(x - halfX, shiftX);
    const int y0 = kfm_div_floor_pow2_cuda(y - halfY, shiftY);
    const int c0x = ((x0 + 1) << shiftX) - (x - halfX);
    const int c1x = scaleX - c0x;
    const int c0y = ((y0 + 1) << shiftY) - (y - halfY);
    const int c1y = scaleY - c0y;
    const int fx0 = clamp(x0, 0, innerWidth - 1) + 4;
    const int fx1 = clamp(x0 + 1, 0, innerWidth - 1) + 4;
    const int fy0 = clamp(y0, 0, innerHeight - 1) + 2;
    const int fy1 = clamp(y0 + 1, 0, innerHeight - 1) + 2;
    const int h0 = ((int)flag[fy0 * flagPitch + fx0] * c0x + (int)flag[fy0 * flagPitch + fx1] * c1x + halfX) >> shiftX;
    const int h1 = ((int)flag[fy1 * flagPitch + fx0] * c0x + (int)flag[fy1 * flagPitch + fx1] * c1x + halfX) >> shiftX;
    const int v = (h0 * c0y + h1 * c1y + halfY) >> shiftY;
    kfm_store_pixel<Type>(dst, dstPitch, x * srcStep + srcOffset, y, kfm_to_type_sat<Type>(v));
}

__global__ void kernel_kfm_copy_u8_buffer_to_plane(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width,
    const int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    dst[y * dstPitch + x] = src[y * srcPitch + x];
}

template<typename Func8, typename Func16>
static RGY_ERR dispatch_kfm_depth(const RGYFrameInfo *frame, Func8 func8, Func16 func16) {
    if (!frame || !frame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    if (RGY_CSP_BIT_DEPTH[frame->csp] > 8) {
        return func16();
    }
    return func8();
}

RGY_ERR run_kfm_zero_plane(RGYFrameInfo *pOutputFrame, cudaStream_t stream) {
    return dispatch_kfm_depth(pOutputFrame,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(pOutputFrame->width, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_zero<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(pOutputFrame->width, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_zero<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_static_calc_combe_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, int srcYOffset, cudaStream_t stream) {
    if (!pOutputFrame || !pInputFrame || !pInputFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const int width4 = pOutputFrame->width >> 2;
    if (width4 <= 0 || (pOutputFrame->width & 3) != 0) {
        return RGY_ERR_INVALID_PARAM;
    }
    return dispatch_kfm_depth(pOutputFrame,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width4, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_calc_combe<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pInputFrame->ptr[0], pInputFrame->pitch[0], width4, pOutputFrame->height, srcYOffset, RGY_CSP_BIT_DEPTH[pOutputFrame->csp]);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width4, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_calc_combe<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pInputFrame->ptr[0], pInputFrame->pitch[0], width4, pOutputFrame->height, srcYOffset, RGY_CSP_BIT_DEPTH[pOutputFrame->csp]);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_temporal_min_diff5_3_plane(
    RGYFrameInfo *pOutputFrame,
    const RGYFrameInfo *src0,
    const RGYFrameInfo *src1,
    const RGYFrameInfo *src2,
    const RGYFrameInfo *src3,
    const RGYFrameInfo *src4,
    const RGYFrameInfo *src5,
    const RGYFrameInfo *src6,
    cudaStream_t stream) {
    if (!src0 || !src1 || !src2 || !src3 || !src4 || !src5 || !src6
        || !src0->ptr[0] || !src1->ptr[0] || !src2->ptr[0] || !src3->ptr[0] || !src4->ptr[0] || !src5->ptr[0] || !src6->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const int width4 = pOutputFrame->width >> 2;
    if (width4 <= 0 || (pOutputFrame->width & 3) != 0) {
        return RGY_ERR_INVALID_PARAM;
    }
    return dispatch_kfm_depth(pOutputFrame,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width4, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_temporal_min_diff5_3<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)src0->ptr[0], (const uint8_t *)src1->ptr[0], (const uint8_t *)src2->ptr[0],
                (const uint8_t *)src3->ptr[0], (const uint8_t *)src4->ptr[0], (const uint8_t *)src5->ptr[0], (const uint8_t *)src6->ptr[0],
                src0->pitch[0], width4, pOutputFrame->height);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width4, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_temporal_min_diff5_3<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)src0->ptr[0], (const uint8_t *)src1->ptr[0], (const uint8_t *)src2->ptr[0],
                (const uint8_t *)src3->ptr[0], (const uint8_t *)src4->ptr[0], (const uint8_t *)src5->ptr[0], (const uint8_t *)src6->ptr[0],
                src0->pitch[0], width4, pOutputFrame->height);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_merge_uv_coefs_plane(RGYFrameInfo *flagY, const RGYFrameInfo *flagU, const RGYFrameInfo *flagV, int logUVx, int logUVy, cudaStream_t stream) {
    if (!flagY || !flagU || !flagV || !flagY->ptr[0] || !flagU->ptr[0] || !flagV->ptr[0]
        || logUVx != 1 || logUVy != 1
        || flagU->width != flagV->width || flagU->height != flagV->height || flagU->pitch[0] != flagV->pitch[0]
        || flagY->width != flagU->width * 2 || flagY->height != flagU->height * 2) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(flagY,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(flagU->width, (int)block.x), divCeil(flagU->height, (int)block.y));
            kernel_kfm_merge_uv_coefs<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)flagY->ptr[0], flagY->pitch[0],
                (const uint8_t *)flagU->ptr[0], (const uint8_t *)flagV->ptr[0], flagU->pitch[0], flagU->width, flagU->height);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(flagU->width, (int)block.x), divCeil(flagU->height, (int)block.y));
            kernel_kfm_merge_uv_coefs<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)flagY->ptr[0], flagY->pitch[0],
                (const uint8_t *)flagU->ptr[0], (const uint8_t *)flagV->ptr[0], flagU->pitch[0], flagU->width, flagU->height);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_extend_coefs_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    if (!pInputFrame || !pInputFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const int width4 = pOutputFrame->width >> 2;
    if (width4 <= 0 || (pOutputFrame->width & 3) != 0) {
        return RGY_ERR_INVALID_PARAM;
    }
    return dispatch_kfm_depth(pOutputFrame,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width4, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_extend_coefs<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pInputFrame->ptr[0], pInputFrame->pitch[0], width4, pOutputFrame->height);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width4, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_extend_coefs<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pInputFrame->ptr[0], pInputFrame->pitch[0], width4, pOutputFrame->height);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_and_coefs_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDiffFrame, float invcombe, float invdiff, cudaStream_t stream) {
    if (!pDiffFrame || !pDiffFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const int width4 = pOutputFrame->width >> 2;
    if (width4 <= 0 || (pOutputFrame->width & 3) != 0) {
        return RGY_ERR_INVALID_PARAM;
    }
    return dispatch_kfm_depth(pOutputFrame,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width4, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_and_coefs<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pDiffFrame->ptr[0], pDiffFrame->pitch[0], width4, pOutputFrame->height, invcombe, invdiff);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width4, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_and_coefs<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pDiffFrame->ptr[0], pDiffFrame->pitch[0], width4, pOutputFrame->height, invcombe, invdiff);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_apply_uv_coefs_420_plane(RGYFrameInfo *flagU, RGYFrameInfo *flagV, const RGYFrameInfo *flagY, cudaStream_t stream) {
    if (!flagU || !flagV || !flagY || !flagU->ptr[0] || !flagV->ptr[0] || !flagY->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(flagU,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil((flagU->width + 1) >> 1, (int)block.x), divCeil(flagU->height, (int)block.y));
            kernel_kfm_apply_uv_coefs_420<uint8_t><<<grid, block, 0, stream>>>((const uint8_t *)flagY->ptr[0], flagY->pitch[0],
                (uint8_t *)flagU->ptr[0], (uint8_t *)flagV->ptr[0], flagU->pitch[0], flagU->width, flagU->height);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil((flagU->width + 1) >> 1, (int)block.x), divCeil(flagU->height, (int)block.y));
            kernel_kfm_apply_uv_coefs_420<uint16_t><<<grid, block, 0, stream>>>((const uint8_t *)flagY->ptr[0], flagY->pitch[0],
                (uint8_t *)flagU->ptr[0], (uint8_t *)flagV->ptr[0], flagU->pitch[0], flagU->width, flagU->height);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_merge_static_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeint60Frame, const RGYFrameInfo *pSourceFrame, const RGYFrameInfo *pFlagFrame, cudaStream_t stream) {
    if (!pDeint60Frame || !pSourceFrame || !pFlagFrame || !pDeint60Frame->ptr[0] || !pSourceFrame->ptr[0] || !pFlagFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const int width4 = pOutputFrame->width >> 2;
    if (width4 <= 0 || (pOutputFrame->width & 3) != 0) {
        return RGY_ERR_INVALID_PARAM;
    }
    return dispatch_kfm_depth(pOutputFrame,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width4, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_merge_static<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pDeint60Frame->ptr[0], pDeint60Frame->pitch[0],
                (const uint8_t *)pSourceFrame->ptr[0], pSourceFrame->pitch[0],
                (const uint8_t *)pFlagFrame->ptr[0], pFlagFrame->pitch[0], width4, pOutputFrame->height);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width4, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_merge_static<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pDeint60Frame->ptr[0], pDeint60Frame->pitch[0],
                (const uint8_t *)pSourceFrame->ptr[0], pSourceFrame->pitch[0],
                (const uint8_t *)pFlagFrame->ptr[0], pFlagFrame->pitch[0], width4, pOutputFrame->height);
            return err_to_rgy(cudaGetLastError());
        });
}

struct KfmWeave420 {
    struct Plane {
        uint8_t *dst;
        const uint8_t *mask, *src[3];
        int pitch, maskPitch, srcPitch[3], width4, height, offset, threshold;
    } planes[3];
};

// 横4画素で判定値を共有し、中間画像を経由せず上下行も織り合わせる。
__global__ void kernel_kfm_weave_remove_420(KfmWeave420 args, int start, int count, int parity, int edgeParity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const auto& p = args.planes[blockIdx.z];
    if (x >= p.width4 || y >= p.height) return;
    const auto weave = [&](int row) {
        return kfm_telecine_weave_pixel_cuda<unsigned>(p.src[0], p.srcPitch[0], p.src[1], p.srcPitch[1], p.src[2], p.srcPitch[2],
            x, row, p.offset, start, count, row < 0 || row >= p.height ? edgeParity : parity);
    };
    unsigned cur = weave(y);
    if (p.mask[(y >> 2) * p.maskPitch + 2 * x] >= p.threshold) {
        const unsigned a = weave(y - 1), b = weave(y + 1);
        const auto smooth = [](unsigned prev, unsigned v, unsigned next) {
            constexpr unsigned m = 0x00ff00ffu;
            return ((((prev & m) + 2 * (v & m) + (next & m) + 0x00020002u) >> 2) & m);
        };
        cur = smooth(a, cur, b) | (smooth(a >> 8, cur >> 8, b >> 8) << 8);
    }
    kfm_store_pixel<unsigned>(p.dst, p.pitch, x, y, cur);
}

RGY_ERR run_kfm_weave_remove_420(RGYFrameInfo *out, const RGYFrameInfo *super, const RGYFrameInfo *const *src,
    int start, int count, int parity, int edgeParity, int thY, int thC, cudaStream_t stream) {
    KfmWeave420 args = {};
    for (int i = 0; i < 3; i++) {
        auto& p = args.planes[i];
        const auto dst = getPlane(out, (RGY_PLANE)i);
        const auto mask = getPlane(super, (RGY_PLANE)i);
        p.dst = dst.ptr[0];
        p.pitch = dst.pitch[0];
        p.width4 = dst.width / 4;
        p.height = dst.height;
        p.mask = mask.ptr[0];
        p.maskPitch = mask.pitch[0];
        p.threshold = i ? thC : thY;
        if (!p.mask || mask.width < p.width4 * 2 || mask.height * 4 < dst.height) return RGY_ERR_INVALID_PARAM;
        for (int j = 0; j < 3; j++) {
            const auto plane = getPlane(src[j], (RGY_PLANE)i);
            if (!j) p.offset = (plane.height - dst.height) / 2;
            if (plane.width != dst.width || plane.height != dst.height + 2 * p.offset || p.offset < 2) return RGY_ERR_INVALID_PARAM;
            p.src[j] = plane.ptr[0];
            p.srcPitch[j] = plane.pitch[0];
        }
    }
    const dim3 block(32, 8), grid(divCeil(out->width / 4, 32), divCeil(out->height, 8), 3);
    kernel_kfm_weave_remove_420<<<grid, block, 0, stream>>>(args, start, count, parity, edgeParity);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_telecine_weave_plane(
    RGYFrameInfo *pOutputFrame,
    const RGYFrameInfo *src0,
    const RGYFrameInfo *src1,
    const RGYFrameInfo *src2,
    int srcYOffset,
    int fieldStart,
    int fieldCount,
    int parity,
    cudaStream_t stream) {
    if (!pOutputFrame || !src0 || !src1 || !src2 || !pOutputFrame->ptr[0] || !src0->ptr[0] || !src1->ptr[0] || !src2->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(pOutputFrame,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const bool pack4 = ((((uintptr_t)pOutputFrame->ptr[0] | (uintptr_t)src0->ptr[0]
                | (uintptr_t)src1->ptr[0] | (uintptr_t)src2->ptr[0] | pOutputFrame->pitch[0]
                | src0->pitch[0] | src1->pitch[0] | src2->pitch[0] | pOutputFrame->width) & 3) == 0);
            const int width = pOutputFrame->width / (pack4 ? 4 : 1);
            const dim3 grid(divCeil(width, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            // 全ポインタ・pitch・幅が4byte単位なら、横4画素をuint32_tとして1スレッドで処理する。
            const auto launch = [&](auto sample) {
                kernel_kfm_telecine_weave<decltype(sample)><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                    (const uint8_t *)src0->ptr[0], src0->pitch[0],
                    (const uint8_t *)src1->ptr[0], src1->pitch[0],
                    (const uint8_t *)src2->ptr[0], src2->pitch[0],
                    width, pOutputFrame->height, srcYOffset, fieldStart, fieldCount, parity);
            };
            if (pack4) launch(uint32_t{}); else launch(uint8_t{});
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(pOutputFrame->width, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_telecine_weave<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)src0->ptr[0], src0->pitch[0],
                (const uint8_t *)src1->ptr[0], src1->pitch[0],
                (const uint8_t *)src2->ptr[0], src2->pitch[0],
                pOutputFrame->width, pOutputFrame->height, srcYOffset, fieldStart, fieldCount, parity);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_analyze_plane(uint8_t *dst, int dstPitch,
    const RGYFrameInfo *src0, const RGYFrameInfo *src1,
    int width, int height, int parity, int pixelStep, int pixelOffset, cudaStream_t stream) {
    if (!dst || !src0 || !src1 || !src0->ptr[0] || !src1->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(src0,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
            kernel_kfm_analyze<uint8_t><<<grid, block, 0, stream>>>(dst, dstPitch,
                (const uint8_t *)src0->ptr[0], (const uint8_t *)src1->ptr[0], src0->pitch[0],
                8, width, height, parity, pixelStep, pixelOffset);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const int bitDepth = RGY_CSP_BIT_DEPTH[src0->csp];
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
            kernel_kfm_analyze<uint16_t><<<grid, block, 0, stream>>>(dst, dstPitch,
                (const uint8_t *)src0->ptr[0], (const uint8_t *)src1->ptr[0], src0->pitch[0],
                bitDepth, width, height, parity, pixelStep, pixelOffset);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_clean_super_direct_max_plane(RGYFrameInfo *dst,
    const RGYFrameInfo *prevSrc0, const RGYFrameInfo *prevSrc1, int prevParity,
    const RGYFrameInfo *curSrc0, const RGYFrameInfo *curSrc1, int curParity,
    int widthPairs, int height, int field, int cleanThresh, int maxMode,
    int dstStep, int dstOffset, int pixelStep, int pixelOffset, cudaStream_t stream) {
    if (!dst || !prevSrc0 || !prevSrc1 || !curSrc0 || !curSrc1
        || !dst->ptr[0] || !prevSrc0->ptr[0] || !prevSrc1->ptr[0] || !curSrc0->ptr[0] || !curSrc1->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(prevSrc0,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(widthPairs, (int)block.x), divCeil(height, (int)block.y));
            kernel_kfm_clean_super_direct_max<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0],
                (const uint8_t *)prevSrc0->ptr[0], (const uint8_t *)prevSrc1->ptr[0], prevSrc0->pitch[0], prevParity,
                (const uint8_t *)curSrc0->ptr[0], (const uint8_t *)curSrc1->ptr[0], curSrc0->pitch[0], curParity,
                8, widthPairs, height, field, cleanThresh, maxMode, dstStep, dstOffset, pixelStep, pixelOffset);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const int bitDepth = RGY_CSP_BIT_DEPTH[prevSrc0->csp];
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(widthPairs, (int)block.x), divCeil(height, (int)block.y));
            kernel_kfm_clean_super_direct_max<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0],
                (const uint8_t *)prevSrc0->ptr[0], (const uint8_t *)prevSrc1->ptr[0], prevSrc0->pitch[0], prevParity,
                (const uint8_t *)curSrc0->ptr[0], (const uint8_t *)curSrc1->ptr[0], curSrc0->pitch[0], curParity,
                bitDepth, widthPairs, height, field, cleanThresh, maxMode, dstStep, dstOffset, pixelStep, pixelOffset);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_clean_separated_super_max_plane(RGYFrameInfo *dst,
    const uint8_t *prevSuper, const uint8_t *curSuper, int superPitch,
    int widthPairs, int height, int field, int cleanThresh, int maxMode,
    int dstStep, int dstOffset, cudaStream_t stream) {
    if (!dst || !dst->ptr[0] || !prevSuper || !curSuper) {
        return RGY_ERR_INVALID_CALL;
    }
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(widthPairs, (int)block.x), divCeil(height, (int)block.y));
    kernel_kfm_clean_separated_super_max<<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0],
        prevSuper, curSuper, superPitch, widthPairs, height, field, cleanThresh, maxMode, dstStep, dstOffset);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_remove_combe_binomial_plane(RGYFrameInfo *pOutputFrame,
    const RGYFrameInfo *pSrcFrame, const RGYFrameInfo *pCombeFrame,
    const RGYFrameInfo *teleSrc0, const RGYFrameInfo *teleSrc1, const RGYFrameInfo *teleSrc2,
    int threshold, int srcStep, int srcOffset, int combeStep, int combeOffset,
    int teleSrcYOffset, int teleFieldStart, int teleFieldCount, int teleParity, cudaStream_t stream) {
    if (!pOutputFrame || !pSrcFrame || !pCombeFrame || !teleSrc0 || !teleSrc1 || !teleSrc2
        || !pOutputFrame->ptr[0] || !pSrcFrame->ptr[0] || !pCombeFrame->ptr[0] || !teleSrc0->ptr[0] || !teleSrc1->ptr[0] || !teleSrc2->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(pOutputFrame,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(pOutputFrame->width, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_remove_combe_binomial<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pSrcFrame->ptr[0], pSrcFrame->pitch[0],
                (const uint8_t *)pCombeFrame->ptr[0], pCombeFrame->pitch[0],
                (const uint8_t *)teleSrc0->ptr[0], teleSrc0->pitch[0],
                (const uint8_t *)teleSrc1->ptr[0], teleSrc1->pitch[0],
                (const uint8_t *)teleSrc2->ptr[0], teleSrc2->pitch[0],
                pOutputFrame->width, pOutputFrame->height, threshold,
                srcStep, srcOffset, combeStep, combeOffset, teleSrcYOffset, teleFieldStart, teleFieldCount, teleParity);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(pOutputFrame->width, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_remove_combe_binomial<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pSrcFrame->ptr[0], pSrcFrame->pitch[0],
                (const uint8_t *)pCombeFrame->ptr[0], pCombeFrame->pitch[0],
                (const uint8_t *)teleSrc0->ptr[0], teleSrc0->pitch[0],
                (const uint8_t *)teleSrc1->ptr[0], teleSrc1->pitch[0],
                (const uint8_t *)teleSrc2->ptr[0], teleSrc2->pitch[0],
                pOutputFrame->width, pOutputFrame->height, threshold,
                srcStep, srcOffset, combeStep, combeOffset, teleSrcYOffset, teleFieldStart, teleFieldCount, teleParity);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_patch_combe_plane(RGYFrameInfo *pOutputFrame,
    const RGYFrameInfo *pBaseFrame, const RGYFrameInfo *pPatchFrame, const RGYFrameInfo *pMaskFrame,
    int threshold, cudaStream_t stream) {
    UNREFERENCED_PARAMETER(threshold);
    if (!pOutputFrame || !pBaseFrame || !pPatchFrame || !pMaskFrame
        || !pOutputFrame->ptr[0] || !pBaseFrame->ptr[0] || !pPatchFrame->ptr[0] || !pMaskFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(pOutputFrame,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(pOutputFrame->width, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_patch_combe<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pBaseFrame->ptr[0], pBaseFrame->pitch[0],
                (const uint8_t *)pPatchFrame->ptr[0], pPatchFrame->pitch[0],
                (const uint8_t *)pMaskFrame->ptr[0], pMaskFrame->pitch[0],
                pOutputFrame->width, pOutputFrame->height);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(pOutputFrame->width, (int)block.x), divCeil(pOutputFrame->height, (int)block.y));
            kernel_kfm_patch_combe<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0],
                (const uint8_t *)pBaseFrame->ptr[0], pBaseFrame->pitch[0],
                (const uint8_t *)pPatchFrame->ptr[0], pPatchFrame->pitch[0],
                (const uint8_t *)pMaskFrame->ptr[0], pMaskFrame->pitch[0],
                pOutputFrame->width, pOutputFrame->height);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_switch_flag_from_super(uint8_t *dstY, int dstYPitch, uint8_t *dstC, int dstCPitch,
    const RGYFrameInfo *superPrevY, const RGYFrameInfo *superY, const RGYFrameInfo *superNextY,
    const RGYFrameInfo *superPrevUV, const RGYFrameInfo *superUV, const RGYFrameInfo *superNextUV,
    const RGYFrameInfo *superPrevV, const RGYFrameInfo *superV, const RGYFrameInfo *superNextV,
    int combeWidth, int combeHeight, int combeCWidth, int combeCHeight,
    int hasUV, int interleavedUV, RGYFrameInfo *dst, int thY, int thC, cudaStream_t stream) {
    if (!dstY || !dstC || !superPrevY || !superY || !superNextY || !superPrevY->ptr[0] || !superY->ptr[0] || !superNextY->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const dim3 block(32, 8);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    kernel_kfm_switch_flag_from_super<<<grid, block, 0, stream>>>(dstY, dstYPitch, dstC, dstCPitch,
        (const uint8_t *)superPrevY->ptr[0], (const uint8_t *)superY->ptr[0], (const uint8_t *)superNextY->ptr[0], superY->pitch[0],
        (const uint8_t *)(superPrevUV && superPrevUV->ptr[0] ? superPrevUV->ptr[0] : superPrevY->ptr[0]),
        (const uint8_t *)(superUV && superUV->ptr[0] ? superUV->ptr[0] : superY->ptr[0]),
        (const uint8_t *)(superNextUV && superNextUV->ptr[0] ? superNextUV->ptr[0] : superNextY->ptr[0]),
        superUV && superUV->ptr[0] ? superUV->pitch[0] : superY->pitch[0],
        (const uint8_t *)(superPrevV && superPrevV->ptr[0] ? superPrevV->ptr[0] : superPrevY->ptr[0]),
        (const uint8_t *)(superV && superV->ptr[0] ? superV->ptr[0] : superY->ptr[0]),
        (const uint8_t *)(superNextV && superNextV->ptr[0] ? superNextV->ptr[0] : superNextY->ptr[0]),
        superV && superV->ptr[0] ? superV->pitch[0] : (superUV && superUV->ptr[0] ? superUV->pitch[0] : superY->pitch[0]),
        combeWidth, combeHeight, combeCWidth, combeCHeight, dst->width, dst->height, hasUV, interleavedUV);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) return err_to_rgy(err);
    kernel_kfm_switch_flag_box2<<<grid, block, 0, stream>>>(dst->ptr[0], dst->pitch[0], dstY, dstC, dst->width, dst->height, thY, thC);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_switch_flag_combe_min(uint8_t *dstY, int dstYPitch, uint8_t *dstC, int dstCPitch,
    const RGYFrameInfo *superPrevY, const RGYFrameInfo *superY, const RGYFrameInfo *superNextY,
    const RGYFrameInfo *superPrevUV, const RGYFrameInfo *superUV, const RGYFrameInfo *superNextUV,
    const RGYFrameInfo *superPrevV, const RGYFrameInfo *superV, const RGYFrameInfo *superNextV,
    int combeWidth, int combeHeight, int combeCWidth, int combeCHeight,
    int hasUV, int interleavedUV, cudaStream_t stream) {
    if (!dstY || !dstC || !superPrevY || !superY || !superNextY || !superPrevY->ptr[0] || !superY->ptr[0] || !superNextY->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(std::max(combeWidth, combeCWidth), (int)block.x), divCeil(std::max(combeHeight, combeCHeight), (int)block.y));
    kernel_kfm_switch_flag_combe_min<<<grid, block, 0, stream>>>(dstY, dstYPitch, dstC, dstCPitch,
        (const uint8_t *)superPrevY->ptr[0], (const uint8_t *)superY->ptr[0], (const uint8_t *)superNextY->ptr[0], superY->pitch[0],
        (const uint8_t *)(superPrevUV && superPrevUV->ptr[0] ? superPrevUV->ptr[0] : superPrevY->ptr[0]),
        (const uint8_t *)(superUV && superUV->ptr[0] ? superUV->ptr[0] : superY->ptr[0]),
        (const uint8_t *)(superNextUV && superNextUV->ptr[0] ? superNextUV->ptr[0] : superNextY->ptr[0]),
        superUV && superUV->ptr[0] ? superUV->pitch[0] : superY->pitch[0],
        (const uint8_t *)(superPrevV && superPrevV->ptr[0] ? superPrevV->ptr[0] : superPrevY->ptr[0]),
        (const uint8_t *)(superV && superV->ptr[0] ? superV->ptr[0] : superY->ptr[0]),
        (const uint8_t *)(superNextV && superNextV->ptr[0] ? superNextV->ptr[0] : superNextY->ptr[0]),
        superV && superV->ptr[0] ? superV->pitch[0] : (superUV && superUV->ptr[0] ? superUV->pitch[0] : superY->pitch[0]),
        combeWidth, combeHeight, combeCWidth, combeCHeight, hasUV, interleavedUV);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_switch_flag_from_combe_min(uint8_t *dstY, int dstYPitch, uint8_t *dstC, int dstCPitch,
    const uint8_t *combeY, int combeYPitch, const uint8_t *combeC, int combeCPitch,
    int flagWidth, int flagHeight, int innerWidth, int innerHeight,
    int combeWidth, int combeHeight, int combeCWidth, int combeCHeight, cudaStream_t stream) {
    if (!dstY || !dstC || !combeY || !combeC) {
        return RGY_ERR_INVALID_CALL;
    }
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(flagWidth, (int)block.x), divCeil(flagHeight, (int)block.y));
    kernel_kfm_switch_flag_from_combe_min<<<grid, block, 0, stream>>>(dstY, dstYPitch, dstC, dstCPitch,
        combeY, combeYPitch, combeC, combeCPitch, flagWidth, flagHeight, innerWidth, innerHeight,
        combeWidth, combeHeight, combeCWidth, combeCHeight);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_switch_flag_box3x3_min(uint8_t *dstY, uint8_t *dstC, const uint8_t *srcY, const uint8_t *srcC, int pitch,
    int width, int height, int innerWidth, int innerHeight, cudaStream_t stream) {
    if (!dstY || !dstC || !srcY || !srcC) {
        return RGY_ERR_INVALID_CALL;
    }
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y), 2);
    kernel_kfm_switch_flag_box3x3_min<<<grid, block, 0, stream>>>(dstY, dstC, srcY, srcC, pitch, width, height, innerWidth, innerHeight);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_switch_flag_binary_extend_hv_min(RGYFrameInfo *dst,
    const uint8_t *srcY, int srcYPitch, const uint8_t *srcC, int srcCPitch,
    int innerWidth, int innerHeight, int thY, int thC, cudaStream_t stream) {
    if (!dst || !dst->ptr[0] || !srcY || !srcC) {
        return RGY_ERR_INVALID_CALL;
    }
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    kernel_kfm_switch_flag_binary_extend_hv_min<<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0],
        srcY, srcYPitch, srcC, srcCPitch, dst->width, dst->height, innerWidth, innerHeight, thY, thC);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_switch_flag_binary_min(RGYFrameInfo *dst,
    const uint8_t *srcY, int srcYPitch, const uint8_t *srcC, int srcCPitch,
    int innerWidth, int innerHeight, int thY, int thC, cudaStream_t stream) {
    if (!dst || !dst->ptr[0] || !srcY || !srcC) {
        return RGY_ERR_INVALID_CALL;
    }
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    kernel_kfm_switch_flag_binary_min<<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0],
        srcY, srcYPitch, srcC, srcCPitch, dst->width, dst->height, innerWidth, innerHeight, thY, thC);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_switch_flag_extend_h_min(uint8_t *dst, int dstPitch, const RGYFrameInfo *src,
    int width, int height, int offsetX, int offsetY, cudaStream_t stream) {
    if (!dst || !src || !src->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
    kernel_kfm_switch_flag_extend_h_min<<<grid, block, 0, stream>>>(dst, dstPitch, (const uint8_t *)src->ptr[0], src->pitch[0],
        width, height, offsetX, offsetY);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_switch_flag_extend_v_min(RGYFrameInfo *dst, const uint8_t *src, int srcPitch,
    int width, int height, int offsetX, int offsetY, cudaStream_t stream) {
    if (!dst || !dst->ptr[0] || !src) {
        return RGY_ERR_INVALID_CALL;
    }
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
    kernel_kfm_switch_flag_extend_v_min<<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], src, srcPitch,
        width, height, offsetX, offsetY);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_contains_combe(const RGYFrameInfo *mask, RGYFrameInfo *dst, uint32_t *count, cudaStream_t stream) {
    if (!mask || !mask->ptr[0] || !dst || !dst->ptr[0] || !count) return RGY_ERR_INVALID_CALL;
    kernel_kfm_contains_combe<<<1, dim3(64, 16), 0, stream>>>(mask->ptr[0], mask->pitch[0],
        mask->width, mask->height, count, dst->ptr[0]);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR run_kfm_combe_mask_resize_bilinear_min_plane(RGYFrameInfo *dst, const RGYFrameInfo *flag,
    int srcStep, int srcOffset, int scaleX, int shiftX, int scaleY, int shiftY,
    int innerWidth, int innerHeight, cudaStream_t stream) {
    if (!dst || !flag || !dst->ptr[0] || !flag->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(dst,
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(dst->width / std::max(1, srcStep), (int)block.x), divCeil(dst->height, (int)block.y));
            kernel_kfm_combe_mask_resize_bilinear_min<uint8_t><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0],
                (const uint8_t *)flag->ptr[0], flag->pitch[0], dst->width / std::max(1, srcStep), dst->height,
                srcStep, srcOffset, scaleX, shiftX, scaleY, shiftY, innerWidth, innerHeight);
            return err_to_rgy(cudaGetLastError());
        },
        [&]() {
            const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
            const dim3 grid(divCeil(dst->width / std::max(1, srcStep), (int)block.x), divCeil(dst->height, (int)block.y));
            kernel_kfm_combe_mask_resize_bilinear_min<uint16_t><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0],
                (const uint8_t *)flag->ptr[0], flag->pitch[0], dst->width / std::max(1, srcStep), dst->height,
                srcStep, srcOffset, scaleX, shiftX, scaleY, shiftY, innerWidth, innerHeight);
            return err_to_rgy(cudaGetLastError());
        });
}

RGY_ERR run_kfm_copy_u8_buffer_to_plane(RGYFrameInfo *dst, const uint8_t *src, int srcPitch,
    int width, int height, cudaStream_t stream) {
    if (!dst || !dst->ptr[0] || !src) {
        return RGY_ERR_INVALID_CALL;
    }
    const dim3 block(KFM_PAD_BLOCK_X, KFM_PAD_BLOCK_Y);
    const dim3 grid(divCeil(width, (int)block.x), divCeil(height, (int)block.y));
    kernel_kfm_copy_u8_buffer_to_plane<<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], src, srcPitch, width, height);
    return err_to_rgy(cudaGetLastError());
}

static constexpr int KFM_UCF_BLOCK_X = 32;
static constexpr int KFM_UCF_BLOCK_Y = 8;
static constexpr int KFM_UCF_LOCAL_SIZE = 512;

#define KFM_UCF_COPY_KERNEL(kernel_name) \
template<typename Type> \
__global__ void kernel_name( \
    uint8_t *dst, \
    const int dstPitch, \
    const uint8_t *src, \
    const int srcPitch, \
    const int width, \
    const int height) { \
    const int x = blockIdx.x * blockDim.x + threadIdx.x; \
    const int y = blockIdx.y * blockDim.y + threadIdx.y; \
    if (x >= width || y >= height) { \
        return; \
    } \
    const Type *pSrc = (const Type *)(src + y * srcPitch + x * (int)sizeof(Type)); \
    Type *pDst = (Type *)(dst + y * dstPitch + x * (int)sizeof(Type)); \
    pDst[0] = pSrc[0]; \
}

KFM_UCF_COPY_KERNEL(kernel_kfm_ucf)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_noise)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_param)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_30)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_24)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_60_flag)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_60)

#undef KFM_UCF_COPY_KERNEL

template<typename Type>
__device__ __forceinline__ int kfm_ucf_read_pix(
    const uint8_t *ptr,
    const int x,
    const int y,
    const int pitch,
    const int width,
    const int height) {
    const int ix = clamp(x, 0, width - 1);
    const int iy = clamp(y, 0, height - 1);
    const Type *p = (const Type *)(ptr + iy * pitch + ix * (int)sizeof(Type));
    return (int)p[0];
}

template<typename Type>
__device__ __forceinline__ int kfm_ucf_read_field_crop_pix(
    const uint8_t *src,
    const int x,
    const int y,
    const int srcPitch,
    const int width,
    const int height,
    const int srcXOffset,
    const int srcYOffset,
    const int srcYStep) {
    const int ix = clamp(x, 0, width - 1);
    const int iy = clamp(y, 0, height - 1);
    const int sx = ix + srcXOffset;
    const int sy = iy * srcYStep + srcYOffset;
    const Type *p = (const Type *)(src + sy * srcPitch + sx * (int)sizeof(Type));
    return (int)p[0];
}

template<typename Type>
__device__ __forceinline__ int kfm_ucf_read_pix_uv_interleaved(
    const uint8_t *ptr,
    const int chromaX,
    const int channel,
    const int y,
    const int pitch,
    const int chromaWidth,
    const int height) {
    const int ix = clamp(chromaX, 0, chromaWidth - 1);
    const int iy = clamp(y, 0, height - 1);
    const Type *p = (const Type *)(ptr + iy * pitch + ((ix << 1) + channel) * (int)sizeof(Type));
    return (int)p[0];
}

template<typename Type>
__device__ __forceinline__ void kfm_ucf_write_pix(
    uint8_t *ptr,
    const int x,
    const int y,
    const int pitch,
    const int value) {
    Type *p = (Type *)(ptr + y * pitch + x * (int)sizeof(Type));
    p[0] = (Type)value;
}

template<typename Type>
__global__ void kernel_kfm_ucf_field_crop(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width,
    const int height,
    const int srcXOffset,
    const int srcYOffset,
    const int srcYStep) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const int srcX = x + srcXOffset;
    const int srcY = y * srcYStep + srcYOffset;
    const Type *pSrc = (const Type *)(src + srcY * srcPitch + srcX * (int)sizeof(Type));
    Type *pDst = (Type *)(dst + y * dstPitch + x * (int)sizeof(Type));
    pDst[0] = pSrc[0];
}

template<typename Type>
__global__ void kernel_kfm_ucf_gaussresize_v(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width,
    const int height,
    const int bitDepth,
    const int *offset,
    const float *coeff,
    const int filterSize) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const int begin = offset[y];
    const int maxValue = (1 << bitDepth) - 1;
    float result = 0.0f;
    for (int i = 0; i < filterSize; i++) {
        result += (float)kfm_ucf_read_pix<Type>(src, x, begin + i, srcPitch, width, height) * coeff[y * filterSize + i];
    }
    kfm_ucf_write_pix<Type>(dst, x, y, dstPitch, (int)(clamp(result, 0.0f, (float)maxValue) + 0.5f));
}

template<typename Type>
__global__ void kernel_kfm_ucf_field_crop_gaussresize_v(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width,
    const int height,
    const int bitDepth,
    const int srcXOffset,
    const int srcYOffset,
    const int srcYStep,
    const int *offset,
    const float *coeff,
    const int filterSize) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const int begin = offset[y];
    const int maxValue = (1 << bitDepth) - 1;
    float result = 0.0f;
    for (int i = 0; i < filterSize; i++) {
        result += (float)kfm_ucf_read_field_crop_pix<Type>(src, x, begin + i, srcPitch, width, height, srcXOffset, srcYOffset, srcYStep) * coeff[y * filterSize + i];
    }
    kfm_ucf_write_pix<Type>(dst, x, y, dstPitch, (int)(clamp(result, 0.0f, (float)maxValue) + 0.5f));
}

template<typename Type>
__global__ void kernel_kfm_ucf_gaussresize_h(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width,
    const int height,
    const int bitDepth,
    const int *offset,
    const float *coeff,
    const int filterSize) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const int begin = offset[x];
    const int maxValue = (1 << bitDepth) - 1;
    float result = 0.0f;
    for (int i = 0; i < filterSize; i++) {
        result += (float)kfm_ucf_read_pix<Type>(src, begin + i, y, srcPitch, width, height) * coeff[x * filterSize + i];
    }
    kfm_ucf_write_pix<Type>(dst, x, y, dstPitch, (int)(clamp(result, 0.0f, (float)maxValue) + 0.5f));
}

template<typename Type>
__global__ void kernel_kfm_ucf_gaussresize_h_uv_interleaved(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const int width,
    const int height,
    const int bitDepth,
    const int chromaWidth,
    const int *offset,
    const float *coeff,
    const int filterSize) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const int chromaX = x >> 1;
    const int channel = x & 1;
    const int begin = offset[chromaX];
    const int maxValue = (1 << bitDepth) - 1;
    float result = 0.0f;
    for (int i = 0; i < filterSize; i++) {
        result += (float)kfm_ucf_read_pix_uv_interleaved<Type>(src, begin + i, channel, y, srcPitch, chromaWidth, height) * coeff[chromaX * filterSize + i];
    }
    kfm_ucf_write_pix<Type>(dst, x, y, dstPitch, (int)(clamp(result, 0.0f, (float)maxValue) + 0.5f));
}

template<typename Type>
__device__ __forceinline__ int4 kfm_ucf_to_int4(const typename KfmVec4Traits<Type>::Type4 v) {
    return KfmVec4Traits<Type>::to_int4(v);
}

template<typename Type>
__device__ __forceinline__ uint64_t kfm_ucf_hsum4u(const int4 v) {
    return (uint64_t)(v.x + v.y + v.z + v.w);
}

template<typename Type>
__device__ __forceinline__ int4 kfm_ucf_calc_combe4(
    const typename KfmVec4Traits<Type>::Type4 a,
    const typename KfmVec4Traits<Type>::Type4 b,
    const typename KfmVec4Traits<Type>::Type4 c,
    const typename KfmVec4Traits<Type>::Type4 d,
    const typename KfmVec4Traits<Type>::Type4 e) {
    const int4 diff = kfm_i4_sub(
        kfm_i4_add(kfm_i4_add(KfmVec4Traits<Type>::to_int4(a), kfm_i4_mul(KfmVec4Traits<Type>::to_int4(c), 4)), KfmVec4Traits<Type>::to_int4(e)),
        kfm_i4_mul(kfm_i4_add(KfmVec4Traits<Type>::to_int4(b), KfmVec4Traits<Type>::to_int4(d)), 3));
    return kfm_i4_abs(diff);
}

template<typename Type>
__global__ void kernel_kfm_ucf_analyze_noise_partial(
    RGYKFM::NoiseResult *dst,
    const int dstOffset,
    const uint8_t *src0,
    const uint8_t *src1,
    const uint8_t *src2,
    const int srcPitch,
    const int bitDepth,
    const int width4,
    const int height) {
    const int groupLinear = blockIdx.x + gridDim.x * blockIdx.y;
    const int localLinear = threadIdx.x + blockDim.x * threadIdx.y;
    const int localSize = blockDim.x * blockDim.y;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ uint64_t lsum0[KFM_UCF_LOCAL_SIZE];
    __shared__ uint64_t lsum1[KFM_UCF_LOCAL_SIZE];
    __shared__ uint64_t lsumR0[KFM_UCF_LOCAL_SIZE];
    __shared__ uint64_t lsumR1[KFM_UCF_LOCAL_SIZE];

    uint64_t sum0 = 0;
    uint64_t sum1 = 0;
    uint64_t sumR0 = 0;
    uint64_t sumR1 = 0;
    if (x < width4 && y < height) {
        const int pitch4 = srcPitch / (int)sizeof(typename KfmVec4Traits<Type>::Type4);
        const int off = x + y * pitch4;
        const typename KfmVec4Traits<Type>::Type4 *f0 = (const typename KfmVec4Traits<Type>::Type4 *)src0;
        const typename KfmVec4Traits<Type>::Type4 *f1 = (const typename KfmVec4Traits<Type>::Type4 *)src1;
        const typename KfmVec4Traits<Type>::Type4 *f2 = (const typename KfmVec4Traits<Type>::Type4 *)src2;
        const int4 s0 = KfmVec4Traits<Type>::to_int4(f0[off]);
        const int4 s1 = KfmVec4Traits<Type>::to_int4(f1[off]);
        const int4 s2 = KfmVec4Traits<Type>::to_int4(f2[off]);
        const int neutral = 1 << max(bitDepth - 1, 0);
        const int4 neutral4 = make_int4(neutral, neutral, neutral, neutral);
        sum0 = kfm_ucf_hsum4u<Type>(kfm_i4_abs(kfm_i4_sub(s0, neutral4)));
        sum1 = kfm_ucf_hsum4u<Type>(kfm_i4_abs(kfm_i4_sub(s1, neutral4)));
        sumR0 = kfm_ucf_hsum4u<Type>(kfm_i4_abs(kfm_i4_sub(s1, s0)));
        sumR1 = kfm_ucf_hsum4u<Type>(kfm_i4_abs(kfm_i4_sub(s2, s1)));
    }

    lsum0[localLinear] = sum0;
    lsum1[localLinear] = sum1;
    lsumR0[localLinear] = sumR0;
    lsumR1[localLinear] = sumR1;
    __syncthreads();

    for (int step = localSize >> 1; step > 0; step >>= 1) {
        if (localLinear < step) {
            lsum0[localLinear] += lsum0[localLinear + step];
            lsum1[localLinear] += lsum1[localLinear + step];
            lsumR0[localLinear] += lsumR0[localLinear + step];
            lsumR1[localLinear] += lsumR1[localLinear + step];
        }
        __syncthreads();
    }

    if (localLinear == 0) {
        RGYKFM::NoiseResult result;
        result.noise0 = lsum0[0];
        result.noise1 = lsum1[0];
        result.noiseR0 = lsumR0[0];
        result.noiseR1 = lsumR1[0];
        result.diff0 = 0;
        result.diff1 = 0;
        dst[dstOffset + groupLinear] = result;
    }
}

template<typename Type>
__global__ void kernel_kfm_ucf_analyze_diff_partial(
    RGYKFM::NoiseResult *dst,
    const int dstOffset,
    const uint8_t *src0,
    const uint8_t *src1,
    const int srcPitch,
    const int bitDepth,
    const int width4,
    const int height,
    const int srcYOffset) {
    const int groupLinear = blockIdx.x + gridDim.x * blockIdx.y;
    const int localLinear = threadIdx.x + blockDim.x * threadIdx.y;
    const int localSize = blockDim.x * blockDim.y;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ uint64_t ldiff0[KFM_UCF_LOCAL_SIZE];
    __shared__ uint64_t ldiff1[KFM_UCF_LOCAL_SIZE];

    uint64_t sum0 = 0;
    uint64_t sum1 = 0;
    if (x < width4 && y < height) {
        const int pitch4 = srcPitch / (int)sizeof(typename KfmVec4Traits<Type>::Type4);
        const typename KfmVec4Traits<Type>::Type4 *f0 = (const typename KfmVec4Traits<Type>::Type4 *)src0;
        const typename KfmVec4Traits<Type>::Type4 *f1 = (const typename KfmVec4Traits<Type>::Type4 *)src1;
        const int yy = y + srcYOffset;
        const typename KfmVec4Traits<Type>::Type4 a0 = f0[x + (yy - 2) * pitch4];
        const typename KfmVec4Traits<Type>::Type4 b0 = f0[x + (yy - 1) * pitch4];
        const typename KfmVec4Traits<Type>::Type4 c0 = f0[x + yy * pitch4];
        const typename KfmVec4Traits<Type>::Type4 d0 = f0[x + (yy + 1) * pitch4];
        const typename KfmVec4Traits<Type>::Type4 e0 = f0[x + (yy + 2) * pitch4];
        sum0 = kfm_ucf_hsum4u<Type>(kfm_ucf_calc_combe4<Type>(a0, b0, c0, d0, e0));

        if (y & 1) {
            const typename KfmVec4Traits<Type>::Type4 a = f0[x + (yy - 2) * pitch4];
            const typename KfmVec4Traits<Type>::Type4 b = f1[x + (yy - 1) * pitch4];
            const typename KfmVec4Traits<Type>::Type4 c = f0[x + yy * pitch4];
            const typename KfmVec4Traits<Type>::Type4 d = f1[x + (yy + 1) * pitch4];
            const typename KfmVec4Traits<Type>::Type4 e = f0[x + (yy + 2) * pitch4];
            sum1 = kfm_ucf_hsum4u<Type>(kfm_ucf_calc_combe4<Type>(a, b, c, d, e));
        } else {
            const typename KfmVec4Traits<Type>::Type4 a = f1[x + (yy - 2) * pitch4];
            const typename KfmVec4Traits<Type>::Type4 b = f0[x + (yy - 1) * pitch4];
            const typename KfmVec4Traits<Type>::Type4 c = f1[x + yy * pitch4];
            const typename KfmVec4Traits<Type>::Type4 d = f0[x + (yy + 1) * pitch4];
            const typename KfmVec4Traits<Type>::Type4 e = f1[x + (yy + 2) * pitch4];
            sum1 = kfm_ucf_hsum4u<Type>(kfm_ucf_calc_combe4<Type>(a, b, c, d, e));
        }
    }

    ldiff0[localLinear] = sum0;
    ldiff1[localLinear] = sum1;
    __syncthreads();

    for (int step = localSize >> 1; step > 0; step >>= 1) {
        if (localLinear < step) {
            ldiff0[localLinear] += ldiff0[localLinear + step];
            ldiff1[localLinear] += ldiff1[localLinear + step];
        }
        __syncthreads();
    }

    if (localLinear == 0) {
        RGYKFM::NoiseResult result;
        result.noise0 = 0;
        result.noise1 = 0;
        result.noiseR0 = 0;
        result.noiseR1 = 0;
        result.diff0 = ldiff0[0];
        result.diff1 = ldiff1[0];
        dst[dstOffset + groupLinear] = result;
    }
}

__device__ __forceinline__ int kfm_ucf_limiter(const int x, const int neutral, const int maxValue, const int nmin, const int range) {
    if (x == neutral) {
        return neutral;
    }
    if (x < neutral) {
        return (((neutral - 1 - range) < x) & (x < (neutral - nmin))) ? 0 : ((56 * neutral) >> 7);
    }
    return (((neutral + nmin) < x) & (x < (neutral + 1 + range))) ? maxValue : ((199 * neutral) >> 7);
}

template<typename Type>
__global__ void kernel_kfm_ucf_noise_limit(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const uint8_t *noise,
    const int noisePitch,
    const int width,
    const int height,
    const int bitDepth,
    const int nmin,
    const int range) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const Type *pSrc = (const Type *)(src + y * srcPitch + x * (int)sizeof(Type));
    const Type *pNoise = (const Type *)(noise + y * noisePitch + x * (int)sizeof(Type));
    Type *pDst = (Type *)(dst + y * dstPitch + x * (int)sizeof(Type));

    const int neutral = 1 << max(bitDepth - 1, 0);
    const int maxValue = (1 << bitDepth) - 1;
    const int v = ((int)pSrc[0] - (int)pNoise[0] + neutral * 2) >> 1;
    const int scaledNmin = nmin << max(bitDepth - 8, 0);
    const int scaledRange = range << max(bitDepth - 8, 0);
    pDst[0] = (Type)clamp(kfm_ucf_limiter(v, neutral, maxValue, scaledNmin, scaledRange), 0, maxValue);
}

template<typename Type>
__global__ void kernel_kfm_ucf_source_crop_noise_limit(
    uint8_t *dst,
    const int dstPitch,
    const uint8_t *src,
    const int srcPitch,
    const uint8_t *noise,
    const int noisePitch,
    const int width,
    const int height,
    const int bitDepth,
    const int srcXOffset,
    const int srcYOffset,
    const int srcYStep,
    const int nmin,
    const int range) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const int sx = x + srcXOffset;
    const int sy = y * srcYStep + srcYOffset;
    const Type *pSrc = (const Type *)(src + sy * srcPitch + sx * (int)sizeof(Type));
    const Type *pNoise = (const Type *)(noise + y * noisePitch + x * (int)sizeof(Type));
    Type *pDst = (Type *)(dst + y * dstPitch + x * (int)sizeof(Type));

    const int neutral = 1 << max(bitDepth - 1, 0);
    const int maxValue = (1 << bitDepth) - 1;
    const int v = ((int)pSrc[0] - (int)pNoise[0] + neutral * 2) >> 1;
    const int scaledNmin = nmin << max(bitDepth - 8, 0);
    const int scaledRange = range << max(bitDepth - 8, 0);
    pDst[0] = (Type)clamp(kfm_ucf_limiter(v, neutral, maxValue, scaledNmin, scaledRange), 0, maxValue);
}

template<typename Type>
static RGY_ERR launch_kfm_ucf_field_crop_plane_t(RGYFrameInfo *dst, const RGYFrameInfo *src, int srcXOffset, int srcYOffset, int srcYStep, cudaStream_t stream) {
    const dim3 block(KFM_UCF_BLOCK_X, KFM_UCF_BLOCK_Y);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    kernel_kfm_ucf_field_crop<Type><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], dst->width, dst->height, srcXOffset, srcYOffset, srcYStep);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR launch_kfm_ucf_gaussresize_v_plane_t(RGYFrameInfo *dst, const RGYFrameInfo *src, int bitDepth, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    const dim3 block(KFM_UCF_BLOCK_X, KFM_UCF_BLOCK_Y);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    kernel_kfm_ucf_gaussresize_v<Type><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], dst->width, dst->height, bitDepth, offset, coeff, filterSize);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR launch_kfm_ucf_field_crop_gaussresize_v_plane_t(RGYFrameInfo *dst, const RGYFrameInfo *src, int bitDepth, int srcXOffset, int srcYOffset, int srcYStep, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    const dim3 block(KFM_UCF_BLOCK_X, KFM_UCF_BLOCK_Y);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    kernel_kfm_ucf_field_crop_gaussresize_v<Type><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], dst->width, dst->height, bitDepth, srcXOffset, srcYOffset, srcYStep, offset, coeff, filterSize);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR launch_kfm_ucf_gaussresize_h_plane_t(RGYFrameInfo *dst, const RGYFrameInfo *src, int bitDepth, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    const dim3 block(KFM_UCF_BLOCK_X, KFM_UCF_BLOCK_Y);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    kernel_kfm_ucf_gaussresize_h<Type><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], dst->width, dst->height, bitDepth, offset, coeff, filterSize);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR launch_kfm_ucf_gaussresize_h_uv_interleaved_plane_t(RGYFrameInfo *dst, const RGYFrameInfo *src, int bitDepth, int chromaWidth, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    const dim3 block(KFM_UCF_BLOCK_X, KFM_UCF_BLOCK_Y);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    kernel_kfm_ucf_gaussresize_h_uv_interleaved<Type><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], dst->width, dst->height, bitDepth, chromaWidth, offset, coeff, filterSize);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR launch_kfm_ucf_analyze_noise_partial_t(RGYKFM::NoiseResult *dst, int dstOffset, const RGYFrameInfo *src0, const RGYFrameInfo *src1, const RGYFrameInfo *src2, int bitDepth, int width4, int height, cudaStream_t stream) {
    const dim3 block(KFM_UCF_BLOCK_X, KFM_UCF_BLOCK_Y);
    const dim3 grid(divCeil(width4, (int)block.x), divCeil(height, (int)block.y));
    kernel_kfm_ucf_analyze_noise_partial<Type><<<grid, block, 0, stream>>>(dst, dstOffset, (const uint8_t *)src0->ptr[0], (const uint8_t *)src1->ptr[0], (const uint8_t *)src2->ptr[0], src0->pitch[0], bitDepth, width4, height);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR launch_kfm_ucf_analyze_diff_partial_t(RGYKFM::NoiseResult *dst, int dstOffset, const RGYFrameInfo *src0, const RGYFrameInfo *src1, int bitDepth, int width4, int height, int srcYOffset, cudaStream_t stream) {
    const dim3 block(KFM_UCF_BLOCK_X, KFM_UCF_BLOCK_Y);
    const dim3 grid(divCeil(width4, (int)block.x), divCeil(height, (int)block.y));
    kernel_kfm_ucf_analyze_diff_partial<Type><<<grid, block, 0, stream>>>(dst, dstOffset, (const uint8_t *)src0->ptr[0], (const uint8_t *)src1->ptr[0], src0->pitch[0], bitDepth, width4, height, srcYOffset);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR launch_kfm_ucf_noise_limit_plane_t(RGYFrameInfo *dst, const RGYFrameInfo *src, const RGYFrameInfo *noise, int nmin, int range, cudaStream_t stream) {
    const dim3 block(KFM_UCF_BLOCK_X, KFM_UCF_BLOCK_Y);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    kernel_kfm_ucf_noise_limit<Type><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], (const uint8_t *)noise->ptr[0], noise->pitch[0], dst->width, dst->height, RGY_CSP_BIT_DEPTH[dst->csp], nmin, range);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR launch_kfm_ucf_source_crop_noise_limit_plane_t(RGYFrameInfo *dst, const RGYFrameInfo *src, const RGYFrameInfo *noise, int bitDepth, int srcXOffset, int srcYOffset, int srcYStep, int nmin, int range, cudaStream_t stream) {
    const dim3 block(KFM_UCF_BLOCK_X, KFM_UCF_BLOCK_Y);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    kernel_kfm_ucf_source_crop_noise_limit<Type><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], (const uint8_t *)noise->ptr[0], noise->pitch[0], dst->width, dst->height, bitDepth, srcXOffset, srcYOffset, srcYStep, nmin, range);
    return err_to_rgy(cudaGetLastError());
}

#define KFM_UCF_COPY_WRAPPER(wrapper_name, kernel_name) \
template<typename Type> \
static RGY_ERR launch_##wrapper_name##_t(RGYFrameInfo *dst, const RGYFrameInfo *src, cudaStream_t stream) { \
    const dim3 block(KFM_UCF_BLOCK_X, KFM_UCF_BLOCK_Y); \
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y)); \
    kernel_name<Type><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], dst->width, dst->height); \
    return err_to_rgy(cudaGetLastError()); \
} \
RGY_ERR wrapper_name(RGYFrameInfo *dst, const RGYFrameInfo *src, cudaStream_t stream) { \
    if (!dst || !src || !dst->ptr[0] || !src->ptr[0]) { \
        return RGY_ERR_INVALID_CALL; \
    } \
    return dispatch_kfm_depth(dst, \
        [&]() { return launch_##wrapper_name##_t<uint8_t>(dst, src, stream); }, \
        [&]() { return launch_##wrapper_name##_t<uint16_t>(dst, src, stream); }); \
}

KFM_UCF_COPY_WRAPPER(run_kfm_ucf, kernel_kfm_ucf)
KFM_UCF_COPY_WRAPPER(run_kfm_ucf_noise, kernel_kfm_ucf_noise)
KFM_UCF_COPY_WRAPPER(run_kfm_ucf_param, kernel_kfm_ucf_param)
KFM_UCF_COPY_WRAPPER(run_kfm_ucf_30, kernel_kfm_ucf_30)
KFM_UCF_COPY_WRAPPER(run_kfm_ucf_24, kernel_kfm_ucf_24)
KFM_UCF_COPY_WRAPPER(run_kfm_ucf_60_flag, kernel_kfm_ucf_60_flag)
KFM_UCF_COPY_WRAPPER(run_kfm_ucf_60, kernel_kfm_ucf_60)

#undef KFM_UCF_COPY_WRAPPER

RGY_ERR run_kfm_ucf_field_crop(RGYFrameInfo *dst, const RGYFrameInfo *src, int srcXOffset, int srcYOffset, int srcYStep, cudaStream_t stream) {
    if (!dst || !src || !dst->ptr[0] || !src->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(dst,
        [&]() { return launch_kfm_ucf_field_crop_plane_t<uint8_t>(dst, src, srcXOffset, srcYOffset, srcYStep, stream); },
        [&]() { return launch_kfm_ucf_field_crop_plane_t<uint16_t>(dst, src, srcXOffset, srcYOffset, srcYStep, stream); });
}

RGY_ERR run_kfm_ucf_gaussresize_v(RGYFrameInfo *dst, const RGYFrameInfo *src, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    if (!dst || !src || !dst->ptr[0] || !src->ptr[0] || !offset || !coeff) {
        return RGY_ERR_INVALID_CALL;
    }
    const int bitDepth = RGY_CSP_BIT_DEPTH[dst->csp];
    return dispatch_kfm_depth(dst,
        [&]() { return launch_kfm_ucf_gaussresize_v_plane_t<uint8_t>(dst, src, bitDepth, offset, coeff, filterSize, stream); },
        [&]() { return launch_kfm_ucf_gaussresize_v_plane_t<uint16_t>(dst, src, bitDepth, offset, coeff, filterSize, stream); });
}

RGY_ERR run_kfm_ucf_field_crop_gaussresize_v(RGYFrameInfo *dst, const RGYFrameInfo *src, int srcXOffset, int srcYOffset, int srcYStep, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    if (!dst || !src || !dst->ptr[0] || !src->ptr[0] || !offset || !coeff) {
        return RGY_ERR_INVALID_CALL;
    }
    const int bitDepth = RGY_CSP_BIT_DEPTH[dst->csp];
    return dispatch_kfm_depth(dst,
        [&]() { return launch_kfm_ucf_field_crop_gaussresize_v_plane_t<uint8_t>(dst, src, bitDepth, srcXOffset, srcYOffset, srcYStep, offset, coeff, filterSize, stream); },
        [&]() { return launch_kfm_ucf_field_crop_gaussresize_v_plane_t<uint16_t>(dst, src, bitDepth, srcXOffset, srcYOffset, srcYStep, offset, coeff, filterSize, stream); });
}

RGY_ERR run_kfm_ucf_gaussresize_h(RGYFrameInfo *dst, const RGYFrameInfo *src, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    if (!dst || !src || !dst->ptr[0] || !src->ptr[0] || !offset || !coeff) {
        return RGY_ERR_INVALID_CALL;
    }
    const int bitDepth = RGY_CSP_BIT_DEPTH[dst->csp];
    return dispatch_kfm_depth(dst,
        [&]() { return launch_kfm_ucf_gaussresize_h_plane_t<uint8_t>(dst, src, bitDepth, offset, coeff, filterSize, stream); },
        [&]() { return launch_kfm_ucf_gaussresize_h_plane_t<uint16_t>(dst, src, bitDepth, offset, coeff, filterSize, stream); });
}

RGY_ERR run_kfm_ucf_gaussresize_h_uv_interleaved(RGYFrameInfo *dst, const RGYFrameInfo *src, int chromaWidth, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    if (!dst || !src || !dst->ptr[0] || !src->ptr[0] || !offset || !coeff) {
        return RGY_ERR_INVALID_CALL;
    }
    const int bitDepth = RGY_CSP_BIT_DEPTH[dst->csp];
    return dispatch_kfm_depth(dst,
        [&]() { return launch_kfm_ucf_gaussresize_h_uv_interleaved_plane_t<uint8_t>(dst, src, bitDepth, chromaWidth, offset, coeff, filterSize, stream); },
        [&]() { return launch_kfm_ucf_gaussresize_h_uv_interleaved_plane_t<uint16_t>(dst, src, bitDepth, chromaWidth, offset, coeff, filterSize, stream); });
}

RGY_ERR run_kfm_ucf_analyze_noise_partial(RGYKFM::NoiseResult *dst, int dstOffset, const RGYFrameInfo *src0, const RGYFrameInfo *src1, const RGYFrameInfo *src2, int width4, int height, cudaStream_t stream) {
    if (!dst || !src0 || !src1 || !src2 || !src0->ptr[0] || !src1->ptr[0] || !src2->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const int bitDepth = RGY_CSP_BIT_DEPTH[src0->csp];
    return dispatch_kfm_depth(src0,
        [&]() { return launch_kfm_ucf_analyze_noise_partial_t<uint8_t>(dst, dstOffset, src0, src1, src2, bitDepth, width4, height, stream); },
        [&]() { return launch_kfm_ucf_analyze_noise_partial_t<uint16_t>(dst, dstOffset, src0, src1, src2, bitDepth, width4, height, stream); });
}

RGY_ERR run_kfm_ucf_analyze_diff_partial(RGYKFM::NoiseResult *dst, int dstOffset, const RGYFrameInfo *src0, const RGYFrameInfo *src1, int width4, int height, int srcYOffset, cudaStream_t stream) {
    if (!dst || !src0 || !src1 || !src0->ptr[0] || !src1->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const int bitDepth = RGY_CSP_BIT_DEPTH[src0->csp];
    return dispatch_kfm_depth(src0,
        [&]() { return launch_kfm_ucf_analyze_diff_partial_t<uint8_t>(dst, dstOffset, src0, src1, bitDepth, width4, height, srcYOffset, stream); },
        [&]() { return launch_kfm_ucf_analyze_diff_partial_t<uint16_t>(dst, dstOffset, src0, src1, bitDepth, width4, height, srcYOffset, stream); });
}

RGY_ERR run_kfm_ucf_noise_limit(RGYFrameInfo *dst, const RGYFrameInfo *src, const RGYFrameInfo *noise, int nmin, int range, cudaStream_t stream) {
    if (!dst || !src || !noise || !dst->ptr[0] || !src->ptr[0] || !noise->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(dst,
        [&]() { return launch_kfm_ucf_noise_limit_plane_t<uint8_t>(dst, src, noise, nmin, range, stream); },
        [&]() { return launch_kfm_ucf_noise_limit_plane_t<uint16_t>(dst, src, noise, nmin, range, stream); });
}

RGY_ERR run_kfm_ucf_source_crop_noise_limit(RGYFrameInfo *dst, const RGYFrameInfo *src, const RGYFrameInfo *noise, int srcXOffset, int srcYOffset, int srcYStep, int nmin, int range, cudaStream_t stream) {
    if (!dst || !src || !noise || !dst->ptr[0] || !src->ptr[0] || !noise->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return dispatch_kfm_depth(dst,
        [&]() { return launch_kfm_ucf_source_crop_noise_limit_plane_t<uint8_t>(dst, src, noise, RGY_CSP_BIT_DEPTH[dst->csp], srcXOffset, srcYOffset, srcYStep, nmin, range, stream); },
        [&]() { return launch_kfm_ucf_source_crop_noise_limit_plane_t<uint16_t>(dst, src, noise, RGY_CSP_BIT_DEPTH[dst->csp], srcXOffset, srcYOffset, srcYStep, nmin, range, stream); });
}

RGY_ERR run_kfm_ucf_copy_plane(RGYFrameInfo *dst, const RGYFrameInfo *src, cudaStream_t stream) {
    return run_kfm_ucf(dst, src, stream);
}

RGY_ERR run_kfm_ucf_field_crop_plane(RGYFrameInfo *dst, const RGYFrameInfo *src, int srcXOffset, int srcYOffset, int srcYStep, cudaStream_t stream) {
    return run_kfm_ucf_field_crop(dst, src, srcXOffset, srcYOffset, srcYStep, stream);
}

RGY_ERR run_kfm_ucf_gaussresize_v_plane(RGYFrameInfo *dst, const RGYFrameInfo *src, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    return run_kfm_ucf_gaussresize_v(dst, src, offset, coeff, filterSize, stream);
}

RGY_ERR run_kfm_ucf_field_crop_gaussresize_v_plane(RGYFrameInfo *dst, const RGYFrameInfo *src, int srcXOffset, int srcYOffset, int srcYStep, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    return run_kfm_ucf_field_crop_gaussresize_v(dst, src, srcXOffset, srcYOffset, srcYStep, offset, coeff, filterSize, stream);
}

RGY_ERR run_kfm_ucf_gaussresize_h_plane(RGYFrameInfo *dst, const RGYFrameInfo *src, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    return run_kfm_ucf_gaussresize_h(dst, src, offset, coeff, filterSize, stream);
}

RGY_ERR run_kfm_ucf_gaussresize_h_uv_interleaved_plane(RGYFrameInfo *dst, const RGYFrameInfo *src, int chromaWidth, const int *offset, const float *coeff, int filterSize, cudaStream_t stream) {
    return run_kfm_ucf_gaussresize_h_uv_interleaved(dst, src, chromaWidth, offset, coeff, filterSize, stream);
}

RGY_ERR run_kfm_ucf_noise_limit_plane(RGYFrameInfo *dst, const RGYFrameInfo *src, const RGYFrameInfo *noise, int nmin, int range, cudaStream_t stream) {
    return run_kfm_ucf_noise_limit(dst, src, noise, nmin, range, stream);
}

RGY_ERR run_kfm_ucf_source_crop_noise_limit_plane(RGYFrameInfo *dst, const RGYFrameInfo *src, const RGYFrameInfo *noise, int srcXOffset, int srcYOffset, int srcYStep, int nmin, int range, cudaStream_t stream) {
    return run_kfm_ucf_source_crop_noise_limit(dst, src, noise, srcXOffset, srcYOffset, srcYStep, nmin, range, stream);
}

// 等倍の単一チャンネルでは左右4列を含む128列を協調処理する。
// 等倍＋微小なクロップ補正の9タップ窓は1列につき最大1列進むので、120列の出力に必要な入力は最大128列。
// 8行で水平係数を共有し、内側は4行の垂直積和を12画素から元の順で計算して整数に丸める。
__device__ __forceinline__ void kfm_ucf_planar(uint8_t *dst, int dstPitch, const uint8_t *src, int srcPitch,
    int width, int height, int srcXOffset, int srcYOffset, int srcYStep,
    const int *offsetV, const float *coeffV, const int *offsetH, const float *coeffH, int nmin, int range) {
    const int lane = threadIdx.x;
    const int ty = threadIdx.y;
    const int baseX = blockIdx.x * 120;
    const int x = baseX + lane;
    const int y = (blockIdx.y * 2 + ty) * 4;
    const int origin = offsetH[baseX];
    const int sx = min(origin + lane, width - 1) + srcXOffset;
    // 4行のV結果と元画素を uint32_t (uchar4) にパックし、共有メモリ使用量とH段の読出し回数を1/4化。
    // 水平重みは [9][120] へ転置格納してバンクコンフリクトを排除し、coeffVもブロックで1回だけ読む。
    __shared__ uint32_t tile[2][128];
    __shared__ uint32_t origTile[2][128];
    __shared__ float cv[2][36];
    __shared__ float weights[9][120];
    const int cols = min(120, width - baseX);
    for (int i = ty * 128 + lane; i < cols * 9; i += 256) {
        const int c = (i * 7282) >> 16; // exact i / 9 for 0..1079
        const int t = i - c * 9;
        weights[t][c] = coeffH[baseX * 9 + i];
    }
    if (lane < 36) {
        const int r = lane / 9;
        const int t = lane - r * 9;
        const int row = min(y + r, height - 1);
        cv[ty][lane] = coeffV[row * 9 + t];
    }
    __syncthreads();
    const int begin = offsetV[min(y, height - 1)];
    const bool fastV = (y + 3 < height) && (offsetV[y + 3] == begin + 3);
    const int origOff = baseX - origin;
    const bool canUseOrigTile = fastV && (begin + 4 == y) && (origOff >= 0) && (origOff + 119 < 128) && (origin + origOff + 119 < width);
    uint32_t packedV = 0u;
    if (fastV) {
        uint8_t raw[12];
        float samples[12];
        #pragma unroll
        for (int i = 0; i < 12; i++) {
            const uint8_t px = src[((begin + i) * srcYStep + srcYOffset) * srcPitch + sx];
            raw[i] = px;
            samples[i] = float(px);
        }
        if (canUseOrigTile) {
            origTile[ty][lane] = (uint32_t)raw[4] | ((uint32_t)raw[5] << 8) | ((uint32_t)raw[6] << 16) | ((uint32_t)raw[7] << 24);
        }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 9; i++) sum += samples[r + i] * cv[ty][r * 9 + i];
            const uint32_t v = (uint32_t)int(clamp(sum, 0.0f, 255.0f) + 0.5f);
            packedV |= (v << (r * 8));
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int row = min(y + r, height - 1);
            const int beginR = offsetV[row];
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 9; i++) {
                sum += float(src[((beginR + i) * srcYStep + srcYOffset) * srcPitch + sx]) * cv[ty][r * 9 + i];
            }
            const uint32_t v = (uint32_t)int(clamp(sum, 0.0f, 255.0f) + 0.5f);
            packedV |= (v << (r * 8));
        }
    }
    tile[ty][lane] = packedV;
    __syncthreads();
    if (lane >= 120 || x >= width) return;
    const int start = offsetH[x] - origin;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; i++) {
        const uint32_t p = tile[ty][start + i];
        const float w = weights[i][lane];
        sum0 += float(p & 0xffu) * w;
        sum1 += float((p >> 8) & 0xffu) * w;
        sum2 += float((p >> 16) & 0xffu) * w;
        sum3 += float(p >> 24) * w;
    }
    const int noise[4] = {
        int(clamp(sum0, 0.0f, 255.0f) + 0.5f),
        int(clamp(sum1, 0.0f, 255.0f) + 0.5f),
        int(clamp(sum2, 0.0f, 255.0f) + 0.5f),
        int(clamp(sum3, 0.0f, 255.0f) + 0.5f)
    };
    const uint32_t packedOrig = canUseOrigTile ? origTile[ty][origOff + lane] : 0u;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        if (y + r < height) {
            const int original = canUseOrigTile
                ? (int)((packedOrig >> (r * 8)) & 0xffu)
                : (int)src[((y + r) * srcYStep + srcYOffset) * srcPitch + x + srcXOffset];
            const int value = (original - noise[r] + 256) >> 1;
            dst[(y + r) * dstPitch + x] = (uint8_t)kfm_ucf_limiter(value, 128, 255, nmin, range);
        }
    }
}

__global__ void kernel_kfm_ucf_preprocess_planar(
    uint8_t *dstA, const int dstPitchA, const uint8_t *srcA, const int srcPitchA,
    const int width, const int height, const int srcXOffset, const int srcYOffset, const int srcYStep,
    const int *offsetV, const float *coeffV, const int *offsetH, const float *coeffH,
    const int nmin, const int range, uint8_t *dstB, const int dstPitchB, const uint8_t *srcB, const int srcPitchB) {
    auto *dst = blockIdx.z == 0 ? dstA : dstB;
    const auto *src = blockIdx.z == 0 ? srcA : srcB;
    const int dstPitch = blockIdx.z == 0 ? dstPitchA : dstPitchB;
    const int srcPitch = blockIdx.z == 0 ? srcPitchA : srcPitchB;
    kfm_ucf_planar(dst, dstPitch, src, srcPitch, width, height, srcXOffset, srcYOffset, srcYStep,
        offsetV, coeffV, offsetH, coeffH, nmin, range);
}

// 同じ係数表を2フィールドで共有し、各ブロックは1プレーンの片方のフィールドを担当する。
__global__ void kernel_kfm_ucf_fields(KfmUcfFields fields, int nmin, int range) {
    const int field = blockIdx.z & 1;
    const auto& p = fields.plane[blockIdx.z >> 1];
    if (blockIdx.x * 120 >= p.width || blockIdx.y * 8 >= p.height) return;
    kfm_ucf_planar(p.dst[field], p.pitch[field], p.src, p.srcPitch, p.width, p.height, p.x, p.y + field, 2,
        p.offsetV, p.coeffV, p.offsetH, p.coeffH, nmin, range);
}

RGY_ERR run_kfm_ucf_fields(const KfmUcfFields& fields, int nmin, int range, cudaStream_t stream) {
    for (const auto& p : fields.plane) {
        if (!p.src || !p.dst[0] || !p.dst[1]) return RGY_ERR_INVALID_PARAM;
    }
    const dim3 grid(divCeil(fields.plane[0].width, 120), divCeil(fields.plane[0].height, 8), 6);
    kernel_kfm_ucf_fields<<<grid, dim3(128, 2), 0, stream>>>(fields, nmin, range);
    return err_to_rgy(cudaGetLastError());
}

// V段の整数丸めをタイル内で済ませ、H段とnoise limitまで中間画像を作らず実行する。
// 左右8画素の余裕は端で片側へ寄る9 tapとUVインターリーブにも対応する。
// 1スレッドが横4画素を担当し、V段の整数丸めを共有タイルへ保存する。
template<typename Type, int channels>
__global__ void kernel_kfm_ucf_preprocess(
    uint8_t *dstA, const int dstPitchA, const uint8_t *srcA, const int srcPitchA,
    const int width, const int height, const int srcXOffset, const int srcYOffset, const int srcYStep,
    const int *offsetV, const float *coeffV, const int *offsetH, const float *coeffH,
    const int nmin, const int range, const int bitDepth,
    uint8_t *dstB, const int dstPitchB, const uint8_t *srcB, const int srcPitchB) {
    // 同形のU/Vはz方向にまとめ、色差だけの小さな起動でSMが余る末尾を減らす。
    auto *dst = blockIdx.z == 0 ? dstA : dstB;
    const auto *src = blockIdx.z == 0 ? srcA : srcB;
    const int dstPitch = blockIdx.z == 0 ? dstPitchA : dstPitchB;
    const int srcPitch = blockIdx.z == 0 ? srcPitchA : srcPitchB;
    const int lx = threadIdx.x, ly = threadIdx.y;
    const int x = (blockIdx.x * 32 + lx) * 4;
    const int y = blockIdx.y * 4 + ly;
    const int baseX = blockIdx.x * 128;
    const int shift = channels == 2 ? 1 : 0;
    const int planeWidth = width >> shift;
    const int beginH = offsetH[baseX >> shift];
    const int endH = min(offsetH[min((baseX + 127) >> shift, planeWidth - 1)] + 9, planeWidth);
    const int origin = ((beginH * channels + srcXOffset) & ~3) - srcXOffset;
    const int tileWidth = endH * channels - origin;
    const int maxValue = (1 << bitDepth) - 1;
    __shared__ Type vertical[4][152];
    __shared__ int horizontalOffset[128 / channels];
    __shared__ float horizontalCoeff[32][4 / channels * 9 + 1];
    // 横係数は全行で共通なので、協調ロードして既存のV段完了同期で共有する。
    // 係数値とH段の加算順序は変えず、同じ係数を各行がglobalから繰り返し読むのを避ける。
    const int localLinear = ly * 32 + lx;
    for (int i = localLinear; i < 128 / channels; i += 128) {
        horizontalOffset[i] = offsetH[min((baseX >> shift) + i, planeWidth - 1)];
    }
    for (int i = localLinear; i < 128 / channels * 9; i += 128) {
        const int hx = min((baseX >> shift) + i / 9, planeWidth - 1);
        // 4画素分ごとに1要素空けて、隣接laneの係数が同じバンクに集中するのを防ぐ。
        constexpr int stride = 4 / channels * 9;
        horizontalCoeff[i / stride][i % stride] = coeffH[hx * 9 + i % 9];
    }
    if (y < height) {
        const int begin = offsetV[y];
        float cv[9];
        #pragma unroll
        for (int i = 0; i < 9; i++) cv[i] = coeffV[y * 9 + i];
        // 128列を4画素ずつ処理した後、残りは1laneに1画素ずつ配って末尾の偏りを減らす。
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {
            const bool tail = pass != 0;
            const int tx = tail ? 128 + lx : lx * 4;
            if (tx >= tileWidth) continue;
            float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < 9; i++) {
                const int iy = height >= 9 ? begin + i : min(begin + i, height - 1);
                const Type *row = (const Type *)(src + (iy * srcYStep + srcYOffset) * srcPitch);
                const int sx = origin + tx + srcXOffset;
                Type pixels[4];
                using Vec = typename KfmVec4Traits<Type>::Type4;
                if (tail) {
                    pixels[0] = row[min(sx, width + srcXOffset - 1)];
                } else if (((srcPitch | (sx * int(sizeof(Type)))) & (sizeof(Vec) - 1)) == 0 && sx + 3 < width + srcXOffset) {
                    const auto v = ((const Vec *)row)[sx >> 2];
                    pixels[0] = v.x; pixels[1] = v.y; pixels[2] = v.z; pixels[3] = v.w;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) pixels[j] = row[min(sx + j, width + srcXOffset - 1)];
                }
                const float c = cv[i];
                if (tail) {
                    result[0] += float(pixels[0]) * c;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) result[j] += float(pixels[j]) * c;
                }
            }
            if (tail) {
                vertical[ly][tx] = Type(int(clamp(result[0], 0.0f, float(maxValue)) + 0.5f));
            } else {
                #pragma unroll
                for (int j = 0; j < 4; j++) vertical[ly][tx + j] = Type(int(clamp(result[j], 0.0f, float(maxValue)) + 0.5f));
            }
        }
    }
    __syncthreads();
    if (x >= width || y >= height) return;
    const int neutral = 1 << (bitDepth - 1);
    const Type *original = (const Type *)(src + (y * srcYStep + srcYOffset) * srcPitch) + srcXOffset;
    Type *out = (Type *)(dst + y * dstPitch);
    const auto *weights = horizontalCoeff[lx];
    if constexpr (channels == 1) {
        // 連続する4個の9タップ窓は12画素を共有する。端で窓が重なる場合は下の個別処理に戻す。
        const int start = horizontalOffset[lx * 4];
        if (x + 3 < width && start + 11 < width && horizontalOffset[lx * 4 + 1] == start + 1
            && horizontalOffset[lx * 4 + 2] == start + 2 && horizontalOffset[lx * 4 + 3] == start + 3) {
            float samples[12];
            #pragma unroll
            for (int i = 0; i < 12; i++) samples[i] = float(vertical[ly][start - origin + i]);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float result = 0.0f;
                #pragma unroll
                for (int i = 0; i < 9; i++) result += samples[i + j] * weights[j * 9 + i];
                const int noise = int(clamp(result, 0.0f, float(maxValue)) + 0.5f);
                const int value = (int(original[x + j]) - noise + neutral * 2) >> 1;
                out[x + j] = Type(clamp(kfm_ucf_limiter(value, neutral, maxValue, nmin << max(bitDepth - 8, 0), range << max(bitDepth - 8, 0)), 0, maxValue));
            }
            return;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const int xx = min(x + j, width - 1);
        const int hx = xx >> shift, channel = xx & (channels - 1);
        const int localHx = hx - (baseX >> shift);
        const int begin = horizontalOffset[localHx];
        float result = 0.0f;
        #pragma unroll
        for (int i = 0; i < 9; i++) {
            const int ix = planeWidth >= 9 ? begin + i : min(begin + i, planeWidth - 1);
            result += float(vertical[ly][ix * channels + channel - origin]) * weights[(j >> shift) * 9 + i];
        }
        const int noise = int(clamp(result, 0.0f, float(maxValue)) + 0.5f);
        const int value = (int(original[xx]) - noise + neutral * 2) >> 1;
        if (x + j < width) out[x + j] = Type(clamp(kfm_ucf_limiter(value, neutral, maxValue, nmin << max(bitDepth - 8, 0), range << max(bitDepth - 8, 0)), 0, maxValue));
    }
}

template<typename Type>
__global__ void kernel_kfm_ucf_analyze_partial(
    RGYKFM::NoiseResult *dst, const int dstOffset,
    const uint8_t *noise0, const uint8_t *noise1, const uint8_t *noise2,
    const int noisePitch, const int noiseWidth4, const int noiseHeight,
    const uint8_t *src0, const uint8_t *src1,
    const int diffPitch, const int diffWidth4, const int diffHeight, const int srcYOffset, const int bitDepth) {
    using Type4 = typename KfmVec4Traits<Type>::Type4;
    const int baseX = blockIdx.x * 128 + threadIdx.x;
    const int y = (blockIdx.y * blockDim.y + threadIdx.y);
    const int localLinear = threadIdx.x + 32 * threadIdx.y;
    // 16bitでも1項目の最大値は256 * 4 * 6 * 65535でuintに収まる。
    __shared__ unsigned int partial[6][8];
    unsigned int sums[6] = { 0, 0, 0, 0, 0, 0 };
    #pragma unroll
    for (int j = 0; j < 4; j++) {
    const int x = baseX + j * 32;
    if (x < noiseWidth4 && y < noiseHeight) {
        const int pitch4 = noisePitch / (int)sizeof(Type4);
        const int off = x + y * pitch4;
        if constexpr (sizeof(Type) == 1) {
            const uint32_t s0 = ((const uint32_t *)noise0)[off];
            const uint32_t s1 = ((const uint32_t *)noise1)[off];
            const uint32_t s2 = ((const uint32_t *)noise2)[off];
            const uint32_t neutral = 0x01010101u << (bitDepth - 1);
            sums[0] += __vsadu4(s0, neutral);
            sums[1] += __vsadu4(s1, neutral);
            sums[2] += __vsadu4(s1, s0);
            sums[3] += __vsadu4(s2, s1);
        } else {
            const int4 s0 = KfmVec4Traits<Type>::to_int4(((const Type4 *)noise0)[off]);
            const int4 s1 = KfmVec4Traits<Type>::to_int4(((const Type4 *)noise1)[off]);
            const int4 s2 = KfmVec4Traits<Type>::to_int4(((const Type4 *)noise2)[off]);
            const int neutral = 1 << max(bitDepth - 1, 0);
            sums[0] += kfm_ucf_hsum4u<Type>(kfm_i4_abs(kfm_i4_sub(s0, make_int4(neutral, neutral, neutral, neutral))));
            sums[1] += kfm_ucf_hsum4u<Type>(kfm_i4_abs(kfm_i4_sub(s1, make_int4(neutral, neutral, neutral, neutral))));
            sums[2] += kfm_ucf_hsum4u<Type>(kfm_i4_abs(kfm_i4_sub(s1, s0)));
            sums[3] += kfm_ucf_hsum4u<Type>(kfm_i4_abs(kfm_i4_sub(s2, s1)));
        }
    }

    if (x < diffWidth4 && y < diffHeight) {
        const int pitch4 = diffPitch / (int)sizeof(Type4);
        const Type4 *f0 = (const Type4 *)src0;
        const Type4 *f1 = (const Type4 *)src1;
        const int yy = y + srcYOffset;
        const Type4 a0 = f0[x + (yy - 2) * pitch4];
        const Type4 b0 = f0[x + (yy - 1) * pitch4];
        const Type4 c0 = f0[x + yy * pitch4];
        const Type4 d0 = f0[x + (yy + 1) * pitch4];
        const Type4 e0 = f0[x + (yy + 2) * pitch4];
        sums[4] += kfm_ucf_hsum4u<Type>(kfm_ucf_calc_combe4<Type>(a0, b0, c0, d0, e0));

        if (y & 1) {
            const Type4 a = a0;
            const Type4 b = f1[x + (yy - 1) * pitch4];
            const Type4 c = c0;
            const Type4 d = f1[x + (yy + 1) * pitch4];
            const Type4 e = e0;
            sums[5] += kfm_ucf_hsum4u<Type>(kfm_ucf_calc_combe4<Type>(a, b, c, d, e));
        } else {
            const Type4 a = f1[x + (yy - 2) * pitch4];
            const Type4 b = b0;
            const Type4 c = f1[x + yy * pitch4];
            const Type4 d = d0;
            const Type4 e = f1[x + (yy + 2) * pitch4];
            sums[5] += kfm_ucf_hsum4u<Type>(kfm_ucf_calc_combe4<Type>(a, b, c, d, e));
        }
    }


    }
    // warp内で先に集約し、共有メモリとブロック同期を減らす。
    const int lane = localLinear & 31, warp = localLinear >> 5;
    for (int i = 0; i < 6; i++) {
#if __CUDA_ARCH__ >= 800
        sums[i] = __reduce_add_sync(0xffffffff, sums[i]);
#else
        for (int step = 16; step > 0; step >>= 1) sums[i] += __shfl_down_sync(0xffffffff, sums[i], step);
#endif
        if (lane == 0) partial[i][warp] = sums[i];
    }
    __syncthreads();
    // 6つの項目を別々のwarpで並行して集計する。
    if (warp < 6) {
        unsigned int sum = lane < 8 ? partial[warp][lane] : 0;
        for (int step = 4; step > 0; step >>= 1) sum += __shfl_down_sync(0xffffffff, sum, step);
        if (lane == 0) partial[warp][0] = sum;
    }
    __syncthreads();
    // 6項目を最終出力へ直接加算し、プレーン別の部分和バッファと縮約カーネルを省く。
    if (localLinear == 0) {
        auto& result = dst[dstOffset];
        atomicAdd(reinterpret_cast<unsigned long long *>(&result.noise0), (unsigned long long)partial[0][0]);
        atomicAdd(reinterpret_cast<unsigned long long *>(&result.noise1), (unsigned long long)partial[1][0]);
        atomicAdd(reinterpret_cast<unsigned long long *>(&result.noiseR0), (unsigned long long)partial[2][0]);
        atomicAdd(reinterpret_cast<unsigned long long *>(&result.noiseR1), (unsigned long long)partial[3][0]);
        atomicAdd(reinterpret_cast<unsigned long long *>(&result.diff0), (unsigned long long)partial[4][0]);
        atomicAdd(reinterpret_cast<unsigned long long *>(&result.diff1), (unsigned long long)partial[5][0]);
    }
}

RGY_ERR run_kfm_ucf_preprocess(RGYFrameInfo *dst, const RGYFrameInfo *src, int srcXOffset, int srcYOffset, int srcYStep, int channels,
    const int *offsetV, const float *coeffV, const int *offsetH, const float *coeffH, int nmin, int range, cudaStream_t stream, const RGYFrameInfo *dstPair, const RGYFrameInfo *srcPair) {
    if ((dstPair == nullptr) != (srcPair == nullptr)) return RGY_ERR_INVALID_PARAM;
    if (dstPair && (dstPair->width != dst->width || dstPair->height != dst->height || dstPair->csp != dst->csp
        || srcPair->width != src->width || srcPair->height != src->height || srcPair->csp != src->csp
        || !dstPair->ptr[0] || !srcPair->ptr[0])) return RGY_ERR_INVALID_PARAM;
    const dim3 block(32, 4), grid(divCeil(dst->width, 128), divCeil(dst->height, 4), dstPair ? 2 : 1);
    auto *dstB = dstPair ? (uint8_t *)dstPair->ptr[0] : nullptr;
    const auto *srcB = srcPair ? (const uint8_t *)srcPair->ptr[0] : nullptr;
    const int dstPitchB = dstPair ? dstPair->pitch[0] : 0;
    const int srcPitchB = srcPair ? srcPair->pitch[0] : 0;
    const int bitDepth = RGY_CSP_BIT_DEPTH[dst->csp];
    if (bitDepth == 8 && channels == 1 && dst->width >= 9 && dst->height >= 9) {
        const dim3 planarGrid(divCeil(dst->width, 120), divCeil(dst->height, 8), grid.z);
        kernel_kfm_ucf_preprocess_planar<<<planarGrid, dim3(128, 2), 0, stream>>>(dst->ptr[0], dst->pitch[0], src->ptr[0], src->pitch[0],
            dst->width, dst->height, srcXOffset, srcYOffset, srcYStep, offsetV, coeffV, offsetH, coeffH,
            nmin, range, dstB, dstPitchB, srcB, srcPitchB);
    } else if (bitDepth <= 8) {
        if (channels == 2) {
            kernel_kfm_ucf_preprocess<uint8_t, 2><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], dst->width, dst->height, srcXOffset, srcYOffset, srcYStep, offsetV, coeffV, offsetH, coeffH, nmin, range, bitDepth, dstB, dstPitchB, srcB, srcPitchB);
        } else {
            kernel_kfm_ucf_preprocess<uint8_t, 1><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], dst->width, dst->height, srcXOffset, srcYOffset, srcYStep, offsetV, coeffV, offsetH, coeffH, nmin, range, bitDepth, dstB, dstPitchB, srcB, srcPitchB);
        }
    } else {
        if (channels == 2) {
            kernel_kfm_ucf_preprocess<uint16_t, 2><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], dst->width, dst->height, srcXOffset, srcYOffset, srcYStep, offsetV, coeffV, offsetH, coeffH, nmin, range, bitDepth, dstB, dstPitchB, srcB, srcPitchB);
        } else {
            kernel_kfm_ucf_preprocess<uint16_t, 1><<<grid, block, 0, stream>>>((uint8_t *)dst->ptr[0], dst->pitch[0], (const uint8_t *)src->ptr[0], src->pitch[0], dst->width, dst->height, srcXOffset, srcYOffset, srcYStep, offsetV, coeffV, offsetH, coeffH, nmin, range, bitDepth, dstB, dstPitchB, srcB, srcPitchB);
        }
    }
    return err_to_rgy(cudaGetLastError());
}
RGY_ERR run_kfm_ucf_analyze_fused(RGYKFM::NoiseResult *dst, int offset, const RGYFrameInfo *n0, const RGYFrameInfo *n1, const RGYFrameInfo *n2,
    const RGYFrameInfo *d0, const RGYFrameInfo *d1, int nw4, int dw4, int dh, int vpad, cudaStream_t stream) {
    const dim3 block(32, 8), grid(divCeil(std::max(nw4, dw4), 128), divCeil(std::max(n0->height, dh), 8));
    const int bitDepth = RGY_CSP_BIT_DEPTH[n0->csp];
    if (bitDepth <= 8) {
        kernel_kfm_ucf_analyze_partial<uint8_t><<<grid, block, 0, stream>>>(dst, offset, (const uint8_t *)n0->ptr[0], (const uint8_t *)n1->ptr[0], (const uint8_t *)n2->ptr[0], n0->pitch[0], nw4, n0->height, (const uint8_t *)d0->ptr[0], (const uint8_t *)d1->ptr[0], d0->pitch[0], dw4, dh, vpad, bitDepth);
    } else {
        kernel_kfm_ucf_analyze_partial<uint16_t><<<grid, block, 0, stream>>>(dst, offset, (const uint8_t *)n0->ptr[0], (const uint8_t *)n1->ptr[0], (const uint8_t *)n2->ptr[0], n0->pitch[0], nw4, n0->height, (const uint8_t *)d0->ptr[0], (const uint8_t *)d1->ptr[0], d0->pitch[0], dw4, dh, vpad, bitDepth);
    }
    return err_to_rgy(cudaGetLastError());
}
