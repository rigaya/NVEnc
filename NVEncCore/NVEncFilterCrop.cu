// -----------------------------------------------------------------------------------------
// NVEnc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2014-2016 rigaya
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

#include <map>
#include <array>
#include <cstdint>
#include "NVEncFilter.h"
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "rgy_cuda_util_kernel.h"

#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 530 || !defined(__CUDA_ARCH__)) && !defined(__CUDA_NO_HALF2_OPERATORS__)
#define ENABLE_CROP_CUDA_FP16_DEVICE 1
#else
#define ENABLE_CROP_CUDA_FP16_DEVICE 0
#endif

template<typename TypeIn>
__device__
float to_float(TypeIn v) {
    return (float)v;
}

template<>
__device__
float to_float<__half>(__half v) {
#if ENABLE_CROP_CUDA_FP16_DEVICE
    return __half2float(v);
#else
    return 0.0f;
#endif
}

template<typename TypeOut, typename TypeIn>
__device__
TypeOut to_pixOut(TypeIn v) {
    return (TypeOut)v;
}
template<> __device__ uint8_t to_pixOut<uint8_t, __half>(__half v) {
#if ENABLE_CROP_CUDA_FP16_DEVICE
    return __half2ushort_rn(v);
#else
    return 0;
#endif
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, int shift_offset>
__device__
static TypeOut conv_data_type(TypeIn c) {
    if (std::is_integral<TypeIn>::value) {
        if (std::is_integral<TypeOut>::value) {
            // int -> int
            return (TypeOut)conv_bit_depth_<out_bit_depth, in_bit_depth, shift_offset>(c);
        } else {
            // int -> float
            const float f = to_float<TypeIn>(c);
            const int high = (1 << in_bit_depth) - 1;
            const float shift_mul = (float)(1.0f / (1 << shift_offset));
            const float ret = (float)f * (float)(1.0f / high) * shift_mul;
            return (TypeOut)ret;
        }
    } else {
        const float f = to_float<TypeIn>(c);
        if (std::is_integral<TypeOut>::value) {
            // float -> int
            const int low = 0;
            const int high = (1 << out_bit_depth) - 1;
            const float shift_mul = (float)(1.0f / (1 << shift_offset));
            const int x = (int)(f * high * shift_mul + 0.5f);
            return (((x) <= (high)) ? (((x) >= (low)) ? (x) : (low)) : (high));
        } else if (std::is_floating_point<TypeOut>::value) {
            // float -> float
            return f;
        } else {
            return to_pixOut<TypeOut, TypeIn>(c);
        }
    }
}

template<typename TypeIn, int inBitDepth>
__global__ void kernel_crop_plane_to_yuv444_f32(float *__restrict__ dst, const int dstPitch,
    const TypeIn *__restrict__ src, const int srcPitch, const int width, const int height,
    const int cropX, const int cropY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        const auto srcRow = (const TypeIn *)((const uint8_t *)src + (y + cropY) * srcPitch);
        auto dstRow = (float *)((uint8_t *)dst + y * dstPitch);
        dstRow[x] = conv_data_type<float, 32, TypeIn, inBitDepth, 0>(srcRow[x + cropX]);
    }
}

template<typename TypeOut, int outBitDepth>
__global__ void kernel_crop_plane_from_yuv444_f32(TypeOut *__restrict__ dst, const int dstPitch,
    const float *__restrict__ src, const int srcPitch, const int width, const int height,
    const int cropX, const int cropY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        const auto srcRow = (const float *)((const uint8_t *)src + (y + cropY) * srcPitch);
        auto dstRow = (TypeOut *)((uint8_t *)dst + y * dstPitch);
        dstRow[x] = conv_data_type<TypeOut, outBitDepth, float, 32, 0>(srcRow[x + cropX]);
    }
}

// 420色差を画素中心に合わせて双線形補間し、crop後の範囲の端では端の値を使う。
// minX/maxX/minY/maxYは参照してよい色差の範囲(crop後の範囲)。
template<typename TypeIn, bool interleaved>
__device__ __forceinline__ float sample_chroma420(const TypeIn *src, int srcPitch,
    int minX, int maxX, int minY, int maxY, int x, int y, int component) {
    const float srcX = ((float)x + 0.5f) * 0.5f - 0.5f;
    const float srcY = ((float)y + 0.5f) * 0.5f - 0.5f;
    const int x0 = (int)floorf(srcX);
    const int y0 = (int)floorf(srcY);
    const float fx = srcX - (float)x0;
    const float fy = srcY - (float)y0;
    const int sx0 = max(minX, min(x0, maxX));
    const int sx1 = max(minX, min(x0 + 1, maxX));
    const int sy0 = max(minY, min(y0, maxY));
    const int sy1 = max(minY, min(y0 + 1, maxY));
    const auto row0 = (const TypeIn *)((const uint8_t *)src + sy0 * srcPitch);
    const auto row1 = (const TypeIn *)((const uint8_t *)src + sy1 * srcPitch);
    const int stride = interleaved ? 2 : 1;
    const float v00 = (float)row0[sx0 * stride + component];
    const float v01 = (float)row0[sx1 * stride + component];
    const float v10 = (float)row1[sx0 * stride + component];
    const float v11 = (float)row1[sx1 * stride + component];
    const float top = v00 + (v01 - v00) * fx;
    const float bottom = v10 + (v11 - v10) * fx;
    return top + (bottom - top) * fy;
}

template<typename TypeIn, int inBitDepth, bool interleaved>
__global__ void kernel_crop_yuv420_to_yuv444_f32(float *__restrict__ dst, const int dstPitch,
    const TypeIn *__restrict__ src, const int srcPitch, const int dstWidth, const int dstHeight,
    const int cropX, const int cropY, const int component) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < dstWidth && y < dstHeight) {
        auto dstRow = (float *)((uint8_t *)dst + y * dstPitch);
        dstRow[x] = sample_chroma420<TypeIn, interleaved>(src, srcPitch,
            cropX >> 1, (cropX + dstWidth - 1) >> 1, cropY >> 1, (cropY + dstHeight - 1) >> 1, x + cropX, y + cropY, component) / (float)((1u << inBitDepth) - 1u);
    }
}

template<typename TypeOut, int outBitDepth, bool interleaved>
__global__ void kernel_crop_yuv444_f32_to_yuv420(TypeOut *__restrict__ dst, const int dstPitch,
    const float *__restrict__ srcU, const float *__restrict__ srcV, const int srcPitchU, const int srcPitchV,
    const int dstWidth, const int dstHeight, const int cropX, const int cropY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < dstWidth && y < dstHeight) {
        const int sx = (x << 1) + cropX;
        const int sy = (y << 1) + cropY;
        const auto u0 = (const float *)((const uint8_t *)srcU + (sy + 0) * srcPitchU);
        const auto u1 = (const float *)((const uint8_t *)srcU + (sy + 1) * srcPitchU);
        const auto v0 = (const float *)((const uint8_t *)srcV + (sy + 0) * srcPitchV);
        const auto v1 = (const float *)((const uint8_t *)srcV + (sy + 1) * srcPitchV);
        const float u = (u0[sx] + u0[sx + 1] + u1[sx] + u1[sx + 1]) * 0.25f;
        const float v = (v0[sx] + v0[sx + 1] + v1[sx] + v1[sx + 1]) * 0.25f;
        auto dstRow = (TypeOut *)((uint8_t *)dst + y * dstPitch);
        const int stride = interleaved ? 2 : 1;
        dstRow[x * stride + 0] = conv_data_type<TypeOut, outBitDepth, float, 32, 0>(u);
        if (interleaved) {
            dstRow[x * stride + 1] = conv_data_type<TypeOut, outBitDepth, float, 32, 0>(v);
        }
    }
}

template<typename TypeIn, int inBitDepth>
RGY_ERR crop_yuv420_to_yuv444_f32(RGYFrameInfo *dst, const RGYFrameInfo *src,
    const sInputCrop *crop, const bool interleaved, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    const auto srcY = getPlane(src, RGY_PLANE_Y);
    auto dstY = getPlane(dst, RGY_PLANE_Y);
    kernel_crop_plane_to_yuv444_f32<TypeIn, inBitDepth><<<grid, block, 0, stream>>>(
        (float *)dstY.ptr[0], dstY.pitch[0], (const TypeIn *)srcY.ptr[0], srcY.pitch[0],
        dstY.width, dstY.height, crop->e.left, crop->e.up);
    if (interleaved) {
        const auto srcC = getPlane(src, RGY_PLANE_C);
        auto dstU = getPlane(dst, RGY_PLANE_U);
        auto dstV = getPlane(dst, RGY_PLANE_V);
        kernel_crop_yuv420_to_yuv444_f32<TypeIn, inBitDepth, true><<<grid, block, 0, stream>>>(
            (float *)dstU.ptr[0], dstU.pitch[0], (const TypeIn *)srcC.ptr[0], srcC.pitch[0],
            dstU.width, dstU.height, crop->e.left, crop->e.up, 0);
        kernel_crop_yuv420_to_yuv444_f32<TypeIn, inBitDepth, true><<<grid, block, 0, stream>>>(
            (float *)dstV.ptr[0], dstV.pitch[0], (const TypeIn *)srcC.ptr[0], srcC.pitch[0],
            dstV.width, dstV.height, crop->e.left, crop->e.up, 1);
    } else {
        for (int i = 1; i < 3; i++) {
            const auto srcC = getPlane(src, (RGY_PLANE)i);
            auto dstC = getPlane(dst, (RGY_PLANE)i);
            kernel_crop_yuv420_to_yuv444_f32<TypeIn, inBitDepth, false><<<grid, block, 0, stream>>>(
                (float *)dstC.ptr[0], dstC.pitch[0], (const TypeIn *)srcC.ptr[0], srcC.pitch[0],
                dstC.width, dstC.height, crop->e.left, crop->e.up, 0);
        }
    }
    return err_to_rgy(cudaGetLastError());
}

template<typename TypeOut, int outBitDepth>
RGY_ERR crop_yuv444_f32_to_yuv420(RGYFrameInfo *dst, const RGYFrameInfo *src,
    const sInputCrop *crop, const bool interleaved, cudaStream_t stream) {
    const dim3 block(32, 8);
    const auto srcY = getPlane(src, RGY_PLANE_Y);
    auto dstY = getPlane(dst, RGY_PLANE_Y);
    const dim3 gridY(divCeil(dstY.width, (int)block.x), divCeil(dstY.height, (int)block.y));
    kernel_crop_plane_from_yuv444_f32<TypeOut, outBitDepth><<<gridY, block, 0, stream>>>(
        (TypeOut *)dstY.ptr[0], dstY.pitch[0], (const float *)srcY.ptr[0], srcY.pitch[0],
        dstY.width, dstY.height, crop->e.left, crop->e.up);
    const auto srcU = getPlane(src, RGY_PLANE_U);
    const auto srcV = getPlane(src, RGY_PLANE_V);
    const dim3 gridC(divCeil(dst->width >> 1, (int)block.x), divCeil(dst->height >> 1, (int)block.y));
    if (interleaved) {
        const auto dstC = getPlane(dst, RGY_PLANE_C);
        kernel_crop_yuv444_f32_to_yuv420<TypeOut, outBitDepth, true><<<gridC, block, 0, stream>>>(
            (TypeOut *)dstC.ptr[0], dstC.pitch[0], (const float *)srcU.ptr[0], (const float *)srcV.ptr[0], srcU.pitch[0], srcV.pitch[0],
            dst->width >> 1, dst->height >> 1, crop->e.left, crop->e.up);
    } else {
        for (int i = 1; i < 3; i++) {
            const auto srcC = getPlane(src, (RGY_PLANE)i);
            auto dstC = getPlane(dst, (RGY_PLANE)i);
            kernel_crop_yuv444_f32_to_yuv420<TypeOut, outBitDepth, false><<<gridC, block, 0, stream>>>(
                (TypeOut *)dstC.ptr[0], dstC.pitch[0], (const float *)srcC.ptr[0], (const float *)srcC.ptr[0], srcC.pitch[0], srcC.pitch[0],
                dst->width >> 1, dst->height >> 1, crop->e.left, crop->e.up);
        }
    }
    return err_to_rgy(cudaGetLastError());
}

template<typename TypeIn, int inBitDepth>
RGY_ERR crop_yuv444_to_yuv444_f32(RGYFrameInfo *dst, const RGYFrameInfo *src,
    const sInputCrop *crop, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    for (int i = 0; i < 3; i++) {
        const auto srcPlane = getPlane(src, (RGY_PLANE)i);
        auto dstPlane = getPlane(dst, (RGY_PLANE)i);
        kernel_crop_plane_to_yuv444_f32<TypeIn, inBitDepth><<<grid, block, 0, stream>>>(
            (float *)dstPlane.ptr[0], dstPlane.pitch[0], (const TypeIn *)srcPlane.ptr[0], srcPlane.pitch[0],
            dstPlane.width, dstPlane.height, crop->e.left, crop->e.up);
    }
    return err_to_rgy(cudaGetLastError());
}

template<typename TypeOut, int outBitDepth>
RGY_ERR crop_yuv444_f32_to_yuv444(RGYFrameInfo *dst, const RGYFrameInfo *src,
    const sInputCrop *crop, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(divCeil(dst->width, (int)block.x), divCeil(dst->height, (int)block.y));
    for (int i = 0; i < 3; i++) {
        const auto srcPlane = getPlane(src, (RGY_PLANE)i);
        auto dstPlane = getPlane(dst, (RGY_PLANE)i);
        kernel_crop_plane_from_yuv444_f32<TypeOut, outBitDepth><<<grid, block, 0, stream>>>(
            (TypeOut *)dstPlane.ptr[0], dstPlane.pitch[0], (const float *)srcPlane.ptr[0], srcPlane.pitch[0],
            dstPlane.width, dstPlane.height, crop->e.left, crop->e.up);
    }
    return err_to_rgy(cudaGetLastError());
}


#if 0
RGY_ERR copyPlane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    const int pix_size = RGY_CSP_BIT_DEPTH[pInputFrame->csp] > 8 ? 2 : 1;
    const auto memkind = getCudaMemcpyKind(pInputFrame->mem_type, pOutputFrame->mem_type);;
    auto cudaerr = cudaMemcpy2DAsync((uint8_t *)pOutputFrame->ptr, pOutputFrame->pitch,
        (uint8_t *)pInputFrame->ptr, pInputFrame->pitch,
        pInputFrame->width * pix_size, pInputFrame->height, memkind, stream);
    if (cudaerr != cudaSuccess) {
        return err_to_rgy(cudaerr);
    }
    return RGY_ERR_NONE;
}

RGY_ERR copyFrame(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    const auto planeInputY = getPlane(pInputFrame, RGY_PLANE_Y);
    const auto planeInputU = getPlane(pInputFrame, RGY_PLANE_U);
    const auto planeInputV = getPlane(pInputFrame, RGY_PLANE_V);
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
    auto err = copyPlane(&planeOutputY, &planeInputY, stream);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    err = copyPlane(&planeOutputU, &planeInputU, stream);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    err = copyPlane(&planeOutputV, &planeInputV, stream);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    return err;
}
#endif

union RGY_CSP_2 {
    struct {
        RGY_CSP a, b;
    } csp;
    uint64_t i;

    RGY_CSP_2() {

    };
    RGY_CSP_2(RGY_CSP _from, RGY_CSP _to) {
        csp.a = rgy_csp_no_alpha(_from);
        csp.b = rgy_csp_no_alpha(_to);
    };
};

#define BIT_DEPTH_CONV(x) \
    conv_bit_depth_<out_bit_depth, in_bit_depth, 0>(x)

#define BIT_DEPTH_CONV_FLOAT(x) (TypeOut)((out_bit_depth == in_bit_depth) \
    ? (x) \
    : ((out_bit_depth > in_bit_depth) \
        ? ((x) * (float)(1 << (out_bit_depth - in_bit_depth))) \
        : ((x) * (float)(1.0f / (1 << (in_bit_depth - out_bit_depth))))))

#define BIT_DEPTH_CONV_AVG(a, b) \
    conv_bit_depth_<out_bit_depth, in_bit_depth, 1>((int)a + (int)b)

#define BIT_DEPTH_CONV_3x1_AVG(a, b) \
    conv_bit_depth_<out_bit_depth, in_bit_depth, 2>((int)a * 3 + (int)b)

#define BIT_DEPTH_CONV_ia_jb_rsh3(i, a, j, b) \
    conv_bit_depth_<out_bit_depth, in_bit_depth, 3>((int)a * i + (int)b * j)

bool isAligned(const RGYFrameInfo& plane, const size_t align) {
    static_assert(sizeof(plane.ptr[0]) == sizeof(size_t), "size mismatch");
    return (((size_t)plane.ptr[0]) & (align - 1)) == 0 && (plane.pitch[0] & (align - 1)) == 0;
}
bool isAlignedRGB(const RGYFrameInfo *plane, const size_t align) {
    return isAligned(getPlane(plane, RGY_PLANE_R), align)
        && isAligned(getPlane(plane, RGY_PLANE_G), align)
        && isAligned(getPlane(plane, RGY_PLANE_B), align);
}
bool isAlignedYUV444(const RGYFrameInfo *plane, const size_t align) {
    return isAligned(getPlane(plane, RGY_PLANE_Y), align)
        && isAligned(getPlane(plane, RGY_PLANE_U), align)
        && isAligned(getPlane(plane, RGY_PLANE_V), align);
}
bool isAlignedYV12(const RGYFrameInfo *plane, const size_t align) {
    return isAlignedYUV444(plane, align);
}
bool isAlignedNV12(const RGYFrameInfo *plane, const size_t align) {
    return isAligned(getPlane(plane, RGY_PLANE_Y), align)
        && isAligned(getPlane(plane, RGY_PLANE_C), align);
}
bool cropEnabled(const sInputCrop *crop) {
    return crop && cropEnabled(*crop);
}

template<typename Type, int bit_depth>
static __device__ Type get_non_transparent_alpha() {
    if (std::is_floating_point<Type>::value) {
        return (Type)(1.0f);
    } else {
        return (Type)((1 << bit_depth) - 1);
    }
}

template<typename Type, typename Type2, bool aligned>
static __device__ Type2 kernel_crop_load2(const void *ptr) {
    static_assert(sizeof(Type2) == sizeof(Type) * 2, "size mismatch");
    static_assert(sizeof(Type2::x) == sizeof(Type), "size mismatch");
    Type2 val;
    if (aligned) {
        val = ((const Type2 *)ptr)[0];
    } else {
        const Type *ptr_scalar = (const Type *)ptr;
        val.x = ptr_scalar[0];
        val.y = ptr_scalar[1];
    }
    return val;
}

template<typename Type, typename Type4, bool aligned>
static __device__ Type4 kernel_crop_load4(const void *ptr) {
    static_assert(sizeof(Type4) == sizeof(Type) * 4, "size mismatch");
    static_assert(sizeof(Type4::x) == sizeof(Type), "size mismatch");
    Type4 val;
    if (aligned) {
        val = ((const Type4 *)ptr)[0];
    } else {
        const Type *ptr_scalar = (const Type *)ptr;
        val.x = ptr_scalar[0];
        val.y = ptr_scalar[1];
        val.z = ptr_scalar[2];
        val.w = ptr_scalar[3];
    }
    return val;
}

template<typename Type, typename Type8, bool aligned>
static __device__ Type8 kernel_crop_load8(const void *ptr) {
    static_assert(sizeof(Type8) == sizeof(Type) * 8, "size mismatch");
    static_assert(sizeof(Type8::s0) == sizeof(Type), "size mismatch");
    Type8 val;
    if (aligned) {
        val = ((const Type8 *)ptr)[0];
    } else {
        const Type *ptr_scalar = (const Type *)ptr;
        val.s0 = ptr_scalar[0];
        val.s1 = ptr_scalar[1];
        val.s2 = ptr_scalar[2];
        val.s3 = ptr_scalar[3];
        val.s4 = ptr_scalar[4];
        val.s5 = ptr_scalar[5];
        val.s6 = ptr_scalar[6];
        val.s7 = ptr_scalar[7];
    }
    return val;
}

template<typename Type, typename Type2, bool aligned>
static __device__ void kernel_crop_store2(Type2 *ptr, const Type2 val) {
    static_assert(sizeof(Type2) == sizeof(Type) * 2, "size mismatch");
    static_assert(sizeof(Type2::x) == sizeof(Type), "size mismatch");
    if (aligned) {
        ptr[0] = val;
    } else {
        Type *ptr_scalar = (Type *)ptr;
        ptr_scalar[0] = val.x;
        ptr_scalar[1] = val.y;
    }
}

template<typename Type, typename Type4, bool aligned>
static __device__ void kernel_crop_store4(Type4 *ptr, const Type4 val) {
    static_assert(sizeof(Type4) == sizeof(Type) * 4, "size mismatch");
    static_assert(sizeof(Type4::x) == sizeof(Type), "size mismatch");
    if (aligned) {
        ptr[0] = val;
    } else {
        Type *ptr_scalar = (Type *)ptr;
        ptr_scalar[0] = val.x;
        ptr_scalar[1] = val.y;
        ptr_scalar[2] = val.z;
        ptr_scalar[3] = val.w;
    }
}

template<typename Type, typename Type8, bool aligned>
static __device__ void kernel_crop_store8(Type8 *ptr, const Type8 val) {
    static_assert(sizeof(Type8) == sizeof(Type) * 8, "size mismatch");
    static_assert(sizeof(Type8::s0) == sizeof(Type), "size mismatch");
    if (aligned) {
        ptr[0] = val;
    } else {
        Type *ptr_scalar = (Type *)ptr;
        ptr_scalar[0] = val.s0;
        ptr_scalar[1] = val.s1;
        ptr_scalar[2] = val.s2;
        ptr_scalar[3] = val.s3;
        ptr_scalar[4] = val.s4;
        ptr_scalar[5] = val.s5;
        ptr_scalar[6] = val.s6;
        ptr_scalar[7] = val.s7;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_nv12_nv12(TypeOut *__restrict__ pDst, const int dstPitch, const int dstWidth, const int dstHeight,
    const TypeIn *__restrict__ pSrc, const int srcPitch, const int srcHeight, const int offsetX, const int offsetY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < dstWidth && y < dstHeight) {
        //Y
        int idst = y * dstPitch + x;
        int isrc = (y + offsetY) * srcPitch + x + offsetX;
        pDst[idst] = pSrc[isrc];
        if (y < (dstHeight >> 1)) {
            //UV
            idst += dstHeight * dstPitch;
            isrc += (srcHeight - (offsetY >> 1)) * srcPitch;
            pDst[idst] = pSrc[isrc];
        }
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_y(uint8_t *__restrict__ pDst, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < dstWidth && y < dstHeight) {
        //Y
        int idst = y * dstPitch + x * sizeof(TypeOut);
        int isrc = (y + offsetY) * srcPitch + (x + offsetX) * sizeof(TypeIn);
        const TypeIn *ptr_src = (const TypeIn *)(pSrc + isrc);
        TypeOut *ptr_dst = (TypeOut *)(pDst + idst);
        ptr_dst[0] = (TypeOut)BIT_DEPTH_CONV(ptr_src[0]);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_y(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(64, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x), divCeil(pOutputFrame->height, blockSize.y));
    kernel_crop_y<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream>>>(
        (uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height,
        (uint8_t *)pInputFrame->ptr[0], pInputFrame->pitch[0], pCrop->e.left, pCrop->e.up);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    auto outPlaneC = getPlane(pOutputFrame, RGY_PLANE_C);
    const auto inPlaneC = getPlane(pInputFrame, RGY_PLANE_C);
    dim3 blockSize(64, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x), divCeil(outPlaneC.height, blockSize.y));
    kernel_crop_y<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream>>>(
        (uint8_t *)outPlaneC.ptr[0], outPlaneC.pitch[0], pOutputFrame->width, outPlaneC.height,
        (const uint8_t *)inPlaneC.ptr[0], inPlaneC.pitch[0], pCrop->e.left, pCrop->e.up >> 1);
}

RGY_ERR convertPlaneBitDepth(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
#define CONV_DEPTH_TO_FROM(to, from) ((to) << 8 | (from))
    static const std::map<int, void (*)(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream)> crop_y_list = {
        { CONV_DEPTH_TO_FROM(16,  8), crop_y<uint16_t, 16, uint8_t,   8> },
        { CONV_DEPTH_TO_FROM(14,  8), crop_y<uint16_t, 14, uint8_t,   8> },
        { CONV_DEPTH_TO_FROM(12,  8), crop_y<uint16_t, 12, uint8_t,   8> },
        { CONV_DEPTH_TO_FROM(10,  8), crop_y<uint16_t, 10, uint8_t,   8> },
        { CONV_DEPTH_TO_FROM( 9,  8), crop_y<uint16_t,  9, uint8_t,   8> },
        { CONV_DEPTH_TO_FROM( 8,  8), crop_y<uint8_t,   8, uint8_t,   8> },
        { CONV_DEPTH_TO_FROM( 8, 16), crop_y<uint8_t,   8, uint16_t, 16> },
        { CONV_DEPTH_TO_FROM( 8, 14), crop_y<uint8_t,   8, uint16_t, 14> },
        { CONV_DEPTH_TO_FROM( 8, 12), crop_y<uint8_t,   8, uint16_t, 12> },
        { CONV_DEPTH_TO_FROM( 8, 10), crop_y<uint8_t,   8, uint16_t, 10> },
        { CONV_DEPTH_TO_FROM( 8,  9), crop_y<uint8_t,   8, uint16_t,  9> },
        { CONV_DEPTH_TO_FROM(16, 16), crop_y<uint16_t, 16, uint16_t, 16> },
        { CONV_DEPTH_TO_FROM(14, 16), crop_y<uint16_t, 14, uint16_t, 16> },
        { CONV_DEPTH_TO_FROM(12, 16), crop_y<uint16_t, 12, uint16_t, 16> },
        { CONV_DEPTH_TO_FROM(10, 16), crop_y<uint16_t, 10, uint16_t, 16> },
        { CONV_DEPTH_TO_FROM( 9, 16), crop_y<uint16_t,  9, uint16_t, 16> },
    };
    const auto bit_depth_conv = CONV_DEPTH_TO_FROM(RGY_CSP_BIT_DEPTH[pOutputFrame->csp], RGY_CSP_BIT_DEPTH[pInputFrame->csp]);
    if (crop_y_list.count(bit_depth_conv) == 0) {
        return RGY_ERR_UNSUPPORTED;
    }
#undef CONV_DEPTH_TO_FROM
    crop_y_list.at(bit_depth_conv)(pOutputFrame, pInputFrame, pCrop, stream);
    return err_to_rgy(cudaGetLastError());
}

// cropはsrcの切り出し位置。A面は輝度と同じ解像度なので、そのまま適用する。
RGY_ERR copyPlaneAlphaAsync(RGYFrameInfo *dst, const RGYFrameInfo *src, cudaStream_t stream, const sInputCrop *pCrop) {
    if (rgy_csp_has_alpha(dst->csp) && rgy_csp_has_alpha(src->csp)) {
        const sInputCrop crop = pCrop ? *pCrop : initCrop();
        const auto planeInputA = getPlane(src, RGY_PLANE_A);
        auto planeOutputA = getPlane(dst, RGY_PLANE_A);
        if (RGY_CSP_BIT_DEPTH[planeInputA.csp] == RGY_CSP_BIT_DEPTH[planeOutputA.csp]) {
            auto sts = copyPlaneAsyncWithCrop(&planeOutputA, &planeInputA, &crop, stream);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        } else {
            auto sts = convertPlaneBitDepth(&planeOutputA, &planeInputA, &crop, stream);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterCspCrop::convertYBitDepth(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    auto pCropParam = std::dynamic_pointer_cast<NVEncFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    auto sts = convertPlaneBitDepth(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
    if (sts == RGY_ERR_UNSUPPORTED) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported bit depth conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return sts;
    } else if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("error at convertYBitDepth(%s -> %s): %s.\n"),
            RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
        return sts;
    }
    return RGY_ERR_NONE;
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_uv_nv12_yv12(uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV,
    const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY) {
    int uv_x = blockIdx.x * blockDim.x + threadIdx.x;
    int uv_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (uv_x < (dstWidth >> 1) && uv_y < (dstHeight >> 1)) {
        int idst = uv_x * sizeof(TypeOut); //YV12 (行はUとVでpitchが違いうるので面ごとに加える)
        int isrc = (uv_y + (offsetY >> 1)) * srcPitch + ((uv_x << 1) + offsetX) * sizeof(TypeIn); //NV12
        const TypeIn *ptr_src = (const TypeIn *)(pSrc  + isrc);
        TypeOut *ptr_dst_u = (TypeOut *)(pDstU + uv_y * dstPitchU + idst);
        TypeOut *ptr_dst_v = (TypeOut *)(pDstV + uv_y * dstPitchV + idst);
        ptr_dst_u[0] = BIT_DEPTH_CONV(ptr_src[0]);
        ptr_dst_v[0] = BIT_DEPTH_CONV(ptr_src[1]);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_nv12_yv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width >> 1, blockSize.x), divCeil(pOutputFrame->height >> 1, blockSize.y));
    auto outPlaneU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto outPlaneV = getPlane(pOutputFrame, RGY_PLANE_V);
    const auto inPlaneC = getPlane(pInputFrame, RGY_PLANE_C);
    kernel_crop_uv_nv12_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream>>>(
        outPlaneU.ptr[0], outPlaneV.ptr[0], outPlaneU.pitch[0], outPlaneV.pitch[0], pOutputFrame->width, pOutputFrame->height,
        inPlaneC.ptr[0], inPlaneC.pitch[0], pCrop->e.left, pCrop->e.up);
}

// 420の色差を444へ拡張する。CPU版(convert_csp)と結果を一致させるため、次の順で計算する。
// 1. 縦を補間して出力ビット深度へ丸める (progressiveは3:1、インタレはフィールド内で7:1か5:3)
// 2. 奇数列は、丸めた後の左右の値を平均する (先に横を平均すると丸め結果が変わる)
// 端の色差はcrop後の範囲の中で複製する。crop外は参照しない。
// スレッドは色差1列×出力1行を担当する。
template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool field>
__global__ void kernel_crop_uv_420_yuv444(uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV,
    const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV,
    const int srcPitchU, const int srcPitchV, const int srcStep, const int offsetX, const int offsetY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < (dstWidth >> 1) && y < dstHeight) {
        const int lumaY = y + offsetY; //入力フレーム上の輝度の行
        const int cyMin = offsetY >> 1;
        const int cyMax = (offsetY + dstHeight - 1) >> 1;
        int line, other, curWeight;
        if (field) {
            // 同じフィールドの色差行(2行おき)だけから補間する。4行周期の前半は前の行、後半は次の行と混ぜる。
            // 入力フレーム上の行で求めるので、cropの上端が4の倍数でなくてもフィールドは入れ替わらない。
            line = ((lumaY >> 2) << 1) + (lumaY & 1);
            if (line < cyMin) line = min(line + 2, cyMax);
            if (line > cyMax) line = max(line - 2, cyMin);
            const int phase = lumaY & 3;
            other = (phase < 2) ? line - 2 : line + 2;
            curWeight = (phase == 0 || phase == 3) ? 7 : 5;
        } else {
            line = lumaY >> 1;
            other = (lumaY & 1) ? line + 1 : line - 1;
            curWeight = 3;
        }
        if (other < cyMin || other > cyMax) other = line;

        constexpr int shift = field ? 3 : 2;
        const auto vertical = [&](const uint8_t *pSrc, const int srcPitch, const int cx) {
            const int pos = (cx + (offsetX >> 1)) * srcStep;
            const int cur = ((const TypeIn *)(pSrc + line  * srcPitch))[pos];
            const int oth = ((const TypeIn *)(pSrc + other * srcPitch))[pos];
            return (int)conv_bit_depth_<out_bit_depth, in_bit_depth, shift>(cur * curWeight + oth * ((1 << shift) - curWeight));
        };
        const bool hasNext = x + 1 < (dstWidth >> 1);
        const int u0 = vertical(pSrcU, srcPitchU, x);
        const int v0 = vertical(pSrcV, srcPitchV, x);
        const int u1 = hasNext ? vertical(pSrcU, srcPitchU, x + 1) : u0;
        const int v1 = hasNext ? vertical(pSrcV, srcPitchV, x + 1) : v0;

        TypeOut *ptr_dst_u = (TypeOut *)(pDstU + y * dstPitchU) + x * 2;
        TypeOut *ptr_dst_v = (TypeOut *)(pDstV + y * dstPitchV) + x * 2;
        ptr_dst_u[0] = (TypeOut)u0;
        ptr_dst_v[0] = (TypeOut)v0;
        ptr_dst_u[1] = (TypeOut)((u0 + u1 + 1) >> 1);
        ptr_dst_v[1] = (TypeOut)((v0 + v1 + 1) >> 1);
    }
}

// srcStepは色差の隣の画素までの要素数 (NV12/P010は2、planarは1)。
template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_420_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop,
    const uint8_t *pSrcU, const uint8_t *pSrcV, const int srcPitchU, const int srcPitchV, const int srcStep, cudaStream_t stream) {
    const auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    const auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width >> 1, blockSize.x), divCeil(pOutputFrame->height, blockSize.y));
    if (interlaced(*pInputFrame)) {
        kernel_crop_uv_420_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true><<<gridSize, blockSize, 0, stream>>>(
            planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputU.pitch[0], planeOutputV.pitch[0], pOutputFrame->width, pOutputFrame->height,
            pSrcU, pSrcV, srcPitchU, srcPitchV, srcStep, pCrop->e.left, pCrop->e.up);
    } else {
        kernel_crop_uv_420_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false><<<gridSize, blockSize, 0, stream>>>(
            planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputU.pitch[0], planeOutputV.pitch[0], pOutputFrame->width, pOutputFrame->height,
            pSrcU, pSrcV, srcPitchU, srcPitchV, srcStep, pCrop->e.left, pCrop->e.up);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_yv12_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputU = getPlane(pInputFrame, RGY_PLANE_U);
    const auto planeInputV = getPlane(pInputFrame, RGY_PLANE_V);
    crop_uv_420_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth>(pOutputFrame, pInputFrame, pCrop,
        planeInputU.ptr[0], planeInputV.ptr[0], planeInputU.pitch[0], planeInputV.pitch[0], 1, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_nv12_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputC = getPlane(pInputFrame, RGY_PLANE_C);
    crop_uv_420_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth>(pOutputFrame, pInputFrame, pCrop,
        planeInputC.ptr[0], planeInputC.ptr[0] + sizeof(TypeIn), planeInputC.pitch[0], planeInputC.pitch[0], 2, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_uv_yv12_nv12(uint8_t *__restrict__ pDst, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV, const int srcPitchU, const int srcPitchV, const int offsetX, const int offsetY) {
    int uv_x = blockIdx.x * blockDim.x + threadIdx.x;
    int uv_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (uv_x < (dstWidth >> 1) && uv_y < (dstHeight >> 1)) {
        int idst = uv_y * dstPitch + (uv_x << 1) * sizeof(TypeOut); //NV12
        const int srcRow = uv_y + (offsetY >> 1);
        int isrc = (uv_x + (offsetX >> 1)) * sizeof(TypeIn); //YV12
        const TypeIn *ptr_src_u = (const TypeIn *)(pSrcU + srcRow * srcPitchU + isrc);
        const TypeIn *ptr_src_v = (const TypeIn *)(pSrcV + srcRow * srcPitchV + isrc);
        TypeOut *ptr_dst = (TypeOut *)(pDst + idst);
        ptr_dst[0] = (TypeOut)BIT_DEPTH_CONV(ptr_src_u[0]);
        ptr_dst[1] = (TypeOut)BIT_DEPTH_CONV(ptr_src_v[0]);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_yv12_nv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width >> 1, blockSize.x), divCeil(pOutputFrame->height >> 1, blockSize.y));
    auto outPlaneC = getPlane(pOutputFrame, RGY_PLANE_C);
    const auto inPlaneU = getPlane(pInputFrame, RGY_PLANE_U);
    const auto inPlaneV = getPlane(pInputFrame, RGY_PLANE_V);
    kernel_crop_uv_yv12_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream>>>(
        outPlaneC.ptr[0], outPlaneC.pitch[0], pOutputFrame->width, pOutputFrame->height,
        inPlaneU.ptr[0], inPlaneV.ptr[0], inPlaneU.pitch[0], inPlaneV.pitch[0], pCrop->e.left, pCrop->e.up);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_uv_nv16_yuv444(uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY) {
    //横方向拡張
    int uv_x_nv16 = blockIdx.x * blockDim.x + threadIdx.x;
    int uv_y      = blockIdx.y * blockDim.y + threadIdx.y;
    if (uv_x_nv16 < (dstWidth >> 1) && uv_y < dstHeight) {
        int idst = (uv_x_nv16 << 1) * sizeof(TypeOut); //YUV444
        int isrc_x = (uv_x_nv16 + (offsetX >> 1));
        int isrc = (uv_y + offsetY) * srcPitch + isrc_x * 2 * sizeof(TypeIn); //NV16
        struct TypeIn2 { TypeIn a, b; };
        const TypeIn2 *ptr_src = (const TypeIn2 *)(pSrc + isrc); //u,v 2要素ロード
        TypeIn2 src0 = ptr_src[0];
        //右端の判定は出力(crop後)の位置で行う。入力側の位置で比べると、左cropの分だけ手前で端扱いになる。
        TypeIn2 src1 = (uv_x_nv16 + 1 < (dstWidth >> 1)) ? ptr_src[1] : src0; //隣のu,v 2要素ロード
        TypeOut *ptr_dst_u = (TypeOut *)(pDstU + uv_y * dstPitchU + idst);
        TypeOut *ptr_dst_v = (TypeOut *)(pDstV + uv_y * dstPitchV + idst);
        struct TypeOut2 { TypeOut a, b; };
        TypeOut2 dst_u = { (TypeOut)BIT_DEPTH_CONV(src0.a), (TypeOut)BIT_DEPTH_CONV_AVG(src0.a, src1.a) };
        TypeOut2 dst_v = { (TypeOut)BIT_DEPTH_CONV(src0.b), (TypeOut)BIT_DEPTH_CONV_AVG(src0.b, src1.b) };
        *(TypeOut2 *)ptr_dst_u = dst_u;
        *(TypeOut2 *)ptr_dst_v = dst_v;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_nv16_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width >> 1, blockSize.x), divCeil(pOutputFrame->height, blockSize.y));
    auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
    const auto planeInputC = getPlane(pInputFrame, RGY_PLANE_C);
    kernel_crop_uv_nv16_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream>>>(
        planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputU.pitch[0], planeOutputV.pitch[0], pOutputFrame->width, pOutputFrame->height,
        planeInputC.ptr[0], planeInputC.pitch[0], pCrop->e.left, pCrop->e.up);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_uv_nv16_yv12_p(uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY) {
    int uv_x = blockIdx.x * blockDim.x + threadIdx.x;
    int uv_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (uv_x < (dstWidth >> 1) && uv_y < (dstHeight >> 1)) {
        int idst = uv_x * sizeof(TypeOut); //yv12
        int isrc_y_nv16 = (uv_y << 1) + offsetY;
        int isrc = isrc_y_nv16 * srcPitch + (uv_x + (offsetX >> 1)) * 2 * sizeof(TypeIn); //nv16

        struct TypeIn2 { TypeIn a, b; };
        const TypeIn2 *ptr_src_0 = (const TypeIn2 *)(pSrc + isrc +        0);
        const TypeIn2 *ptr_src_1 = (const TypeIn2 *)(pSrc + isrc + srcPitch);
        TypeIn2 src0 = *ptr_src_0; //u,v 2要素ロード
        TypeIn2 src1 = *ptr_src_1; //下のu,v 2要素ロード

        TypeOut *ptr_dst_u = (TypeOut *)(pDstU + uv_y * dstPitchU + idst);
        TypeOut *ptr_dst_v = (TypeOut *)(pDstV + uv_y * dstPitchV + idst);

        ptr_dst_u[0] = (TypeOut)BIT_DEPTH_CONV_AVG(src0.a, src1.a);
        ptr_dst_v[0] = (TypeOut)BIT_DEPTH_CONV_AVG(src0.b, src1.b);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_nv16_yv12_p(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    if (interlaced(*pInputFrame)) {
        fprintf(stderr, "interlaced yuv422 -> yuv420 is not supported.\n");
        exit(1);
    } else {
        dim3 blockSize(32, 4);
        dim3 gridSize(divCeil(pOutputFrame->width >> 1, blockSize.x), divCeil(pOutputFrame->height >> 1, blockSize.y));
        auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
        auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
        const auto planeInputC = getPlane(pInputFrame, RGY_PLANE_C);
        kernel_crop_uv_nv16_yv12_p<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream>>>(
            planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputU.pitch[0], planeOutputV.pitch[0], pOutputFrame->width, pOutputFrame->height,
            planeInputC.ptr[0], planeInputC.pitch[0], pCrop->e.left, pCrop->e.up);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_uv_nv16_nv12_p(uint8_t *__restrict__ pDstC, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY) {
    int uv_x = blockIdx.x * blockDim.x + threadIdx.x;
    int uv_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (uv_x < (dstWidth >> 1) && uv_y < (dstHeight >> 1)) {
        int idst = uv_y * dstPitch + uv_x * sizeof(TypeOut) * 2; //nv12
        int isrc_y_nv16 = (uv_y << 1) + offsetY;
        int isrc = isrc_y_nv16 * srcPitch + (uv_x + (offsetX >> 1)) * sizeof(TypeIn) * 2; //nv16

        struct TypeIn2 { TypeIn a, b; };
        const TypeIn2 *ptr_src_0 = (const TypeIn2 *)(pSrc + isrc +        0);
        const TypeIn2 *ptr_src_1 = (const TypeIn2 *)(pSrc + isrc + srcPitch);
        TypeIn2 src0 = *ptr_src_0; //u,v 2要素ロード
        TypeIn2 src1 = *ptr_src_1; //下のu,v 2要素ロード

        struct TypeOut2 { TypeOut a, b; };
        TypeOut2 dst = { (TypeOut)BIT_DEPTH_CONV_AVG(src0.a, src1.a), (TypeOut)BIT_DEPTH_CONV_AVG(src0.b, src1.b) };

        *(TypeOut2 *)(pDstC + idst) = dst;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_nv16_nv12_p(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    if (interlaced(*pInputFrame)) {
        fprintf(stderr, "interlaced yuv422 -> yuv420 is not supported.\n");
        exit(1);
    } else {
        dim3 blockSize(32, 4);
        dim3 gridSize(divCeil(pOutputFrame->width >> 1, blockSize.x), divCeil(pOutputFrame->height >> 1, blockSize.y));
        auto planeOutputC = getPlane(pOutputFrame, RGY_PLANE_C);
        const auto planeInputC = getPlane(pInputFrame, RGY_PLANE_C);
        kernel_crop_uv_nv16_nv12_p<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream>>>(
            planeOutputC.ptr[0], planeOutputC.pitch[0], pOutputFrame->width, pOutputFrame->height,
            planeInputC.ptr[0], planeInputC.pitch[0], pCrop->e.left, pCrop->e.up);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_uv_yuv444_nv12_p(uint8_t *__restrict__ pDstC, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV, const int srcPitchU, const int srcPitchV, const int offsetX, const int offsetY) {
    int uv_x = blockIdx.x * blockDim.x + threadIdx.x;
    int uv_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (uv_x < (dstWidth >> 1) && uv_y < (dstHeight >> 1)) {
        int idst = uv_y * dstPitch + uv_x * sizeof(TypeOut) * 2; //nv12
        const int srcRow = (uv_y << 1) + offsetY;
        const int isrc = ((uv_x << 1) + offsetX) * sizeof(TypeIn); //yuv444

        const TypeIn src_u0 = *(const TypeIn *)(pSrcU + (srcRow + 0) * srcPitchU + isrc);
        const TypeIn src_u1 = *(const TypeIn *)(pSrcU + (srcRow + 1) * srcPitchU + isrc);
        const TypeIn src_v0 = *(const TypeIn *)(pSrcV + (srcRow + 0) * srcPitchV + isrc);
        const TypeIn src_v1 = *(const TypeIn *)(pSrcV + (srcRow + 1) * srcPitchV + isrc);

        struct TypeOut2 { TypeOut a, b; };
        TypeOut2 dst = { (TypeOut)BIT_DEPTH_CONV_AVG(src_u0, src_u1), (TypeOut)BIT_DEPTH_CONV_AVG(src_v0, src_v1) };
        *(TypeOut2 *)(pDstC + idst) = dst;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_uv_yuv444_nv12_i(uint8_t *__restrict__ pDstC, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV, const int srcPitchU, const int srcPitchV, const int offsetX, const int offsetY) {
    int uv_x = blockIdx.x * blockDim.x + threadIdx.x;
    int uv_y = (blockIdx.y * blockDim.y + threadIdx.y) << 1;
    if (uv_x < (dstWidth >> 1) && uv_y < (dstHeight >> 1)) {
        int idst = uv_y * dstPitch + uv_x * sizeof(TypeOut) * 2; //nv12
        const int srcRow = (uv_y << 1) + offsetY;
        const int isrc = ((uv_x << 1) + offsetX) * sizeof(TypeIn); //yuv444

        const TypeIn src_u0 = *(const TypeIn *)(pSrcU + (srcRow + 0) * srcPitchU + isrc);
        const TypeIn src_u1 = *(const TypeIn *)(pSrcU + (srcRow + 1) * srcPitchU + isrc);
        const TypeIn src_u2 = *(const TypeIn *)(pSrcU + (srcRow + 2) * srcPitchU + isrc);
        const TypeIn src_u3 = *(const TypeIn *)(pSrcU + (srcRow + 3) * srcPitchU + isrc);
        const TypeIn src_v0 = *(const TypeIn *)(pSrcV + (srcRow + 0) * srcPitchV + isrc);
        const TypeIn src_v1 = *(const TypeIn *)(pSrcV + (srcRow + 1) * srcPitchV + isrc);
        const TypeIn src_v2 = *(const TypeIn *)(pSrcV + (srcRow + 2) * srcPitchV + isrc);
        const TypeIn src_v3 = *(const TypeIn *)(pSrcV + (srcRow + 3) * srcPitchV + isrc);

        struct TypeOut2 { TypeOut a, b; };
        TypeOut2 dst0 = { (TypeOut)BIT_DEPTH_CONV_3x1_AVG(src_u0, src_u2), (TypeOut)BIT_DEPTH_CONV_3x1_AVG(src_v0, src_v2) };
        TypeOut2 dst1 = { (TypeOut)BIT_DEPTH_CONV_3x1_AVG(src_u3, src_u1), (TypeOut)BIT_DEPTH_CONV_3x1_AVG(src_v3, src_v1) };

        *(TypeOut2 *)(pDstC + idst +        0) = dst0;
        *(TypeOut2 *)(pDstC + idst + dstPitch) = dst1;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_yuv444_nv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputU = getPlane(pInputFrame, RGY_PLANE_U);
    const auto planeInputV = getPlane(pInputFrame, RGY_PLANE_V);
    auto planeOutputC = getPlane(pOutputFrame, RGY_PLANE_C);
    dim3 blockSize(32, 4);
    if (interlaced(*pInputFrame)) {
        dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 2), divCeil(pOutputFrame->height, blockSize.y * 4));
        kernel_crop_uv_yuv444_nv12_i<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream>>>(
            planeOutputC.ptr[0], planeOutputC.pitch[0], pOutputFrame->width, pOutputFrame->height,
            planeInputU.ptr[0], planeInputV.ptr[0], planeInputU.pitch[0], planeInputV.pitch[0], pCrop->e.left, pCrop->e.up);
    } else {
        dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 2), divCeil(pOutputFrame->height, blockSize.y * 2));
        kernel_crop_uv_yuv444_nv12_p<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream>>>(
            planeOutputC.ptr[0], planeOutputC.pitch[0], pOutputFrame->width, pOutputFrame->height,
            planeInputU.ptr[0], planeInputV.ptr[0], planeInputU.pitch[0], planeInputV.pitch[0], pCrop->e.left, pCrop->e.up);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_uv_yuv444_yv12_p(uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV, const int srcPitchU, const int srcPitchV, const int offsetX, const int offsetY) {
    int uv_x = blockIdx.x * blockDim.x + threadIdx.x;
    int uv_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (uv_x < (dstWidth >> 1) && uv_y < (dstHeight >> 1)) {
        const int idst = uv_x * sizeof(TypeOut); //yv12
        const int srcRow = (uv_y << 1) + offsetY;
        const int isrc = ((uv_x << 1) + offsetX) * sizeof(TypeIn); //yuv444

        const TypeIn src_u0 = *(const TypeIn *)(pSrcU + (srcRow + 0) * srcPitchU + isrc);
        const TypeIn src_u1 = *(const TypeIn *)(pSrcU + (srcRow + 1) * srcPitchU + isrc);
        const TypeIn src_v0 = *(const TypeIn *)(pSrcV + (srcRow + 0) * srcPitchV + isrc);
        const TypeIn src_v1 = *(const TypeIn *)(pSrcV + (srcRow + 1) * srcPitchV + isrc);

        *(TypeOut *)(pDstU + uv_y * dstPitchU + idst) = (TypeOut)BIT_DEPTH_CONV_AVG(src_u0, src_u1);
        *(TypeOut *)(pDstV + uv_y * dstPitchV + idst) = (TypeOut)BIT_DEPTH_CONV_AVG(src_v0, src_v1);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_uv_yuv444_yv12_i(uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV, const int srcPitchU, const int srcPitchV, const int offsetX, const int offsetY) {
    int uv_x = blockIdx.x * blockDim.x + threadIdx.x;
    int uv_y = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (uv_x < (dstWidth >> 1) && uv_y < (dstHeight >> 1)) {
        const int idst = uv_x * sizeof(TypeOut); //yv12
        const int srcRow = (uv_y << 1) + offsetY;
        const int isrc = ((uv_x << 1) + offsetX) * sizeof(TypeIn); //yuv444

        const TypeIn src_u0 = *(const TypeIn *)(pSrcU + (srcRow + 0) * srcPitchU + isrc);
        const TypeIn src_u1 = *(const TypeIn *)(pSrcU + (srcRow + 1) * srcPitchU + isrc);
        const TypeIn src_u2 = *(const TypeIn *)(pSrcU + (srcRow + 2) * srcPitchU + isrc);
        const TypeIn src_u3 = *(const TypeIn *)(pSrcU + (srcRow + 3) * srcPitchU + isrc);
        const TypeIn src_v0 = *(const TypeIn *)(pSrcV + (srcRow + 0) * srcPitchV + isrc);
        const TypeIn src_v1 = *(const TypeIn *)(pSrcV + (srcRow + 1) * srcPitchV + isrc);
        const TypeIn src_v2 = *(const TypeIn *)(pSrcV + (srcRow + 2) * srcPitchV + isrc);
        const TypeIn src_v3 = *(const TypeIn *)(pSrcV + (srcRow + 3) * srcPitchV + isrc);

        *(TypeOut *)(pDstU + (uv_y + 0) * dstPitchU + idst) = (TypeOut)BIT_DEPTH_CONV_3x1_AVG(src_u0, src_u2);
        *(TypeOut *)(pDstV + (uv_y + 0) * dstPitchV + idst) = (TypeOut)BIT_DEPTH_CONV_3x1_AVG(src_v0, src_v2);
        *(TypeOut *)(pDstU + (uv_y + 1) * dstPitchU + idst) = (TypeOut)BIT_DEPTH_CONV_3x1_AVG(src_u3, src_u1);
        *(TypeOut *)(pDstV + (uv_y + 1) * dstPitchV + idst) = (TypeOut)BIT_DEPTH_CONV_3x1_AVG(src_v3, src_v1);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_yuv444_yv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputU = getPlane(pInputFrame, RGY_PLANE_U);
    const auto planeInputV = getPlane(pInputFrame, RGY_PLANE_V);
    auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
    dim3 blockSize(32, 4);
    if (interlaced(*pInputFrame)) {
        dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 2), divCeil(pOutputFrame->height, blockSize.y * 4));
        kernel_crop_uv_yuv444_yv12_i<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream>>>(
            planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputU.pitch[0], planeOutputV.pitch[0], pOutputFrame->width, pOutputFrame->height,
            planeInputU.ptr[0], planeInputV.ptr[0], planeInputU.pitch[0], planeInputV.pitch[0], pCrop->e.left, pCrop->e.up);
    } else {
        dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 2), divCeil(pOutputFrame->height, blockSize.y * 2));
        kernel_crop_uv_yuv444_yv12_p<TypeOut, out_bit_depth, TypeIn, in_bit_depth><<<gridSize, blockSize, 0, stream >>>(
            planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputU.pitch[0], planeOutputV.pitch[0], pOutputFrame->width, pOutputFrame->height,
            planeInputU.ptr[0], planeInputV.ptr[0], planeInputU.pitch[0], planeInputV.pitch[0], pCrop->e.left, pCrop->e.up);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_uv_yuv444_nv16(uint8_t *__restrict__ pDstC, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV, const int srcPitchU, const int srcPitchV, const int offsetX, const int offsetY) {
    int uv_x = blockIdx.x * blockDim.x + threadIdx.x;
    int uv_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (uv_x < (dstWidth >> 1) && uv_y < dstHeight) {
        int idst = uv_y * dstPitch + uv_x * sizeof(TypeOut) * 2; //nv16
        int isrc = ((uv_x << 1) + offsetX) * sizeof(TypeIn); //yuv444

        const TypeIn src_u0 = *(const TypeIn *)(pSrcU + (uv_y + offsetY) * srcPitchU + isrc);
        const TypeIn src_v0 = *(const TypeIn *)(pSrcV + (uv_y + offsetY) * srcPitchV + isrc);

        struct TypeOut2 { TypeOut a, b; };
        TypeOut2 dst = { (TypeOut)BIT_DEPTH_CONV(src_u0), (TypeOut)BIT_DEPTH_CONV(src_v0) };
        *(TypeOut2 *)(pDstC + idst) = dst;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_uv_yuv444_nv16(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputU = getPlane(pInputFrame, RGY_PLANE_U);
    const auto planeInputV = getPlane(pInputFrame, RGY_PLANE_V);
    auto planeOutputC = getPlane(pOutputFrame, RGY_PLANE_C);
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 2), divCeil(pOutputFrame->height, blockSize.y));
    kernel_crop_uv_yuv444_nv16<TypeOut, out_bit_depth, TypeIn, in_bit_depth> << <gridSize, blockSize, 0, stream >> > (
        planeOutputC.ptr[0], planeOutputC.pitch[0], pOutputFrame->width, pOutputFrame->height,
        planeInputU.ptr[0], planeInputV.ptr[0], planeInputU.pitch[0], planeInputV.pitch[0], pCrop->e.left, pCrop->e.up);
}

static __device__ __inline__
float mat_det(const float mat[3][3]) {
    const float determinant =
        + mat[0][0] * (mat[1][1] * mat[2][2] - mat[2][1] * mat[1][2])
        - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
        + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0]);
    return determinant;
}

static __device__ __inline__
float mat_det2(float a00, float a01, float a10, float a11) {
    return a00 * a11 - a01 * a10;
}

static __device__ __inline__
void mat_inv(float rmat[3][3], const float mat[3][3]) {
    const float invdet = 1.0f / mat_det(mat);

    rmat[0][0] = mat_det2(mat[1][1], mat[1][2], mat[2][1], mat[2][2]) * invdet;
    rmat[0][1] = mat_det2(mat[0][2], mat[0][1], mat[2][2], mat[2][1]) * invdet;
    rmat[0][2] = mat_det2(mat[0][1], mat[0][2], mat[1][1], mat[1][2]) * invdet;
    rmat[1][0] = mat_det2(mat[1][2], mat[1][0], mat[2][2], mat[2][0]) * invdet;
    rmat[1][1] = mat_det2(mat[0][0], mat[0][2], mat[2][0], mat[2][2]) * invdet;
    rmat[1][2] = mat_det2(mat[0][2], mat[0][0], mat[1][2], mat[1][0]) * invdet;
    rmat[2][0] = mat_det2(mat[1][0], mat[1][1], mat[2][0], mat[2][1]) * invdet;
    rmat[2][1] = mat_det2(mat[0][1], mat[0][0], mat[2][1], mat[2][0]) * invdet;
    rmat[2][2] = mat_det2(mat[0][0], mat[0][1], mat[1][0], mat[1][1]) * invdet;
}

static __device__ __inline__
void genMatrix(float mat[3][3], const float r, const float b) {
    const float g = 1.0f - (r + b);
    const float u = 0.5f / (1.0f - b);
    const float v = 0.5f / (1.0f - r);
    mat[0][0] =                r; mat[0][1] =      g; mat[0][2] =             b;
    mat[1][0] =           -r * u; mat[1][1] = -g * u; mat[1][2] = (1.0f - b) * u;
    mat[2][0] =   (1.0f - r) * v; mat[2][1] = -g * v; mat[2][2] =        -b * v;
}

template<CspMatrix matrix>
static __device__ __inline__ void getMatrix(float mat[3][3]) {
    switch (matrix) {
    //case RGY_MATRIX_YCGCO:
    //    return mat3x3(
    //     0.25, 0.5,  0.25,
    //    -0.25, 0.5, -0.25,
    //      0.5, 0.0,  -0.5);
    //case RGY_MATRIX_2100_LMS:
    //    return mat3x3(
    //        1688.0 / 4096.0, 2146.0 / 4096.0,  262.0 / 4096.0,
    //         683.0 / 4096.0, 2951.0 / 4096.0,  462.0 / 4096.0,
    //          99.0 / 4096.0,  309.0 / 4096.0, 3688.0 / 4096.0);
    case RGY_MATRIX_RGB:       genMatrix(mat, 0.0f,       0.0f); break;
    case RGY_MATRIX_BT709:     genMatrix(mat, 0.2126f, 0.0722f); break;
    case RGY_MATRIX_FCC:       genMatrix(mat, 0.3f,      0.11f); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:   genMatrix(mat, 0.299f,   0.114f); break;
    case RGY_MATRIX_ST240_M:   genMatrix(mat, 0.212f,   0.087f); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: genMatrix(mat, 0.2627f, 0.0593f); break;
    default:                   return;
    }
}

template<CspMatrix matrix>
static __device__ float3 yuv_2_rgb(float3 yuv) {
    float mattmp[3][3];
    getMatrix<matrix>(mattmp);
    float mat[3][3];
    mat_inv(mat, mattmp);

    float3 rgb;
    rgb.x = mat[0][0] * yuv.x + mat[0][1] * yuv.y + mat[0][2] * yuv.z;
    rgb.y = mat[1][0] * yuv.x + mat[1][1] * yuv.y + mat[1][2] * yuv.z;
    rgb.z = mat[2][0] * yuv.x + mat[2][1] * yuv.y + mat[2][2] * yuv.z;
    return rgb;
}

template<CspMatrix matrix>
static __device__ float3 rgb_2_yuv(float3 rgb) {
    float mat[3][3];
    getMatrix<matrix>(mat);
    float3 yuv;
    yuv.x = mat[0][0] * rgb.x + mat[0][1] * rgb.y + mat[0][2] * rgb.z;
    yuv.y = mat[1][0] * rgb.x + mat[1][1] * rgb.y + mat[1][2] * rgb.z;
    yuv.z = mat[2][0] * rgb.x + mat[2][1] * rgb.y + mat[2][2] * rgb.z;
    return yuv;
}

template<typename TypeOut, int out_bit_depth>
static __device__ TypeOut scaleRGBFloatToPix(float x) {
    if (out_bit_depth == 32) {
        return x;
    }
    const float range = (float)((1ll << out_bit_depth) - 1);
    return (TypeOut)clamp(x * range + 0.5f, 0.0f, (float)(1ll << (out_bit_depth)) - 0.5f);
}

template<typename TypeOut, int out_bit_depth, bool fullRange = false>
static __device__ TypeOut scaleYFloatToPix(float x) {
    if (out_bit_depth == 32) {
        return x;
    }
    const float range = fullRange ? (float)((1ll << out_bit_depth) - 1) : (float)(219 << (out_bit_depth - 8));
    const float offset = fullRange ? 0.0f : (float)(16 << (out_bit_depth - 8));
    return (TypeOut)clamp(x * range + offset + 0.5f, 0.0f, (float)(1ll << (out_bit_depth)) - 0.5f);
}

template<typename TypeOut, int out_bit_depth, bool fullRange = false>
static __device__ TypeOut scaleUVFloatToPix(float x) {
    if (out_bit_depth == 32) {
        return x;
    }
    const float range = fullRange ? (float)((1ll << out_bit_depth) - 1) : (float)(224 << (out_bit_depth - 8));
    const float offset = (float)(1 << (out_bit_depth - 1));
    return (TypeOut)clamp(x * range + offset + 0.5f, 0.0f, (float)(1ll << (out_bit_depth)) - 0.5f);
}

template<typename TypeIn, int in_bit_depth>
static __device__ float scaleRGBPixToFloat(TypeIn x) {
    if (in_bit_depth == 32) {
        return x;
    }
    const float range = (float)((1ll << in_bit_depth) - 1);
    const float range_inv = 1.0f / range;
    return clamp((float)x * range_inv, 0.0f, 1.0f);
}

template<typename TypeIn, int in_bit_depth, bool fullRange = false>
static __device__ float scaleYPixToFloat(TypeIn x) {
    if (in_bit_depth == 32) {
        return x;
    }
    const float range = fullRange ? (float)((1ll << in_bit_depth) - 1) : (float)(219 << (in_bit_depth - 8));
    const float offset = fullRange ? 0.0f : (float)(16 << (in_bit_depth - 8));
    const float range_inv = 1.0f / range;
    const float offset_inv = -offset * (1.0f / range);
    return clamp((float)x * range_inv + offset_inv, 0.0f, 1.0f);
}

template<typename TypeIn, int in_bit_depth, bool fullRange = false>
static __device__ float scaleUVPixToFloat(TypeIn x) {
    if (in_bit_depth == 32) {
        return x;
    }
    const float range = fullRange ? (float)((1ll << in_bit_depth) - 1) : (float)(224 << (in_bit_depth - 8));
    const float offset = (float)(1 << (in_bit_depth - 1));
    const float range_inv = 1.0f / range;
    const float offset_inv = -offset * (1.0f / range);
    return clamp((float)x * range_inv + offset_inv, -0.5f, 0.5f);
}

template<typename TypeIn, int bit_depth, bool fullRange = false>
static __device__ float3 make_float_yuv3(TypeIn y, TypeIn u, TypeIn v) {
    if (bit_depth == 32) {
        return make_float3(y, u, v);
    }
    return make_float3(
        scaleYPixToFloat<TypeIn, bit_depth, fullRange>(y),
        scaleUVPixToFloat<TypeIn, bit_depth, fullRange>(u),
        scaleUVPixToFloat<TypeIn, bit_depth, fullRange>(v));
}

template<typename TypeIn, int bit_depth>
static __device__ float3 make_float_rgb3(TypeIn r, TypeIn g, TypeIn b) {
    if (bit_depth == 32) {
        return make_float3(r, g, b);
    }
    return make_float3(
        scaleRGBPixToFloat<TypeIn, bit_depth>(r),
        scaleRGBPixToFloat<TypeIn, bit_depth>(g),
        scaleRGBPixToFloat<TypeIn, bit_depth>(b));
}


template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix>
static __device__ void rgb3_2_yuv444(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV, const TypeIn *ptr) {
    float3 rgb = make_float_rgb3<TypeIn, in_bit_depth>(ptr[0], ptr[1], ptr[2]);
    float3 yuv = rgb_2_yuv<matrix>(rgb);

    TypeOut *ptr_dst_y = (TypeOut *)(pDstY);
    TypeOut *ptr_dst_u = (TypeOut *)(pDstU);
    TypeOut *ptr_dst_v = (TypeOut *)(pDstV);
    ptr_dst_y[0] = (TypeOut)(scaleYFloatToPix<TypeOut, out_bit_depth>(yuv.x) + 0.5f);
    ptr_dst_u[0] = (TypeOut)(scaleUVFloatToPix<TypeOut, out_bit_depth>(yuv.y) + 0.5f);
    ptr_dst_v[0] = (TypeOut)(scaleUVFloatToPix<TypeOut, out_bit_depth>(yuv.z) + 0.5f);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix>
__global__ void kernel_crop_rgb3_yuv444(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV,
    const int dstPitchY, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; //スレッドはpixel数分立てる
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    //ブロック内のスレッドは32pixelx4
    //読み込み量は 96要素x4
    __shared__ TypeIn ptrSharedIn[32 * 3 * 4];
    struct TypeIn4 {
        TypeIn x, y, z, w;
    };
    const int shared_read = blockDim.x * 3 / 4;
    if (x < dstWidth && y < dstHeight && threadIdx.x < shared_read) {
        const int isrc = (y + offsetY) * srcPitch + (blockIdx.x * sizeof(TypeIn) * blockDim.x * 3) + (threadIdx.x * sizeof(TypeIn4)) + offsetX * 3;
        TypeIn4 *ptrSharedIn4 = (TypeIn4 *)ptrSharedIn;
        ptrSharedIn4[threadIdx.x + threadIdx.y * shared_read] = *((TypeIn4 *)(pSrc + isrc));
    }
    __syncthreads();
    if (x < dstWidth && y < dstHeight) {
        const int isrc = (threadIdx.y * blockDim.x * 3 + threadIdx.x * 3) * sizeof(TypeIn);
        const int idst = x * sizeof(TypeOut);
        rgb3_2_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, matrix>(pDstY + y * dstPitchY + idst, pDstU + y * dstPitchU + idst, pDstV + y * dstPitchV + idst, ptrSharedIn + isrc);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix>
void crop_rgb3_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x), divCeil(pOutputFrame->height, blockSize.y));
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
    kernel_crop_rgb3_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, matrix><<<gridSize, blockSize, 0, stream>>>(
        planeOutputY.ptr[0], planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputY.pitch[0], planeOutputU.pitch[0], planeOutputV.pitch[0], pOutputFrame->width, pOutputFrame->height,
        pInputFrame->ptr[0], pInputFrame->pitch[0], pCrop->e.left, pCrop->e.up);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb3_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_rgb3_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_rgb3_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_rgb3_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange>
static __device__ void rgb4_2_yuv444(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV, const uint8_t *ptr) {
    struct __align__(sizeof(TypeIn) * 4) TypeIn4 {
        TypeIn x, y, z, w;
    };
    TypeIn4 input = *(TypeIn4 *)ptr;
    float3 yuv = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(input.x, input.y, input.z));

    TypeOut *ptr_dst_y = (TypeOut *)(pDstY);
    TypeOut *ptr_dst_u = (TypeOut *)(pDstU);
    TypeOut *ptr_dst_v = (TypeOut *)(pDstV);
    ptr_dst_y[0] = (TypeOut)(scaleYFloatToPix<TypeOut, out_bit_depth, fullRange> (yuv.x) + 0.5f);
    ptr_dst_u[0] = (TypeOut)(scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv.y) + 0.5f);
    ptr_dst_v[0] = (TypeOut)(scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv.z) + 0.5f);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange>
__global__ void kernel_crop_rgb4_yuv444(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV,
    const int dstPitchY, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; //スレッドはpixel数分立てる
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < dstWidth && y < dstHeight) {
        const int isrc = (y + offsetY) * srcPitch + (x + offsetX) * 4 * sizeof(TypeIn);
        const int idst = x * sizeof(TypeOut);
        rgb4_2_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, matrix, fullRange>(pDstY + y * dstPitchY + idst, pDstU + y * dstPitchU + idst, pDstV + y * dstPitchV + idst, pSrc + isrc);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange>
void crop_rgb4_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x), divCeil(pOutputFrame->height, blockSize.y));
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
    kernel_crop_rgb4_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, matrix, fullRange><<<gridSize, blockSize, 0, stream>>>(
        planeOutputY.ptr[0], planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputY.pitch[0], planeOutputU.pitch[0], planeOutputV.pitch[0], pOutputFrame->width, pOutputFrame->height,
        pInputFrame->ptr[0], pInputFrame->pitch[0], pCrop->e.left, pCrop->e.up);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool fullRange = false>
void crop_rgb4_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_rgb4_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_rgb4_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_rgb4_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix>
__global__ void kernel_crop_rgb_yuv444(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV,
    const int dstPitchY, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcR, const uint8_t *__restrict__ pSrcG, const uint8_t *__restrict__ pSrcB,
    const int srcPitchR, const int srcPitchG, const int srcPitchB, const int offsetX, const int offsetY) {
    const int PIX_PER_THREAD = 4;
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * PIX_PER_THREAD; //4pixel分ロードする
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    struct __align__(sizeof(TypeIn) * 4) TypeIn4 {
        TypeIn x, y, z, w;
    };
    struct __align__(sizeof(TypeOut) * 4) TypeOut4 {
        TypeOut x, y, z, w;
    };
    // Allow the tail thread to write through pitch padding so the last valid pixels are not left stale.
    if (x < dstWidth && y < dstHeight) {
        TypeIn4 srcR = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcR + (y + offsetY) * srcPitchR + (x + offsetX) * sizeof(TypeIn));
        TypeIn4 srcG = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcG + (y + offsetY) * srcPitchG + (x + offsetX) * sizeof(TypeIn));
        TypeIn4 srcB = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcB + (y + offsetY) * srcPitchB + (x + offsetX) * sizeof(TypeIn));

        float3 pix0 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(srcR.x, srcG.x, srcB.x));
        float3 pix1 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(srcR.y, srcG.y, srcB.y));
        float3 pix2 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(srcR.z, srcG.z, srcB.z));
        float3 pix3 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(srcR.w, srcG.w, srcB.w));

        TypeOut4 dstY, dstU, dstV;
        dstY.x = scaleYFloatToPix<TypeOut, out_bit_depth>(pix0.x); dstU.x = scaleUVFloatToPix<TypeOut, out_bit_depth>(pix0.y); dstV.x = scaleUVFloatToPix<TypeOut, out_bit_depth>(pix0.z);
        dstY.y = scaleYFloatToPix<TypeOut, out_bit_depth>(pix1.x); dstU.y = scaleUVFloatToPix<TypeOut, out_bit_depth>(pix1.y); dstV.y = scaleUVFloatToPix<TypeOut, out_bit_depth>(pix1.z);
        dstY.z = scaleYFloatToPix<TypeOut, out_bit_depth>(pix2.x); dstU.z = scaleUVFloatToPix<TypeOut, out_bit_depth>(pix2.y); dstV.z = scaleUVFloatToPix<TypeOut, out_bit_depth>(pix2.z);
        dstY.w = scaleYFloatToPix<TypeOut, out_bit_depth>(pix3.x); dstU.w = scaleUVFloatToPix<TypeOut, out_bit_depth>(pix3.y); dstV.w = scaleUVFloatToPix<TypeOut, out_bit_depth>(pix3.z);

        TypeOut4 *ptrDstY = (TypeOut4 *)(pDstY + y * dstPitchY + x * sizeof(TypeOut));
        TypeOut4 *ptrDstU = (TypeOut4 *)(pDstU + y * dstPitchU + x * sizeof(TypeOut));
        TypeOut4 *ptrDstV = (TypeOut4 *)(pDstV + y * dstPitchV + x * sizeof(TypeOut));

        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptrDstY, dstY);
        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptrDstU, dstU);
        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptrDstV, dstV);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix>
void crop_rgb_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputR = getPlane(pInputFrame, RGY_PLANE_R);
    const auto planeInputG = getPlane(pInputFrame, RGY_PLANE_G);
    const auto planeInputB = getPlane(pInputFrame, RGY_PLANE_B);
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);

    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 4), divCeil(pOutputFrame->height, blockSize.y));
    kernel_crop_rgb_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, aligned, matrix><<<gridSize, blockSize, 0, stream>>>(
        planeOutputY.ptr[0], planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputY.pitch[0], planeOutputU.pitch[0], planeOutputV.pitch[0], planeOutputY.width, planeOutputY.height,
        planeInputR.ptr[0], planeInputG.ptr[0], planeInputB.ptr[0], planeInputR.pitch[0], planeInputG.pitch[0], planeInputB.pitch[0], pCrop->e.left, pCrop->e.up);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix>
void crop_rgb_yuv444_a(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const bool aligned = isAlignedYUV444(pOutputFrame, sizeof(TypeOut) * 4) && isAlignedRGB(pInputFrame, sizeof(TypeIn) * 4) && !cropEnabled(pCrop);
    (aligned) ? crop_rgb_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true, matrix>(pOutputFrame, pInputFrame, pCrop, stream)
                : crop_rgb_yuv444<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false, matrix>(pOutputFrame, pInputFrame, pCrop, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_rgb_yuv444_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_rgb_yuv444_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_rgb_yuv444_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange>
static __device__ void yuv444_2_rgb4(uint8_t *__restrict__ pDst, const uint8_t *__restrict__ pSrcY, const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV) {
    struct __align__(sizeof(TypeOut) * 4) TypeOut4 {
        TypeOut x, y, z, w;
    };

    TypeIn y = *(TypeIn *)pSrcY;
    TypeIn u = *(TypeIn *)pSrcU;
    TypeIn v = *(TypeIn *)pSrcV;
    float3 rgb = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(y,u,v));

    TypeOut4 out;
    out.x = (TypeOut)(scaleRGBFloatToPix<TypeOut, out_bit_depth>(rgb.x) + 0.5f);
    out.y = (TypeOut)(scaleRGBFloatToPix<TypeOut, out_bit_depth>(rgb.y) + 0.5f);
    out.z = (TypeOut)(scaleRGBFloatToPix<TypeOut, out_bit_depth>(rgb.z) + 0.5f);
    out.w = 255 << (out_bit_depth - 8);

    TypeOut4 *ptr_dst = (TypeOut4 *)(pDst);
    ptr_dst[0] = out;
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange>
__global__ void kernel_crop_yuv444_rgb4(uint8_t *__restrict__ pDst,
    const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcY, const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV,
    const int srcPitchY, const int srcPitchU, const int srcPitchV, const int offsetX, const int offsetY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; //スレッドはpixel数分立てる
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < dstWidth && y < dstHeight) {
        const int isrc = (x + offsetX) * sizeof(TypeIn);
        const int srcRow = y + offsetY;
        const int idst = y * dstPitch + x * 4 * sizeof(TypeOut);
        yuv444_2_rgb4<TypeOut, out_bit_depth, TypeIn, in_bit_depth, matrix, fullRange>(pDst + idst,
            pSrcY + srcRow * srcPitchY + isrc, pSrcU + srcRow * srcPitchU + isrc, pSrcV + srcRow * srcPitchV + isrc);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange>
void crop_yuv444_rgb4(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x), divCeil(pOutputFrame->height, blockSize.y));
    auto planeInputY = getPlane(pInputFrame, RGY_PLANE_Y);
    auto planeInputU = getPlane(pInputFrame, RGY_PLANE_U);
    auto planeInputV = getPlane(pInputFrame, RGY_PLANE_V);
    kernel_crop_yuv444_rgb4<TypeOut, out_bit_depth, TypeIn, in_bit_depth, matrix, fullRange> << <gridSize, blockSize, 0, stream >> > (
        pOutputFrame->ptr[0], pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height,
        planeInputY.ptr[0], planeInputU.ptr[0], planeInputV.ptr[0], planeInputY.pitch[0], planeInputU.pitch[0], planeInputV.pitch[0], pCrop->e.left, pCrop->e.up);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool fullRange = false>
void crop_yuv444_rgb4(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_yuv444_rgb4<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_yuv444_rgb4<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_yuv444_rgb4<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix>
__global__ void kernel_crop_yuv444_rgb(
    uint8_t *__restrict__ pDstR, uint8_t *__restrict__ pDstG, uint8_t *__restrict__ pDstB,
    const int dstPitchR, const int dstPitchG, const int dstPitchB, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcY, const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV,
    const int srcPitchY, const int srcPitchU, const int srcPitchV, const int offsetX, const int offsetY) {
    const int PIX_PER_THREAD = 4;
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * PIX_PER_THREAD; //4pixel分ロードする
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    struct __align__(sizeof(TypeIn) * 4) TypeIn4 {
        TypeIn x, y, z, w;
    };
    struct __align__(sizeof(TypeOut) * 4) TypeOut4 {
        TypeOut x, y, z, w;
    };
    // Allow the tail thread to write through pitch padding so the last valid pixels are not left stale.
    if (x < dstWidth && y < dstHeight) {
        TypeIn4 srcY = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcY + (y + offsetY) * srcPitchY + (x + offsetX) * sizeof(TypeIn));
        TypeIn4 srcU = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcU + (y + offsetY) * srcPitchU + (x + offsetX) * sizeof(TypeIn));
        TypeIn4 srcV = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcV + (y + offsetY) * srcPitchV + (x + offsetX) * sizeof(TypeIn));

        float3 pix0 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth>(srcY.x, srcU.x, srcV.x));
        float3 pix1 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth>(srcY.y, srcU.y, srcV.y));
        float3 pix2 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth>(srcY.z, srcU.z, srcV.z));
        float3 pix3 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth>(srcY.w, srcU.w, srcV.w));

        TypeOut4 dstR, dstG, dstB;
        dstR.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix0.x); dstG.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix0.y); dstB.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix0.z);
        dstR.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix1.x); dstG.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix1.y); dstB.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix1.z);
        dstR.z = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix2.x); dstG.z = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix2.y); dstB.z = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix2.z);
        dstR.w = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix3.x); dstG.w = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix3.y); dstB.w = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix3.z);

        TypeOut4 *ptrDstR = (TypeOut4 *)(pDstR + y * dstPitchR + x * sizeof(TypeOut));
        TypeOut4 *ptrDstG = (TypeOut4 *)(pDstG + y * dstPitchG + x * sizeof(TypeOut));
        TypeOut4 *ptrDstB = (TypeOut4 *)(pDstB + y * dstPitchB + x * sizeof(TypeOut));

        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptrDstR, dstR);
        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptrDstG, dstG);
        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptrDstB, dstB);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix>
void crop_yuv444_rgb(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputY = getPlane(pInputFrame, RGY_PLANE_Y);
    const auto planeInputU = getPlane(pInputFrame, RGY_PLANE_U);
    const auto planeInputV = getPlane(pInputFrame, RGY_PLANE_V);
    auto planeOutputR = getPlane(pOutputFrame, RGY_PLANE_R);
    auto planeOutputG = getPlane(pOutputFrame, RGY_PLANE_G);
    auto planeOutputB = getPlane(pOutputFrame, RGY_PLANE_B);

    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 4), divCeil(pOutputFrame->height, blockSize.y));
    kernel_crop_yuv444_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, aligned, matrix> << <gridSize, blockSize, 0, stream >> > (
        planeOutputR.ptr[0], planeOutputG.ptr[0], planeOutputB.ptr[0], planeOutputR.pitch[0], planeOutputG.pitch[0], planeOutputB.pitch[0], planeOutputR.width, planeOutputR.height,
        planeInputY.ptr[0], planeInputU.ptr[0], planeInputV.ptr[0], planeInputY.pitch[0], planeInputU.pitch[0], planeInputV.pitch[0],
        pCrop->e.left, pCrop->e.up);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix>
void crop_yuv444_rgb_a(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const bool aligned = isAlignedRGB(pOutputFrame, sizeof(TypeOut) * 4) && isAlignedYUV444(pInputFrame, sizeof(TypeIn) * 4) && !cropEnabled(pCrop);
    (aligned) ? crop_yuv444_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true, matrix>(pOutputFrame, pInputFrame, pCrop, stream)
                : crop_yuv444_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false, matrix>(pOutputFrame, pInputFrame, pCrop, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_yuv444_rgb(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_yuv444_rgb_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_yuv444_rgb_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_yuv444_rgb_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeIn, int in_bit_depth, CspMatrix matrix>
static __device__ float3 rgb3_2_yuv(const TypeIn *ptr) {
    float3 rgb = make_float_rgb3<TypeIn, in_bit_depth>(ptr[0], ptr[1], ptr[2]);
    return rgb_2_yuv<matrix>(rgb);
}

// インタレのRGB→420で、色差行cyの色差を同じフィールドの2行(左の列)から作る。重みは444→420と同じで、
// 上フィールドは3:1、下フィールドは1:3。pR/pG/pBは各成分の先頭で、packedの場合も成分ごとの位置を渡す。
// xByteは読み出す画素の行内の位置、heightは出力の輝度の高さ。戻り値のy,zがU,V。
template<typename TypeIn, int in_bit_depth, CspMatrix matrix>
static __device__ float3 rgb_field_chroma(const uint8_t *pR, const uint8_t *pG, const uint8_t *pB,
    const int pitchR, const int pitchG, const int pitchB, const int xByte, const int cy, const int height, const int offsetY) {
    const int first = ((cy >> 1) << 2) + (cy & 1);
    const int second = (first + 2 < height) ? first + 2 : first;
    const float weight = (cy & 1) ? 1.0f : 3.0f;
    const auto toYUV = [&](const int y) {
        const int row = y + offsetY;
        return rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(
            *(const TypeIn *)(pR + row * pitchR + xByte),
            *(const TypeIn *)(pG + row * pitchG + xByte),
            *(const TypeIn *)(pB + row * pitchB + xByte)));
    };
    const float3 a = toYUV(first);
    const float3 b = toYUV(second);
    return make_float3(0.0f, (a.y * weight + b.y * (4.0f - weight)) * 0.25f, (a.z * weight + b.z * (4.0f - weight)) * 0.25f);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix>
__global__ void kernel_crop_rgb3_yv12(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV,
    const int dstPitchY, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY, const bool interlaced) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; //スレッドはpixel数/2
    int y = blockIdx.y * blockDim.y + threadIdx.y; //スレッドはpixel数/2
    if (x * 2 < dstWidth && y * 2 < dstHeight) {
        // 入力は直接読む。4要素単位でまとめて読むと、左cropが4の倍数でないときにアライメント違反になり、
        // 出力幅の端数がある場合は読み込みを担当するスレッドが欠けて値が壊れる。
        const uint8_t *pSrc0 = pSrc + (y * 2 + 0 + offsetY) * srcPitch + (x * 2 + offsetX) * 3 * sizeof(TypeIn);
        const uint8_t *pSrc1 = pSrc0 + srcPitch;
        float3 yuv00 = rgb3_2_yuv<TypeIn, in_bit_depth, matrix>((const TypeIn *)pSrc0);
        float3 yuv01 = rgb3_2_yuv<TypeIn, in_bit_depth, matrix>((const TypeIn *)pSrc0 + 3);
        float3 yuv10 = rgb3_2_yuv<TypeIn, in_bit_depth, matrix>((const TypeIn *)pSrc1);
        float3 yuv11 = rgb3_2_yuv<TypeIn, in_bit_depth, matrix>((const TypeIn *)pSrc1 + 3);

        float chromaU = (yuv00.y + yuv01.y + yuv10.y + yuv11.y) * 0.25f;
        float chromaV = (yuv00.z + yuv01.z + yuv10.z + yuv11.z) * 0.25f;
        if (interlaced) {
            const float3 chroma = rgb_field_chroma<TypeIn, in_bit_depth, matrix>(pSrc, pSrc + sizeof(TypeIn), pSrc + 2 * sizeof(TypeIn),
                srcPitch, srcPitch, srcPitch, (x * 2 + offsetX) * 3 * sizeof(TypeIn), y, dstHeight, offsetY);
            chromaU = chroma.y;
            chromaV = chroma.z;
        }
        TypeOut *ptr_dst_y00 = (TypeOut *)(pDstY + ((y * 2 + 0) * dstPitchY) + (x * 2 + 0) * sizeof(TypeOut));
        TypeOut *ptr_dst_y01 = (TypeOut *)(pDstY + ((y * 2 + 0) * dstPitchY) + (x * 2 + 1) * sizeof(TypeOut));
        TypeOut *ptr_dst_y10 = (TypeOut *)(pDstY + ((y * 2 + 1) * dstPitchY) + (x * 2 + 0) * sizeof(TypeOut));
        TypeOut *ptr_dst_y11 = (TypeOut *)(pDstY + ((y * 2 + 1) * dstPitchY) + (x * 2 + 1) * sizeof(TypeOut));
        TypeOut *ptr_dst_u = (TypeOut *)(pDstU + y * dstPitchU + x * sizeof(TypeOut));
        TypeOut *ptr_dst_v = (TypeOut *)(pDstV + y * dstPitchV + x * sizeof(TypeOut));
        ptr_dst_y00[0] = scaleYFloatToPix<TypeOut, out_bit_depth>(yuv00.x);
        ptr_dst_y01[0] = scaleYFloatToPix<TypeOut, out_bit_depth>(yuv01.x);
        ptr_dst_y10[0] = scaleYFloatToPix<TypeOut, out_bit_depth>(yuv10.x);
        ptr_dst_y11[0] = scaleYFloatToPix<TypeOut, out_bit_depth>(yuv11.x);
        ptr_dst_u[0]   = scaleUVFloatToPix<TypeOut, out_bit_depth>(chromaU);
        ptr_dst_v[0]   = scaleUVFloatToPix<TypeOut, out_bit_depth>(chromaV);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix>
void crop_rgb3_yv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width / 2, blockSize.x), divCeil(pOutputFrame->height / 2, blockSize.y));
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
    kernel_crop_rgb3_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, matrix><<<gridSize, blockSize, 0, stream>>>(
        planeOutputY.ptr[0], planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputY.pitch[0], planeOutputU.pitch[0], planeOutputV.pitch[0], pOutputFrame->width, pOutputFrame->height,
        pInputFrame->ptr[0], pInputFrame->pitch[0], pCrop->e.left, pCrop->e.up, interlaced(*pInputFrame));
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb3_yv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_rgb3_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_rgb3_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_rgb3_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix>
__global__ void kernel_crop_rgb3_nv12(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstC,
    const int dstPitchY, const int dstPitchC, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY, const bool interlaced) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; //スレッドはpixel数/2
    int y = blockIdx.y * blockDim.y + threadIdx.y; //スレッドはpixel数/2
    if (x * 2 < dstWidth && y * 2 < dstHeight) {
        // 入力は直接読む。4要素単位でまとめて読むと、左cropが4の倍数でないときにアライメント違反になり、
        // 出力幅の端数がある場合は読み込みを担当するスレッドが欠けて値が壊れる。
        const uint8_t *pSrc0 = pSrc + (y * 2 + 0 + offsetY) * srcPitch + (x * 2 + offsetX) * 3 * sizeof(TypeIn);
        const uint8_t *pSrc1 = pSrc0 + srcPitch;
        float3 yuv00 = rgb3_2_yuv<TypeIn, in_bit_depth, matrix>((const TypeIn *)pSrc0);
        float3 yuv01 = rgb3_2_yuv<TypeIn, in_bit_depth, matrix>((const TypeIn *)pSrc0 + 3);
        float3 yuv10 = rgb3_2_yuv<TypeIn, in_bit_depth, matrix>((const TypeIn *)pSrc1);
        float3 yuv11 = rgb3_2_yuv<TypeIn, in_bit_depth, matrix>((const TypeIn *)pSrc1 + 3);

        float chromaU = (yuv00.y + yuv01.y + yuv10.y + yuv11.y) * 0.25f;
        float chromaV = (yuv00.z + yuv01.z + yuv10.z + yuv11.z) * 0.25f;
        if (interlaced) {
            const float3 chroma = rgb_field_chroma<TypeIn, in_bit_depth, matrix>(pSrc, pSrc + sizeof(TypeIn), pSrc + 2 * sizeof(TypeIn),
                srcPitch, srcPitch, srcPitch, (x * 2 + offsetX) * 3 * sizeof(TypeIn), y, dstHeight, offsetY);
            chromaU = chroma.y;
            chromaV = chroma.z;
        }
        TypeOut *ptr_dst_y00 = (TypeOut *)(pDstY + ((y * 2 + 0) * dstPitchY) + (x * 2 + 0) * sizeof(TypeOut));
        TypeOut *ptr_dst_y01 = (TypeOut *)(pDstY + ((y * 2 + 0) * dstPitchY) + (x * 2 + 1) * sizeof(TypeOut));
        TypeOut *ptr_dst_y10 = (TypeOut *)(pDstY + ((y * 2 + 1) * dstPitchY) + (x * 2 + 0) * sizeof(TypeOut));
        TypeOut *ptr_dst_y11 = (TypeOut *)(pDstY + ((y * 2 + 1) * dstPitchY) + (x * 2 + 1) * sizeof(TypeOut));
        TypeOut *ptr_dst_c = (TypeOut *)(pDstC + y * dstPitchC + x * 2 * sizeof(TypeOut));
        ptr_dst_y00[0] = scaleYFloatToPix<TypeOut, out_bit_depth>(yuv00.x);
        ptr_dst_y01[0] = scaleYFloatToPix<TypeOut, out_bit_depth>(yuv01.x);
        ptr_dst_y10[0] = scaleYFloatToPix<TypeOut, out_bit_depth>(yuv10.x);
        ptr_dst_y11[0] = scaleYFloatToPix<TypeOut, out_bit_depth>(yuv11.x);
        ptr_dst_c[0]   = scaleUVFloatToPix<TypeOut, out_bit_depth>(chromaU);
        ptr_dst_c[1]   = scaleUVFloatToPix<TypeOut, out_bit_depth>(chromaV);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix>
void crop_rgb3_nv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width / 2, blockSize.x), divCeil(pOutputFrame->height / 2, blockSize.y));
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeOutputC = getPlane(pOutputFrame, RGY_PLANE_C);
    kernel_crop_rgb3_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, matrix><<<gridSize, blockSize, 0, stream>>>(
        planeOutputY.ptr[0], planeOutputC.ptr[0], planeOutputY.pitch[0], planeOutputC.pitch[0], pOutputFrame->width, pOutputFrame->height,
        pInputFrame->ptr[0], pInputFrame->pitch[0], pCrop->e.left, pCrop->e.up, interlaced(*pInputFrame));
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb3_nv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_rgb3_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_rgb3_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_rgb3_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeIn, int in_bit_depth, CspMatrix matrix>
static __device__ float3 rgb4_2_yuv(const TypeIn *ptr) {
    struct __align__(sizeof(TypeIn) * 4) TypeIn4 {
        TypeIn x, y, z, w;
    };
    TypeIn4 input = *(TypeIn4 *)ptr;
    float3 rgb = make_float_rgb3<TypeIn, in_bit_depth>(input.x, input.y, input.z);
    return rgb_2_yuv<matrix>(rgb);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange>
__global__ void kernel_crop_rgb4_yv12(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV,
    const int dstPitchY, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY, const bool interlaced) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; //スレッドはpixel数/2
    int y = blockIdx.y * blockDim.y + threadIdx.y; //スレッドはpixel数/2
    if (x * 2 < dstWidth && y * 2 < dstHeight) {
        float3 yuv00 = rgb4_2_yuv<TypeIn, in_bit_depth, matrix>(pSrc + (y * 2 + 0 + offsetY) * srcPitch + (x * 2 + 0 + offsetX) * 4 * sizeof(TypeIn));
        float3 yuv01 = rgb4_2_yuv<TypeIn, in_bit_depth, matrix>(pSrc + (y * 2 + 0 + offsetY) * srcPitch + (x * 2 + 1 + offsetX) * 4 * sizeof(TypeIn));
        float3 yuv10 = rgb4_2_yuv<TypeIn, in_bit_depth, matrix>(pSrc + (y * 2 + 1 + offsetY) * srcPitch + (x * 2 + 0 + offsetX) * 4 * sizeof(TypeIn));
        float3 yuv11 = rgb4_2_yuv<TypeIn, in_bit_depth, matrix>(pSrc + (y * 2 + 1 + offsetY) * srcPitch + (x * 2 + 1 + offsetX) * 4 * sizeof(TypeIn));

        float chromaU = (yuv00.y + yuv01.y + yuv10.y + yuv11.y) * 0.25f;
        float chromaV = (yuv00.z + yuv01.z + yuv10.z + yuv11.z) * 0.25f;
        if (interlaced) {
            const float3 chroma = rgb_field_chroma<TypeIn, in_bit_depth, matrix>(pSrc, pSrc + sizeof(TypeIn), pSrc + 2 * sizeof(TypeIn),
                srcPitch, srcPitch, srcPitch, (x * 2 + offsetX) * 4 * sizeof(TypeIn), y, dstHeight, offsetY);
            chromaU = chroma.y;
            chromaV = chroma.z;
        }
        TypeOut *ptr_dst_y00 = (TypeOut *)(pDstY + ((y * 2 + 0) * dstPitchY) + (x * 2 + 0) * sizeof(TypeOut));
        TypeOut *ptr_dst_y01 = (TypeOut *)(pDstY + ((y * 2 + 0) * dstPitchY) + (x * 2 + 1) * sizeof(TypeOut));
        TypeOut *ptr_dst_y10 = (TypeOut *)(pDstY + ((y * 2 + 1) * dstPitchY) + (x * 2 + 0) * sizeof(TypeOut));
        TypeOut *ptr_dst_y11 = (TypeOut *)(pDstY + ((y * 2 + 1) * dstPitchY) + (x * 2 + 1) * sizeof(TypeOut));
        TypeOut *ptr_dst_u = (TypeOut *)(pDstU + y * dstPitchU + x * sizeof(TypeOut));
        TypeOut *ptr_dst_v = (TypeOut *)(pDstV + y * dstPitchV + x * sizeof(TypeOut));
        ptr_dst_y00[0] = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv00.x);
        ptr_dst_y01[0] = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv01.x);
        ptr_dst_y10[0] = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv10.x);
        ptr_dst_y11[0] = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv11.x);
        ptr_dst_u[0]   = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaU);
        ptr_dst_v[0]   = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaV);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange>
void crop_rgb4_yv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width / 2, blockSize.x), divCeil(pOutputFrame->height / 2, blockSize.y));
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
    kernel_crop_rgb4_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, matrix, fullRange><<<gridSize, blockSize, 0, stream>>>(
        planeOutputY.ptr[0], planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputY.pitch[0], planeOutputU.pitch[0], planeOutputV.pitch[0], pOutputFrame->width, pOutputFrame->height,
        pInputFrame->ptr[0], pInputFrame->pitch[0], pCrop->e.left, pCrop->e.up, interlaced(*pInputFrame));
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool fullRange = false>
void crop_rgb4_yv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_rgb4_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_rgb4_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_rgb4_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange>
__global__ void kernel_crop_rgb4_nv12(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstC,
    const int dstPitchY, const int dstPitchC, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY, const bool interlaced) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; //スレッドはpixel数/2
    int y = blockIdx.y * blockDim.y + threadIdx.y; //スレッドはpixel数/2
    if (x * 2 < dstWidth && y * 2 < dstHeight) {
        float3 yuv00 = rgb4_2_yuv<TypeIn, in_bit_depth, matrix>(pSrc + (y * 2 + 0 + offsetY) * srcPitch + (x * 2 + 0 + offsetX) * 4 * sizeof(TypeIn));
        float3 yuv01 = rgb4_2_yuv<TypeIn, in_bit_depth, matrix>(pSrc + (y * 2 + 0 + offsetY) * srcPitch + (x * 2 + 1 + offsetX) * 4 * sizeof(TypeIn));
        float3 yuv10 = rgb4_2_yuv<TypeIn, in_bit_depth, matrix>(pSrc + (y * 2 + 1 + offsetY) * srcPitch + (x * 2 + 0 + offsetX) * 4 * sizeof(TypeIn));
        float3 yuv11 = rgb4_2_yuv<TypeIn, in_bit_depth, matrix>(pSrc + (y * 2 + 1 + offsetY) * srcPitch + (x * 2 + 1 + offsetX) * 4 * sizeof(TypeIn));

        float chromaU = (yuv00.y + yuv01.y + yuv10.y + yuv11.y) * 0.25f;
        float chromaV = (yuv00.z + yuv01.z + yuv10.z + yuv11.z) * 0.25f;
        if (interlaced) {
            const float3 chroma = rgb_field_chroma<TypeIn, in_bit_depth, matrix>(pSrc, pSrc + sizeof(TypeIn), pSrc + 2 * sizeof(TypeIn),
                srcPitch, srcPitch, srcPitch, (x * 2 + offsetX) * 4 * sizeof(TypeIn), y, dstHeight, offsetY);
            chromaU = chroma.y;
            chromaV = chroma.z;
        }
        TypeOut *ptr_dst_y00 = (TypeOut *)(pDstY + ((y * 2 + 0) * dstPitchY) + (x * 2 + 0) * sizeof(TypeOut));
        TypeOut *ptr_dst_y01 = (TypeOut *)(pDstY + ((y * 2 + 0) * dstPitchY) + (x * 2 + 1) * sizeof(TypeOut));
        TypeOut *ptr_dst_y10 = (TypeOut *)(pDstY + ((y * 2 + 1) * dstPitchY) + (x * 2 + 0) * sizeof(TypeOut));
        TypeOut *ptr_dst_y11 = (TypeOut *)(pDstY + ((y * 2 + 1) * dstPitchY) + (x * 2 + 1) * sizeof(TypeOut));
        TypeOut *ptr_dst_c = (TypeOut *)(pDstC + y * dstPitchC + x * 2 * sizeof(TypeOut));
        ptr_dst_y00[0] = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv00.x);
        ptr_dst_y01[0] = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv01.x);
        ptr_dst_y10[0] = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv10.x);
        ptr_dst_y11[0] = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv11.x);
        ptr_dst_c[0]   = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaU);
        ptr_dst_c[1]   = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaV);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange>
void crop_rgb4_nv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width / 2, blockSize.x), divCeil(pOutputFrame->height / 2, blockSize.y));
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeOutputC = getPlane(pOutputFrame, RGY_PLANE_C);
    kernel_crop_rgb4_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, matrix, fullRange><<<gridSize, blockSize, 0, stream>>>(
        planeOutputY.ptr[0], planeOutputC.ptr[0], planeOutputY.pitch[0], planeOutputC.pitch[0], pOutputFrame->width, pOutputFrame->height,
        pInputFrame->ptr[0], pInputFrame->pitch[0], pCrop->e.left, pCrop->e.up, interlaced(*pInputFrame));
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool fullRange = false>
void crop_rgb4_nv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_rgb4_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_rgb4_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_rgb4_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix, bool fullRange = false>
__global__ void kernel_crop_rgb_yv12(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV,
    const int dstPitchY, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcR, const uint8_t *__restrict__ pSrcG, const uint8_t *__restrict__ pSrcB,
    const int srcPitchR, const int srcPitchG, const int srcPitchB, const int offsetX, const int offsetY, const bool interlaced) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; //スレッドはpixel数/4
    int y = blockIdx.y * blockDim.y + threadIdx.y; //スレッドはpixel数/2
    struct __align__(sizeof(TypeIn) * 4) TypeIn4 {
        TypeIn x, y, z, w;
    };
    struct __align__(sizeof(TypeOut) * 4) TypeOut4 {
        TypeOut x, y, z, w;
    };
    struct __align__(sizeof(TypeOut) * 2) TypeOut2 {
        TypeOut x, y;
    };
    if (((x*4 + 3) & ~3) < dstWidth && y * 2 < dstHeight) {
        TypeIn4 r_x0123_y0 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcR + (y * 2 + 0 + offsetY) * srcPitchR + (x * 4 + offsetX) * sizeof(TypeIn));
        TypeIn4 r_x0123_y1 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcR + (y * 2 + 1 + offsetY) * srcPitchR + (x * 4 + offsetX) * sizeof(TypeIn));
        TypeIn4 g_x0123_y0 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcG + (y * 2 + 0 + offsetY) * srcPitchG + (x * 4 + offsetX) * sizeof(TypeIn));
        TypeIn4 g_x0123_y1 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcG + (y * 2 + 1 + offsetY) * srcPitchG + (x * 4 + offsetX) * sizeof(TypeIn));
        TypeIn4 b_x0123_y0 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcB + (y * 2 + 0 + offsetY) * srcPitchB + (x * 4 + offsetX) * sizeof(TypeIn));
        TypeIn4 b_x0123_y1 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcB + (y * 2 + 1 + offsetY) * srcPitchB + (x * 4 + offsetX) * sizeof(TypeIn));

        float3 yuv_x0_y0 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y0.x, g_x0123_y0.x, b_x0123_y0.x));
        float3 yuv_x1_y0 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y0.y, g_x0123_y0.y, b_x0123_y0.y));
        float3 yuv_x2_y0 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y0.z, g_x0123_y0.z, b_x0123_y0.z));
        float3 yuv_x3_y0 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y0.w, g_x0123_y0.w, b_x0123_y0.w));
        float3 yuv_x0_y1 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y1.x, g_x0123_y1.x, b_x0123_y1.x));
        float3 yuv_x1_y1 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y1.y, g_x0123_y1.y, b_x0123_y1.y));
        float3 yuv_x2_y1 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y1.z, g_x0123_y1.z, b_x0123_y1.z));
        float3 yuv_x3_y1 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y1.w, g_x0123_y1.w, b_x0123_y1.w));

        float chromaU0 = (yuv_x0_y0.y + yuv_x1_y0.y + yuv_x0_y1.y + yuv_x1_y1.y) * 0.25f;
        float chromaV0 = (yuv_x0_y0.z + yuv_x1_y0.z + yuv_x0_y1.z + yuv_x1_y1.z) * 0.25f;
        float chromaU1 = (yuv_x2_y0.y + yuv_x3_y0.y + yuv_x2_y1.y + yuv_x3_y1.y) * 0.25f;
        float chromaV1 = (yuv_x2_y0.z + yuv_x3_y0.z + yuv_x2_y1.z + yuv_x3_y1.z) * 0.25f;
        if (interlaced) {
            const int xByte = (x * 4 + offsetX) * sizeof(TypeIn);
            const float3 chroma0 = rgb_field_chroma<TypeIn, in_bit_depth, matrix>(pSrcR, pSrcG, pSrcB,
                srcPitchR, srcPitchG, srcPitchB, xByte, y, dstHeight, offsetY);
            const float3 chroma1 = rgb_field_chroma<TypeIn, in_bit_depth, matrix>(pSrcR, pSrcG, pSrcB,
                srcPitchR, srcPitchG, srcPitchB, xByte + 2 * sizeof(TypeIn), y, dstHeight, offsetY);
            chromaU0 = chroma0.y; chromaV0 = chroma0.z;
            chromaU1 = chroma1.y; chromaV1 = chroma1.z;
        }
        TypeOut4 *ptr_dst_y0 = (TypeOut4 *)(pDstY + ((y * 2 + 0) * dstPitchY) + x * 4 * sizeof(TypeOut));
        TypeOut4 *ptr_dst_y1 = (TypeOut4 *)(pDstY + ((y * 2 + 1) * dstPitchY) + x * 4 * sizeof(TypeOut));
        TypeOut4 dstY0, dstY1;
        dstY0.x = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x0_y0.x); dstY1.x = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x0_y1.x);
        dstY0.y = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x1_y0.x); dstY1.y = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x1_y1.x);
        dstY0.z = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x2_y0.x); dstY1.z = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x2_y1.x);
        dstY0.w = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x3_y0.x); dstY1.w = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x3_y1.x);
        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptr_dst_y0, dstY0);
        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptr_dst_y1, dstY1);

        TypeOut2 *ptr_dst_u = (TypeOut2 *)(pDstU + y * dstPitchU + x * 2 * sizeof(TypeOut));
        TypeOut2 *ptr_dst_v = (TypeOut2 *)(pDstV + y * dstPitchV + x * 2 * sizeof(TypeOut));
        TypeOut2 dstU, dstV;
        dstU.x = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaU0);
        dstU.y = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaU1);
        dstV.x = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaV0);
        dstV.y = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaV1);
        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptr_dst_u, dstU);
        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptr_dst_v, dstV);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix, bool fullRange = false>
void crop_rgb_yv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputR = getPlane(pInputFrame, RGY_PLANE_R);
    const auto planeInputG = getPlane(pInputFrame, RGY_PLANE_G);
    const auto planeInputB = getPlane(pInputFrame, RGY_PLANE_B);
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 4), divCeil(pOutputFrame->height, blockSize.y * 2));
    kernel_crop_rgb_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, aligned, matrix, fullRange><<<gridSize, blockSize, 0, stream >>>(
        planeOutputY.ptr[0], planeOutputU.ptr[0], planeOutputV.ptr[0], planeOutputY.pitch[0], planeOutputU.pitch[0], planeOutputV.pitch[0], planeOutputY.width, planeOutputY.height,
        planeInputR.ptr[0], planeInputG.ptr[0], planeInputB.ptr[0], planeInputR.pitch[0], planeInputG.pitch[0], planeInputB.pitch[0], pCrop->e.left, pCrop->e.up, interlaced(*pInputFrame));
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange = false>
void crop_rgb_yv12_a(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const bool aligned = isAlignedYV12(pOutputFrame, sizeof(TypeOut) * 4) && isAlignedRGB(pInputFrame, sizeof(TypeIn) * 4) && !cropEnabled(pCrop);
    (aligned) ? crop_rgb_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true, matrix, fullRange>(pOutputFrame, pInputFrame, pCrop, stream)
                : crop_rgb_yv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false, matrix, fullRange>(pOutputFrame, pInputFrame, pCrop, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool fullRange = false>
void crop_rgb_yv12_range(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_rgb_yv12_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_rgb_yv12_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_rgb_yv12_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb_yv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    crop_rgb_yv12_range<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false>(pOutputFrame, pInputFrame, pCrop, matrix, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb_yv12_full(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    crop_rgb_yv12_range<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true>(pOutputFrame, pInputFrame, pCrop, matrix, stream);
}

// 420の色差をRGBへの変換で使う値を読む。lumaYは入力フレーム上の輝度の行。縦はQSVEnc版と同じ重みで補間する。
// progressiveは近い方の色差行と遠い方の色差行を3:1で混ぜる。
// インタレは同じフィールドの色差行(2行おき)だけを7:1か5:3で混ぜる。
// 2行ずつをまとめて1つの色差行にすると、別のフィールドの色が混ざる。
// cyMin/cyMaxはcrop後の色差の範囲で、その外は端の行を複製する。
// 入力フレーム上の行で求めるので、cropの上端が4の倍数でなくてもフィールドは入れ替わらない。
template<typename TypeIn>
__device__ __forceinline__ TypeIn load_chroma420_row(const uint8_t *pSrc, const int srcPitch, const int xByte,
    const int lumaY, const int cyMin, const int cyMax, const bool interlaced) {
    int line, other, curWeight; // curWeightは8分のlineの重み
    if (interlaced) {
        line = ((lumaY >> 2) << 1) + (lumaY & 1);
        if (line < cyMin) line = min(line + 2, cyMax);
        if (line > cyMax) line = max(line - 2, cyMin);
        const int phase = lumaY & 3;
        // 4行周期の前半は前の色差行、後半は次の色差行と混ぜる。
        other = (phase < 2) ? line - 2 : line + 2;
        curWeight = (phase == 0 || phase == 3) ? 7 : 5;
    } else {
        line = lumaY >> 1;
        other = (lumaY & 1) ? line + 1 : line - 1;
        curWeight = 6; // 3:1
    }
    if (other < cyMin || other > cyMax) other = line;
    const int cur = *(const TypeIn *)(pSrc + line  * srcPitch + xByte);
    const int oth = *(const TypeIn *)(pSrc + other * srcPitch + xByte);
    return (TypeIn)((cur * curWeight + oth * (8 - curWeight) + 4) >> 3);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix, bool fullRange = false>
__global__ void kernel_crop_yv12_rgb(
    uint8_t *__restrict__ pDstR, uint8_t *__restrict__ pDstG, uint8_t *__restrict__ pDstB,
    const int dstPitchR, const int dstPitchG, const int dstPitchB, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcY, const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV,
    const int srcPitchY, const int srcPitchU, const int srcPitchV, const int offsetX, const int offsetY, const bool interlaced) {
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2; //2pixel分ロードする
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2; //2pixel分ロードする
    struct __align__(sizeof(TypeIn) * 2) TypeIn2 {
        TypeIn x, y;
    };
    struct __align__(sizeof(TypeOut) * 2) TypeOut2 {
        TypeOut x, y;
    };
    if (x < dstWidth && y < dstHeight) {
        const int srcX = x + offsetX; //入力側の位置はcrop位置を足して求める
        const int srcY = y + offsetY;
        TypeIn2 srcY0 = kernel_crop_load2<TypeIn, TypeIn2, aligned>(pSrcY + (srcY+0) * srcPitchY + srcX * sizeof(TypeIn));
        TypeIn2 srcY1 = kernel_crop_load2<TypeIn, TypeIn2, aligned>(pSrcY + (srcY+1) * srcPitchY + srcX * sizeof(TypeIn));

        TypeIn srcY00 = srcY0.x;
        TypeIn srcY01 = srcY0.y;
        TypeIn srcY10 = srcY1.x;
        TypeIn srcY11 = srcY1.y;

        const int cyMin = offsetY >> 1;
        const int cyMax = (offsetY + dstHeight - 1) >> 1;
        const int chromaX = (srcX >> 1) * (sizeof(TypeIn));
        const bool hasNext = x + 2 < dstWidth;
        TypeIn srcU00[2], srcV00[2], srcU001[2], srcV001[2]; //添字は輝度の行
        for (int i = 0; i < 2; i++) {
            srcU00[i] = load_chroma420_row<TypeIn>(pSrcU, srcPitchU, chromaX, srcY + i, cyMin, cyMax, interlaced);
            srcV00[i] = load_chroma420_row<TypeIn>(pSrcV, srcPitchV, chromaX, srcY + i, cyMin, cyMax, interlaced);
            const TypeIn srcU01 = hasNext ? load_chroma420_row<TypeIn>(pSrcU, srcPitchU, chromaX + (sizeof(TypeIn)), srcY + i, cyMin, cyMax, interlaced) : srcU00[i];
            const TypeIn srcV01 = hasNext ? load_chroma420_row<TypeIn>(pSrcV, srcPitchV, chromaX + (sizeof(TypeIn)), srcY + i, cyMin, cyMax, interlaced) : srcV00[i];
            srcU001[i] = (out_bit_depth == 32) ? srcU00[i] : (TypeIn)((srcU00[i] + srcU01 + 1) >> 1);
            srcV001[i] = (out_bit_depth == 32) ? srcV00[i] : (TypeIn)((srcV00[i] + srcV01 + 1) >> 1);
        }

        float3 pix00 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY00, srcU00[0],  srcV00[0]));
        float3 pix01 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY01, srcU001[0], srcV001[0]));
        float3 pix10 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY10, srcU00[1],  srcV00[1]));
        float3 pix11 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY11, srcU001[1], srcV001[1]));

        TypeOut2 dstR0, dstR1, dstG0, dstG1, dstB0, dstB1;
        dstR0.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix00.x); dstG0.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix00.y); dstB0.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix00.z);
        dstR0.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix01.x); dstG0.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix01.y); dstB0.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix01.z);
        dstR1.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix10.x); dstG1.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix10.y); dstB1.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix10.z);
        dstR1.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix11.x); dstG1.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix11.y); dstB1.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix11.z);

        TypeOut2 *ptrDstR = (TypeOut2 *)(pDstR + y * dstPitchR + x * sizeof(TypeOut));
        TypeOut2 *ptrDstG = (TypeOut2 *)(pDstG + y * dstPitchG + x * sizeof(TypeOut));
        TypeOut2 *ptrDstB = (TypeOut2 *)(pDstB + y * dstPitchB + x * sizeof(TypeOut));

        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstR, dstR0);
        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstG, dstG0);
        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstB, dstB0);

        ptrDstR = (TypeOut2 *)(pDstR + (y+1) * dstPitchR + x * sizeof(TypeOut));
        ptrDstG = (TypeOut2 *)(pDstG + (y+1) * dstPitchG + x * sizeof(TypeOut));
        ptrDstB = (TypeOut2 *)(pDstB + (y+1) * dstPitchB + x * sizeof(TypeOut));

        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstR, dstR1);
        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstG, dstG1);
        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstB, dstB1);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix, bool fullRange = false>
void crop_yv12_rgb(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputY = getPlane(pInputFrame, RGY_PLANE_Y);
    const auto planeInputU = getPlane(pInputFrame, RGY_PLANE_U);
    const auto planeInputV = getPlane(pInputFrame, RGY_PLANE_V);
    auto planeOutputR = getPlane(pOutputFrame, RGY_PLANE_R);
    auto planeOutputG = getPlane(pOutputFrame, RGY_PLANE_G);
    auto planeOutputB = getPlane(pOutputFrame, RGY_PLANE_B);

    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 2), divCeil(pOutputFrame->height, blockSize.y * 2));
    kernel_crop_yv12_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, aligned, matrix, fullRange> << <gridSize, blockSize, 0, stream >> > (
        planeOutputR.ptr[0], planeOutputG.ptr[0], planeOutputB.ptr[0], planeOutputR.pitch[0], planeOutputG.pitch[0], planeOutputB.pitch[0], planeOutputR.width, planeOutputR.height,
        planeInputY.ptr[0], planeInputU.ptr[0], planeInputV.ptr[0], planeInputY.pitch[0], planeInputU.pitch[0], planeInputV.pitch[0],
        pCrop->e.left, pCrop->e.up, interlaced(*pInputFrame));
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange = false>
void crop_yv12_rgb_a(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const bool aligned = isAlignedRGB(pOutputFrame, sizeof(TypeOut)*2) && isAlignedYV12(pInputFrame, sizeof(TypeIn) * 2) && !cropEnabled(pCrop);
    (aligned) ? crop_yv12_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true, matrix, fullRange>(pOutputFrame, pInputFrame, pCrop, stream)
                : crop_yv12_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false, matrix, fullRange>(pOutputFrame, pInputFrame, pCrop, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool fullRange = false>
void crop_yv12_rgb_range(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_yv12_rgb_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_yv12_rgb_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_yv12_rgb_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_yv12_rgb(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    crop_yv12_rgb_range<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false>(pOutputFrame, pInputFrame, pCrop, matrix, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_yv12_rgb_full(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    crop_yv12_rgb_range<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true>(pOutputFrame, pInputFrame, pCrop, matrix, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix, bool semiplanar, bool fullRange>
__global__ void kernel_crop_yuv420_rgb_packed(
    uint8_t *__restrict__ pDst, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcY, const uint8_t *__restrict__ pSrcU, const uint8_t *__restrict__ pSrcV,
    const int srcPitchY, const int srcPitchU, const int srcPitchV, const int offsetX, const int offsetY, const bool interlaced) {
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2; //2pixel分ロードする
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2; //2pixel分ロードする
    struct __align__(sizeof(TypeIn) * 2) TypeIn2 {
        TypeIn x, y;
    };
    struct __align__(sizeof(TypeOut) * 8) TypeOut8 {
        TypeOut s0, s1, s2, s3, s4, s5, s6, s7;
    };
    if (x < dstWidth && y < dstHeight) {
        const int srcX = x + offsetX;
        const int srcY = y + offsetY;
        TypeIn2 srcY0 = kernel_crop_load2<TypeIn, TypeIn2, aligned>(pSrcY + (srcY + 0) * srcPitchY + srcX * sizeof(TypeIn));
        TypeIn2 srcY1 = kernel_crop_load2<TypeIn, TypeIn2, aligned>(pSrcY + (srcY + 1) * srcPitchY + srcX * sizeof(TypeIn));
        constexpr int chromaStepBytes = (semiplanar ? 2 : 1) * sizeof(TypeIn);

        TypeIn srcY00 = srcY0.x;
        TypeIn srcY01 = srcY0.y;
        TypeIn srcY10 = srcY1.x;
        TypeIn srcY11 = srcY1.y;

        const int cyMin = offsetY >> 1;
        const int cyMax = (offsetY + dstHeight - 1) >> 1;
        const int chromaX = (srcX >> 1) * (chromaStepBytes);
        const bool hasNext = x + 2 < dstWidth;
        TypeIn srcU00[2], srcV00[2], srcU001[2], srcV001[2]; //添字は輝度の行
        for (int i = 0; i < 2; i++) {
            srcU00[i] = load_chroma420_row<TypeIn>(pSrcU, srcPitchU, chromaX, srcY + i, cyMin, cyMax, interlaced);
            srcV00[i] = load_chroma420_row<TypeIn>(pSrcV, srcPitchV, chromaX, srcY + i, cyMin, cyMax, interlaced);
            const TypeIn srcU01 = hasNext ? load_chroma420_row<TypeIn>(pSrcU, srcPitchU, chromaX + (chromaStepBytes), srcY + i, cyMin, cyMax, interlaced) : srcU00[i];
            const TypeIn srcV01 = hasNext ? load_chroma420_row<TypeIn>(pSrcV, srcPitchV, chromaX + (chromaStepBytes), srcY + i, cyMin, cyMax, interlaced) : srcV00[i];
            srcU001[i] = (out_bit_depth == 32) ? srcU00[i] : (TypeIn)((srcU00[i] + srcU01 + 1) >> 1);
            srcV001[i] = (out_bit_depth == 32) ? srcV00[i] : (TypeIn)((srcV00[i] + srcV01 + 1) >> 1);
        }

        float3 pix00 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY00, srcU00[0], srcV00[0]));
        float3 pix01 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY01, srcU001[0], srcV001[0]));
        float3 pix10 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY10, srcU00[1], srcV00[1]));
        float3 pix11 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY11, srcU001[1], srcV001[1]));

        TypeOut8 dstRGB0, dstRGB1;
        dstRGB0.s0 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix00.x); dstRGB0.s1 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix00.y); dstRGB0.s2 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix00.z); dstRGB0.s3 = 255; // alpha 255 = 不透明
        dstRGB0.s4 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix01.x); dstRGB0.s5 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix01.y); dstRGB0.s6 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix01.z); dstRGB0.s7 = 255; // alpha 255 = 不透明
        dstRGB1.s0 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix10.x); dstRGB1.s1 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix10.y); dstRGB1.s2 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix10.z); dstRGB1.s3 = 255; // alpha 255 = 不透明
        dstRGB1.s4 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix11.x); dstRGB1.s5 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix11.y); dstRGB1.s6 = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix11.z); dstRGB1.s7 = 255; // alpha 255 = 不透明

        TypeOut8 *ptrDstRGB0 = (TypeOut8 *)(pDst + (y + 0) * dstPitch + x * sizeof(TypeOut) * 4);
        TypeOut8 *ptrDstRGB1 = (TypeOut8 *)(pDst + (y + 1) * dstPitch + x * sizeof(TypeOut) * 4);

        kernel_crop_store8<TypeOut, TypeOut8, aligned>(ptrDstRGB0, dstRGB0);
        kernel_crop_store8<TypeOut, TypeOut8, aligned>(ptrDstRGB1, dstRGB1);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix, bool semiplanar, bool fullRange>
void crop_yuv420_rgb_packed(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputY = getPlane(pInputFrame, RGY_PLANE_Y);
    const auto planeInputU = getPlane(pInputFrame, semiplanar ? RGY_PLANE_C : RGY_PLANE_U);
    const auto inputV = semiplanar ? planeInputU.ptr[0] + sizeof(TypeIn) : getPlane(pInputFrame, RGY_PLANE_V).ptr[0];
    const int pitchV = semiplanar ? planeInputU.pitch[0] : getPlane(pInputFrame, RGY_PLANE_V).pitch[0];

    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 2), divCeil(pOutputFrame->height, blockSize.y * 2));
    kernel_crop_yuv420_rgb_packed<TypeOut, out_bit_depth, TypeIn, in_bit_depth, aligned, matrix, semiplanar, fullRange> << <gridSize, blockSize, 0, stream >> > (
        pOutputFrame->ptr[0], pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height,
        planeInputY.ptr[0], planeInputU.ptr[0], inputV, planeInputY.pitch[0], planeInputU.pitch[0], pitchV,
        pCrop->e.left, pCrop->e.up, interlaced(*pInputFrame));
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool semiplanar, bool fullRange>
void crop_yuv420_rgb_a_packed(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const bool alignedInput = semiplanar ? isAlignedNV12(pInputFrame, sizeof(TypeIn) * 2) : isAlignedYV12(pInputFrame, sizeof(TypeIn) * 2);
    const bool aligned = isAlignedRGB(pOutputFrame, sizeof(TypeOut) * 8) && alignedInput && !cropEnabled(pCrop);
    (aligned) ? crop_yuv420_rgb_packed<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true, matrix, semiplanar, fullRange>(pOutputFrame, pInputFrame, pCrop, stream)
              : crop_yuv420_rgb_packed<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false, matrix, semiplanar, fullRange>(pOutputFrame, pInputFrame, pCrop, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool semiplanar = false, bool fullRange = false>
void crop_yuv420_rgb_packed(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_yuv420_rgb_a_packed<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709, semiplanar, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_yuv420_rgb_a_packed<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL, semiplanar, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_yuv420_rgb_a_packed<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M, semiplanar, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix, bool fullRange = false>
__global__ void kernel_crop_nv12_rgb(
    uint8_t *__restrict__ pDstR, uint8_t *__restrict__ pDstG, uint8_t *__restrict__ pDstB,
    const int dstPitchR, const int dstPitchG, const int dstPitchB, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcY, const uint8_t *__restrict__ pSrcC,
    const int srcPitchY, const int srcPitchC, const int offsetX, const int offsetY, const bool interlaced) {
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2; //2pixel分ロードする
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2; //2pixel分ロードする
    struct __align__(sizeof(TypeIn) * 2) TypeIn2 {
        TypeIn x, y;
    };
    struct __align__(sizeof(TypeOut) * 2) TypeOut2 {
        TypeOut x, y;
    };
    if (x < dstWidth && y < dstHeight) {
        const int srcX = x + offsetX; //入力側の位置はcrop位置を足して求める
        const int srcY = y + offsetY;
        TypeIn2 srcY0 = kernel_crop_load2<TypeIn, TypeIn2, aligned>(pSrcY + (srcY+0) * srcPitchY + srcX * sizeof(TypeIn));
        TypeIn2 srcY1 = kernel_crop_load2<TypeIn, TypeIn2, aligned>(pSrcY + (srcY+1) * srcPitchY + srcX * sizeof(TypeIn));

        TypeIn srcY00 = srcY0.x;
        TypeIn srcY01 = srcY0.y;
        TypeIn srcY10 = srcY1.x;
        TypeIn srcY11 = srcY1.y;

        const int cyMin = offsetY >> 1;
        const int cyMax = (offsetY + dstHeight - 1) >> 1;
        const int chromaX = (srcX >> 1) * (sizeof(TypeIn) * 2);
        const bool hasNext = x + 2 < dstWidth;
        TypeIn srcU00[2], srcV00[2], srcU001[2], srcV001[2]; //添字は輝度の行
        for (int i = 0; i < 2; i++) {
            srcU00[i] = load_chroma420_row<TypeIn>(pSrcC, srcPitchC, chromaX, srcY + i, cyMin, cyMax, interlaced);
            srcV00[i] = load_chroma420_row<TypeIn>(pSrcC + sizeof(TypeIn), srcPitchC, chromaX, srcY + i, cyMin, cyMax, interlaced);
            const TypeIn srcU01 = hasNext ? load_chroma420_row<TypeIn>(pSrcC, srcPitchC, chromaX + (sizeof(TypeIn) * 2), srcY + i, cyMin, cyMax, interlaced) : srcU00[i];
            const TypeIn srcV01 = hasNext ? load_chroma420_row<TypeIn>(pSrcC + sizeof(TypeIn), srcPitchC, chromaX + (sizeof(TypeIn) * 2), srcY + i, cyMin, cyMax, interlaced) : srcV00[i];
            srcU001[i] = (out_bit_depth == 32) ? srcU00[i] : (TypeIn)((srcU00[i] + srcU01 + 1) >> 1);
            srcV001[i] = (out_bit_depth == 32) ? srcV00[i] : (TypeIn)((srcV00[i] + srcV01 + 1) >> 1);
        }

        float3 pix00 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY00, srcU00[0],  srcV00[0]));
        float3 pix01 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY01, srcU001[0], srcV001[0]));
        float3 pix10 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY10, srcU00[1],  srcV00[1]));
        float3 pix11 = yuv_2_rgb<matrix>(make_float_yuv3<TypeIn, in_bit_depth, fullRange>(srcY11, srcU001[1], srcV001[1]));

        TypeOut2 dstR0, dstR1, dstG0, dstG1, dstB0, dstB1;
        dstR0.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix00.x); dstG0.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix00.y); dstB0.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix00.z);
        dstR0.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix01.x); dstG0.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix01.y); dstB0.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix01.z);
        dstR1.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix10.x); dstG1.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix10.y); dstB1.x = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix10.z);
        dstR1.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix11.x); dstG1.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix11.y); dstB1.y = scaleRGBFloatToPix<TypeOut, out_bit_depth>(pix11.z);

        TypeOut2 *ptrDstR = (TypeOut2 *)(pDstR + y * dstPitchR + x * sizeof(TypeOut));
        TypeOut2 *ptrDstG = (TypeOut2 *)(pDstG + y * dstPitchG + x * sizeof(TypeOut));
        TypeOut2 *ptrDstB = (TypeOut2 *)(pDstB + y * dstPitchB + x * sizeof(TypeOut));

        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstR, dstR0);
        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstG, dstG0);
        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstB, dstB0);

        ptrDstR = (TypeOut2 *)(pDstR + (y+1) * dstPitchR + x * sizeof(TypeOut));
        ptrDstG = (TypeOut2 *)(pDstG + (y+1) * dstPitchG + x * sizeof(TypeOut));
        ptrDstB = (TypeOut2 *)(pDstB + (y+1) * dstPitchB + x * sizeof(TypeOut));

        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstR, dstR1);
        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstG, dstG1);
        kernel_crop_store2<TypeOut, TypeOut2, aligned>(ptrDstB, dstB1);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix, bool fullRange = false>
void crop_nv12_rgb(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputY = getPlane(pInputFrame, RGY_PLANE_Y);
    const auto planeInputC = getPlane(pInputFrame, RGY_PLANE_C);
    auto planeOutputR = getPlane(pOutputFrame, RGY_PLANE_R);
    auto planeOutputG = getPlane(pOutputFrame, RGY_PLANE_G);
    auto planeOutputB = getPlane(pOutputFrame, RGY_PLANE_B);

    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 2), divCeil(pOutputFrame->height, blockSize.y * 2));
    kernel_crop_nv12_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, aligned, matrix, fullRange> << <gridSize, blockSize, 0, stream >> > (
        planeOutputR.ptr[0], planeOutputG.ptr[0], planeOutputB.ptr[0], planeOutputR.pitch[0], planeOutputG.pitch[0], planeOutputB.pitch[0], planeOutputR.width, planeOutputR.height,
        planeInputY.ptr[0], planeInputC.ptr[0], planeInputY.pitch[0], planeInputC.pitch[0],
        pCrop->e.left, pCrop->e.up, interlaced(*pInputFrame));
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange = false>
void crop_nv12_rgb_a(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const bool aligned = isAlignedRGB(pOutputFrame, sizeof(TypeOut)*2) && isAlignedYV12(pInputFrame, sizeof(TypeIn) * 2) && !cropEnabled(pCrop);
    (aligned) ? crop_nv12_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true, matrix, fullRange>(pOutputFrame, pInputFrame, pCrop, stream)
              : crop_nv12_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false, matrix, fullRange>(pOutputFrame, pInputFrame, pCrop, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool fullRange = false>
void crop_nv12_rgb_range(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_nv12_rgb_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_nv12_rgb_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_nv12_rgb_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_nv12_rgb(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    crop_nv12_rgb_range<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false>(pOutputFrame, pInputFrame, pCrop, matrix, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_nv12_rgb_full(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    crop_nv12_rgb_range<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true>(pOutputFrame, pInputFrame, pCrop, matrix, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix, bool fullRange = false>
__global__ void kernel_crop_rgb_nv12(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstC,
    const int dstPitchY, const int dstPitchC, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcR, const uint8_t *__restrict__ pSrcG, const uint8_t *__restrict__ pSrcB,
    const int srcPitchR, const int srcPitchG, const int srcPitchB, const int offsetX, const int offsetY, const bool interlaced) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; //スレッドはpixel数/4
    int y = blockIdx.y * blockDim.y + threadIdx.y; //スレッドはpixel数/2
    struct __align__(sizeof(TypeIn) * 4) TypeIn4 {
        TypeIn x, y, z, w;
    };
    struct __align__(sizeof(TypeOut) * 4) TypeOut4 {
        TypeOut x, y, z, w;
    };
    if (((x*4 + 3) & ~3) < dstWidth && y * 2 < dstHeight) {
        TypeIn4 r_x0123_y0 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcR + (y * 2 + 0 + offsetY) * srcPitchR + (x * 4 + offsetX) * sizeof(TypeIn));
        TypeIn4 r_x0123_y1 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcR + (y * 2 + 1 + offsetY) * srcPitchR + (x * 4 + offsetX) * sizeof(TypeIn));
        TypeIn4 g_x0123_y0 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcG + (y * 2 + 0 + offsetY) * srcPitchG + (x * 4 + offsetX) * sizeof(TypeIn));
        TypeIn4 g_x0123_y1 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcG + (y * 2 + 1 + offsetY) * srcPitchG + (x * 4 + offsetX) * sizeof(TypeIn));
        TypeIn4 b_x0123_y0 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcB + (y * 2 + 0 + offsetY) * srcPitchB + (x * 4 + offsetX) * sizeof(TypeIn));
        TypeIn4 b_x0123_y1 = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrcB + (y * 2 + 1 + offsetY) * srcPitchB + (x * 4 + offsetX) * sizeof(TypeIn));

        float3 yuv_x0_y0 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y0.x, g_x0123_y0.x, b_x0123_y0.x));
        float3 yuv_x1_y0 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y0.y, g_x0123_y0.y, b_x0123_y0.y));
        float3 yuv_x2_y0 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y0.z, g_x0123_y0.z, b_x0123_y0.z));
        float3 yuv_x3_y0 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y0.w, g_x0123_y0.w, b_x0123_y0.w));
        float3 yuv_x0_y1 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y1.x, g_x0123_y1.x, b_x0123_y1.x));
        float3 yuv_x1_y1 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y1.y, g_x0123_y1.y, b_x0123_y1.y));
        float3 yuv_x2_y1 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y1.z, g_x0123_y1.z, b_x0123_y1.z));
        float3 yuv_x3_y1 = rgb_2_yuv<matrix>(make_float_rgb3<TypeIn, in_bit_depth>(r_x0123_y1.w, g_x0123_y1.w, b_x0123_y1.w));

        float chromaU0 = (yuv_x0_y0.y + yuv_x1_y0.y + yuv_x0_y1.y + yuv_x1_y1.y) * 0.25f;
        float chromaV0 = (yuv_x0_y0.z + yuv_x1_y0.z + yuv_x0_y1.z + yuv_x1_y1.z) * 0.25f;
        float chromaU1 = (yuv_x2_y0.y + yuv_x3_y0.y + yuv_x2_y1.y + yuv_x3_y1.y) * 0.25f;
        float chromaV1 = (yuv_x2_y0.z + yuv_x3_y0.z + yuv_x2_y1.z + yuv_x3_y1.z) * 0.25f;
        if (interlaced) {
            const int xByte = (x * 4 + offsetX) * sizeof(TypeIn);
            const float3 chroma0 = rgb_field_chroma<TypeIn, in_bit_depth, matrix>(pSrcR, pSrcG, pSrcB,
                srcPitchR, srcPitchG, srcPitchB, xByte, y, dstHeight, offsetY);
            const float3 chroma1 = rgb_field_chroma<TypeIn, in_bit_depth, matrix>(pSrcR, pSrcG, pSrcB,
                srcPitchR, srcPitchG, srcPitchB, xByte + 2 * sizeof(TypeIn), y, dstHeight, offsetY);
            chromaU0 = chroma0.y; chromaV0 = chroma0.z;
            chromaU1 = chroma1.y; chromaV1 = chroma1.z;
        }
        TypeOut4 *ptr_dst_y0 = (TypeOut4 *)(pDstY + ((y * 2 + 0) * dstPitchY) + x * 4 * sizeof(TypeOut));
        TypeOut4 *ptr_dst_y1 = (TypeOut4 *)(pDstY + ((y * 2 + 1) * dstPitchY) + x * 4 * sizeof(TypeOut));
        TypeOut4 dstY0, dstY1;
        dstY0.x = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x0_y0.x); dstY1.x = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x0_y1.x);
        dstY0.y = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x1_y0.x); dstY1.y = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x1_y1.x);
        dstY0.z = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x2_y0.x); dstY1.z = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x2_y1.x);
        dstY0.w = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x3_y0.x); dstY1.w = scaleYFloatToPix<TypeOut, out_bit_depth, fullRange>(yuv_x3_y1.x);
        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptr_dst_y0, dstY0);
        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptr_dst_y1, dstY1);

        TypeOut4 *ptr_dst_c = (TypeOut4 *)(pDstC + y * dstPitchC + x * 4 * sizeof(TypeOut));
        TypeOut4 dstC;
        dstC.x = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaU0);
        dstC.y = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaV0);
        dstC.z = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaU1);
        dstC.w = scaleUVFloatToPix<TypeOut, out_bit_depth, fullRange>(chromaV1);
        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptr_dst_c, dstC);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned, CspMatrix matrix, bool fullRange = false>
void crop_rgb_nv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputR = getPlane(pInputFrame, RGY_PLANE_R);
    const auto planeInputG = getPlane(pInputFrame, RGY_PLANE_G);
    const auto planeInputB = getPlane(pInputFrame, RGY_PLANE_B);
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeOutputC = getPlane(pOutputFrame, RGY_PLANE_U);
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 4), divCeil(pOutputFrame->height, blockSize.y * 2));
    kernel_crop_rgb_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, aligned, matrix, fullRange><<<gridSize, blockSize, 0, stream>>>(
        planeOutputY.ptr[0], planeOutputC.ptr[0], planeOutputY.pitch[0], planeOutputC.pitch[0], planeOutputY.width, planeOutputY.height,
        planeInputR.ptr[0], planeInputG.ptr[0], planeInputB.ptr[0], planeInputR.pitch[0], planeInputG.pitch[0], planeInputB.pitch[0], pCrop->e.left, pCrop->e.up, interlaced(*pInputFrame));
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, CspMatrix matrix, bool fullRange = false>
void crop_rgb_nv12_a(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const bool aligned = isAlignedNV12(pOutputFrame, sizeof(TypeOut) * 4) && isAlignedRGB(pInputFrame, sizeof(TypeIn) * 4) && !cropEnabled(pCrop);
    (aligned) ? crop_rgb_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true, matrix, fullRange>(pOutputFrame, pInputFrame, pCrop, stream)
              : crop_rgb_nv12<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false, matrix, fullRange>(pOutputFrame, pInputFrame, pCrop, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool fullRange = false>
void crop_rgb_nv12_range(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    switch (matrix) {
    case RGY_MATRIX_BT709:     crop_rgb_nv12_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT709, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT2020_NCL:
    case RGY_MATRIX_BT2020_CL: crop_rgb_nv12_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_BT2020_NCL, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    case RGY_MATRIX_BT470_BG:
    case RGY_MATRIX_ST170_M:
    default:                   crop_rgb_nv12_a<TypeOut, out_bit_depth, TypeIn, in_bit_depth, RGY_MATRIX_ST170_M, fullRange>(pOutputFrame, pInputFrame, pCrop, stream); break;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb_nv12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    crop_rgb_nv12_range<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false>(pOutputFrame, pInputFrame, pCrop, matrix, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb_nv12_full(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    crop_rgb_nv12_range<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true>(pOutputFrame, pInputFrame, pCrop, matrix, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned>
__global__ void kernel_crop_rgb_rgb(uint8_t *__restrict__ pDst, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY) {
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    struct __align__(sizeof(TypeIn) * 4) TypeIn4 {
        TypeIn x, y, z, w;
    };
    struct __align__(sizeof(TypeOut) * 4) TypeOut4 {
        TypeOut x, y, z, w;
    };
    if (x < dstWidth && y < dstHeight) {
        TypeIn4 src = kernel_crop_load4<TypeIn, TypeIn4, aligned>(pSrc + (y + offsetY) * srcPitch + (x + offsetX) * sizeof(TypeIn));

        TypeOut4 pix;
        pix.x = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(src.x);
        pix.y = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(src.y);
        pix.z = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(src.z);
        pix.w = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(src.w);

        TypeOut4 *ptr_dst = (TypeOut4 *)(pDst + (y * dstPitch) + x * sizeof(TypeOut));
        kernel_crop_store4<TypeOut, TypeOut4, aligned>(ptr_dst, pix);
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth, bool aligned>
void crop_rgb_rgb(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeInputR = getPlane(pInputFrame, RGY_PLANE_R);
    const auto planeInputG = getPlane(pInputFrame, RGY_PLANE_G);
    const auto planeInputB = getPlane(pInputFrame, RGY_PLANE_B);
    auto planeOutputR = getPlane(pOutputFrame, RGY_PLANE_R);
    auto planeOutputG = getPlane(pOutputFrame, RGY_PLANE_G);
    auto planeOutputB = getPlane(pOutputFrame, RGY_PLANE_B);
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x * 4), divCeil(pOutputFrame->height, blockSize.y));
    kernel_crop_rgb_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, aligned> << <gridSize, blockSize, 0, stream >> > (
        planeOutputR.ptr[0], planeOutputR.pitch[0], planeOutputR.width, planeOutputR.height,
        planeInputR.ptr[0], planeInputR.pitch[0], pCrop->e.left, pCrop->e.up);
    kernel_crop_rgb_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, aligned> << <gridSize, blockSize, 0, stream >> > (
        planeOutputG.ptr[0], planeOutputG.pitch[0], planeOutputG.width, planeOutputG.height,
        planeInputG.ptr[0], planeInputG.pitch[0], pCrop->e.left, pCrop->e.up);
    kernel_crop_rgb_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, aligned> << <gridSize, blockSize, 0, stream >> > (
        planeOutputB.ptr[0], planeOutputB.pitch[0], planeOutputB.width, planeOutputB.height,
        planeInputB.ptr[0], planeInputB.pitch[0], pCrop->e.left, pCrop->e.up);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb_rgb(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    UNREFERENCED_PARAMETER(matrix);
    const bool aligned = isAlignedRGB(pOutputFrame, sizeof(TypeOut) * 4) && isAlignedRGB(pInputFrame, sizeof(TypeIn) * 4) && !cropEnabled(pCrop);
    (aligned) ? crop_rgb_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, true>(pOutputFrame, pInputFrame, pCrop, stream)
              : crop_rgb_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth, false>(pOutputFrame, pInputFrame, pCrop, stream);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_rgb_rgb_packed(uint8_t *__restrict__ pDst, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrcR, const uint8_t *__restrict__ pSrcG, const uint8_t *__restrict__ pSrcB, const int srcPitchR, const int srcPitchG, const int srcPitchB,
    const uint8_t *__restrict__ pSrcA, const int srcPitchA, const int offsetX, const int offsetY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    struct __align__(sizeof(TypeOut) * 4) TypeOut4 {
        TypeOut x, y, z, w;
    };
    if (x < dstWidth && y < dstHeight) {
        TypeIn srcR = *(TypeIn *)(pSrcR + (y + offsetY) * srcPitchR + (x + offsetX) * sizeof(TypeIn));
        TypeIn srcG = *(TypeIn *)(pSrcG + (y + offsetY) * srcPitchG + (x + offsetX) * sizeof(TypeIn));
        TypeIn srcB = *(TypeIn *)(pSrcB + (y + offsetY) * srcPitchB + (x + offsetX) * sizeof(TypeIn));

        TypeOut4 pix;
        pix.x = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(srcR);
        pix.y = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(srcG);
        pix.z = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(srcB);
        if (pSrcA) {
            pix.w = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(*(TypeIn *)(pSrcA + (y + offsetY) * srcPitchA + (x + offsetX) * sizeof(TypeIn)));
        } else {
            //アルファのない入力から8bitのRGB32を作る場合は、CPU版(convert_csp)と同じく0を書く
            pix.w = std::is_same<TypeOut, uint8_t>::value ? (TypeOut)0 : get_non_transparent_alpha<TypeOut, out_bit_depth>();
        }

        TypeOut4 *ptr_dst = (TypeOut4 *)(pDst + (y * dstPitch) + x * 4 * sizeof(TypeOut));
        ptr_dst[0] = pix;
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb_rgb_packed(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    UNREFERENCED_PARAMETER(matrix);
    const auto planeInputR = getPlane(pInputFrame, RGY_PLANE_R);
    const auto planeInputG = getPlane(pInputFrame, RGY_PLANE_G);
    const auto planeInputB = getPlane(pInputFrame, RGY_PLANE_B);
    const auto planeInputA = getPlane(pInputFrame, RGY_PLANE_A); //アルファのない入力ではptrがnullptr
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x), divCeil(pOutputFrame->height, blockSize.y));
    kernel_crop_rgb_rgb_packed<TypeOut, out_bit_depth, TypeIn, in_bit_depth> << <gridSize, blockSize, 0, stream >> > (
        pOutputFrame->ptr[0], pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height,
        planeInputR.ptr[0], planeInputG.ptr[0], planeInputB.ptr[0], planeInputR.pitch[0], planeInputG.pitch[0], planeInputB.pitch[0],
        planeInputA.ptr[0], planeInputA.pitch[0], pCrop->e.left, pCrop->e.up);
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
__global__ void kernel_crop_rgb_packed_rgb(uint8_t *__restrict__ pDstR, uint8_t *__restrict__ pDstG, uint8_t *__restrict__ pDstB, uint8_t *__restrict__ pDstA, const int dstPitchR, const int dstPitchG, const int dstPitchB, const int dstPitchA, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    struct __align__(sizeof(TypeIn) * 4) TypeIn4 {
        TypeIn x, y, z, w;
    };
    if (x < dstWidth && y < dstHeight) {
        TypeIn4 src = *(TypeIn4 *)(pSrc + (y + offsetY) * srcPitch + (x + offsetX) * 4 * sizeof(TypeIn));

        TypeOut *ptr_dst_r = (TypeOut *)(pDstR + (y * dstPitchR) + x * sizeof(TypeOut));
        TypeOut *ptr_dst_g = (TypeOut *)(pDstG + (y * dstPitchG) + x * sizeof(TypeOut));
        TypeOut *ptr_dst_b = (TypeOut *)(pDstB + (y * dstPitchB) + x * sizeof(TypeOut));
        ptr_dst_r[0] = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(src.x);
        ptr_dst_g[0] = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(src.y);
        ptr_dst_b[0] = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(src.z);
        if (pDstA) { //RGBA出力では4番目の成分をA面へ書く
            ((TypeOut *)(pDstA + y * dstPitchA))[x] = conv_data_type<TypeOut, out_bit_depth, TypeIn, in_bit_depth, 0>(src.w);
        }
    }
}

template<typename TypeOut, int out_bit_depth, typename TypeIn, int in_bit_depth>
void crop_rgb_packed_rgb(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, const CspMatrix matrix, cudaStream_t stream) {
    UNREFERENCED_PARAMETER(matrix);
    auto planeOutputR = getPlane(pOutputFrame, RGY_PLANE_R);
    auto planeOutputG = getPlane(pOutputFrame, RGY_PLANE_G);
    auto planeOutputB = getPlane(pOutputFrame, RGY_PLANE_B);
    auto planeOutputA = getPlane(pOutputFrame, RGY_PLANE_A); //アルファのない出力ではptrがnullptr
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x), divCeil(pOutputFrame->height, blockSize.y));
    kernel_crop_rgb_packed_rgb<TypeOut, out_bit_depth, TypeIn, in_bit_depth> << <gridSize, blockSize, 0, stream >> > (
        planeOutputR.ptr[0], planeOutputG.ptr[0], planeOutputB.ptr[0], planeOutputA.ptr[0], planeOutputR.pitch[0], planeOutputG.pitch[0], planeOutputB.pitch[0], planeOutputA.pitch[0], planeOutputR.width, planeOutputR.height,
        pInputFrame->ptr[0], pInputFrame->pitch[0], pCrop->e.left, pCrop->e.up);
}

// packed 8bit 4:4:4 (VUYA: メモリ上の並びはV,U,Y,A)をplanarのYUV444へ分解する。
__global__ void kernel_crop_vuya_yuv444(uint8_t *__restrict__ pDstY, uint8_t *__restrict__ pDstU, uint8_t *__restrict__ pDstV,
    const int dstPitchY, const int dstPitchU, const int dstPitchV, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const int offsetX, const int offsetY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < dstWidth && y < dstHeight) {
        const uint8_t *src = pSrc + (y + offsetY) * srcPitch + (x + offsetX) * 4;
        pDstV[y * dstPitchV + x] = src[0];
        pDstU[y * dstPitchU + x] = src[1];
        pDstY[y * dstPitchY + x] = src[2];
    }
}

static void crop_vuya_yuv444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream) {
    const auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    const auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
    const auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
    dim3 blockSize(32, 4);
    dim3 gridSize(divCeil(planeOutputY.width, blockSize.x), divCeil(planeOutputY.height, blockSize.y));
    kernel_crop_vuya_yuv444<<<gridSize, blockSize, 0, stream>>>(
        planeOutputY.ptr[0], planeOutputU.ptr[0], planeOutputV.ptr[0],
        planeOutputY.pitch[0], planeOutputU.pitch[0], planeOutputV.pitch[0], planeOutputY.width, planeOutputY.height,
        pInputFrame->ptr[0], pInputFrame->pitch[0], pCrop->e.left, pCrop->e.up);
}

static bool cspIsPackedYUV(const RGY_CSP csp);

using CropRGBFunc = void (*)(RGYFrameInfo *, const RGYFrameInfo *, const sInputCrop *, CspMatrix, cudaStream_t);

struct CropRGBConversion {
    CropRGBFunc limited;
    CropRGBFunc full;

    CropRGBConversion(CropRGBFunc limited_, CropRGBFunc full_ = nullptr) : limited(limited_), full(full_) {}

    void operator()(RGYFrameInfo *output, const RGYFrameInfo *input, const NVEncFilterParamCrop& param, cudaStream_t stream) const {
        const auto convert = full && param.colorrange == RGY_COLORRANGE_FULL ? full : limited;
        convert(output, input, &param.crop, param.matrix, stream);
    }
};

RGY_ERR NVEncFilterCspCrop::convertCspFromNV12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    auto pCropParam = std::dynamic_pointer_cast<NVEncFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (pOutputFrame->csp == RGY_CSP_YUV444_F32) {
        const auto err = (pInputFrame->csp == RGY_CSP_NV12)
            ? crop_yuv420_to_yuv444_f32<uint8_t, 8>(pOutputFrame, pInputFrame, &pCropParam->crop, true, stream)
            : crop_yuv420_to_yuv444_f32<uint16_t, 16>(pOutputFrame, pInputFrame, &pCropParam->crop, true, stream);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("YUV444 FP32への変換に失敗しました: %s -> %s: %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
        }
        return err;
    }
    if (RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB || RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB_PACKED) {
        static const std::map<uint64_t, CropRGBConversion> convert_from_nv12_to_rgb_list = {
            { RGY_CSP_2(RGY_CSP_NV12,    RGY_CSP_RGB32  ).i, { crop_yuv420_rgb_packed<uint8_t, 8, uint8_t,  8, true>, crop_yuv420_rgb_packed<uint8_t, 8, uint8_t,  8, true, true> } },
            { RGY_CSP_2(RGY_CSP_P010,    RGY_CSP_RGB32  ).i, { crop_yuv420_rgb_packed<uint8_t, 8, uint16_t, 16, true>, crop_yuv420_rgb_packed<uint8_t, 8, uint16_t, 16, true, true> } },
            { RGY_CSP_2(RGY_CSP_NV12,    RGY_CSP_RGB    ).i, crop_nv12_rgb<uint8_t,   8, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_P010,    RGY_CSP_RGB    ).i, crop_nv12_rgb<uint8_t,   8, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_NV12,    RGY_CSP_GBR    ).i, crop_nv12_rgb<uint8_t,   8, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_P010,    RGY_CSP_GBR    ).i, crop_nv12_rgb<uint8_t,   8, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_NV12,    RGY_CSP_RGB_16 ).i, crop_nv12_rgb<uint16_t, 16, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_P010,    RGY_CSP_RGB_16 ).i, crop_nv12_rgb<uint16_t, 16, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_NV12,    RGY_CSP_BGR_16 ).i, crop_nv12_rgb<uint16_t, 16, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_P010,    RGY_CSP_BGR_16 ).i, crop_nv12_rgb<uint16_t, 16, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_NV12,    RGY_CSP_GBR_16 ).i, crop_nv12_rgb<uint16_t, 16, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_P010,    RGY_CSP_GBR_16 ).i, crop_nv12_rgb<uint16_t, 16, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_NV12,    RGY_CSP_RGB_F32).i, crop_nv12_rgb<float,    32, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_P010,    RGY_CSP_RGB_F32).i, crop_nv12_rgb<float,    32, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_NV12,    RGY_CSP_BGR_F32).i, crop_nv12_rgb<float,    32, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_P010,    RGY_CSP_BGR_F32).i, crop_nv12_rgb<float,    32, uint16_t, 16> }
        };
        const auto cspconv = RGY_CSP_2(pInputFrame->csp, pOutputFrame->csp);
        if (convert_from_nv12_to_rgb_list.count(cspconv.i) == 0) {
            AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
            return RGY_ERR_UNSUPPORTED;
        }
        if (pCropParam->colorrange == RGY_COLORRANGE_FULL && pOutputFrame->csp == RGY_CSP_RGB_F32) {
            if (pInputFrame->csp == RGY_CSP_NV12) {
                crop_nv12_rgb_full<float, 32, uint8_t, 8>(pOutputFrame, pInputFrame, &pCropParam->crop, pCropParam->matrix, stream);
            } else {
                crop_nv12_rgb_full<float, 32, uint16_t, 16>(pOutputFrame, pInputFrame, &pCropParam->crop, pCropParam->matrix, stream);
            }
        } else {
            convert_from_nv12_to_rgb_list.at(cspconv.i)(pOutputFrame, pInputFrame, *pCropParam, stream);
        }
        auto cudaerr = cudaGetLastError();
        if (cudaerr != cudaSuccess) {
            auto sts = err_to_rgy(cudaerr);
            AddMessage(RGY_LOG_ERROR, _T("error at convert_from_nv12_to_rgb_list(%s -> %s): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
            return sts;
        }
        return RGY_ERR_NONE;
    }
    //Y
    if (RGY_CSP_BIT_DEPTH[pInputFrame->csp] == RGY_CSP_BIT_DEPTH[pOutputFrame->csp]) {
        auto sts = copyPlaneAsyncWithCrop(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at cudaMemcpy2DAsync (convertCspFromNV12(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
            return sts;
        }
        CUDA_DEBUG_SYNC_ERR;
    } else {
        auto ret = convertYBitDepth(pOutputFrame, pInputFrame, stream);
        if (ret != RGY_ERR_NONE) {
            return ret;
        }
        CUDA_DEBUG_SYNC_ERR;
    }

    //UV
    static const std::map<uint64_t, void (*)(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream)> convert_from_nv12_list = {
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YV12   ).i,    crop_uv_nv12_yv12<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YV12_16).i,    crop_uv_nv12_yv12<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YV12_14).i,    crop_uv_nv12_yv12<uint16_t, 14, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YV12_12).i,    crop_uv_nv12_yv12<uint16_t, 12, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YV12_10).i,    crop_uv_nv12_yv12<uint16_t, 10, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YV12_09).i,    crop_uv_nv12_yv12<uint16_t,  9, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YV12   ).i,    crop_uv_nv12_yv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YV12_16).i,    crop_uv_nv12_yv12<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YV12_14).i,    crop_uv_nv12_yv12<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YV12_12).i,    crop_uv_nv12_yv12<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YV12_10).i,    crop_uv_nv12_yv12<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YV12_09).i,    crop_uv_nv12_yv12<uint16_t,  9, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YUV444   ).i,  crop_uv_nv12_yuv444<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YUV444_16).i,  crop_uv_nv12_yuv444<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YUV444_14).i,  crop_uv_nv12_yuv444<uint16_t, 14, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YUV444_12).i,  crop_uv_nv12_yuv444<uint16_t, 12, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YUV444_10).i,  crop_uv_nv12_yuv444<uint16_t, 10, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_YUV444_09).i,  crop_uv_nv12_yuv444<uint16_t,  9, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YUV444   ).i,  crop_uv_nv12_yuv444<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YUV444_16).i,  crop_uv_nv12_yuv444<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YUV444_14).i,  crop_uv_nv12_yuv444<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YUV444_12).i,  crop_uv_nv12_yuv444<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YUV444_10).i,  crop_uv_nv12_yuv444<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_YUV444_09).i,  crop_uv_nv12_yuv444<uint16_t,  9, uint16_t, 16> },

        { RGY_CSP_2(RGY_CSP_NV12, RGY_CSP_P010     ).i,  crop_uv<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_P010, RGY_CSP_NV12     ).i,  crop_uv<uint8_t,   8, uint16_t, 16> },
    };
    const auto cspconv = RGY_CSP_2(pInputFrame->csp, pOutputFrame->csp);
    if (convert_from_nv12_list.count(cspconv.i) == 0) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    convert_from_nv12_list.at(cspconv.i)(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
    auto cudaerr = cudaGetLastError();
    if (cudaerr != cudaSuccess) {
        auto sts = err_to_rgy(cudaerr);
        AddMessage(RGY_LOG_ERROR, _T("error at convert_from_nv12_list(%s -> %s): %s.\n"),
            RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
        return sts;
    }
    CUDA_DEBUG_SYNC_ERR;
    return RGY_ERR_NONE;
}
RGY_ERR NVEncFilterCspCrop::convertCspFromYV12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    auto pCropParam = std::dynamic_pointer_cast<NVEncFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (pOutputFrame->csp == RGY_CSP_YUV444_F32) {
        RGY_ERR err = RGY_ERR_UNSUPPORTED;
        switch (pInputFrame->csp) {
        case RGY_CSP_YV12:    err = crop_yuv420_to_yuv444_f32<uint8_t, 8>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YV12_09: err = crop_yuv420_to_yuv444_f32<uint16_t, 9>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YV12_10: err = crop_yuv420_to_yuv444_f32<uint16_t, 10>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YV12_12: err = crop_yuv420_to_yuv444_f32<uint16_t, 12>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YV12_14: err = crop_yuv420_to_yuv444_f32<uint16_t, 14>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YV12_16: err = crop_yuv420_to_yuv444_f32<uint16_t, 16>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        default: break;
        }
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("YUV444 FP32への変換に失敗しました: %s -> %s: %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
        }
        return err;
    }
    if (RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB || RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB_PACKED) {
        static const std::map<uint64_t, CropRGBConversion> convert_from_yv12_to_rgb_list = {
            { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_RGB    ).i, crop_yv12_rgb<uint8_t,   8, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_RGB    ).i, crop_yv12_rgb<uint8_t,   8, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YV12_14, RGY_CSP_RGB    ).i, crop_yv12_rgb<uint8_t,   8, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YV12_12, RGY_CSP_RGB    ).i, crop_yv12_rgb<uint8_t,   8, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YV12_10, RGY_CSP_RGB    ).i, crop_yv12_rgb<uint8_t,   8, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_GBR    ).i, crop_yv12_rgb<uint8_t,   8, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_GBR    ).i, crop_yv12_rgb<uint8_t,   8, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YV12_14, RGY_CSP_GBR    ).i, crop_yv12_rgb<uint8_t,   8, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YV12_12, RGY_CSP_GBR    ).i, crop_yv12_rgb<uint8_t,   8, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YV12_10, RGY_CSP_GBR    ).i, crop_yv12_rgb<uint8_t,   8, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_RGB_16 ).i, crop_yv12_rgb<uint16_t, 16, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_RGB_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YV12_14, RGY_CSP_RGB_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YV12_12, RGY_CSP_RGB_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YV12_10, RGY_CSP_RGB_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_BGR_16 ).i, crop_yv12_rgb<uint16_t, 16, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_BGR_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YV12_14, RGY_CSP_BGR_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YV12_12, RGY_CSP_BGR_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YV12_10, RGY_CSP_BGR_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_GBR_16 ).i, crop_yv12_rgb<uint16_t, 16, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_GBR_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YV12_14, RGY_CSP_GBR_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YV12_12, RGY_CSP_GBR_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YV12_10, RGY_CSP_GBR_16 ).i, crop_yv12_rgb<uint16_t, 16, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_RGB_F32).i, crop_yv12_rgb<float,    32, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_RGB_F32).i, crop_yv12_rgb<float,    32, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YV12_14, RGY_CSP_RGB_F32).i, crop_yv12_rgb<float,    32, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YV12_12, RGY_CSP_RGB_F32).i, crop_yv12_rgb<float,    32, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YV12_10, RGY_CSP_RGB_F32).i, crop_yv12_rgb<float,    32, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_BGR_F32).i, crop_yv12_rgb<float,    32, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_BGR_F32).i, crop_yv12_rgb<float,    32, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YV12_14, RGY_CSP_BGR_F32).i, crop_yv12_rgb<float,    32, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YV12_12, RGY_CSP_BGR_F32).i, crop_yv12_rgb<float,    32, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YV12_10, RGY_CSP_BGR_F32).i, crop_yv12_rgb<float,    32, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_RGB32  ).i, { crop_yuv420_rgb_packed<uint8_t,   8, uint8_t,   8>, crop_yuv420_rgb_packed<uint8_t,   8, uint8_t,   8, false, true> } },
            { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_RGB32  ).i, { crop_yuv420_rgb_packed<uint8_t,   8, uint16_t, 16>, crop_yuv420_rgb_packed<uint8_t,   8, uint16_t, 16, false, true> } },
            { RGY_CSP_2(RGY_CSP_YV12_14, RGY_CSP_RGB32  ).i, { crop_yuv420_rgb_packed<uint8_t,   8, uint16_t, 14>, crop_yuv420_rgb_packed<uint8_t,   8, uint16_t, 14, false, true> } },
            { RGY_CSP_2(RGY_CSP_YV12_12, RGY_CSP_RGB32  ).i, { crop_yuv420_rgb_packed<uint8_t,   8, uint16_t, 12>, crop_yuv420_rgb_packed<uint8_t,   8, uint16_t, 12, false, true> } },
            { RGY_CSP_2(RGY_CSP_YV12_10, RGY_CSP_RGB32  ).i, { crop_yuv420_rgb_packed<uint8_t,   8, uint16_t, 10>, crop_yuv420_rgb_packed<uint8_t,   8, uint16_t, 10, false, true> } },
        };
        const auto cspconv = RGY_CSP_2(pInputFrame->csp, pOutputFrame->csp);
        if (convert_from_yv12_to_rgb_list.count(cspconv.i) == 0) {
            AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
            return RGY_ERR_UNSUPPORTED;
        }
        if (pCropParam->colorrange == RGY_COLORRANGE_FULL
            && pInputFrame->csp == RGY_CSP_YV12 && pOutputFrame->csp == RGY_CSP_RGB_F32) {
            crop_yv12_rgb_full<float, 32, uint8_t, 8>(pOutputFrame, pInputFrame, &pCropParam->crop, pCropParam->matrix, stream);
        } else {
            convert_from_yv12_to_rgb_list.at(cspconv.i)(pOutputFrame, pInputFrame, *pCropParam, stream);
        }
        auto cudaerr = cudaGetLastError();
        if (cudaerr != cudaSuccess) {
            auto sts = err_to_rgy(cudaerr);
            AddMessage(RGY_LOG_ERROR, _T("error at convert_from_yv12_to_rgb_list(%s -> %s): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
            return sts;
        }
        return RGY_ERR_NONE;
    }

    //Y
    if (RGY_CSP_BIT_DEPTH[pInputFrame->csp] == RGY_CSP_BIT_DEPTH[pOutputFrame->csp]) {
        auto sts = copyPlaneAsyncWithCrop(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at cudaMemcpy2DAsync (convertCspFromYV12(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
            return sts;
        }
        CUDA_DEBUG_SYNC_ERR;
    } else {
        auto ret = convertYBitDepth(pOutputFrame, pInputFrame, stream);
        if (ret != RGY_ERR_NONE) {
            return ret;
        }
        CUDA_DEBUG_SYNC_ERR;
    }
    // YV12 - UV
    static const auto supportedCspYV12 = make_array<RGY_CSP>(RGY_CSP_YV12, RGY_CSP_YV12_09, RGY_CSP_YV12_10, RGY_CSP_YV12_12, RGY_CSP_YV12_14, RGY_CSP_YV12_16);
    if (std::find(supportedCspYV12.begin(), supportedCspYV12.end(), pOutputFrame->csp) != supportedCspYV12.end()) {
        const auto planeInputU = getPlane(pInputFrame, RGY_PLANE_U);
        const auto planeInputV = getPlane(pInputFrame, RGY_PLANE_V);
        auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
        auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
        //未対応のbit深度の組では何も書かないので、戻り値を捨てると色差が未書き込みのまま成功扱いになる
        //420の色差は輝度の半分の解像度なので、cropも半分にする(輝度用のconvertYBitDepthは使えない)。
        const auto cropC = getPlane(&pCropParam->crop, pInputFrame->csp, RGY_PLANE_U);
        auto sts = convertPlaneBitDepth(&planeOutputU, &planeInputU, &cropC, stream);
        if (sts == RGY_ERR_NONE) {
            sts = convertPlaneBitDepth(&planeOutputV, &planeInputV, &cropC, stream);
        }
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at converting bit depth of chroma planes (%s -> %s): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
            return sts;
        }
        return RGY_ERR_NONE;
    }
    // NV12 - UV
    static const std::map<uint64_t, void (*)(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream)> crop_uv_from_yv12_list = {
        { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_NV12).i, crop_uv_yv12_nv12<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_NV12).i, crop_uv_yv12_nv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_YV12_14, RGY_CSP_NV12).i, crop_uv_yv12_nv12<uint8_t,   8, uint16_t, 14> },
        { RGY_CSP_2(RGY_CSP_YV12_12, RGY_CSP_NV12).i, crop_uv_yv12_nv12<uint8_t,   8, uint16_t, 12> },
        { RGY_CSP_2(RGY_CSP_YV12_10, RGY_CSP_NV12).i, crop_uv_yv12_nv12<uint8_t,   8, uint16_t, 10> },
        { RGY_CSP_2(RGY_CSP_YV12_09, RGY_CSP_NV12).i, crop_uv_yv12_nv12<uint8_t,   8, uint16_t,  9> },
        { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_P010).i, crop_uv_yv12_nv12<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_P010).i, crop_uv_yv12_nv12<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_YV12_14, RGY_CSP_P010).i, crop_uv_yv12_nv12<uint16_t, 16, uint16_t, 14> },
        { RGY_CSP_2(RGY_CSP_YV12_12, RGY_CSP_P010).i, crop_uv_yv12_nv12<uint16_t, 16, uint16_t, 12> },
        { RGY_CSP_2(RGY_CSP_YV12_10, RGY_CSP_P010).i, crop_uv_yv12_nv12<uint16_t, 16, uint16_t, 10> },
        { RGY_CSP_2(RGY_CSP_YV12_09, RGY_CSP_P010).i, crop_uv_yv12_nv12<uint16_t, 16, uint16_t,  9> },

        { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_YUV444   ).i, crop_uv_yv12_yuv444<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_YUV444_16).i, crop_uv_yv12_yuv444<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_YUV444_14).i, crop_uv_yv12_yuv444<uint16_t, 14, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_YUV444_12).i, crop_uv_yv12_yuv444<uint16_t, 12, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_YUV444_10).i, crop_uv_yv12_yuv444<uint16_t, 10, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YV12,    RGY_CSP_YUV444_09).i, crop_uv_yv12_yuv444<uint16_t,  9, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_YUV444   ).i, crop_uv_yv12_yuv444<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_YUV444_16).i, crop_uv_yv12_yuv444<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_YUV444_14).i, crop_uv_yv12_yuv444<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_YUV444_12).i, crop_uv_yv12_yuv444<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_YUV444_10).i, crop_uv_yv12_yuv444<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_YV12_16, RGY_CSP_YUV444_09).i, crop_uv_yv12_yuv444<uint16_t,  9, uint16_t, 16> },
    };
    const auto cspconv = RGY_CSP_2(pInputFrame->csp, pOutputFrame->csp);
    if (crop_uv_from_yv12_list.count(cspconv.i) == 0) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    crop_uv_from_yv12_list.at(cspconv.i)(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
    auto cudaerr = cudaGetLastError();
    if (cudaerr != cudaSuccess) {
        auto sts = err_to_rgy(cudaerr);
        AddMessage(RGY_LOG_ERROR, _T("error at crop_uv_nv12_yv12_list(%s -> %s): %s.\n"),
            RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
        return sts;
    }
    CUDA_DEBUG_SYNC_ERR;
    return RGY_ERR_NONE;

}

RGY_ERR NVEncFilterCspCrop::convertCspFromNV16(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    auto pCropParam = std::dynamic_pointer_cast<NVEncFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    //Y
    if (RGY_CSP_BIT_DEPTH[pInputFrame->csp] == RGY_CSP_BIT_DEPTH[pOutputFrame->csp]) {
        auto sts = copyPlaneAsyncWithCrop(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at cudaMemcpy2DAsync (convertCspFromNV16(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
            return sts;
        }
        CUDA_DEBUG_SYNC_ERR;
    } else {
        auto ret = convertYBitDepth(pOutputFrame, pInputFrame, stream);
        if (ret != RGY_ERR_NONE) {
            return ret;
        }
        CUDA_DEBUG_SYNC_ERR;
    }

    //UV
    static const std::map<uint64_t, void(*)(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream)> convert_from_nv16_list = {
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YV12).i,      crop_uv_nv16_yv12_p<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YV12_16).i,   crop_uv_nv16_yv12_p<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YV12_14).i,   crop_uv_nv16_yv12_p<uint16_t, 14, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YV12_12).i,   crop_uv_nv16_yv12_p<uint16_t, 12, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YV12_10).i,   crop_uv_nv16_yv12_p<uint16_t, 10, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YV12_09).i,   crop_uv_nv16_yv12_p<uint16_t,  9, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YV12).i,      crop_uv_nv16_yv12_p<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YV12_16).i,   crop_uv_nv16_yv12_p<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YV12_14).i,   crop_uv_nv16_yv12_p<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YV12_12).i,   crop_uv_nv16_yv12_p<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YV12_10).i,   crop_uv_nv16_yv12_p<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YV12_09).i,   crop_uv_nv16_yv12_p<uint16_t,  9, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_NV12).i,      crop_uv_nv16_nv12_p<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_P010).i,      crop_uv_nv16_nv12_p<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_NV12).i,      crop_uv_nv16_nv12_p<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_P010).i,      crop_uv_nv16_nv12_p<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YUV444).i,    crop_uv_nv16_yuv444<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YUV444_16).i, crop_uv_nv16_yuv444<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YUV444_14).i, crop_uv_nv16_yuv444<uint16_t, 14, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YUV444_12).i, crop_uv_nv16_yuv444<uint16_t, 12, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YUV444_10).i, crop_uv_nv16_yuv444<uint16_t, 10, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_NV16, RGY_CSP_YUV444_09).i, crop_uv_nv16_yuv444<uint16_t,  9, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YUV444).i,    crop_uv_nv16_yuv444<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YUV444_16).i, crop_uv_nv16_yuv444<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YUV444_14).i, crop_uv_nv16_yuv444<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YUV444_12).i, crop_uv_nv16_yuv444<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YUV444_10).i, crop_uv_nv16_yuv444<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_P210, RGY_CSP_YUV444_09).i, crop_uv_nv16_yuv444<uint16_t,  9, uint16_t, 16> },
    };
    if (interlaced(*pInputFrame) && RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_YUV420) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported interlaced csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    const auto cspconv = RGY_CSP_2(pInputFrame->csp, pOutputFrame->csp);
    if (convert_from_nv16_list.count(cspconv.i) == 0) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    convert_from_nv16_list.at(cspconv.i)(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
    auto cudaerr = cudaGetLastError();
    if (cudaerr != cudaSuccess) {
        auto sts = err_to_rgy(cudaerr);
        AddMessage(RGY_LOG_ERROR, _T("error at convert_from_nv16_list(%s -> %s): %s.\n"),
            RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
        return sts;
    }
    CUDA_DEBUG_SYNC_ERR;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterCspCrop::convertCspFromYUV444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    auto pCropParam = std::dynamic_pointer_cast<NVEncFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    //packed形式の入力は、以下のplanar用の処理に回すと画素の並びを取り違える。
    //専用カーネルがあるのはVUYA→YUV444(8bit)だけで、それ以外は未対応とする。
    if (cspIsPackedYUV(pInputFrame->csp)) {
        if (pInputFrame->csp != RGY_CSP_VUYA || pOutputFrame->csp != RGY_CSP_YUV444) {
            AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
            return RGY_ERR_UNSUPPORTED;
        }
        crop_vuya_yuv444(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        auto cudaerr = cudaGetLastError();
        if (cudaerr != cudaSuccess) {
            auto sts = err_to_rgy(cudaerr);
            AddMessage(RGY_LOG_ERROR, _T("error at crop_vuya_yuv444: %s.\n"), get_err_mes(sts));
            return sts;
        }
        return RGY_ERR_NONE;
    }
    if (pInputFrame->csp == RGY_CSP_YUV444_F32 && pOutputFrame->csp != RGY_CSP_YUV444_F32) {
        RGY_ERR err = RGY_ERR_UNSUPPORTED;
        switch (pOutputFrame->csp) {
        case RGY_CSP_NV12:     err = crop_yuv444_f32_to_yuv420<uint8_t, 8>(pOutputFrame, pInputFrame, &pCropParam->crop, true, stream); break;
        case RGY_CSP_P010:     err = crop_yuv444_f32_to_yuv420<uint16_t, 16>(pOutputFrame, pInputFrame, &pCropParam->crop, true, stream); break;
        case RGY_CSP_YV12:     err = crop_yuv444_f32_to_yuv420<uint8_t, 8>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YV12_09:  err = crop_yuv444_f32_to_yuv420<uint16_t, 9>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YV12_10:  err = crop_yuv444_f32_to_yuv420<uint16_t, 10>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YV12_12:  err = crop_yuv444_f32_to_yuv420<uint16_t, 12>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YV12_14:  err = crop_yuv444_f32_to_yuv420<uint16_t, 14>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YV12_16:  err = crop_yuv444_f32_to_yuv420<uint16_t, 16>(pOutputFrame, pInputFrame, &pCropParam->crop, false, stream); break;
        case RGY_CSP_YUV444:    err = crop_yuv444_f32_to_yuv444<uint8_t, 8>(pOutputFrame, pInputFrame, &pCropParam->crop, stream); break;
        case RGY_CSP_YUV444_09: err = crop_yuv444_f32_to_yuv444<uint16_t, 9>(pOutputFrame, pInputFrame, &pCropParam->crop, stream); break;
        case RGY_CSP_YUV444_10: err = crop_yuv444_f32_to_yuv444<uint16_t, 10>(pOutputFrame, pInputFrame, &pCropParam->crop, stream); break;
        case RGY_CSP_YUV444_12: err = crop_yuv444_f32_to_yuv444<uint16_t, 12>(pOutputFrame, pInputFrame, &pCropParam->crop, stream); break;
        case RGY_CSP_YUV444_14: err = crop_yuv444_f32_to_yuv444<uint16_t, 14>(pOutputFrame, pInputFrame, &pCropParam->crop, stream); break;
        case RGY_CSP_YUV444_16: err = crop_yuv444_f32_to_yuv444<uint16_t, 16>(pOutputFrame, pInputFrame, &pCropParam->crop, stream); break;
        default: break;
        }
        return err;
    }
    if (pOutputFrame->csp == RGY_CSP_YUV444_F32 && pInputFrame->csp != RGY_CSP_YUV444_F32) {
        switch (pInputFrame->csp) {
        case RGY_CSP_YUV444:    return crop_yuv444_to_yuv444_f32<uint8_t, 8>(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        case RGY_CSP_YUV444_09: return crop_yuv444_to_yuv444_f32<uint16_t, 9>(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        case RGY_CSP_YUV444_10: return crop_yuv444_to_yuv444_f32<uint16_t, 10>(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        case RGY_CSP_YUV444_12: return crop_yuv444_to_yuv444_f32<uint16_t, 12>(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        case RGY_CSP_YUV444_14: return crop_yuv444_to_yuv444_f32<uint16_t, 14>(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        case RGY_CSP_YUV444_16: return crop_yuv444_to_yuv444_f32<uint16_t, 16>(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        default: return RGY_ERR_UNSUPPORTED;
        }
    }
    if (RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB) {
        static const std::map<uint64_t, decltype(&crop_yuv444_rgb<uint8_t, 8, uint8_t, 8>)> convert_from_yuv444_to_rgb_list = {
            { RGY_CSP_2(RGY_CSP_YUV444,    RGY_CSP_RGB    ).i, crop_yuv444_rgb<uint8_t,   8, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YUV444_16, RGY_CSP_RGB    ).i, crop_yuv444_rgb<uint8_t,   8, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YUV444_14, RGY_CSP_RGB    ).i, crop_yuv444_rgb<uint8_t,   8, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YUV444_12, RGY_CSP_RGB    ).i, crop_yuv444_rgb<uint8_t,   8, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YUV444_10, RGY_CSP_RGB    ).i, crop_yuv444_rgb<uint8_t,   8, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YUV444,    RGY_CSP_GBR    ).i, crop_yuv444_rgb<uint8_t,   8, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YUV444_16, RGY_CSP_GBR    ).i, crop_yuv444_rgb<uint8_t,   8, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YUV444_14, RGY_CSP_GBR    ).i, crop_yuv444_rgb<uint8_t,   8, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YUV444_12, RGY_CSP_GBR    ).i, crop_yuv444_rgb<uint8_t,   8, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YUV444_10, RGY_CSP_GBR    ).i, crop_yuv444_rgb<uint8_t,   8, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YUV444,    RGY_CSP_RGB_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YUV444_16, RGY_CSP_RGB_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YUV444_14, RGY_CSP_RGB_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YUV444_12, RGY_CSP_RGB_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YUV444_10, RGY_CSP_RGB_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YUV444,    RGY_CSP_BGR_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YUV444_16, RGY_CSP_BGR_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YUV444_14, RGY_CSP_BGR_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YUV444_12, RGY_CSP_BGR_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YUV444_10, RGY_CSP_BGR_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YUV444,    RGY_CSP_GBR_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YUV444_16, RGY_CSP_GBR_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YUV444_14, RGY_CSP_GBR_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YUV444_12, RGY_CSP_GBR_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YUV444_10, RGY_CSP_GBR_16 ).i, crop_yuv444_rgb<uint16_t, 16, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YUV444,    RGY_CSP_RGB_F32).i, crop_yuv444_rgb<float,    32, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YUV444_16, RGY_CSP_RGB_F32).i, crop_yuv444_rgb<float,    32, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YUV444_14, RGY_CSP_RGB_F32).i, crop_yuv444_rgb<float,    32, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YUV444_12, RGY_CSP_RGB_F32).i, crop_yuv444_rgb<float,    32, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YUV444_10, RGY_CSP_RGB_F32).i, crop_yuv444_rgb<float,    32, uint16_t, 10> },
            { RGY_CSP_2(RGY_CSP_YUV444,    RGY_CSP_BGR_F32).i, crop_yuv444_rgb<float,    32, uint8_t,   8> },
            { RGY_CSP_2(RGY_CSP_YUV444_16, RGY_CSP_BGR_F32).i, crop_yuv444_rgb<float,    32, uint16_t, 16> },
            { RGY_CSP_2(RGY_CSP_YUV444_14, RGY_CSP_BGR_F32).i, crop_yuv444_rgb<float,    32, uint16_t, 14> },
            { RGY_CSP_2(RGY_CSP_YUV444_12, RGY_CSP_BGR_F32).i, crop_yuv444_rgb<float,    32, uint16_t, 12> },
            { RGY_CSP_2(RGY_CSP_YUV444_10, RGY_CSP_BGR_F32).i, crop_yuv444_rgb<float,    32, uint16_t, 10> },
        };
        const auto cspconv = RGY_CSP_2(pInputFrame->csp, pOutputFrame->csp);
        if (convert_from_yuv444_to_rgb_list.count(cspconv.i) == 0) {
            AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
            return RGY_ERR_UNSUPPORTED;
        }
        convert_from_yuv444_to_rgb_list.at(cspconv.i)(pOutputFrame, pInputFrame, &pCropParam->crop, pCropParam->matrix, stream);
        auto cudaerr = cudaGetLastError();
        if (cudaerr != cudaSuccess) {
            auto sts = err_to_rgy(cudaerr);
            AddMessage(RGY_LOG_ERROR, _T("error at convert_from_yuv444_to_rgb_list(%s -> %s): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
            return sts;
        }
        return RGY_ERR_NONE;
    }
    if (RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB_PACKED) {
        static const std::map<uint64_t, CropRGBConversion> convert_from_yuv444_to_rgb4_list = {
            { RGY_CSP_2(RGY_CSP_YUV444,    RGY_CSP_RGB32  ).i, { crop_yuv444_rgb4<uint8_t,   8, uint8_t,   8>, crop_yuv444_rgb4<uint8_t,   8, uint8_t,   8, true> } },
            { RGY_CSP_2(RGY_CSP_YUV444_16, RGY_CSP_RGB32  ).i, { crop_yuv444_rgb4<uint8_t,   8, uint16_t, 16>, crop_yuv444_rgb4<uint8_t,   8, uint16_t, 16, true> } },
            { RGY_CSP_2(RGY_CSP_YUV444_14, RGY_CSP_RGB32  ).i, { crop_yuv444_rgb4<uint8_t,   8, uint16_t, 14>, crop_yuv444_rgb4<uint8_t,   8, uint16_t, 14, true> } },
            { RGY_CSP_2(RGY_CSP_YUV444_12, RGY_CSP_RGB32  ).i, { crop_yuv444_rgb4<uint8_t,   8, uint16_t, 12>, crop_yuv444_rgb4<uint8_t,   8, uint16_t, 12, true> } },
            { RGY_CSP_2(RGY_CSP_YUV444_10, RGY_CSP_RGB32  ).i, { crop_yuv444_rgb4<uint8_t,   8, uint16_t, 10>, crop_yuv444_rgb4<uint8_t,   8, uint16_t, 10, true> } },
        };
        const auto cspconv = RGY_CSP_2(pInputFrame->csp, pOutputFrame->csp);
        if (convert_from_yuv444_to_rgb4_list.count(cspconv.i) == 0) {
            AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
            return RGY_ERR_UNSUPPORTED;
        }
        convert_from_yuv444_to_rgb4_list.at(cspconv.i)(pOutputFrame, pInputFrame, *pCropParam, stream);
        auto cudaerr = cudaGetLastError();
        if (cudaerr != cudaSuccess) {
            auto sts = err_to_rgy(cudaerr);
            AddMessage(RGY_LOG_ERROR, _T("error at convert_from_yuv444_to_rgb4_list(%s -> %s): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
            return sts;
        }
        return RGY_ERR_NONE;
    }
    //Y
    if (RGY_CSP_BIT_DEPTH[pInputFrame->csp] == RGY_CSP_BIT_DEPTH[pOutputFrame->csp]) {
        auto sts = copyPlaneAsyncWithCrop(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at cudaMemcpy2DAsync (convertCspFromYUV444(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
            return sts;
        }
        CUDA_DEBUG_SYNC_ERR;
    } else {
        auto ret = convertYBitDepth(pOutputFrame, pInputFrame, stream);
        if (ret != RGY_ERR_NONE) {
            return ret;
        }
        CUDA_DEBUG_SYNC_ERR;
    }

    //UV
    static const std::map<uint64_t, void(*)(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const sInputCrop *pCrop, cudaStream_t stream)> convert_from_yuv444_list = {
        { RGY_CSP_2(RGY_CSP_YUV444,     RGY_CSP_NV12).i, crop_uv_yuv444_nv12<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YUV444,     RGY_CSP_P010).i, crop_uv_yuv444_nv12<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YUV444_09,  RGY_CSP_NV12).i, crop_uv_yuv444_nv12<uint8_t,   8, uint16_t,  9> },
        { RGY_CSP_2(RGY_CSP_YUV444_09,  RGY_CSP_P010).i, crop_uv_yuv444_nv12<uint16_t, 16, uint16_t,  9> },
        { RGY_CSP_2(RGY_CSP_YUV444_10,  RGY_CSP_NV12).i, crop_uv_yuv444_nv12<uint8_t,   8, uint16_t, 10> },
        { RGY_CSP_2(RGY_CSP_YUV444_10,  RGY_CSP_P010).i, crop_uv_yuv444_nv12<uint16_t, 16, uint16_t, 10> },
        { RGY_CSP_2(RGY_CSP_YUV444_12,  RGY_CSP_NV12).i, crop_uv_yuv444_nv12<uint8_t,   8, uint16_t, 12> },
        { RGY_CSP_2(RGY_CSP_YUV444_12,  RGY_CSP_P010).i, crop_uv_yuv444_nv12<uint16_t, 16, uint16_t, 12> },
        { RGY_CSP_2(RGY_CSP_YUV444_14,  RGY_CSP_NV12).i, crop_uv_yuv444_nv12<uint8_t,   8, uint16_t, 14> },
        { RGY_CSP_2(RGY_CSP_YUV444_14,  RGY_CSP_P010).i, crop_uv_yuv444_nv12<uint16_t, 16, uint16_t, 14> },
        { RGY_CSP_2(RGY_CSP_YUV444_16,  RGY_CSP_NV12).i, crop_uv_yuv444_nv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_YUV444_16,  RGY_CSP_P010).i, crop_uv_yuv444_nv12<uint16_t, 16, uint16_t, 16> },

        { RGY_CSP_2(RGY_CSP_YUV444,     RGY_CSP_YV12).i,    crop_uv_yuv444_yv12<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YUV444,     RGY_CSP_YV12_16).i, crop_uv_yuv444_yv12<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YUV444_16,  RGY_CSP_YV12).i,    crop_uv_yuv444_yv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_YUV444_16,  RGY_CSP_YV12_16).i, crop_uv_yuv444_yv12<uint16_t, 16, uint16_t, 16> },

        { RGY_CSP_2(RGY_CSP_YUV444,     RGY_CSP_NV16).i, crop_uv_yuv444_nv16<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YUV444,     RGY_CSP_P210).i, crop_uv_yuv444_nv16<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_YUV444_16,  RGY_CSP_NV16).i, crop_uv_yuv444_nv16<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_YUV444_16,  RGY_CSP_P210).i, crop_uv_yuv444_nv16<uint16_t, 16, uint16_t, 16> },
    };
    const auto cspconv = RGY_CSP_2(pInputFrame->csp, pOutputFrame->csp);
    if (convert_from_yuv444_list.count(cspconv.i) != 0) {
        convert_from_yuv444_list.at(cspconv.i)(pOutputFrame, pInputFrame, &pCropParam->crop, stream);
        auto cudaerr = cudaGetLastError();
        if (cudaerr != cudaSuccess) {
            auto sts = err_to_rgy(cudaerr);
            AddMessage(RGY_LOG_ERROR, _T("error at convert_from_yuv444(%s -> %s): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
            return sts;
        }
        CUDA_DEBUG_SYNC_ERR;
        return RGY_ERR_NONE;
    }
    static const auto supportedCspYUV444 = make_array<RGY_CSP>(RGY_CSP_YUV444, RGY_CSP_YUV444_09, RGY_CSP_YUV444_10, RGY_CSP_YUV444_12, RGY_CSP_YUV444_14, RGY_CSP_YUV444_16, RGY_CSP_YUV444_F32);
    if (std::find(supportedCspYUV444.begin(), supportedCspYUV444.end(), pOutputFrame->csp) != supportedCspYUV444.end()) {
        const auto planeInputU = getPlane(pInputFrame, RGY_PLANE_U);
        const auto planeInputV = getPlane(pInputFrame, RGY_PLANE_V);
        auto planeOutputU = getPlane(pOutputFrame, RGY_PLANE_U);
        auto planeOutputV = getPlane(pOutputFrame, RGY_PLANE_V);
        //未対応のbit深度の組では何も書かないので、戻り値を捨てると色差が未書き込みのまま成功扱いになる
        auto sts = convertYBitDepth(&planeOutputU, &planeInputU, stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = convertYBitDepth(&planeOutputV, &planeInputV, stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        CUDA_DEBUG_SYNC_ERR;
        return RGY_ERR_NONE;
    }
    AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
    //ここでRGY_ERR_NONEを返すと、色差が未書き込みの出力がエラーなしで後段に渡る
    return RGY_ERR_UNSUPPORTED;
}

RGY_ERR NVEncFilterCspCrop::convertCspFromRGB(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    auto pCropParam = std::dynamic_pointer_cast<NVEncFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    static const std::map<uint64_t, CropRGBConversion> convert_from_rgb_list = {
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YUV444).i,    crop_rgb3_yuv444<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YUV444_09).i, crop_rgb3_yuv444<uint16_t,  9, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YUV444_10).i, crop_rgb3_yuv444<uint16_t, 10, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YUV444_12).i, crop_rgb3_yuv444<uint16_t, 12, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YUV444_14).i, crop_rgb3_yuv444<uint16_t, 14, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YUV444_16).i, crop_rgb3_yuv444<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YV12).i,      crop_rgb3_yv12<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YV12_09).i,   crop_rgb3_yv12<uint16_t,  9, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YV12_10).i,   crop_rgb3_yv12<uint16_t, 10, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YV12_12).i,   crop_rgb3_yv12<uint16_t, 12, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YV12_14).i,   crop_rgb3_yv12<uint16_t, 14, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_YV12_16).i,   crop_rgb3_yv12<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_NV12).i,      crop_rgb3_nv12<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB24, RGY_CSP_P010).i,      crop_rgb3_nv12<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YUV444).i,    { crop_rgb4_yuv444<uint8_t,   8, uint8_t, 8>, crop_rgb4_yuv444<uint8_t,   8, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YUV444_09).i, { crop_rgb4_yuv444<uint16_t,  9, uint8_t, 8>, crop_rgb4_yuv444<uint16_t,  9, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YUV444_10).i, { crop_rgb4_yuv444<uint16_t, 10, uint8_t, 8>, crop_rgb4_yuv444<uint16_t, 10, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YUV444_12).i, { crop_rgb4_yuv444<uint16_t, 12, uint8_t, 8>, crop_rgb4_yuv444<uint16_t, 12, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YUV444_14).i, { crop_rgb4_yuv444<uint16_t, 14, uint8_t, 8>, crop_rgb4_yuv444<uint16_t, 14, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YUV444_16).i, { crop_rgb4_yuv444<uint16_t, 16, uint8_t, 8>, crop_rgb4_yuv444<uint16_t, 16, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YV12).i,      { crop_rgb4_yv12<uint8_t,   8, uint8_t, 8>, crop_rgb4_yv12<uint8_t,   8, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YV12_09).i,   { crop_rgb4_yv12<uint16_t,  9, uint8_t, 8>, crop_rgb4_yv12<uint16_t,  9, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YV12_10).i,   { crop_rgb4_yv12<uint16_t, 10, uint8_t, 8>, crop_rgb4_yv12<uint16_t, 10, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YV12_12).i,   { crop_rgb4_yv12<uint16_t, 12, uint8_t, 8>, crop_rgb4_yv12<uint16_t, 12, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YV12_14).i,   { crop_rgb4_yv12<uint16_t, 14, uint8_t, 8>, crop_rgb4_yv12<uint16_t, 14, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_YV12_16).i,   { crop_rgb4_yv12<uint16_t, 16, uint8_t, 8>, crop_rgb4_yv12<uint16_t, 16, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_NV12).i,      { crop_rgb4_nv12<uint8_t,   8, uint8_t, 8>, crop_rgb4_nv12<uint8_t,   8, uint8_t, 8, true> } },
        { RGY_CSP_2(RGY_CSP_RGB32, RGY_CSP_P010).i,      { crop_rgb4_nv12<uint16_t, 16, uint8_t, 8>, crop_rgb4_nv12<uint16_t, 16, uint8_t, 8, true> } },

        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, uint8_t, 8> },

        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, uint16_t, 16> },

        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, uint16_t, 16> },

        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, float, 32> },

        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, float, 32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, float, 32> },

        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444).i,    crop_rgb_yuv444<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444_09).i, crop_rgb_yuv444<uint16_t,  9, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444_10).i, crop_rgb_yuv444<uint16_t, 10, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444_12).i, crop_rgb_yuv444<uint16_t, 12, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444_14).i, crop_rgb_yuv444<uint16_t, 14, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YUV444_16).i, crop_rgb_yuv444<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12).i,      crop_rgb_yv12<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12_09).i,   crop_rgb_yv12<uint16_t,  9, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12_10).i,   crop_rgb_yv12<uint16_t, 10, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12_12).i,   crop_rgb_yv12<uint16_t, 12, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12_14).i,   crop_rgb_yv12<uint16_t, 14, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_YV12_16).i,   crop_rgb_yv12<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_NV12).i,      crop_rgb_nv12<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_GBR, RGY_CSP_P010).i,      crop_rgb_nv12<uint16_t, 16, uint8_t, 8> },

        { RGY_CSP_2(RGY_CSP_RGB,     RGY_CSP_RGB_16).i,   crop_rgb_rgb<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_RGB,     RGY_CSP_RGB_F32).i,  crop_rgb_rgb<float,    32, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_RGB_16,  RGY_CSP_RGB).i,      crop_rgb_rgb<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16,  RGY_CSP_RGB_F32).i,  crop_rgb_rgb<float,    32, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_RGB).i,      crop_rgb_rgb<uint8_t,   8, float,    32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_RGB_16).i,   crop_rgb_rgb<uint16_t, 16, float,    32> },

        { RGY_CSP_2(RGY_CSP_RGB,     RGY_CSP_GBR).i,      crop_rgb_rgb<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_RGB,     RGY_CSP_GBR_16).i,   crop_rgb_rgb<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_RGB_16,  RGY_CSP_GBR).i,      crop_rgb_rgb<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16,  RGY_CSP_GBR_16).i,   crop_rgb_rgb<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_GBR).i,      crop_rgb_rgb<uint8_t,   8, float,    32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_GBR_16).i,   crop_rgb_rgb<uint16_t, 16, float,    32> },

        { RGY_CSP_2(RGY_CSP_RGB,     RGY_CSP_RGB32).i,       crop_rgb_rgb_packed<uint8_t, 8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_RGB,     RGY_CSP_RGBA_FP16_P).i, crop_rgb_rgb_packed<__half, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_RGB_16,  RGY_CSP_RGB32).i,       crop_rgb_rgb_packed<uint8_t, 8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_16,  RGY_CSP_RGBA_FP16_P).i, crop_rgb_rgb_packed<__half, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_RGB32).i,       crop_rgb_rgb_packed<uint8_t, 8, float,    32> },
        { RGY_CSP_2(RGY_CSP_RGB_F32, RGY_CSP_RGBA_FP16_P).i, crop_rgb_rgb_packed<__half, 16, float,    32> },

        { RGY_CSP_2(RGY_CSP_GBR,     RGY_CSP_RGB).i,      crop_rgb_rgb<uint8_t,   8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_GBR,     RGY_CSP_RGB_16).i,   crop_rgb_rgb<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_GBR,     RGY_CSP_RGB_F32).i,  crop_rgb_rgb<float,    32, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_GBR_16,  RGY_CSP_RGB).i,      crop_rgb_rgb<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_GBR_16,  RGY_CSP_RGB_16).i,   crop_rgb_rgb<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_GBR_16,  RGY_CSP_RGB_F32).i,  crop_rgb_rgb<float,    32, uint16_t, 16> },

        { RGY_CSP_2(RGY_CSP_GBR,     RGY_CSP_BGR_16).i,   crop_rgb_rgb<uint16_t, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_GBR,     RGY_CSP_BGR_F32).i,  crop_rgb_rgb<float,    32, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_GBR_16,  RGY_CSP_BGR_16).i,   crop_rgb_rgb<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_GBR_16,  RGY_CSP_BGR_F32).i,  crop_rgb_rgb<float,    32, uint16_t, 16> },

        { RGY_CSP_2(RGY_CSP_GBR,     RGY_CSP_RGB32).i,       crop_rgb_rgb_packed<uint8_t, 8, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_GBR,     RGY_CSP_RGBA_FP16_P).i, crop_rgb_rgb_packed<__half, 16, uint8_t,   8> },
        { RGY_CSP_2(RGY_CSP_GBR_16,  RGY_CSP_RGB32).i,       crop_rgb_rgb_packed<uint8_t, 8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_GBR_16,  RGY_CSP_RGBA_FP16_P).i, crop_rgb_rgb_packed<__half, 16, uint16_t, 16> },

        { RGY_CSP_2(RGY_CSP_BGR_16,  RGY_CSP_RGB).i,      crop_rgb_rgb<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16,  RGY_CSP_RGB_16).i,   crop_rgb_rgb<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16,  RGY_CSP_RGB_F32).i,  crop_rgb_rgb<float,    32, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16,  RGY_CSP_GBR).i,      crop_rgb_rgb<uint8_t,   8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16,  RGY_CSP_GBR_16).i,   crop_rgb_rgb<uint16_t, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16,  RGY_CSP_BGR_F32).i,  crop_rgb_rgb<float,    32, uint16_t, 16> },

        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_RGB).i,      crop_rgb_rgb<uint8_t,   8, float,    32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_RGB_16).i,   crop_rgb_rgb<uint16_t, 16, float,    32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_RGB_F32).i,  crop_rgb_rgb<float,    32, float,    32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_GBR).i,      crop_rgb_rgb<uint8_t,   8, float,    32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_GBR_16).i,   crop_rgb_rgb<uint16_t, 16, float,    32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_BGR_16).i,   crop_rgb_rgb<uint16_t, 16, float,    32> },

        { RGY_CSP_2(RGY_CSP_BGR_16,  RGY_CSP_RGB32).i,       crop_rgb_rgb_packed<uint8_t, 8, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_16,  RGY_CSP_RGBA_FP16_P).i, crop_rgb_rgb_packed<__half, 16, uint16_t, 16> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_RGB32).i,       crop_rgb_rgb_packed<uint8_t, 8, float,    32> },
        { RGY_CSP_2(RGY_CSP_BGR_F32, RGY_CSP_RGBA_FP16_P).i, crop_rgb_rgb_packed<__half, 16, float,    32> },
        
        { RGY_CSP_2(RGY_CSP_RGB32,       RGY_CSP_RGB).i,     crop_rgb_packed_rgb<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB32,       RGY_CSP_RGB_16).i,  crop_rgb_packed_rgb<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB32,       RGY_CSP_RGB_F32).i, crop_rgb_packed_rgb<float,    32, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGBA_FP16_P, RGY_CSP_RGB).i,     crop_rgb_packed_rgb<uint8_t,   8, __half, 16> },
        { RGY_CSP_2(RGY_CSP_RGBA_FP16_P, RGY_CSP_RGB_16).i,  crop_rgb_packed_rgb<uint16_t, 16, __half, 16> },
        { RGY_CSP_2(RGY_CSP_RGBA_FP16_P, RGY_CSP_RGB_F32).i, crop_rgb_packed_rgb<float,    32, __half, 16> },

        { RGY_CSP_2(RGY_CSP_RGB32,       RGY_CSP_GBR).i,     crop_rgb_packed_rgb<uint8_t,   8, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB32,       RGY_CSP_GBR_16).i,  crop_rgb_packed_rgb<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGBA_FP16_P, RGY_CSP_GBR).i,     crop_rgb_packed_rgb<uint8_t,   8, __half, 16> },
        { RGY_CSP_2(RGY_CSP_RGBA_FP16_P, RGY_CSP_GBR_16).i,  crop_rgb_packed_rgb<uint16_t, 16, __half, 16> },

        { RGY_CSP_2(RGY_CSP_RGB32,       RGY_CSP_BGR_16).i,  crop_rgb_packed_rgb<uint16_t, 16, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGB32,       RGY_CSP_BGR_F32).i, crop_rgb_packed_rgb<float,    32, uint8_t, 8> },
        { RGY_CSP_2(RGY_CSP_RGBA_FP16_P, RGY_CSP_BGR_16).i,  crop_rgb_packed_rgb<uint16_t, 16, __half, 16> },
        { RGY_CSP_2(RGY_CSP_RGBA_FP16_P, RGY_CSP_BGR_F32).i, crop_rgb_packed_rgb<float,    32, __half, 16> }
    };
    const auto cspconv = RGY_CSP_2(pInputFrame->csp, pOutputFrame->csp);
    if (convert_from_rgb_list.count(cspconv.i) == 0) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    if (pCropParam->colorrange == RGY_COLORRANGE_FULL && pInputFrame->csp == RGY_CSP_RGB_F32) {
        if (pOutputFrame->csp == RGY_CSP_NV12) {
            crop_rgb_nv12_full<uint8_t, 8, float, 32>(pOutputFrame, pInputFrame, &pCropParam->crop, pCropParam->matrix, stream);
        } else if (pOutputFrame->csp == RGY_CSP_P010) {
            crop_rgb_nv12_full<uint16_t, 16, float, 32>(pOutputFrame, pInputFrame, &pCropParam->crop, pCropParam->matrix, stream);
        } else if (pOutputFrame->csp == RGY_CSP_YV12) {
            crop_rgb_yv12_full<uint8_t, 8, float, 32>(pOutputFrame, pInputFrame, &pCropParam->crop, pCropParam->matrix, stream);
        } else {
            convert_from_rgb_list.at(cspconv.i)(pOutputFrame, pInputFrame, *pCropParam, stream);
        }
    } else {
        convert_from_rgb_list.at(cspconv.i)(pOutputFrame, pInputFrame, *pCropParam, stream);
    }
    auto cudaerr = cudaGetLastError();
    if (cudaerr != cudaSuccess) {
        auto sts = err_to_rgy(cudaerr);
        AddMessage(RGY_LOG_ERROR, _T("error at convert_from_rgb_list(%s -> %s): %s.\n"),
            RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(sts));
        return sts;
    }
    CUDA_DEBUG_SYNC_ERR;
    return RGY_ERR_NONE;
}

NVEncFilterCspCrop::NVEncFilterCspCrop() {
    m_name = _T("copy/cspconv/crop");
}

NVEncFilterCspCrop::~NVEncFilterCspCrop() {
    close();
}

static std::pair<int, int> cropAlignMaskFromCsp(const RGY_CSP csp) {
    switch (RGY_CSP_CHROMA_FORMAT[csp]) {
    case RGY_CHROMAFMT_YUV420: return std::make_pair(1, 1);
    case RGY_CHROMAFMT_YUV422: return std::make_pair(1, 0);
    default:                   return std::make_pair(0, 0);
    }
}

static bool cropAlignedToCsp(const sInputCrop& crop, const RGY_CSP csp) {
    const auto mask = cropAlignMaskFromCsp(csp);
    return (crop.e.left & mask.first) == 0 && (crop.e.right & mask.first) == 0
        && (crop.e.up & mask.second) == 0 && (crop.e.bottom & mask.second) == 0;
}

static bool sizeAlignedToCsp(const int width, const int height, const RGY_CSP csp) {
    const auto mask = cropAlignMaskFromCsp(csp);
    return (width & mask.first) == 0 && (height & mask.second) == 0;
}

static bool cspCanUseYUV444IntermediateForCrop(const RGY_CSP csp) {
    if (rgy_csp_has_alpha(csp) || rgy_chromafmt_is_rgb(RGY_CSP_CHROMA_FORMAT[csp])) {
        return false;
    }
    return RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_YUV420
        || RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_YUV422
        || RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_YUV444;
}

static RGY_CSP yuv444IntermediateCspForCrop(const RGY_CSP csp) {
    return (RGY_CSP_BIT_DEPTH[csp] > 8) ? RGY_CSP_YUV444_16 : RGY_CSP_YUV444;
}

//packed YUVへ書き出す変換カーネルはない
static bool cspIsPackedYUV(const RGY_CSP csp) {
    switch (csp) {
    case RGY_CSP_YUY2:
    case RGY_CSP_UYVY:
    case RGY_CSP_Y210:
    case RGY_CSP_Y216:
    case RGY_CSP_VUYA:
    case RGY_CSP_VUYA_16:
    case RGY_CSP_Y410:
    case RGY_CSP_Y416:
        return true;
    default:
        return false;
    }
}

RGY_ERR NVEncFilterCspCrop::init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    RGY_ERR sts = RGY_ERR_NONE;
    m_pLog = pPrintMes;
    m_cropChain.clear();
    auto pCropParam = std::dynamic_pointer_cast<NVEncFilterParamCrop>(pParam);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    //フィルタ名の調整
    m_name = _T("");
    if (cropEnabled(pCropParam->crop)) {
        m_name += _T("crop");
    }
    if (pCropParam->frameOut.csp != pCropParam->frameIn.csp) {
        m_name += (m_name.length()) ? _T("/cspconv") : _T("cspconv");
    }
    if (m_name.length() == 0) {
        const auto memcpyKind = getCudaMemcpyKind(pParam->frameIn.mem_type, pParam->frameOut.mem_type);
        m_name += getCudaMemcpyKindStr(memcpyKind);
    }
    //yuv422->yuv420のインタレ対応の変換はないので、yuv444を経由するようにする
    if (RGY_CSP_CHROMA_FORMAT[pCropParam->frameIn.csp] == RGY_CHROMAFMT_YUV422
        && RGY_CSP_CHROMA_FORMAT[pCropParam->frameOut.csp] == RGY_CHROMAFMT_YUV420
        && (pCropParam->frameIn.picstruct & RGY_PICSTRUCT_INTERLACED) != 0) {
        pCropParam->frameOut.csp = (RGY_CSP_BIT_DEPTH[pCropParam->frameOut.csp] > 8) ? RGY_CSP_YUV444_16 : RGY_CSP_YUV444;
    }
    //cspの組だけで変換できないと分かるものは初期化で断る。それ以外の非対応(インタレ等を含む)は実行時に返す。
    if (pCropParam->frameOut.csp != pCropParam->frameIn.csp
        //NV24はchroma formatがYUV444のため、3面のplanarとして読んで存在しない面(nullptr)にアクセスしてしまう
        && (pCropParam->frameIn.csp == RGY_CSP_NV24
            //packed YUVは1面目のコピーがpitch不足のCUDAエラーになり、非対応と区別できない
            || cspIsPackedYUV(pCropParam->frameOut.csp))) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pCropParam->frameIn.csp], RGY_CSP_NAMES[pCropParam->frameOut.csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    pCropParam->frameOut.picstruct = pCropParam->frameIn.picstruct;
    pCropParam->frameOut.height = pCropParam->frameIn.height - pCropParam->crop.e.bottom - pCropParam->crop.e.up;
    pCropParam->frameOut.width = pCropParam->frameIn.width - pCropParam->crop.e.left - pCropParam->crop.e.right;
    if (pCropParam->frameOut.height <= 0 || pCropParam->frameOut.width <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("crop size is too big.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    if (!cropAlignedToCsp(pCropParam->crop, pCropParam->frameIn.csp)) {
        if (interlaced(pCropParam->frameIn)
            || !cspCanUseYUV444IntermediateForCrop(pCropParam->frameIn.csp)
            || !cspCanUseYUV444IntermediateForCrop(pCropParam->frameOut.csp)
            || !sizeAlignedToCsp(pCropParam->frameOut.width, pCropParam->frameOut.height, pCropParam->frameOut.csp)
            || pCropParam->frameIn.mem_type != pCropParam->frameOut.mem_type) {
            AddMessage(RGY_LOG_ERROR, _T("crop not aligned to input chroma subsampling (%d,%d,%d,%d) for %s.\n"),
                pCropParam->crop.e.left, pCropParam->crop.e.up, pCropParam->crop.e.right, pCropParam->crop.e.bottom,
                RGY_CSP_NAMES[pCropParam->frameIn.csp]);
            return RGY_ERR_INVALID_PARAM;
        }

        RGYFrameInfo chainFrame = pCropParam->frameIn;
        auto addCropChain = [&](const RGY_CSP outCsp, const sInputCrop& crop) {
            auto filter = std::make_unique<NVEncFilterCspCrop>();
            auto param = std::make_shared<NVEncFilterParamCrop>();
            param->frameIn = chainFrame;
            param->frameOut = chainFrame;
            param->frameOut.csp = outCsp;
            param->frameOut.bitdepth = RGY_CSP_BIT_DEPTH[param->frameOut.csp];
            param->baseFps = pCropParam->baseFps;
            param->matrix = pCropParam->matrix;
            param->colorrange = pCropParam->colorrange;
            param->crop = crop;
            param->bOutOverwrite = pCropParam->bOutOverwrite;
            auto ret = filter->init(param, pPrintMes);
            if (ret != RGY_ERR_NONE) {
                return ret;
            }
            chainFrame = param->frameOut;
            m_cropChain.push_back(std::move(filter));
            return RGY_ERR_NONE;
        };

        const auto cropCsp = yuv444IntermediateCspForCrop(pCropParam->frameIn.csp);
        const auto noCrop = initCrop();
        sts = addCropChain(cropCsp, noCrop);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = addCropChain(cropCsp, pCropParam->crop);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = addCropChain(pCropParam->frameOut.csp, noCrop);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        pCropParam->frameOut = chainFrame;
        setFilterInfo(pCropParam->print());
        m_param = pCropParam;
        return RGY_ERR_NONE;
    }

    sts = AllocFrameBuf(pCropParam->frameOut, 1);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory: %s.\n"), get_err_mes(sts));
        return sts;
    }
    for (int i = 0; i < RGY_CSP_PLANES[pParam->frameOut.csp]; i++) {
        pCropParam->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i]; //以前は[0]固定で、プレーンごとにpitchが異なるcspで下流のpitchが壊れていた
    }

    //フィルタ情報の調整
    setFilterInfo(pCropParam->print());
    m_param = pCropParam;
    return sts;
}

tstring NVEncFilterParamCrop::print() const {
    tstring filterInfo;
    if (cropEnabled(crop)) {
        filterInfo += strsprintf(_T("crop: %d,%d,%d,%d"), crop.e.left, crop.e.up, crop.e.right, crop.e.bottom);
    }
    if (frameOut.csp != frameIn.csp) {
        filterInfo += (filterInfo.length()) ? _T("/cspconv") : _T("cspconv");
        filterInfo += strsprintf(_T("(%s -> %s)"), RGY_CSP_NAMES[frameIn.csp], RGY_CSP_NAMES[frameOut.csp]);
        if (   RGY_CSP_CHROMA_FORMAT[frameIn.csp]  == RGY_CHROMAFMT_RGB
            || RGY_CSP_CHROMA_FORMAT[frameOut.csp] == RGY_CHROMAFMT_RGB) {
            if (   matrix == RGY_MATRIX_BT709
                || matrix == RGY_MATRIX_BT470_BG
                || matrix == RGY_MATRIX_ST170_M
                || matrix == RGY_MATRIX_BT2020_NCL
                || matrix == RGY_MATRIX_BT2020_CL) {
                //filterInfo += strsprintf(_T(" [%s]"), get_cx_desc(list_colormatrix, matrix));
            }
        }
    }
    if (filterInfo.length() == 0) {
        filterInfo += getCudaMemcpyKindStr(frameIn.mem_type, frameOut.mem_type);
    }
    return filterInfo;
}

// P010/P210の上位詰め出力で、切り捨て前に指定精度へ丸める。
template<int depth>
__global__ void kernel_round_output(uint8_t *dst, int pitch, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        auto line = (uint16_t *)(dst + (size_t)y * pitch);
        line[x] = (uint16_t)(conv_bit_depth_<depth, 16, 0>(line[x]) << (16 - depth));
    }
}

template<int depth>
static RGY_ERR round_output(RGYFrameInfo *frame, cudaStream_t stream) {
    for (const auto plane : { RGY_PLANE_Y, RGY_PLANE_C }) {
        const auto dst = getPlane(frame, plane);
        const dim3 block(32, 8);
        const dim3 grid(divCeil(frame->width, block.x), divCeil(dst.height, block.y));
        kernel_round_output<depth><<<grid, block, 0, stream>>>(dst.ptr[0], dst.pitch[0], frame->width, dst.height);
        const auto err = cudaGetLastError();
        if (err != cudaSuccess) return err_to_rgy(err);
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterCspCrop::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) {
    RGY_ERR sts = RGY_ERR_NONE;

    if (pInputFrame->ptr[0] == nullptr) {
        return sts;
    }

    if (m_cropChain.size() > 0) {
        RGYFrameInfo inputFrame = *pInputFrame;
        RGYFrameInfo *pChainInput = &inputFrame;
        RGYFrameInfo *pChainOutput[1] = { nullptr };
        int chainOutputNum = 0;
        for (size_t ichain = 0; ichain < m_cropChain.size(); ichain++) {
            pChainOutput[0] = nullptr;
            chainOutputNum = 0;
            auto ppOutput = (ichain + 1 == m_cropChain.size()) ? ppOutputFrames : pChainOutput;
            sts = m_cropChain[ichain]->filter(pChainInput, ppOutput, &chainOutputNum, stream);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            pChainInput = ppOutput[0];
        }
        *pOutputFrameNum = chainOutputNum;
        return sts;
    }

    *pOutputFrameNum = 1;
    if (ppOutputFrames[0] == nullptr) {
        auto pOutFrame = m_frameBuf[m_nFrameIdx].get();
        ppOutputFrames[0] = &pOutFrame->frame;
        m_nFrameIdx = (m_nFrameIdx + 1) % m_frameBuf.size();
    }
    auto pCropParam = std::dynamic_pointer_cast<NVEncFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const auto memcpyKind = getCudaMemcpyKind(pInputFrame->mem_type, ppOutputFrames[0]->mem_type);
    ppOutputFrames[0]->picstruct = pInputFrame->picstruct;
    if (m_param->frameOut.csp == m_param->frameIn.csp) {
        auto cudaMemcpyErrMes = [&](RGY_ERR sts, const TCHAR *mes) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s (filter(%s)): %s.\n"),
                mes, RGY_CSP_NAMES[pInputFrame->csp], get_err_mes(sts));
            return sts;
        };
#if 1
        if (!cropEnabled(pCropParam->crop)) {
            //cropがなければ、一度に転送可能
            sts = copyFrameAsync(ppOutputFrames[0], pInputFrame, stream);;
            if (sts != RGY_ERR_NONE) {
                return cudaMemcpyErrMes(sts, _T("cudaMemcpy2DAsyncAll"));
            };
            CUDA_DEBUG_SYNC_ERR;
        } else {
            //NV12/P010のUV面も、面ごとのcrop(上下は半分、左右はインタリーブなのでそのまま)で同じようにコピーできる。
            //以前のNV12専用の経路はコピー幅が入力幅で、色差の入力pitchにY面の値を使っていた。
            for (int iplane = 0; iplane < RGY_CSP_PLANES[pInputFrame->csp]; iplane++) {
                const auto planeInput = getPlane(pInputFrame, (RGY_PLANE)iplane);
                auto planeOutput = getPlane(ppOutputFrames[0], (RGY_PLANE)iplane);
                //YUVA420のA面は輝度と同じ解像度なので、色差のように半分にしない。
                const auto planeCrop = (iplane == RGY_PLANE_A) ? pCropParam->crop : getPlane(&pCropParam->crop, pInputFrame->csp, (RGY_PLANE)iplane);
                sts = copyPlaneAsyncWithCrop(&planeOutput, &planeInput, &planeCrop, stream);
                if (sts != RGY_ERR_NONE) {
                    return cudaMemcpyErrMes(sts, _T("cudaMemcpy2DAsync_crop"));
                }
            }
            CUDA_DEBUG_SYNC_ERR;
        }
#else
        if (pCropParam->frameOut.csp == RGY_CSP_NV12) {
            dim3 blockSize(32, 4);
            dim3 gridSize(divCeil(pCropParam->frameOut.width, blockSize.x), divCeil(pCropParam->frameOut.height, blockSize.y));
            kernel_crop_nv12_nv12<uint8_t><<<gridSize, blockSize, 0, stream>>>((uint8_t *)ppOutputFrames[0]->ptr, (uint8_t *)pInputFrame->ptr, pInputFrame->pitch);
        } else {
            AddMessage(RGY_LOG_ERROR, _T("unsupported output csp.\n"));
            return NV_ENC_ERR_UNSUPPORTED_PARAM;
        }
#endif
    } else if (memcpyKind != cudaMemcpyDeviceToDevice) {
        AddMessage(RGY_LOG_ERROR, _T("converting csp while copying from host to device is not supported.\n"));
        return RGY_ERR_UNSUPPORTED;
    } else {
        //色空間変換
        static const auto supportedCspNV12   = make_array<RGY_CSP>(RGY_CSP_NV12, RGY_CSP_P010, RGY_CSP_NV12A, RGY_CSP_P010A);
        if (std::find(supportedCspNV12.begin(), supportedCspNV12.end(), pCropParam->frameIn.csp) != supportedCspNV12.end()) {
            sts = convertCspFromNV12(ppOutputFrames[0], pInputFrame, stream);
        } else if (RGY_CSP_CHROMA_FORMAT[pCropParam->frameIn.csp] == RGY_CHROMAFMT_YUV420) {
            sts = convertCspFromYV12(ppOutputFrames[0], pInputFrame, stream);
        } else if (RGY_CSP_CHROMA_FORMAT[pCropParam->frameIn.csp] == RGY_CHROMAFMT_YUV422) {
            sts = convertCspFromNV16(ppOutputFrames[0], pInputFrame, stream);
        } else if (RGY_CSP_CHROMA_FORMAT[pCropParam->frameIn.csp] == RGY_CHROMAFMT_YUV444) {
            sts = convertCspFromYUV444(ppOutputFrames[0], pInputFrame, stream);
        } else if (RGY_CSP_CHROMA_FORMAT[pCropParam->frameIn.csp] == RGY_CHROMAFMT_RGB || RGY_CSP_CHROMA_FORMAT[pCropParam->frameIn.csp] == RGY_CHROMAFMT_RGB_PACKED) {
            sts = convertCspFromRGB(ppOutputFrames[0], pInputFrame, stream);
        } else {
            AddMessage(RGY_LOG_ERROR, _T("converting csp from %s is not supported.\n"), RGY_CSP_NAMES[pCropParam->frameIn.csp]);
            sts = RGY_ERR_UNSUPPORTED;
        }
        //変換の失敗はここで返す。以前はアルファのコピーの戻り値で上書きされ、
        //未対応の変換でも成功扱いになって、壊れた出力がそのままエンコードされていた。
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = copyPlaneAlphaAsync(ppOutputFrames[0], pInputFrame, stream, &pCropParam->crop);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("Failed to copy alpha plane: %s.\n"), get_err_mes(sts));
            return sts;
        }
    }
    const auto& out = pCropParam->frameOut;
    if (sts == RGY_ERR_NONE && out.mem_type == RGY_MEM_TYPE_GPU
        && (out.csp == RGY_CSP_P010 || out.csp == RGY_CSP_P210)
        && RGY_CSP_BIT_DEPTH[pInputFrame->csp] > out.bitdepth) {
        switch (out.bitdepth) {
        case 10: return round_output<10>(ppOutputFrames[0], stream);
        case 12: return round_output<12>(ppOutputFrames[0], stream);
        case 14: return round_output<14>(ppOutputFrames[0], stream);
        }
    }
    return sts;
}

void NVEncFilterCspCrop::close() {
    m_cropChain.clear();
    m_frameBuf.clear();
}


// VFG用にBT.2020 NCLのP010とRGB10A2をGPU上で相互変換する。
// P010の上位10bitを入力のレンジに応じて正規化する。
// RGB10A2のフルレンジRGB′にはPQまたはHLGの信号値を格納し、伝達特性は変換しない。
// Rは0–9bit、Gは10–19bit、Bは20–29bit、不透明アルファは30–31bit。
namespace nvvfx_rgb10a2 {

__device__ __forceinline__ float saturate01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

__device__ __forceinline__ unsigned quant10(float v) {
    return (unsigned)__float2int_rn(saturate01(v) * 1023.0f);
}

__device__ __forceinline__ unsigned video10(float v, float center, float scale, int minimum, int maximum) {
    const int q = __float2int_rn(center + scale * v);
    return (unsigned)min(max(q, minimum), maximum);
}

__device__ __forceinline__ void yuvToRgb(float y, float cb, float cr, bool fullrange,
                                         float& r, float& g, float& b) {
    const float yp = (y - (fullrange ? 0.0f : 64.0f)) / (fullrange ? 1023.0f : 876.0f);
    const float u = (cb - 512.0f) / (fullrange ? 1023.0f : 896.0f);
    const float v = (cr - 512.0f) / (fullrange ? 1023.0f : 896.0f);
    r = saturate01(yp + 1.4746f * v);
    g = saturate01(yp - 0.16455312684f * u - 0.57135312684f * v);
    b = saturate01(yp + 1.8814f * u);
}

__device__ __forceinline__ uint32_t packRgb(float r, float g, float b) {
    return quant10(r) | (quant10(g) << 10) | (quant10(b) << 20) | (3u << 30);
}

__device__ __forceinline__ void rgbToYuv(uint32_t packed, float& y, float& u, float& v) {
    const float r = (float)(packed & 1023u) * (1.0f / 1023.0f);
    const float g = (float)((packed >> 10) & 1023u) * (1.0f / 1023.0f);
    const float b = (float)((packed >> 20) & 1023u) * (1.0f / 1023.0f);
    y = 0.2627f * r + 0.6780f * g + 0.0593f * b;
    u = (b - y) * (1.0f / 1.8814f);
    v = (r - y) * (1.0f / 1.4746f);
}

__global__ void p010ToRgbKernel(const uint8_t* srcY, const uint8_t* srcUV, int srcPitch,
                                uint8_t* dstRgb, int dstPitch, int width, int height, bool fullrange) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const auto yRow = reinterpret_cast<const uint16_t*>(srcY + (size_t)y * srcPitch);
    const unsigned y10 = yRow[x] >> 6;
    const auto uv = reinterpret_cast<const uint16_t*>(srcUV);
    const float cb = sample_chroma420<uint16_t, true>(uv, srcPitch, 0, width / 2 - 1, 0, height / 2 - 1, x, y, 0) * (1.0f / 64.0f);
    const float cr = sample_chroma420<uint16_t, true>(uv, srcPitch, 0, width / 2 - 1, 0, height / 2 - 1, x, y, 1) * (1.0f / 64.0f);
    float r, g, b;
    yuvToRgb(y10, cb, cr, fullrange, r, g, b);
    reinterpret_cast<uint32_t*>(dstRgb + (size_t)y * dstPitch)[x] = packRgb(r, g, b);
}

__global__ void rgbToP010Kernel(const uint8_t* srcRgb, int srcPitch,
                                uint8_t* dstY, uint8_t* dstUV, int dstPitch,
                                int width, int height, bool fullrange) {
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;
    const int x = bx * 2, y = by * 2;
    if (x + 1 >= width || y + 1 >= height) return;
    float avgU = 0.f, avgV = 0.f;
    for (int dy = 0; dy < 2; ++dy) {
        auto outY = reinterpret_cast<uint16_t*>(dstY + (size_t)(y + dy) * dstPitch);
        const auto in = reinterpret_cast<const uint32_t*>(srcRgb + (size_t)(y + dy) * srcPitch);
        for (int dx = 0; dx < 2; ++dx) {
            float yp, u, v;
            rgbToYuv(in[x + dx], yp, u, v);
            outY[x + dx] = (uint16_t)(video10(yp, fullrange ? 0.f : 64.f, fullrange ? 1023.f : 876.f, fullrange ? 0 : 64, fullrange ? 1023 : 940) << 6);
            avgU += u;
            avgV += v;
        }
    }
    auto outUV = reinterpret_cast<uint16_t*>(dstUV + (size_t)by * dstPitch);
    outUV[bx * 2]     = (uint16_t)(video10(avgU * .25f, 512.f, fullrange ? 1023.f : 896.f, fullrange ? 0 : 64, fullrange ? 1023 : 960) << 6);
    outUV[bx * 2 + 1] = (uint16_t)(video10(avgV * .25f, 512.f, fullrange ? 1023.f : 896.f, fullrange ? 0 : 64, fullrange ? 1023 : 960) << 6);
}
} // namespace nvvfx_rgb10a2

cudaError_t runNvvfxP010ToRGB10A2(
    const uint8_t* y, const uint8_t* uv, int srcPitch,
    uint8_t* rgb, int rgbPitch, int width, int height, bool fullrange, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    nvvfx_rgb10a2::p010ToRgbKernel<<<grid, block, 0, stream>>>(
        y, uv, srcPitch, rgb, rgbPitch, width, height, fullrange);
    return cudaPeekAtLastError();
}

cudaError_t runNvvfxRGB10A2ToP010(
    const uint8_t* rgb, int rgbPitch,
    uint8_t* y, uint8_t* uv, int dstPitch,
    int width, int height, bool fullrange, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(((width / 2) + block.x - 1) / block.x,
                    ((height / 2) + block.y - 1) / block.y);
    nvvfx_rgb10a2::rgbToP010Kernel<<<grid, block, 0, stream>>>(
        rgb, rgbPitch, y, uv, dstPitch, width, height, fullrange);
    return cudaPeekAtLastError();
}
