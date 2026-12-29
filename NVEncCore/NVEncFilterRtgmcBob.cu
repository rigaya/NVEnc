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

#include "convert_csp.h"
#include "NVEncFilterRtgmc.h"
#include "rgy_cuda_util_kernel.h"
#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)

static const int RTGMC_BOB_BLOCK_X = 32;
static const int RTGMC_BOB_BLOCK_Y = 8;

template<typename Type>
struct alignas(4 * sizeof(Type)) BobPixels {
    Type v[4];
};

template<typename Type>
__device__ BobPixels<Type> bobRead4(const uint8_t *src, int x, int y, int pitch, int width, int height) {
    const auto row = (const Type *)(src + clamp(y, 0, height - 1) * pitch);
    if (x + 3 < width && ((uintptr_t)row % alignof(BobPixels<Type>)) == 0) {
        return ((const BobPixels<Type> *)row)[x / 4];
    }
    BobPixels<Type> pixels;
    #pragma unroll
    for (int i = 0; i < 4; i++) pixels.v[i] = row[min(x + i, width - 1)];
    return pixels;
}

// Mitchell & Netravali, "Reconstruction Filters in Computer Graphics", SIGGRAPH 1988.
__device__ float mitchell_netravali_weight(const float x, const float b, const float c) {
    const float ax = fabsf(x);
    if (ax < 1.0f) {
        return ((12.0f - 9.0f * b - 6.0f * c) * ax * ax * ax
              + (-18.0f + 12.0f * b + 6.0f * c) * ax * ax
              + (6.0f - 2.0f * b)) / 6.0f;
    }
    if (ax < 2.0f) {
        return ((-b - 6.0f * c) * ax * ax * ax
              + (6.0f * b + 30.0f * c) * ax * ax
              + (-12.0f * b - 48.0f * c) * ax
              + (8.0f * b + 24.0f * c)) / 6.0f;
    }
    return 0.0f;
}

template<typename Type>
__device__ BobPixels<Type> bobInterpolate(
    const uint8_t *__restrict__ src, const int ix, const int iy,
    const int pitch, const int width, const int height,
    const int preservedParity, const int phaseQuarter, const int maxVal
) {
    const int sourceHeight = (height + 1 - preservedParity) >> 1;
    const float cropStart = 0.25f * (float)phaseQuarter;
    const float fieldPosRaw = cropStart - 0.25f + 0.5f * (float)iy;
    const float fieldPos = clamp(fieldPosRaw, 0.0f, (float)(sourceHeight - 1));
    int endTapField = (int)(fieldPosRaw + 2.0f);
    if (endTapField > sourceHeight - 1) {
        endTapField = sourceHeight - 1;
    }
    int firstTapField = endTapField - 3;
    if (firstTapField < 0) {
        firstTapField = 0;
    }
    float weightSum = 0.0f;
    float interp[4] = {};

    for (int tap = 0; tap < 4; tap++) {
        const int tapField = firstTapField + tap;
        const int tapY = preservedParity + tapField * 2;
        const float tapWeight = mitchell_netravali_weight((float)tapField - fieldPos, 0.0f, 0.5f);
        const auto pixels = bobRead4<Type>(src, ix, tapY, pitch, width, height);
        #pragma unroll
        for (int i = 0; i < 4; i++) interp[i] += (float)pixels.v[i] * tapWeight;
        weightSum += tapWeight;
    }
    BobPixels<Type> result;
    #pragma unroll
    for (int i = 0; i < 4; i++) result.v[i] = (Type)clamp((int)(interp[i] / weightSum + 0.5f), 0, maxVal);
    return result;
}

template<typename Type>
__global__ void kernel_rtgmc_bob(
    uint8_t *__restrict__ pDst, const int dstPitch,
    const uint8_t *__restrict__ pSrc, const int srcPitch,
    const int width,
    const int height,
    const int max_val,
    const int preservedParity,
    const int phaseQuarter
) {
    const int ix = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= width || iy >= height) return;

    // 同じ行の4画素で補間係数を共有し、右端の端数だけ個別に書き込む。
    BobPixels<Type> value;
    if ((iy & 1) == preservedParity) {
        value = bobRead4<Type>(pSrc, ix, iy, srcPitch, width, height);
        // 16bit格納の10/12bit入力ではコピー行にも元の上限処理を適用する。
        if constexpr (sizeof(Type) > 1) {
            #pragma unroll
            for (int i = 0; i < 4; i++) value.v[i] = (Type)min((int)value.v[i], max_val);
        }
    } else {
        value = bobInterpolate<Type>(pSrc, ix, iy, srcPitch, width, height, preservedParity, phaseQuarter, max_val);
    }
    Type *row = (Type *)(pDst + iy * dstPitch);
    if (ix + 3 < width && ((uintptr_t)row % alignof(BobPixels<Type>)) == 0) {
        ((BobPixels<Type> *)row)[ix / 4] = value;
    } else {
        for (int i = 0; i < 4 && ix + i < width; i++) row[ix + i] = value.v[i];
    }
}

struct BobPlane {
    uint8_t *dst;
    const uint8_t *src;
    int dstPitch, srcPitch, width, height;
};

// Yの下に左右に並べたU/Vを配置し、保存行と補間行で同じ入力を共有する。
__global__ void kernel_rtgmc_bob_yv12(BobPlane y, BobPlane u, BobPlane v, int parity) {
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    const int row = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    const bool chroma = row >= y.height;
    const auto plane = chroma ? (x < u.width ? u : v) : y;
    const int col = (x - (chroma && x >= u.width ? u.width : 0)) / 16;
    const int pair = row - (chroma ? y.height : 0);
    if (x >= y.width || pair >= plane.height) return;
    const int copyY = pair + parity;
    const int interpY = pair + 1 - parity;
    const auto load = [&](int sy) { return ((const uint4 *)(plane.src + sy * plane.srcPitch))[col]; };
    const uint4 saved = load(copyY);
    ((uint4 *)(plane.dst + copyY * plane.dstPitch))[col] = saved;
    const int last = plane.height / 2 - 1;
    const float pos = clamp(0.5f * interpY - 0.5f * parity, 0.0f, (float)last);
    const int first = max(0, min((int)(pos + 2.0f), last) - 3);
    float sums[16] = {};
    float weights = 0.0f;
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        const int sy = parity + 2 * (first + t);
        const uint4 val = sy == copyY ? saved : load(sy);
        const float w = mitchell_netravali_weight(first + t - pos, 0.0f, 0.5f);
        weights += w;
        #pragma unroll
        for (int i = 0; i < 16; i++) sums[i] += ((const uint8_t *)&val)[i] * w;
    }
    uint4 out;
    #pragma unroll
    for (int i = 0; i < 16; i++) ((uint8_t *)&out)[i] = (uint8_t)clamp((int)(sums[i] / weights + 0.5f), 0, 255);
    ((uint4 *)(plane.dst + interpY * plane.dstPitch))[col] = out;
}

tstring NVEncFilterParamRtgmcBob::print() const {
    const TCHAR *orderStr = _T("auto");
    if (order == RGYRtgmcBobFieldOrder::TFF) {
        orderStr = _T("tff");
    } else if (order == RGYRtgmcBobFieldOrder::BFF) {
        orderStr = _T("bff");
    }
    return strsprintf(_T("rtgmc-bob: order=%s"), orderStr);
}

NVEncFilterRtgmcBob::NVEncFilterRtgmcBob() :
    NVEncFilter(),
    m_buildOptions(),
    m_defaultTff(true) {
    m_name = _T("rtgmc-bob");
}

NVEncFilterRtgmcBob::~NVEncFilterRtgmcBob() {
    close();
}

RGY_ERR NVEncFilterRtgmcBob::checkParam(const std::shared_ptr<NVEncFilterParamRtgmcBob> prm) {
    if (prm->frameOut.height <= 0 || prm->frameOut.width <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->frameOut.csp == RGY_CSP_NA || RGY_CSP_PLANES[prm->frameOut.csp] <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid colorspace.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterRtgmcBob::init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamRtgmcBob>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    auto sts = checkParam(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    prm->frameOut.picstruct = RGY_PICSTRUCT_FRAME;
    m_pathThrough = FILTER_PATHTHROUGH_NONE;
    pParam->baseFps *= 2;

    auto prmPrev = std::dynamic_pointer_cast<NVEncFilterParamRtgmcBob>(m_param);
    if (!prmPrev
        || RGY_CSP_BIT_DEPTH[prmPrev->frameOut.csp] != RGY_CSP_BIT_DEPTH[pParam->frameOut.csp]) {
        const int bitDepth = RGY_CSP_BIT_DEPTH[prm->frameOut.csp];
        const int maxVal = (1 << bitDepth) - 1;
        m_buildOptions = strsprintf("-D Type=%s -D bit_depth=%d -D max_val=%d -D rtgmc_bob_block_x=%d -D rtgmc_bob_block_y=%d",
            bitDepth > 8 ? "ushort" : "uchar",
            bitDepth, maxVal,
            RTGMC_BOB_BLOCK_X, RTGMC_BOB_BLOCK_Y);
        AddMessage(RGY_LOG_DEBUG, _T("Using CUDA kernel for rtgmc-bob: %s\n"),
            char_to_tstring(m_buildOptions).c_str());
    }

    m_outputFramePool = std::make_shared<NVRtgmcSharedFramePool>("RTGMC bob");
    auto probe = m_outputFramePool->acquire(&prm->frameOut);
    if (!probe) return RGY_ERR_MEMORY_ALLOC;
    for (int i = 0; i < RGY_CSP_PLANES[prm->frameOut.csp]; i++) {
        prm->frameOut.pitch[i] = probe->frame.pitch[i];
    }

    m_defaultTff = (prm->frameIn.picstruct & RGY_PICSTRUCT_BFF) == 0;
    setFilterInfo(prm->print() + _T("\n                         auto-order-fallback=") + (m_defaultTff ? _T("tff") : _T("bff")));
    m_param = prm;
    return RGY_ERR_NONE;
}

bool NVEncFilterRtgmcBob::getInputTff(const RGYFrameInfo *frame) const {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamRtgmcBob>(m_param);
    if (!prm) {
        return m_defaultTff;
    }
    if (prm->order == RGYRtgmcBobFieldOrder::TFF) {
        return true;
    }
    if (prm->order == RGYRtgmcBobFieldOrder::BFF) {
        return false;
    }
    if (frame) {
        if (frame->picstruct & RGY_PICSTRUCT_BFF) {
            return false;
        }
        if (frame->picstruct & RGY_PICSTRUCT_TFF) {
            return true;
        }
    }
    return m_defaultTff;
}

RGY_ERR NVEncFilterRtgmcBob::processFrame(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const int preservedParity,
    const int phaseQuarter,
    cudaStream_t stream) {
    if (pInputFrame->csp == RGY_CSP_YV12 && pOutputFrame->csp == RGY_CSP_YV12
        && pInputFrame->width % 32 == 0 && pInputFrame->height % 4 == 0 && pInputFrame->height >= 16
        && phaseQuarter == 1 - 2 * preservedParity) {
        BobPlane planes[3];
        uintptr_t alignment = 0;
        for (int i = 0; i < 3; i++) {
            const auto src = getPlane(pInputFrame, (RGY_PLANE)i);
            const auto dst = getPlane(pOutputFrame, (RGY_PLANE)i);
            planes[i] = { dst.ptr[0], src.ptr[0], dst.pitch[0], src.pitch[0], src.width, src.height };
            alignment |= (uintptr_t)src.ptr[0] | (uintptr_t)dst.ptr[0] | src.pitch[0] | dst.pitch[0];
        }
        if ((alignment & 15) == 0) {
            const dim3 block(32, 4);
            const dim3 grid(divCeil(planes[0].width, 16 * 32), divCeil(planes[0].height + planes[1].height, 8));
            kernel_rtgmc_bob_yv12<<<grid, block, 0, stream>>>(planes[0], planes[1], planes[2], preservedParity);
            return err_to_rgy(cudaGetLastError());
        }
    }
    const char *kernelName = "kernel_rtgmc_bob";
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto dstPlane = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(pInputFrame, (RGY_PLANE)iplane);

        const dim3 blockSize(RTGMC_BOB_BLOCK_X, RTGMC_BOB_BLOCK_Y);
        const dim3 gridSize(divCeil(dstPlane.width, blockSize.x * 4), divCeil(dstPlane.height, blockSize.y));
        const int bitDepth = RGY_CSP_BIT_DEPTH[pOutputFrame->csp];
        if (bitDepth <= 8) {
            kernel_rtgmc_bob<uint8_t><<<gridSize, blockSize, 0, stream>>>(
                dstPlane.ptr[0], dstPlane.pitch[0],
                srcPlane.ptr[0], srcPlane.pitch[0],
                dstPlane.width, dstPlane.height,
                (1 << bitDepth) - 1,
                preservedParity,
                phaseQuarter);
        } else {
            kernel_rtgmc_bob<uint16_t><<<gridSize, blockSize, 0, stream>>>(
                dstPlane.ptr[0], dstPlane.pitch[0],
                srcPlane.ptr[0], srcPlane.pitch[0],
                dstPlane.width, dstPlane.height,
                (1 << bitDepth) - 1,
                preservedParity,
                phaseQuarter);
        }
        const auto cudaerr = cudaGetLastError();
        if (cudaerr != cudaSuccess) {
            const auto err = err_to_rgy(cudaerr);
            AddMessage(RGY_LOG_ERROR, _T("error at %s (plane %d): %s.\n"),
                char_to_tstring(kernelName).c_str(), iplane, get_err_mes(err));
            return err;
        }
    }
    return RGY_ERR_NONE;
}

void NVEncFilterRtgmcBob::setBobTimestamp(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamRtgmcBob>(m_param);
    auto frameDuration = pInputFrame->duration;
    if (frameDuration == 0 && prm && prm->timebase.is_valid()) {
        frameDuration = (decltype(frameDuration))((prm->timebase.inv() / prm->baseFps * 2).qdouble() + 0.5);
    }
    ppOutputFrames[0]->timestamp = pInputFrame->timestamp;
    ppOutputFrames[0]->duration = (frameDuration + 1) / 2;
    ppOutputFrames[1]->timestamp = ppOutputFrames[0]->timestamp + ppOutputFrames[0]->duration;
    ppOutputFrames[1]->duration = frameDuration - ppOutputFrames[0]->duration;
    ppOutputFrames[0]->inputFrameId = pInputFrame->inputFrameId;
    ppOutputFrames[0]->dataList = pInputFrame->dataList;
    ppOutputFrames[1]->inputFrameId = pInputFrame->inputFrameId;
    ppOutputFrames[1]->dataList = pInputFrame->dataList;
}

RGY_ERR NVEncFilterRtgmcBob::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames,
    int *pOutputFrameNum, cudaStream_t stream) {
    *pOutputFrameNum = 0;
    ppOutputFrames[0] = nullptr;
    ppOutputFrames[1] = nullptr;

    if (!pInputFrame || !pInputFrame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    const auto memcpyKind = getCudaMemcpyKind(pInputFrame->mem_type, m_param->frameOut.mem_type);
    if (memcpyKind != cudaMemcpyDeviceToDevice) {
        AddMessage(RGY_LOG_ERROR, _T("only supported on device memory.\n"));
        return RGY_ERR_INVALID_CALL;
    }
    if (m_param->frameOut.csp != m_param->frameIn.csp) {
        AddMessage(RGY_LOG_ERROR, _T("csp does not match.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    const bool inputTff = getInputTff(pInputFrame);
    const int firstFieldParity = inputTff ? 0 : 1;
    const int secondFieldParity = inputTff ? 1 : 0;
    const int firstFieldPhaseQuarter = (firstFieldParity == 0) ? +1 : -1;
    const int secondFieldPhaseQuarter = (secondFieldParity == 0) ? +1 : -1;

    std::shared_ptr<CUFrameBuf> frames[2];
    for (int i = 0; i < 2; i++) {
        m_outputInfos[i].dataList.clear();
        frames[i] = m_outputFramePool->acquire(&m_param->frameOut);
        if (!frames[i]) return RGY_ERR_MEMORY_ALLOC;
        auto& out = frames[i]->frame;
        auto err = processFrame(&out, pInputFrame, i == 0 ? firstFieldParity : secondFieldParity,
            i == 0 ? firstFieldPhaseQuarter : secondFieldPhaseQuarter, stream);
        if (err != RGY_ERR_NONE) return err;
        out.picstruct = RGY_PICSTRUCT_FRAME;
        out.flags = RGY_FRAME_FLAG_NONE;
        ppOutputFrames[i] = &out;
    }
    setBobTimestamp(pInputFrame, ppOutputFrames);
    for (int i = 0; i < 2; i++) {
        // 自己参照を避けるため所有権は出力用の情報にだけ添付する。
        auto& info = frames[i]->frame;
        info.dataList.erase(std::remove_if(info.dataList.begin(), info.dataList.end(), [](const std::shared_ptr<RGYFrameData>& data) {
            return std::dynamic_pointer_cast<RGYFrameDataRtgmcFrameRef>(data) != nullptr;
        }), info.dataList.end());
        m_outputInfos[i] = info;
        m_outputInfos[i].dataList.push_back(std::make_shared<RGYFrameDataRtgmcFrameRef>(frames[i]));
        ppOutputFrames[i] = &m_outputInfos[i];
    }
    *pOutputFrameNum = 2;
    return RGY_ERR_NONE;
}

void NVEncFilterRtgmcBob::close() {
    m_buildOptions.clear();
    for (auto& info : m_outputInfos) info.dataList.clear();
    m_outputFramePool.reset();
}
