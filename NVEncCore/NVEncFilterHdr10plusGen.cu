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
#include "NVEncFilterHdr10plusGen.h"
#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)
#include "rgy_cuda_util_kernel.h"
#include <cstring>
#include <vector>

namespace {
static const int HDR10PLUS_GEN_THREADS = 256;
static const int HDR10PLUS_GEN_BLOCKS = 256;

// 各スレッドはグリッドの幅・高さを刻みとして画素を走査し、色差は対応するサブサンプルを補間せずに使う。
// BT.2020非定輝度のY'CbCrをPQのR'G'B'に変換する。EOTFは単調増加なので、maxRGBはPQのまま求める。
__global__ void kernel_hdr10plus_gen(Hdr10plusGenDevStat *__restrict__ stat, const float *__restrict__ eotfLut,
    const uint8_t *__restrict__ ptrY, const int pitchY,
    const uint8_t *__restrict__ ptrU, const uint8_t *__restrict__ ptrV, const int pitchU, const int pitchV,
    const int uvInterleaved, const int shiftX, const int shiftY, const int sampleShift,
    const int width, const int height,
    const float yOffset, const float yScale, const float cOffset, const float cScale) {
    __shared__ uint32_t sHist[RGY_HDR10PLUS_GEN_HIST_BINS];
    __shared__ float sMax[3][HDR10PLUS_GEN_THREADS];
    __shared__ float sSum[HDR10PLUS_GEN_THREADS];
    for (int i = threadIdx.x; i < RGY_HDR10PLUS_GEN_HIST_BINS; i += blockDim.x) {
        sHist[i] = 0;
    }
    __syncthreads();

    float maxR = 0.0f, maxG = 0.0f, maxB = 0.0f, sum = 0.0f;
    const int pixels = width * height;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < pixels; idx += gridDim.x * blockDim.x) {
        const int x = idx % width;
        const int y = idx / width;
        const float dY = (float)(*(const uint16_t *)(ptrY + y * pitchY + x * sizeof(uint16_t)) >> sampleShift);
        const int cx = x >> shiftX;
        const int cy = y >> shiftY;
        float dU, dV;
        if (uvInterleaved) {
            const uint16_t *pUV = (const uint16_t *)(ptrU + cy * pitchU) + cx * 2;
            dU = (float)(pUV[0] >> sampleShift);
            dV = (float)(pUV[1] >> sampleShift);
        } else {
            dU = (float)(*(const uint16_t *)(ptrU + cy * pitchU + cx * sizeof(uint16_t)) >> sampleShift);
            dV = (float)(*(const uint16_t *)(ptrV + cy * pitchV + cx * sizeof(uint16_t)) >> sampleShift);
        }
        const float Y  = (dY - yOffset) * yScale;
        const float Cb = (dU - cOffset) * cScale;
        const float Cr = (dV - cOffset) * cScale;
        const float r = __saturatef(Y + 1.4746f * Cr);
        const float g = __saturatef(Y - 0.1645531f * Cb - 0.5713531f * Cr);
        const float b = __saturatef(Y + 1.8814f * Cb);
        const float m = fmaxf(fmaxf(r, g), b);
        maxR = fmaxf(maxR, r);
        maxG = fmaxf(maxG, g);
        maxB = fmaxf(maxB, b);
        // SMPTE ST 2084のEOTFをテーブルの線形補間で求める。1.0は10000 cd/m²。
        const float pos = m * (float)RGY_HDR10PLUS_GEN_EOTF_LUT_SIZE;
        const int i0 = min((int)pos, RGY_HDR10PLUS_GEN_EOTF_LUT_SIZE - 1);
        const float l0 = __ldg(&eotfLut[i0]);
        sum += l0 + (__ldg(&eotfLut[i0 + 1]) - l0) * (pos - (float)i0);
        const int bin = min((int)(m * (float)RGY_HDR10PLUS_GEN_HIST_BINS), RGY_HDR10PLUS_GEN_HIST_BINS - 1);
        atomicAdd(&sHist[bin], 1u);
    }
    sMax[0][threadIdx.x] = maxR;
    sMax[1][threadIdx.x] = maxG;
    sMax[2][threadIdx.x] = maxB;
    sSum[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            sMax[0][threadIdx.x] = fmaxf(sMax[0][threadIdx.x], sMax[0][threadIdx.x + step]);
            sMax[1][threadIdx.x] = fmaxf(sMax[1][threadIdx.x], sMax[1][threadIdx.x + step]);
            sMax[2][threadIdx.x] = fmaxf(sMax[2][threadIdx.x], sMax[2][threadIdx.x + step]);
            sSum[threadIdx.x] += sSum[threadIdx.x + step];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        // 非負の浮動小数点数は、ビット列を符号なし整数として比較しても大小関係が変わらない。
        atomicMax(&stat->maxPQ[0], __float_as_uint(sMax[0][0]));
        atomicMax(&stat->maxPQ[1], __float_as_uint(sMax[1][0]));
        atomicMax(&stat->maxPQ[2], __float_as_uint(sMax[2][0]));
        atomicAdd(&stat->sumLinear, (unsigned long long)llrint((double)sSum[0] * HDR10PLUS_GEN_SUM_SCALE));
    }
    for (int i = threadIdx.x; i < RGY_HDR10PLUS_GEN_HIST_BINS; i += blockDim.x) {
        if (sHist[i]) {
            atomicAdd(&stat->hist[i], sHist[i]);
        }
    }
}

RGY_ERR hdr10plusGenRunKernel(Hdr10plusGenDevStat *devStat, const float *eotfLut, const RGYFrameInfo *pInputFrame,
    const int sampleBitDepth, const bool fullRange, cudaStream_t stream) {
    const auto csp = pInputFrame->csp;
    const bool uvInterleaved = (RGY_CSP_PLANES[csp] == 2);
    const bool yuv444 = (RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_YUV444);
    // 格納ビット数とエンコーダの有効ビット数の差だけ下位ビットを捨て、エンコーダが受け取る値で測る。
    const int sampleShift = RGY_CSP_BIT_DEPTH[csp] - sampleBitDepth;
    const float mul = (float)(1 << (sampleBitDepth - 8));
    float yOffset, yScale, cOffset, cScale;
    if (fullRange) {
        const float maxv = (float)((1 << sampleBitDepth) - 1);
        yOffset = 0.0f;
        yScale = 1.0f / maxv;
        cOffset = (float)(1 << (sampleBitDepth - 1));
        cScale = 1.0f / maxv;
    } else {
        yOffset = 16.0f * mul;
        yScale = 1.0f / (219.0f * mul);
        cOffset = 128.0f * mul;
        cScale = 1.0f / (224.0f * mul);
    }
    const auto planeY = getPlane(pInputFrame, RGY_PLANE_Y);
    const auto planeU = getPlane(pInputFrame, RGY_PLANE_U);
    const auto planeV = getPlane(pInputFrame, RGY_PLANE_V);
    auto err = cudaMemsetAsync(devStat, 0, sizeof(Hdr10plusGenDevStat), stream);
    if (err != cudaSuccess) {
        return err_to_rgy(err);
    }
    kernel_hdr10plus_gen<<<HDR10PLUS_GEN_BLOCKS, HDR10PLUS_GEN_THREADS, 0, stream>>>(devStat, eotfLut,
        planeY.ptr[0], planeY.pitch[0],
        planeU.ptr[0], (uvInterleaved) ? planeU.ptr[0] : planeV.ptr[0], planeU.pitch[0], (uvInterleaved) ? planeU.pitch[0] : planeV.pitch[0],
        uvInterleaved ? 1 : 0, yuv444 ? 0 : 1, yuv444 ? 0 : 1, sampleShift,
        pInputFrame->width, pInputFrame->height,
        yOffset, yScale, cOffset, cScale);
    return err_to_rgy(cudaGetLastError());
}

bool hdr10plusGenSupportedCsp(const RGY_CSP csp) {
    switch (csp) {
    case RGY_CSP_YV12_16:
    case RGY_CSP_YUV444_16:
    case RGY_CSP_P010:
        return true;
    default:
        return false;
    }
}
} // namespace

tstring NVEncFilterParamHdr10plusGen::print() const {
    return _T("dhdr10-gen");
}

NVEncFilterHdr10plusGen::NVEncFilterHdr10plusGen() :
    m_stats(),
    m_eotfLut(),
    m_readback(),
    m_events(),
    m_pending(-1),
    m_next(0) {
    m_name = _T("dhdr10-gen");
    // 出力は1フレーム遅れるため、入力のタイムスタンプやデータを出力へ写させない(flush時は入力が空)。
    m_pathThrough = FILTER_PATHTHROUGH_NONE;
}

NVEncFilterHdr10plusGen::~NVEncFilterHdr10plusGen() {
    close();
}

RGY_ERR NVEncFilterHdr10plusGen::init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamHdr10plusGen>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const auto &input = prm->frameIn;
    if (input.mem_type != RGY_MEM_TYPE_GPU || !hdr10plusGenSupportedCsp(input.csp)
        || prm->sampleBitDepth < 10 || prm->sampleBitDepth > RGY_CSP_BIT_DEPTH[input.csp]) {
        AddMessage(RGY_LOG_ERROR, _T("--dhdr10-gen requires 10-bit or higher 4:2:0 or 4:4:4 YUV output: %s, %d bit.\n"),
            RGY_CSP_NAMES[input.csp], prm->sampleBitDepth);
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->vui.transfer != RGY_TRANSFER_ST2084 || prm->vui.matrix != RGY_MATRIX_BT2020_NCL
        || prm->vui.colorprim != RGY_PRIM_BT2020) {
        AddMessage(RGY_LOG_ERROR, _T("--dhdr10-gen requires PQ, BT.2020 primaries and BT.2020 non-constant luminance.\n"));
        return RGY_ERR_INVALID_VIDEO_PARAM;
    }

    close();
    prm->frameOut = input;
    auto sts = AllocFrameBuf(prm->frameOut, SLOTS);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory: %s.\n"), get_err_mes(sts));
        return sts;
    }
    for (int i = 0; i < RGY_CSP_PLANES[prm->frameOut.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }

    m_stats = std::make_unique<CUMemBuf>(sizeof(Hdr10plusGenDevStat));
    sts = m_stats->alloc();
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory: %s.\n"), get_err_mes(sts));
        return sts;
    }
    for (int i = 0; i < SLOTS; i++) {
        Hdr10plusGenDevStat *host = nullptr;
        auto err = cudaMallocHost(&host, sizeof(*host));
        if (err != cudaSuccess) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate host memory: %s.\n"), char_to_tstring(cudaGetErrorString(err)).c_str());
            return err_to_rgy(err);
        }
        m_readback[i].reset(host);
        auto event = std::make_unique<cudaEvent_t>();
        err = cudaEventCreateWithFlags(event.get(), cudaEventDisableTiming);
        if (err != cudaSuccess) {
            AddMessage(RGY_LOG_ERROR, _T("failed to create event: %s.\n"), char_to_tstring(cudaGetErrorString(err)).c_str());
            return err_to_rgy(err);
        }
        m_events[i].reset(event.release());
    }

    std::vector<float> lut(RGY_HDR10PLUS_GEN_EOTF_LUT_SIZE + 1);
    for (int i = 0; i <= RGY_HDR10PLUS_GEN_EOTF_LUT_SIZE; i++) {
        lut[i] = (float)rgy_hdr10plus_gen_pq_to_linear((double)i / RGY_HDR10PLUS_GEN_EOTF_LUT_SIZE);
    }
    m_eotfLut = std::make_unique<CUMemBuf>(lut.size() * sizeof(lut[0]));
    sts = m_eotfLut->alloc();
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory: %s.\n"), get_err_mes(sts));
        return sts;
    }
    sts = err_to_rgy(cudaMemcpy(m_eotfLut->ptr, lut.data(), m_eotfLut->nSize, cudaMemcpyHostToDevice));
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to upload EOTF table: %s.\n"), get_err_mes(sts));
        return sts;
    }

    setFilterInfo(pParam->print());
    m_param = pParam;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterHdr10plusGen::enqueueStats(int slot, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamHdr10plusGen>(m_param);
    // 入力面は呼び出し後に上流で再利用されるため、出力まで保持する面へ写してから測る。
    auto &dst = m_frameBuf[slot]->frame;
    auto sts = copyFrameAsync(&dst, pInputFrame, stream);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    copyFramePropWithoutRes(&dst, pInputFrame);
    sts = hdr10plusGenRunKernel((Hdr10plusGenDevStat *)m_stats->ptr, (const float *)m_eotfLut->ptr, &dst,
        prm->sampleBitDepth, prm->vui.colorrange == RGY_COLORRANGE_FULL, stream);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    // 統計バッファは同一ストリーム上で再利用し、スロットごとの固定ページへ読み戻す。
    auto err = cudaMemcpyAsync(m_readback[slot].get(), m_stats->ptr, m_stats->nSize, cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) {
        err = cudaEventRecord(*m_events[slot], stream);
    }
    if (err != cudaSuccess) {
        // 完了イベントが記録されていないため、転送が終わるまで読み戻し先を再利用しない。
        cudaStreamSynchronize(stream);
        return err_to_rgy(err);
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterHdr10plusGen::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) {
    *pOutputFrameNum = 0;
    ppOutputFrames[0] = nullptr;

    // 現フレームの統計処理を先にキューへ入れ、GPUで計測中にホストで前フレームを仕上げる。
    // 前フレームの面は同じストリーム上で後段が読み終えてから上書きされるため、2面で足りる。
    const int ready = m_pending;
    m_pending = -1;
    if (pInputFrame && pInputFrame->ptr[0]) {
        const int slot = m_next;
        auto sts = enqueueStats(slot, pInputFrame, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to enqueue HDR10+ statistics: %s.\n"), get_err_mes(sts));
            return sts;
        }
        m_pending = slot;
        m_next = (slot + 1) % SLOTS;
    }
    if (ready < 0) {
        return RGY_ERR_NONE;
    }
    auto sts = err_to_rgy(cudaEventSynchronize(*m_events[ready]));
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to wait HDR10+ statistics: %s.\n"), get_err_mes(sts));
        return sts;
    }
    const auto &stat = *m_readback[ready];
    float maxPQ[3];
    static_assert(sizeof(maxPQ) == sizeof(stat.maxPQ), "unexpected float width");
    std::memcpy(maxPQ, stat.maxPQ, sizeof(maxPQ));
    auto &frame = m_frameBuf[ready]->frame;
    sts = rgy_hdr10plus_gen_attach(frame, maxPQ, (double)stat.sumLinear / HDR10PLUS_GEN_SUM_SCALE, stat.hist);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to attach HDR10+ metadata: %s.\n"), get_err_mes(sts));
        return sts;
    }
    ppOutputFrames[0] = &frame;
    *pOutputFrameNum = 1;
    return RGY_ERR_NONE;
}

void NVEncFilterHdr10plusGen::close() {
    // 読み戻し中の固定ページを解放しないよう、転送完了を待つ。
    for (int i = 0; i < SLOTS; i++) {
        if (m_events[i]) {
            cudaEventSynchronize(*m_events[i]);
        }
        m_events[i].reset();
        m_readback[i].reset();
    }
    m_pending = -1;
    m_next = 0;
    m_stats.reset();
    m_eotfLut.reset();
    m_frameBuf.clear();
}
