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

#include "NVEncFilterAutoLevels.h"

#include <algorithm>
#include <new>

namespace {
constexpr int STATS_BLOCK_X = 32;
constexpr int STATS_BLOCK_Y = 8;
constexpr int STATS_PIXELS_PER_THREAD = 4;

bool supportsAutoLevels(RGY_CSP csp) {
    const auto chroma = RGY_CSP_CHROMA_FORMAT[csp];
    const auto planes = RGY_CSP_PLANES[csp];
    return !rgy_csp_has_alpha(csp)
        && (chroma == RGY_CHROMAFMT_YUV420 || chroma == RGY_CHROMAFMT_YUV422 || chroma == RGY_CHROMAFMT_YUV444)
        && (planes == 3 || csp == RGY_CSP_NV12 || csp == RGY_CSP_P010
            || csp == RGY_CSP_NV16 || csp == RGY_CSP_P210);
}

template<typename T, bool comparePrev>
__global__ void kernel_autolevels_stats(
    const uint8_t *src, int srcPitch, const uint8_t *prev, int prevPitch,
    int left, int top, int width, int height, int bins,
    int binShift, int sampleShift, int maxValue, int threshold, uint32_t *result) {
    extern __shared__ uint32_t histogram[];
    const int worker = threadIdx.y * STATS_BLOCK_X + threadIdx.x;
    constexpr int workers = STATS_BLOCK_X * STATS_BLOCK_Y;
    for (int i = worker; i <= bins; i += workers) {
        histogram[i] = 0;
    }
    __syncthreads();

    const int x = blockIdx.x * (STATS_PIXELS_PER_THREAD * STATS_BLOCK_X) + threadIdx.x;
    const int y = blockIdx.y * STATS_BLOCK_Y + threadIdx.y;
    if (y < height) {
        const auto row = reinterpret_cast<const T *>(src + (size_t)(top + y) * srcPitch) + left;
        const auto previous = reinterpret_cast<const T *>(prev + (size_t)(top + y) * prevPitch) + left;
        uint32_t changed = 0;
        #pragma unroll
        for (int i = 0; i < STATS_PIXELS_PER_THREAD; i++) {
            const int col = x + i * STATS_BLOCK_X;
            if (col < width) {
                const int value = min((int)row[col] >> sampleShift, maxValue);
                atomicAdd(&histogram[value >> binShift], 1);
                if constexpr (comparePrev) {
                    changed += abs(value - min((int)previous[col] >> sampleShift, maxValue)) > threshold;
                }
            }
        }
        if constexpr (comparePrev) {
            if (changed) {
                atomicAdd(&histogram[bins], changed);
            }
        }
    }
    __syncthreads();

    for (int i = worker; i <= bins; i += workers) {
        if (histogram[i]) {
            atomicAdd(&result[i], histogram[i]);
        }
    }
}

struct Plane {
    uint8_t *dst;
    const uint8_t *src;
    int dstPitch;
    int srcPitch;
    int width;
    int height;
};

struct Planes {
    Plane planes[3];
};

template<typename T>
__global__ void kernel_autolevels_apply(Planes frame, const uint16_t *lut, int sampleShift, int maxValue) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const auto plane = frame.planes[blockIdx.z];
    if (x >= plane.width || y >= plane.height) {
        return;
    }
    auto dst = reinterpret_cast<T *>(plane.dst + (size_t)y * plane.dstPitch);
    const auto src = reinterpret_cast<const T *>(plane.src + (size_t)y * plane.srcPitch);
    const auto offset = blockIdx.z == 0 ? 0 : maxValue + 1;
    const int value = min((int)src[x] >> sampleShift, maxValue);
    dst[x] = (T)(lut[offset + value] << sampleShift);
}

template<typename T, bool comparePrev>
void launchStats(const RGYFrameInfo &src, const RGYFrameInfo &prev, const RGYAutoLevelsCore &core,
                 int sampleShift, uint32_t *histogram, cudaStream_t stream) {
    const auto block = dim3(STATS_BLOCK_X, STATS_BLOCK_Y);
    const auto grid = dim3(divCeil(core.width(), STATS_PIXELS_PER_THREAD * STATS_BLOCK_X),
                          divCeil(core.height(), STATS_BLOCK_Y));
    kernel_autolevels_stats<T, comparePrev><<<grid, block, (core.bins() + 1) * sizeof(uint32_t), stream>>>(
        src.ptr[0], src.pitch[0], prev.ptr[0], prev.pitch[0], core.left(), core.top(), core.width(), core.height(),
        core.bins(), core.binShift(), sampleShift, core.maxValue(), core.pixelThreshold(), histogram);
}

template<typename T>
RGY_ERR allocPinned(std::unique_ptr<T, cudahost_deleter> &buffer, size_t count) {
    T *ptr = nullptr;
    const auto err = cudaMallocHost(&ptr, count * sizeof(T));
    if (err == cudaSuccess) {
        buffer.reset(ptr);
    }
    return err_to_rgy(err);
}

RGY_ERR allocEvent(std::unique_ptr<cudaEvent_t, cudaevent_deleter> &event) {
    auto handle = std::make_unique<cudaEvent_t>();
    const auto err = cudaEventCreateWithFlags(handle.get(), cudaEventDisableTiming);
    if (err == cudaSuccess) {
        event.reset(handle.release());
    }
    return err_to_rgy(err);
}

RGY_ERR recordTransfer(cudaEvent_t event, bool &pending, cudaStream_t stream) {
    const auto err = cudaEventRecord(event, stream);
    if (err == cudaSuccess) {
        pending = true;
    } else {
        // 非同期転送の後でイベントを記録できなかった場合も、ホストバッファの解放前に転送を待つ。
        cudaStreamSynchronize(stream);
    }
    return err_to_rgy(err);
}
}

NVEncFilterAutoLevels::NVEncFilterAutoLevels() {
    m_name = _T("autolevels");
    m_pathThrough = FILTER_PATHTHROUGH_NONE;
}

NVEncFilterAutoLevels::~NVEncFilterAutoLevels() {
    close();
}

RGY_ERR NVEncFilterAutoLevels::init(shared_ptr<NVEncFilterParam> param, shared_ptr<RGYLog> log) {
    m_pLog = log;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamAutoLevels>(param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }

    const auto &input = prm->frameIn;
    const int storageBitDepth = RGY_CSP_BIT_DEPTH[input.csp];
    const int bitDepth = prm->sampleBitDepth > 0 ? prm->sampleBitDepth : storageBitDepth;
    if (!supportsAutoLevels(input.csp) || bitDepth < 8 || storageBitDepth < bitDepth || storageBitDepth > 16
        || input.mem_type != RGY_MEM_TYPE_GPU) {
        AddMessage(RGY_LOG_ERROR, _T("autolevels requires planar or semiplanar 8-16 bit YUV in CUDA buffers: %s.\n"),
            RGY_CSP_NAMES[input.csp]);
        return RGY_ERR_UNSUPPORTED;
    }

    close();
    auto err = m_core.init(prm->autolevels, input.width, input.height, bitDepth, prm->vui.colorrange == RGY_COLORRANGE_FULL);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("invalid autolevels parameters.\n"));
        return err;
    }
    m_sampleShift = storageBitDepth - bitDepth;
    if (prm->vui.transfer == RGY_TRANSFER_ST2084 || prm->vui.transfer == RGY_TRANSFER_ARIB_B67) {
        AddMessage(RGY_LOG_WARN, _T("autolevels applies SDR level adjustment to PQ/HLG input.\n"));
    }

    prm->frameOut = input;
    prm->bOutOverwrite = false;
    err = AllocFrameBuf(prm->frameOut, 1);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    for (int plane = 0; plane < RGY_CSP_PLANES[input.csp]; plane++) {
        prm->frameOut.pitch[plane] = m_frameBuf[0]->frame.pitch[plane];
    }

    try {
        m_histogram = std::make_unique<CUMemBuf>((m_core.bins() + 1) * sizeof(uint32_t));
        err = m_histogram->alloc();
        if (err != RGY_ERR_NONE) {
            return err;
        }
        const auto lutSize = 2 * (m_core.maxValue() + 1);
        for (auto &lut : m_luts) {
            lut.buffer = std::make_unique<CUMemBuf>(lutSize * sizeof(uint16_t));
            if ((err = lut.buffer->alloc()) != RGY_ERR_NONE
                || (err = allocPinned(lut.values, lutSize)) != RGY_ERR_NONE
                || (err = allocEvent(lut.writeDone)) != RGY_ERR_NONE) {
                return err;
            }
        }
    } catch (const std::bad_alloc &) {
        return RGY_ERR_MEMORY_ALLOC;
    }
    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterAutoLevels::enqueueStats(const RGYFrameInfo *input, cudaStream_t stream) {
    const auto &p = static_cast<const NVEncFilterParamAutoLevels &>(*m_param).autolevels;
    // 短い入力に対して大きな半径を指定しても、到着したフレーム分だけ確保する。
    if ((size_t)m_inputCount == m_frames.size() && m_frames.size() < (size_t)p.radius + RGYAutoLevelsCore::READBACK_LAG + 2) {
        try {
            auto cached = FrameSlot{};
            cached.image = std::make_unique<CUFrameBuf>(*input);
            cached.image->releasePtr();
            auto err = cached.image->alloc();
            if (err != RGY_ERR_NONE
                || (err = allocPinned(cached.histogram, m_core.bins() + 1)) != RGY_ERR_NONE
                || (err = allocEvent(cached.readDone)) != RGY_ERR_NONE) {
                return err;
            }
            m_frames.push_back(std::move(cached));
        } catch (const std::bad_alloc &) {
            return RGY_ERR_MEMORY_ALLOC;
        }
    }

    auto &current = slot(m_inputCount);
    auto &src = current.image->frame;
    const auto &prev = m_inputCount > 0 ? slot(m_inputCount - 1).image->frame : src;
    auto err = copyFrameAsync(&src, input, stream);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    copyFramePropWithoutRes(&src, input);

    const auto histogram = static_cast<uint32_t *>(m_histogram->ptr);
    auto cudaerr = cudaMemsetAsync(histogram, 0, m_histogram->nSize, stream);
    if (cudaerr != cudaSuccess) {
        return err_to_rgy(cudaerr);
    }
    const bool compare = m_inputCount > 0 && p.sc2_thresh < 256;
    if (RGY_CSP_BIT_DEPTH[src.csp] > 8) {
        if (compare) {
            launchStats<uint16_t, true>(src, prev, m_core, m_sampleShift, histogram, stream);
        } else {
            launchStats<uint16_t, false>(src, prev, m_core, m_sampleShift, histogram, stream);
        }
    } else if (compare) {
        launchStats<uint8_t, true>(src, prev, m_core, m_sampleShift, histogram, stream);
    } else {
        launchStats<uint8_t, false>(src, prev, m_core, m_sampleShift, histogram, stream);
    }
    cudaerr = cudaGetLastError();
    if (cudaerr != cudaSuccess) {
        return err_to_rgy(cudaerr);
    }
    cudaerr = cudaMemcpyAsync(current.histogram.get(), histogram, m_histogram->nSize, cudaMemcpyDeviceToHost, stream);
    if (cudaerr != cudaSuccess) {
        return err_to_rgy(cudaerr);
    }
    err = recordTransfer(*current.readDone, current.pendingRead, stream);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    m_inputCount++;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterAutoLevels::resolveStats(int64_t last) {
    for (auto frame = m_core.nextStatsFrame(); frame <= last; frame++) {
        auto &current = slot(frame);
        const auto err = cudaEventSynchronize(*current.readDone);
        if (err != cudaSuccess) {
            return err_to_rgy(err);
        }
        current.pendingRead = false;
        m_core.addStats(current.histogram.get());
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterAutoLevels::applyLut(RGYFrameInfo *dst, const RGYFrameInfo *src, const LutSlot &lut, cudaStream_t stream) {
    Planes frame{};
    const int planeCount = RGY_CSP_PLANES[src->csp];
    for (int plane = 0; plane < planeCount; plane++) {
        const auto srcPlane = getPlane(src, (RGY_PLANE)plane);
        const auto dstPlane = getPlane(dst, (RGY_PLANE)plane);
        frame.planes[plane] = { dstPlane.ptr[0], srcPlane.ptr[0], dstPlane.pitch[0], srcPlane.pitch[0],
                                srcPlane.width, srcPlane.height };
    }

    const auto block = dim3(32, 8);
    const auto grid = dim3(divCeil(src->width, block.x), divCeil(src->height, block.y), planeCount);
    const auto values = static_cast<const uint16_t *>(lut.buffer->ptr);
    if (RGY_CSP_BIT_DEPTH[src->csp] > 8) {
        kernel_autolevels_apply<uint16_t><<<grid, block, 0, stream>>>(frame, values, m_sampleShift, m_core.maxValue());
    } else {
        kernel_autolevels_apply<uint8_t><<<grid, block, 0, stream>>>(frame, values, m_sampleShift, m_core.maxValue());
    }
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR NVEncFilterAutoLevels::run_filter(const RGYFrameInfo *input, RGYFrameInfo **outputs, int *outputCount, cudaStream_t stream) {
    *outputCount = 0;
    const int radius = static_cast<const NVEncFilterParamAutoLevels &>(*m_param).autolevels.radius;
    if (input && input->ptr[0]) {
        if (cmpFrameInfoCspResolution(input, &m_param->frameIn) || input->mem_type != RGY_MEM_TYPE_GPU) {
            AddMessage(RGY_LOG_ERROR, _T("autolevels input format changed without reinitialization.\n"));
            return RGY_ERR_INVALID_VIDEO_PARAM;
        }
        const auto err = enqueueStats(input, stream);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        if (m_inputCount - m_outputCount <= (int64_t)radius + RGYAutoLevelsCore::READBACK_LAG) {
            return RGY_ERR_NONE;
        }
    } else if (m_outputCount == m_inputCount) {
        return RGY_ERR_NONE;
    }

    const int64_t first = std::max<int64_t>(0, m_outputCount - radius);
    const int64_t last = std::min(m_inputCount - 1, m_outputCount + radius);
    auto err = resolveStats(last);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    auto &lut = m_luts[(size_t)m_outputCount % m_luts.size()];
    if (lut.pendingWrite) {
        const auto cudaerr = cudaEventSynchronize(*lut.writeDone);
        if (cudaerr != cudaSuccess) {
            return err_to_rgy(cudaerr);
        }
        lut.pendingWrite = false;
    }
    m_core.makeLut(m_outputCount, first, last, lut.values.get());

    // 同じストリーム上の適用処理が前回のデバイス側LUTを使い終えた後に転送される。
    const auto cudaerr = cudaMemcpyAsync(lut.buffer->ptr, lut.values.get(), lut.buffer->nSize, cudaMemcpyHostToDevice, stream);
    if (cudaerr != cudaSuccess) {
        return err_to_rgy(cudaerr);
    }
    err = recordTransfer(*lut.writeDone, lut.pendingWrite, stream);
    if (err != RGY_ERR_NONE) {
        return err;
    }

    auto &src = slot(m_outputCount).image->frame;
    auto *dst = outputs[0] ? outputs[0] : &m_frameBuf[0]->frame;
    err = applyLut(dst, &src, lut, stream);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    copyFramePropWithoutRes(dst, &src);
    src.dataList.clear();
    outputs[0] = dst;
    *outputCount = 1;
    m_outputCount++;
    m_core.discardBefore(std::min(m_outputCount - radius, last));
    return RGY_ERR_NONE;
}

void NVEncFilterAutoLevels::resetTemporalState() {
    for (auto &frame : m_frames) {
        if (frame.pendingRead) {
            cudaEventSynchronize(*frame.readDone);
            frame.pendingRead = false;
        }
        frame.image->frame.dataList.clear();
    }
    for (auto &lut : m_luts) {
        if (lut.pendingWrite) {
            cudaEventSynchronize(*lut.writeDone);
            lut.pendingWrite = false;
        }
    }
    m_core.reset();
    m_inputCount = m_outputCount = 0;
}

void NVEncFilterAutoLevels::close() {
    resetTemporalState();
    m_frames.clear();
    m_frameBuf.clear();
    m_histogram.reset();
    for (auto &lut : m_luts) {
        lut.buffer.reset();
        lut.values.reset();
        lut.writeDone.reset();
    }
}
