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

#pragma once

#include <array>
#include "NVEncFilter.h"
#include "rgy_filter_autolevels_core.h"

class NVEncFilterParamAutoLevels : public NVEncFilterParam {
public:
    VppAutoLevels autolevels;
    VideoVUIInfo vui;
    int sampleBitDepth = 0;

    tstring print() const override { return autolevels.print(); }
};

class NVEncFilterAutoLevels : public NVEncFilter {
public:
    NVEncFilterAutoLevels();
    ~NVEncFilterAutoLevels() override;
    RGY_ERR init(shared_ptr<NVEncFilterParam> param, shared_ptr<RGYLog> log) override;
    void resetTemporalState() override;

protected:
    RGY_ERR run_filter(const RGYFrameInfo *input, RGYFrameInfo **outputs, int *outputCount, cudaStream_t stream) override;
    void close() override;

private:
    struct FrameSlot {
        std::unique_ptr<CUFrameBuf> image;
        std::unique_ptr<uint32_t, cudahost_deleter> histogram;
        std::unique_ptr<cudaEvent_t, cudaevent_deleter> readDone;
        bool pendingRead = false;
    };

    struct LutSlot {
        std::unique_ptr<CUMemBuf> buffer;
        std::unique_ptr<uint16_t, cudahost_deleter> values;
        std::unique_ptr<cudaEvent_t, cudaevent_deleter> writeDone;
        bool pendingWrite = false;
    };

    FrameSlot &slot(int64_t frame) { return m_frames[(size_t)frame % m_frames.size()]; }
    RGY_ERR enqueueStats(const RGYFrameInfo *input, cudaStream_t stream);
    RGY_ERR resolveStats(int64_t last);
    RGY_ERR applyLut(RGYFrameInfo *dst, const RGYFrameInfo *src, const LutSlot &lut, cudaStream_t stream);

    RGYAutoLevelsCore m_core;
    std::vector<FrameSlot> m_frames;
    std::unique_ptr<CUMemBuf> m_histogram;
    std::array<LutSlot, RGYAutoLevelsCore::READBACK_LAG + 2> m_luts;
    int64_t m_inputCount = 0;
    int64_t m_outputCount = 0;
    int m_sampleShift = 0;
};
