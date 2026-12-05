// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc/VCEEnc by rigaya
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

#include <cstdint>
#include <deque>
#include "rgy_err.h"
#include "rgy_prm.h"

class RGYAutoLevelsCore {
public:
    static constexpr int READBACK_LAG = 2;

    RGY_ERR init(const VppAutoLevels &p, int width, int height, int bitDepth, bool fullRange);
    int left() const { return m_left; }
    int top() const { return m_top; }
    int width() const { return m_width; }
    int height() const { return m_height; }
    int binShift() const { return m_binShift; }
    int bins() const { return m_bins; }
    int maxValue() const { return m_max; }
    int pixelThreshold() const { return m_pixelThreshold; }
    int64_t nextStatsFrame() const { return m_statsStart + (int64_t)m_stats.size(); }

    // ヒストグラムは入力順に渡す。末尾の要素は差分画素数。
    void addStats(const uint32_t *histogram);
    // valuesには輝度、色差の順で各maxValue()+1要素を格納する。
    void makeLut(int64_t outputFrame, int64_t first, int64_t last, uint16_t *values) const;
    void discardBefore(int64_t frame);
    void reset();

private:
    struct FrameStats {
        int min;
        int max;
        double mean;
        bool sceneStart;
    };

    const FrameStats &stats(int64_t frame) const { return m_stats[frame - m_statsStart]; }
    VppAutoLevels m_params;
    std::deque<FrameStats> m_stats;
    int64_t m_statsStart = 0;
    int m_bitDepth = 0;
    int m_binShift = 0;
    int m_bins = 0;
    int m_max = 0;
    int m_left = 0;
    int m_top = 0;
    int m_width = 0;
    int m_height = 0;
    int m_sceneThreshold = 0;
    int m_pixelThreshold = 0;
    int m_minRange = 0;
    int m_inputLow = -1;
    int m_inputHigh = -1;
    int m_outputLow = 0;
    int m_outputHigh = 0;
};
