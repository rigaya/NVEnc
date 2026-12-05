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

#include "rgy_filter_autolevels_core.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include "rgy_util.h"

RGY_ERR RGYAutoLevelsCore::init(const VppAutoLevels &p, int width, int height, int bitDepth, bool fullRange) {
    if (bitDepth < 8 || bitDepth > 16) {
        return RGY_ERR_INVALID_PARAM;
    }
    const auto inRange = [](double value, double low, double high) { return value >= low && value <= high; };
    const auto validLevel = [&](int value) { return inRange(value, -1, 255); };
    if (p.radius < 0 || p.radius > (std::numeric_limits<int>::max)() - 2
        || p.scene_thresh < 0 || p.scene_thresh > 255 || p.sc2_thresh < 0 || p.sc2_thresh > 256
        || !(p.sc2_perc >= 0.0 && p.sc2_perc < 100.0)
        || !inRange(p.ignore_low, 0.0, 0.45) || !inRange(p.ignore_high, 0.0, 0.45)
        || !std::isfinite(p.gamma) || p.gamma <= 0.0 || !(p.midpoint > 0.0 && p.midpoint < 1.0)
        || !inRange(p.gammax, 1.0, 10.0) || (p.gammin != -1.0 && !inRange(p.gammin, 0.1, 1.0))
        || (p.min_range != 0 && !inRange(p.min_range, 64, 128))
        || p.border < 0 || p.border_l < 0 || p.border_r < 0 || p.border_t < 0 || p.border_b < 0
        || !validLevel(p.input_low) || !validLevel(p.input_high)
        || !validLevel(p.output_low) || !validLevel(p.output_high)
        || (p.input_low >= 0 && p.input_high >= 0 && p.input_low >= p.input_high)) {
        return RGY_ERR_INVALID_PARAM;
    }
    const int left = std::max(p.border, p.border_l);
    const int right = std::max(p.border, p.border_r);
    const int top = std::max(p.border, p.border_t);
    const int bottom = std::max(p.border, p.border_b);
    if (left >= width || right >= width - left
        || top >= height || bottom >= height - top) {
        return RGY_ERR_INVALID_PARAM;
    }

    m_bitDepth = bitDepth;
    m_binShift = std::max(0, bitDepth - 12);
    m_bins = 1 << (bitDepth - m_binShift);
    m_max = (1 << bitDepth) - 1;
    m_left = left;
    m_top = top;
    m_width = width - left - right;
    m_height = height - top - bottom;
    if ((uint64_t)m_width * m_height > (std::numeric_limits<uint32_t>::max)()) {
        return RGY_ERR_INVALID_PARAM;
    }
    const auto scale = [&](int value) {
        if (value < 0) {
            return value;
        }
        return fullRange ? (value * m_max + 127) / 255 : value << (bitDepth - 8);
    };
    m_sceneThreshold = scale(p.scene_thresh);
    m_pixelThreshold = scale(p.sc2_thresh);
    m_minRange = scale(p.min_range);
    m_inputLow = scale(p.input_low);
    m_inputHigh = scale(p.input_high);
    m_outputLow = scale(p.output_low >= 0 ? p.output_low : (fullRange ? 0 : 16));
    m_outputHigh = scale(p.output_high >= 0 ? p.output_high : (fullRange ? 255 : 235));
    m_params = p;
    reset();
    return RGY_ERR_NONE;
}

void RGYAutoLevelsCore::addStats(const uint32_t *hist) {
    const auto &p = m_params;
    const auto pixels = (uint64_t)m_width * m_height;
    const auto ignoreLow = (uint64_t)std::floor(pixels * p.ignore_low);
    const auto ignoreHigh = (uint64_t)std::floor(pixels * p.ignore_high);
    int low = 0, high = m_bins - 1;
    uint64_t count = 0;
    while ((count += hist[low]) <= ignoreLow) {
        low++;
    }
    count = 0;
    while ((count += hist[high]) <= ignoreHigh) {
        high--;
    }

    uint64_t samples = 0, sum = 0;
    for (int bin = low; bin <= high; bin++) {
        samples += hist[bin];
        sum += (uint64_t)hist[bin] * (bin << m_binShift);
    }
    FrameStats result{ low << m_binShift, high << m_binShift, (double)sum / samples, false };
    if (nextStatsFrame() > 0) {
        const auto &prev = m_stats.back();
        result.sceneStart = (std::abs(prev.min - result.min) >= m_sceneThreshold
            || std::abs(prev.max - result.max) >= m_sceneThreshold
            || std::abs(prev.mean - result.mean) >= 0.5 * m_sceneThreshold)
            && (p.sc2_thresh == 256 || 100.0 * hist[m_bins] / pixels > p.sc2_perc);
    }
    m_stats.push_back(result);
}

void RGYAutoLevelsCore::makeLut(int64_t outputFrame, int64_t first, int64_t last, uint16_t *values) const {
    const auto &p = m_params;
    for (int64_t frame = outputFrame; frame > first; frame--) {
        if (stats(frame).sceneStart) {
            first = frame;
            break;
        }
    }
    for (int64_t frame = outputFrame + 1; frame <= last; frame++) {
        if (stats(frame).sceneStart) {
            last = frame - 1;
            break;
        }
    }
    double lo = 0.0, hi = 0.0, mean = 0.0;
    for (int64_t frame = first; frame <= last; frame++) {
        const auto &s = stats(frame);
        lo += s.min;
        hi += s.max;
        mean += s.mean;
    }
    const auto count = (double)(last - first + 1);
    lo = m_inputLow >= 0 ? m_inputLow : (p.autolevel ? lo / count : 0.0);
    hi = m_inputHigh >= 0 ? m_inputHigh : (p.autolevel ? hi / count : m_max);
    double gamma = p.gamma;
    const int shift = m_bitDepth - 8;
    if (p.autogamma) {
        const auto meanNorm = clamp(mean / count, (double)(1 << shift), (double)(254 << shift)) / m_max;
        gamma = clamp(std::log(meanNorm) / std::log(p.midpoint), 0.1, 10.0);
        gamma = clamp(gamma, p.gammin < 0.0 ? 1.0 / p.gammax : p.gammin, p.gammax);
    }
    const auto &current = stats(outputFrame);
    const int range = current.max - current.min;
    if (range < m_minRange) {
        const double f = (double)range / m_minRange;
        if (m_inputLow < 0) {
            lo *= f;
        }
        if (m_inputHigh < 0) {
            hi = m_max - (m_max - hi) * f;
        }
        gamma = (gamma - 1.0) * f + 1.0;
    }
    const int low = (int)std::lround(lo);
    const int high = (int)std::lround(hi);
    const int inputRange = std::max(1, std::abs(high - low));
    const int direction = high < low ? -1 : 1;
    const int outputRange = m_outputHigh - m_outputLow;
    const int chromaMid = 128 << shift;
    const double inverseGamma = 1.0 / gamma;
    // 線形変換では整数の有理数を丸め、端数がちょうど0.5のときも浮動小数点の誤差を避ける。
    const auto roundRatio = [inputRange](int64_t numerator) {
        const int64_t rounded = (std::abs(numerator) + inputRange / 2) / inputRange;
        return numerator < 0 ? -rounded : rounded;
    };
    auto *chroma = values + m_max + 1;
    for (int x = 0; x <= m_max; x++) {
        const int level = clamp(direction * (x - low), 0, inputRange);
        if (gamma == 1.0) {
            values[x] = (uint16_t)roundRatio((int64_t)level * outputRange + (int64_t)m_outputLow * inputRange);
        } else {
            const double normalized = (double)level / inputRange;
            const double luma = level == 0 || level == inputRange ? normalized : std::pow(normalized, inverseGamma);
            values[x] = (uint16_t)clamp(std::lround(luma * outputRange + m_outputLow), 0L, (long)m_max);
        }
        const int64_t difference = roundRatio((int64_t)(x - chromaMid) * outputRange * direction);
        chroma[x] = (uint16_t)std::clamp<int64_t>(difference + chromaMid, 0, m_max);
    }
}

void RGYAutoLevelsCore::discardBefore(int64_t frame) {
    // 次の窓と、シーン判定に必要な直前の統計だけを残す。
    while (m_statsStart < frame) {
        m_stats.pop_front();
        m_statsStart++;
    }
}

void RGYAutoLevelsCore::reset() {
    m_stats.clear();
    m_statsStart = 0;
}
