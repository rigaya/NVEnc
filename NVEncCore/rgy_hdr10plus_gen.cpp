// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc by rigaya
// -----------------------------------------------------------------------------------------
// The MIT License
//
// Copyright (c) 2019 rigaya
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
// --------------------------------------------------------------------------------------------

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include "rgy_hdr10plus_gen.h"
#include "rgy_frame.h"
#include "rgy_log.h"
#include "rgy_prm.h"

#if ENABLE_AVSW_READER
extern "C" {
#include <libavutil/hdr_dynamic_metadata.h>
#include <libavutil/mem.h>
}
#endif

double rgy_hdr10plus_gen_pq_to_linear(double pq) {
    constexpr double m1 = 2610.0 / 16384.0;
    constexpr double m2 = 2523.0 / 4096.0 * 128.0;
    constexpr double c1 = 3424.0 / 4096.0;
    constexpr double c2 = 2413.0 / 4096.0 * 32.0;
    constexpr double c3 = 2392.0 / 4096.0 * 32.0;
    const double p = std::pow(std::min(std::max(pq, 0.0), 1.0), 1.0 / m2);
    return std::pow(std::max(p - c1, 0.0) / (c2 - c3 * p), 1.0 / m1);
}

RGY_ERR rgy_hdr10plus_gen_check(const RGYParamCommon &prm, RGY_CODEC codec, RGYLog &log) {
    if (!prm.hdr10plusGen) {
        return RGY_ERR_NONE;
    }
    if (prm.hdr10plusMetadataCopy || !prm.dynamicHdr10plusJson.empty()) {
        log.write(RGY_LOG_ERROR, RGY_LOGT_HDR10PLUS, _T("--dhdr10-gen cannot be combined with --dhdr10-info.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (codec != RGY_CODEC_HEVC && codec != RGY_CODEC_AV1) {
        log.write(RGY_LOG_ERROR, RGY_LOGT_HDR10PLUS, _T("--dhdr10-gen requires HEVC or AV1 output.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
#if !ENABLE_AVSW_READER
    log.write(RGY_LOG_ERROR, RGY_LOGT_HDR10PLUS, _T("--dhdr10-gen requires libavutil.\n"));
    return RGY_ERR_UNSUPPORTED;
#else
    return RGY_ERR_NONE;
#endif
}

RGY_ERR rgy_hdr10plus_gen_attach(RGYFrameInfo &frame, const float maxPQ[3], double sumLinear,
    const uint32_t hist[RGY_HDR10PLUS_GEN_HIST_BINS]) {
#if ENABLE_AVSW_READER
    if (frame.width <= 0 || frame.height <= 0 || !std::isfinite(sumLinear)
        || !std::all_of(maxPQ, maxPQ + 3, [](float pq) { return std::isfinite(pq); })) {
        return RGY_ERR_INVALID_PARAM;
    }
    constexpr int rgbDen = 100000;
    // MSVCはキャプチャなしラムダから外側のconstexprを参照できない。
    const auto toRaw = [](double linear) {
        constexpr int scale = 100000;
        return (int)std::lround(std::min(std::max(linear, 0.0), 1.0) * scale);
    };
    const uint64_t pixels = (uint64_t)frame.width * frame.height;
    std::unique_ptr<AVDynamicHDRPlus, decltype(&av_free)> hdr(av_dynamic_hdr_plus_alloc(nullptr), av_free);
    if (!hdr) {
        return RGY_ERR_MEMORY_ALLOC;
    }
    hdr->application_version = 1;
    hdr->num_windows = 1;
    hdr->targeted_system_display_maximum_luminance = { 0, 1 }; // Profile Aでは対象ディスプレイの輝度やトーンマッピング曲線を指定しない。
    auto &params = hdr->params[0];
    int peak = 0;
    for (int i = 0; i < 3; i++) {
        const int val = toRaw(rgy_hdr10plus_gen_pq_to_linear(maxPQ[i]));
        params.maxscl[i] = { val, rgbDen };
        peak = std::max(peak, val);
    }
    params.average_maxrgb = { std::min(toRaw(sumLinear / pixels), peak), rgbDen };
    params.fraction_bright_pixels = { 0, 1 };

    // ST 2094-40のapplication version 1では、インデックス5と10は固定値とし、
    // インデックス99には実測した99.98パーセンタイルを入れる。
    constexpr std::array<int, 9> indices = { 1, 5, 10, 25, 50, 75, 90, 95, 99 };
    constexpr std::array<int, 9> percentPer10000 = { 100, 0, 0, 2500, 5000, 7500, 9000, 9500, 9998 };
    params.num_distribution_maxrgb_percentiles = (uint8_t)indices.size();
    uint64_t cumulative = 0;
    int bin = -1;
    for (size_t i = 0; i < indices.size(); i++) {
        auto &dist = params.distribution_maxrgb[i];
        dist.percentage = (uint8_t)indices[i];
        int value = 0;
        if (indices[i] == 10) {
            value = 255;
        } else if (percentPer10000[i] > 0) {
            const uint64_t target = (pixels * percentPer10000[i] + 9999) / 10000;
            while (cumulative < target && bin + 1 < RGY_HDR10PLUS_GEN_HIST_BINS) {
                bin++;
                cumulative += hist[bin];
            }
            if (cumulative < target) {
                return RGY_ERR_INVALID_DATA_TYPE;
            }
            value = std::min(toRaw(rgy_hdr10plus_gen_pq_to_linear((bin + 0.5) / RGY_HDR10PLUS_GEN_HIST_BINS)), peak);
        }
        dist.percentile = { value, rgbDen };
    }

    // libavutilの出力はapplication_versionから始まる。RGYFrameDataHDR10plusには
    // ヘッダを含むT.35ペイロードを渡す。開始コード、SEI、OBUはここでは付けない。
    constexpr size_t headerSize = 6;
    std::array<uint8_t, 64> payload = { 0xb5, 0x00, 0x3c, 0x00, 0x01, 0x04 };
    uint8_t *body = payload.data() + headerSize;
    size_t bodySize = payload.size() - headerSize;
    if (av_dynamic_hdr_plus_to_t35(hdr.get(), &body, &bodySize) < 0) {
        return RGY_ERR_INVALID_DATA_TYPE;
    }

    auto metadata = std::make_shared<RGYFrameDataHDR10plus>(payload.data(), headerSize + bodySize, frame.timestamp);
    auto &list = frame.dataList;
    // VPPフィルタは--dhdr10-info copyとは無関係に入力のHDRメタデータを要求することがある。
    // 入力から引き継いだHDR10+を除去し、生成したメタデータが使われるようにする。
    list.erase(std::remove_if(list.begin(), list.end(), [](const std::shared_ptr<RGYFrameData> &data) {
        return data && data->dataType() == RGY_FRAME_DATA_HDR10PLUS;
    }), list.end());
    list.push_back(std::move(metadata));
    return RGY_ERR_NONE;
#else
    return RGY_ERR_UNSUPPORTED;
#endif
}
