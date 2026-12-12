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

#pragma once

#include <array>
#include "NVEncFilter.h"
#include "rgy_hdr10plus_gen.h"

constexpr double HDR10PLUS_GEN_SUM_SCALE = 16777216.0;

struct Hdr10plusGenDevStat {
    uint32_t maxPQ[3]; // 非負の浮動小数点数のビット列
    unsigned long long sumLinear;
    uint32_t hist[RGY_HDR10PLUS_GEN_HIST_BINS];
};

class NVEncFilterParamHdr10plusGen : public NVEncFilterParam {
public:
    VideoVUIInfo vui;   // エンコーダが出力するVUI
    int sampleBitDepth; // エンコーダへ渡す有効ビット数。格納ビット数との差だけ下位ビットを捨てて測る

    NVEncFilterParamHdr10plusGen() : vui(), sampleBitDepth(0) {};
    virtual ~NVEncFilterParamHdr10plusGen() {};
    virtual tstring print() const override;
};

// 各フレームの統計を測り、HDR10+のメタデータをフレームに付与する。
// 統計の読み戻しを待たずに次のフレームを投入できるよう、出力は1フレーム遅らせる。
class NVEncFilterHdr10plusGen : public NVEncFilter {
public:
    NVEncFilterHdr10plusGen();
    virtual ~NVEncFilterHdr10plusGen();
    virtual RGY_ERR init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) override;
protected:
    virtual RGY_ERR run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) override;
    virtual void close() override;
    RGY_ERR enqueueStats(int slot, const RGYFrameInfo *pInputFrame, cudaStream_t stream);

    static constexpr int SLOTS = 2;
    std::unique_ptr<CUMemBuf> m_stats;
    std::unique_ptr<CUMemBuf> m_eotfLut;
    std::array<std::unique_ptr<Hdr10plusGenDevStat, cudahost_deleter>, SLOTS> m_readback;
    std::array<std::unique_ptr<cudaEvent_t, cudaevent_deleter>, SLOTS> m_events;
    int m_pending; // 統計の読み戻し待ちで、まだ出力していないスロット。なければ-1
    int m_next;    // 次の入力を入れるスロット
};
