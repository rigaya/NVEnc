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
#include "NVEncFilterDegrain.h"
#include "NVEncFilterRtgmc.h"
#include "rgy_filesystem.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>

namespace {
static constexpr int KFM_SOURCE_VPAD = 4;
static constexpr int KFM_FMCOUNT_PAIRS = 9;
static constexpr int KFM_FMCOUNT_COUNT = KFM_FMCOUNT_PAIRS * 2;
static constexpr int KFM_FMCOUNT_SOURCE_FRAMES = KFM_FMCOUNT_PAIRS + 2;
static constexpr int KFM_FMCOUNT_ASYNC_DELAY_CYCLES = 1;
static constexpr int KFM_THRESH_MOVE_Y = 20;
static constexpr int KFM_THRESH_SHIMA_Y = 12;
static constexpr int KFM_THRESH_MOVE_C = 24;
static constexpr int KFM_THRESH_SHIMA_C = 16;
static constexpr int KFM_CLEAN_THRESH_Y = 10;
static constexpr int KFM_CLEAN_THRESH_C = 8;
static constexpr int KFM_REMOVE_COMBE_THRESH_Y = 6;
static constexpr int KFM_REMOVE_COMBE_THRESH_C = 6;
static constexpr int KFM_SWITCH_FLAG_THRESH_Y = 60;
static constexpr int KFM_SWITCH_FLAG_THRESH_C = 80;
static constexpr int KFM_REALTIMEPLUS_SOURCE_CACHE_MARGIN = 64;
static constexpr int KFM_REALTIMEPLUS_DEINT60_CACHE_MARGIN = KFM_REALTIMEPLUS_SOURCE_CACHE_MARGIN * 2;
static constexpr int KFM_VFR_SOURCE_TRIM_LOOKBEHIND = 8;
static constexpr int KFM_VFR_DEINT60_TRIM_LOOKBEHIND = 16;
static constexpr int KFM_MAX_OUTPUT_FRAMES = 16;
static constexpr int KFM_UCF_NOISE_LIMIT_NMIN = 1;
static constexpr int KFM_UCF_NOISE_LIMIT_RANGE = 128;
static constexpr int KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY = 2;
// UCFのbefore60/after60レーンが要求範囲の後ろに投入するsource数 (レーンの出力の遅延)。
static constexpr int KFM_UCF_LANE_FEED_LOOKAHEAD = 2;
// UCFの需要駆動RTGMCが短い巻き戻しを行える余裕を残す。
// 512フレーム保持は1080iで数GBの常駐を招くため、realtime+の履歴余裕2個分に抑える。
static constexpr int KFM_UCF_LAZY_SOURCE_CACHE_MARGIN = KFM_REALTIMEPLUS_SOURCE_CACHE_MARGIN * 2;
static constexpr size_t KFM_CLEAN_SUPER_CACHE_SIZE = 6;
static constexpr double KFM_UCF_GAUSS_P = 2.5;
static constexpr double KFM_UCF_GAUSS_CROP_EPS = 0.0001;

static int64_t kfmProfileNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

template<typename TStats, typename TCounter>
class KfmProfileScope {
public:
    KfmProfileScope(TStats& stats, TCounter& counter, int items = 0)
        : m_stats(stats), m_counter(counter), m_startNs(stats.enabled ? kfmProfileNowNs() : 0), m_items(items) {};
    ~KfmProfileScope() {
        if (m_startNs > 0) {
            m_counter.add(kfmProfileNowNs() - m_startNs, m_items);
        }
    }
private:
    TStats& m_stats;
    TCounter& m_counter;
    int64_t m_startNs;
    int m_items;
};

static double kfmUcfGaussValue(const double value, const double p) {
    const auto param = std::min(std::max(p, 0.1), 100.0);
    return std::pow(2.0, -(param * 0.1) * value * value);
}

static int kfmFloorDiv2(const int value) {
    return value >= 0 ? value / 2 : -((1 - value) / 2);
}

static int kfmDepthScale(RGY_CSP csp) {
    return 1 << std::max(0, RGY_CSP_BIT_DEPTH[csp] - 8);
}

static int kfmPow2Shift(int scale) {
    if (scale <= 0 || (scale & (scale - 1)) != 0) {
        return -1;
    }
    int shift = 0;
    while ((1 << shift) < scale) {
        shift++;
    }
    return shift;
}

static bool kfmUseFusedSwitchFlagBinaryExtend() {
    const char *env = std::getenv("NVENC_KFM_SWITCH_FLAG_BINARY_EXTEND_FUSED");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static bool kfmUseFusedCleanSuper() {
    const char *env = std::getenv("NVENC_KFM_CLEAN_SUPER_FUSED");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static bool kfmUseCleanSuperCache() {
    const char *env = std::getenv("NVENC_KFM_CLEAN_SUPER_CACHE");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static bool kfmUseLazyCombeMask() {
    const char *env = std::getenv("NVENC_KFM_LAZY_COMBE_MASK");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static bool kfmUcfNoGaussForTest() {
    // 既定はGaussあり (QSVEnc/VCEEncと同じ)。Gaussなしはnoise和が常に0になり、
    // UCFのnoise判定が働かなくなるため、テスト時に NVENC_KFM_UCF_NO_GAUSS=1 で明示した場合だけ使う。
    const char *env = std::getenv("NVENC_KFM_UCF_NO_GAUSS");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static bool kfmUcfConstantNoiseNeedsNoRtgmc() {
    // Gaussなしではnoiseが定数Nとなり、noise和は0でUCFの前後レーンを選ばない。
    // field_diffによるCLEAN_1への上書きに隠れない大きなdiffも与え、将来の判定変更時は省略を止める。
    RGYKFM::UCFNoiseMeta meta;
    meta.srcw = meta.srch = 64;
    meta.srcUVw = meta.srcUVh = 32;
    meta.noisew = 56;
    meta.noiseh = 24;
    meta.noiseUVw = 28;
    meta.noiseUVh = 12;
    RGYKFM::DecombUCFParam param;
    for (const auto diff : { uint64_t(0), std::numeric_limits<uint64_t>::max() / 4 }) {
        RGYKFM::NoiseResult results[2] = {};
        for (auto& result : results) {
            result.diff0 = result.diff1 = diff;
        }
        for (const bool second : { false, true }) {
            try {
                const auto result = RGYKFM::CalcDecombUCF(&meta, &param, results, results, second);
                if (result != RGYKFM::DECOMB_UCF_CLEAN_1 && result != RGYKFM::DECOMB_UCF_CLEAN_2) {
                    return false;
                }
            } catch (...) {
                return false;
            }
        }
    }
    return true;
}

static bool kfmUseFusedUcfPreprocess() {
    const char *env = std::getenv("NVENC_KFM_UCF_PREPROCESS_FUSED");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static bool kfmDisableCCDuration() {
    const char *env = std::getenv("NVENC_KFM_DISABLE_CC_DURATION");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static bool kfmDeint60BranchEnabled() {
    const char *env = std::getenv("NVENC_KFM_ENABLE_DEINT60_BRANCH");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static bool kfmForceEagerRtgmc() {
    const char *env = std::getenv("NVENC_KFM_FORCE_EAGER_RTGMC");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static bool kfmCspHasInterleavedUV(const RGY_CSP csp) {
    return csp == RGY_CSP_NV12 || csp == RGY_CSP_P010
        || csp == RGY_CSP_NV16 || csp == RGY_CSP_P210;
}

static const TCHAR *kfmUcfKernelName(VppKfmMode mode) {
    switch (mode) {
    case VppKfmMode::P60:
        return _T("kernel_kfm_ucf_60");
    case VppKfmMode::P24:
        return _T("kernel_kfm_ucf_24");
    case VppKfmMode::VFR:
    default:
        return _T("kernel_kfm_ucf_param");
    }
}

static void kfmEraseInternalFrameData(RGYFrameInfo *frame) {
    if (!frame) {
        return;
    }
    frame->dataList.erase(std::remove_if(frame->dataList.begin(), frame->dataList.end(), [](const std::shared_ptr<RGYFrameData>& data) {
        return data
            && !(data->dataType() == RGY_FRAME_DATA_QP
                || data->dataType() == RGY_FRAME_DATA_METADATA
                || data->dataType() == RGY_FRAME_DATA_HDR10PLUS
                || data->dataType() == RGY_FRAME_DATA_DOVIRPU
                || data->dataType() == RGY_FRAME_DATA_KFM_SWITCH);
    }), frame->dataList.end());
}

static void kfmEraseRtgmcSearchLumaFrameData(RGYFrameInfo *frame) {
    if (!frame) {
        return;
    }
    // RTGMC search luma is a shared_ptr side-data to a pooled frame. KFM keeps
    // source/UCF work frames in caches, so carrying it here prevents pool reuse.
    frame->dataList.erase(std::remove_if(frame->dataList.begin(), frame->dataList.end(), [](const std::shared_ptr<RGYFrameData>& data) {
        return data && data->dataType() == RGY_FRAME_DATA_RTGMC_SEARCH_LUMA;
    }), frame->dataList.end());
}

static int kfmFrameParity(const RGYFrameInfo *frame) {
    return (frame && (frame->picstruct & RGY_PICSTRUCT_BFF)) ? 0 : 1;
}

static RGYFrameInfo *kfmDebugStageFrame(VppKfmDebugStage stage, RGYFrameInfo *switchFlag, RGYFrameInfo *containsCombe, RGYFrameInfo *combeMask) {
    switch (stage) {
    case VppKfmDebugStage::SwitchFlag:
        return switchFlag;
    case VppKfmDebugStage::ContainsCombe:
        return containsCombe;
    case VppKfmDebugStage::CombeMask:
        return combeMask;
    case VppKfmDebugStage::None:
    default:
        return nullptr;
    }
}

static std::string kfmStageDumpName(const char *stage) {
    std::string name = (stage && stage[0]) ? stage : "stage";
    for (auto& c : name) {
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            c = '_';
        }
    }
    return name + ".y4m";
}

static RGY_ERR kfmWaitEvents(cudaStream_t stream, const std::vector<RGYCudaEvent> &waitEvents) {
    for (const auto& waitEvent : waitEvents) {
        const auto sts = waitEvent.waitOnStream(stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    return RGY_ERR_NONE;
}

static RGY_ERR kfmRecordEvent(cudaStream_t stream, RGYCudaEvent *event) {
    if (event) {
        event->recordStream(stream);
    }
    return RGY_ERR_NONE;
}

static std::unique_ptr<CUFrameBuf> kfmCreateFrameBuffer(const RGYFrameInfo& info) {
    auto frame = std::make_unique<CUFrameBuf>(info);
    return frame->alloc() == RGY_ERR_NONE ? std::move(frame) : nullptr;
}

static void resetKfmFrameState(RGYFrameInfo& frame) {
    frame.timestamp = 0;
    frame.duration = 0;
    frame.picstruct = RGY_PICSTRUCT_UNKNOWN;
    frame.flags = RGY_FRAME_FLAG_NONE;
    frame.inputFrameId = -1;
    frame.dataList.clear();
}

static RGY_ERR kfmCopyFrame(RGYFrameInfo *dst, const RGYFrameInfo *src, const void *,
    cudaStream_t stream, const std::vector<RGYCudaEvent>& waits, RGYCudaEvent *event) {
    auto sts = kfmWaitEvents(stream, waits);
    if (sts != RGY_ERR_NONE) return sts;
    sts = run_kfm_copy_frame(dst, src, stream);
    return sts == RGY_ERR_NONE ? kfmRecordEvent(stream, event) : sts;
}

struct KfmUcfCalcDumpInfo {
    const char *classification;
    double fieldDiff;
    double diff;
};

static double kfmUcfCalcNoiseDiff(const RGYKFM::UCFNoiseMeta& meta, const RGYKFM::DecombUCFParam& param,
    const RGYKFM::NoiseResult *result0, const RGYKFM::NoiseResult *result1, bool second) {
    const double noisepixels = static_cast<double>(meta.noisew) * meta.noiseh;
    const double noisepixelsUV = static_cast<double>(meta.noiseUVw) * meta.noiseUVh * 2.0;

    const double noise_t_y = (second ? result0[0].noise1 : result0[0].noise0) / noisepixels;
    const double noise_t_uv = (second ? result0[1].noise1 : result0[1].noise0) / noisepixelsUV;
    const double noise_b_y = (second ? result1[0].noise0 : result0[0].noise1) / noisepixels;
    const double noise_b_uv = (second ? result1[1].noise0 : result0[1].noise1) / noisepixelsUV;
    const double diff1_y = noise_t_y - noise_b_y;
    const double diff1_uv = noise_t_uv - noise_b_uv;

    double diff1 = 0.0;
    if (param.chroma == 0) {
        diff1 = diff1_y;
    } else if (param.chroma == 1) {
        diff1 = diff1_uv;
    } else {
        diff1 = (diff1_y + diff1_uv) / 2.0;
    }

    const double absdiff1 = std::abs(diff1);
    return absdiff1 < 1.8 ? diff1 * 10.0
        : absdiff1 < 5.0 ? diff1 * 5.0 + (diff1 / absdiff1) * 9.0
        : absdiff1 < 10.0 ? diff1 * 2.0 + (diff1 / absdiff1) * 24.0
        : diff1 + (diff1 / absdiff1) * 34.0;
}

static KfmUcfCalcDumpInfo kfmUcfCalcDumpInfo(const RGYKFM::UCFNoiseMeta& meta, const RGYKFM::NoiseResult *result0,
    const RGYKFM::NoiseResult *result1, bool second) {
    RGYKFM::DecombUCFParam param;
    const auto classification = RGYKFM::CalcDecombUCF(&meta, &param, result0, result1, second);
    const double pixels = static_cast<double>(meta.srcw) * meta.srch;
    const double fieldDiff = (second
        ? static_cast<double>(result0[0].diff1 + result0[1].diff1)
        : static_cast<double>(result0[0].diff0 + result0[1].diff0)) / (6.0 * pixels) * 100.0;
    return { RGYKFM::decombUCFResultToString(classification), fieldDiff, kfmUcfCalcNoiseDiff(meta, param, result0, result1, second) };
}
}

tstring NVEncFilterParamKfm::print() const {
    return kfm.print();
}

NVEncFilterKfm::NVEncFilterKfm() :
    NVEncFilter(),
    m_rtgmc(),
    m_deint60Rtgmc(),
    m_before60Rtgmc(),
    m_after60Rtgmc(),
    m_nrFilter(),
    m_analyzer(),
    m_kfmFramePool(),
    m_kfmSourceSlab(),
    m_kfmSourceSlabUsed(0),
    m_kfmSourceSlotFree(),
    m_kfmSourceSlotRetired(),
    m_sourceCache(),
    m_deint60Lane(),
    m_before60Lane(),
    m_after60Lane(),
    m_ucfNoiseCache(),
    m_pendingUcfNoiseResults(),
    m_fmCountBufPool(),
    m_ucfNoiseResultBufPool(),
    m_ucfNoiseResultCache(),
    m_pendingUcfNoiseDump(),
    m_staticFlag(),
    m_staticFlagCacheKey(),
    m_staticFlagCacheEvent(),
    m_staticFlagCacheValid(false),
    m_staticWorkFrames(),
    m_analyzeFlags(),
    m_pendingFMCounts(),
    m_previousFMCounts(),
    m_previousFMCountCycle(-1),
    m_pendingVfrOutputs(),
    m_telecineSuperRaw(),
    m_telecineSuperFrames(),
    m_telecineSuperNeighborFrames(),
    m_cleanSuperCache(),
    m_cleanSuperCacheGeneration(0),
    m_switchFlagFrames(),
    m_containsCombeFrames(),
    m_combeMaskFrames(),
    m_patchCombeFrames(),
    m_ucfNoiseFieldFrames(),
    m_ucfNoiseGaussTmpFrames(),
    m_ucfNoiseGaussFrames(),
    m_ucfNoiseGaussVert(),
    m_ucfNoiseGaussHori(),
    m_switchFlagWork(),
    m_switchFlagWorkEvent(),
    m_containsCombeCount(),
    m_containsCombeReadbackPool(),
    m_fpResult(nullptr),
    m_fpFMCount(nullptr),
    m_fpTimecode(nullptr),
    m_fpSwitchDuration(nullptr),
    m_switchDurationNext60(0),
    m_fpFrameInfo(nullptr),
    m_fpContainsCombe(nullptr),
    m_fpUcfNoise(nullptr),
    m_switchDurationPath(),
    m_switchTimecodePath(),
    m_stageDumpDir(),
    m_lastAnalyzeResult(),
    m_analyzerOutputResults(),
    m_analyzerMark60pCommitted(0),
    m_analyzerMark60pState(true),
    m_hasLastAnalyzeResult(false),
    m_analyzerFinalized(false),
    m_switchTimingDumped(false),
    m_analyzeSourceFrames(0),
    m_nextAnalyzeCycle(0),
    m_nextFMCountSubmitCycle(0),
    m_nextFMCountDumpFrame(0),
    m_cachedSourceFrames(0),
    m_nextSwitchN60(0),
    m_nextSwitchPts(0),
    m_switchPtsOffset(0),
    m_rffPrevSourceIndex(-1),
    m_rffPrevInputPts(-1),
    m_rffPrevFlags(RGY_FRAME_FLAG_NONE),
    m_rffAnchorOutputPts(0),
    m_rffRunIndex(0),
    m_rffLastOutputPts(-1),
    m_p24InputOriginPts(-1),
    m_p24InputEndPts(-1),
    m_p60LastProcessedSourceIndex(-1),
    m_p60LastRffSourceIndex(-1),
    m_p60LastRtgmcSourceIndex(-1),
    m_p60RtgmcFieldInSource(0),
    m_hasLastSwitchTiming(false),
    m_lastSwitchStart60(0),
    m_lastSwitchDuration60(0),
    m_lastSwitchStart120(0),
    m_lastSwitchIsFrame24(false),
    m_switchSingleFrameN60(),
    m_stageDumpFrameCounts(),
    m_stageDumpFrameIndices(),
    m_stageDumpTargetFrames(),
    m_nextTelecine24Frame(0),
    m_nextTelecine24Pts(0),
    m_telecine24OutputDurations(),
    m_telecineSuperBufferIndex(0),
    m_maskBranchBufferIndex(0),
    m_patchCombeBufferIndex(0),
    m_stageDumpMaxFrames(0),
    m_timecodeFrameIndex(0),
    m_outputBufferIndex(0),
    m_workFrameBuf(),
    m_workBufferIndex(0) {
    m_name = _T("kfm");
}

NVEncFilterKfm::~NVEncFilterKfm() {
    close();
}

NVEncFilterKfm::KfmRtgmcLane::KfmRtgmcLane() :
    m_owner(nullptr),
    m_rtgmc(nullptr),
    m_stage(nullptr),
    m_cacheLabel(nullptr),
    m_dumpStaticFlag(false),
    m_cache(),
    m_intermediateGenerations(),
    m_submittedFrames(0),
    m_nextFeedSourceIndex(-1),
    m_nextOutputN60(0),
    m_hotUntilSourceIndex(-1),
    m_cacheFloorN60(0),
    m_feedCount(0),
    m_cacheCopyEvent() {
}

void NVEncFilterKfm::KfmRtgmcLane::init(NVEncFilterKfm *owner, NVEncFilterRtgmc *rtgmc, const char *stage, const TCHAR *cacheLabel, bool dumpStaticFlag) {
    m_owner = owner;
    m_rtgmc = rtgmc;
    m_stage = stage;
    m_cacheLabel = cacheLabel;
    m_dumpStaticFlag = dumpStaticFlag;
    reset();
}

void NVEncFilterKfm::KfmRtgmcLane::clear() {
    m_cache.clear();
    m_intermediateGenerations.clear();
    m_submittedFrames = 0;
    m_cacheCopyEvent = RGYCudaEvent();
}

void NVEncFilterKfm::KfmRtgmcLane::reset() {
    clear();
    m_nextFeedSourceIndex = -1;
    m_nextOutputN60 = 0;
    m_hotUntilSourceIndex = -1;
    m_cacheFloorN60 = 0;
    m_feedCount = 0;
    m_resetCounts.fill(0);
}

RGY_ERR NVEncFilterKfm::KfmRtgmcLane::feed(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, int *cachedFrames) {
    if (cachedFrames) {
        *cachedFrames = 0;
    }
    if (!m_rtgmc) {
        return RGY_ERR_NONE;
    }

    int rtgmcOutNum = 0;
    RGYFrameInfo *rtgmcOutFrames[8] = { 0 };
    RGYCudaEvent rtgmcEvent;
    if (frame && frame->ptr[0]) {
        m_feedCount++;
    }
    auto sts = m_rtgmc->filter(const_cast<RGYFrameInfo *>(frame), rtgmcOutFrames, &rtgmcOutNum, stream, wait_events, &rtgmcEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    // 通常投入・解析のみ・drainのいずれでも、遅れて出た中間データを元のsourceへ登録する。
    if (m_owner && m_rtgmc == m_owner->m_deint60Rtgmc.get()) {
        m_owner->captureDeint60Intermediates();
    }

    std::vector<RGYCudaEvent> cacheWaitEvents;
    if (rtgmcEvent.valid()) {
        cacheWaitEvents.push_back(rtgmcEvent);
    }
    for (int i = 0; i < rtgmcOutNum; i++) {
        RGYCudaEvent cacheEvent;
        sts = cacheFrame(rtgmcOutFrames[i], stream, cacheWaitEvents, &cacheEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (cacheEvent.valid()) {
            m_cacheCopyEvent = cacheEvent;
        }
        if (cachedFrames) {
            (*cachedFrames)++;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::KfmRtgmcLane::drain(cudaStream_t stream, int maxDrainIterations, int *cachedFrames) {
    if (cachedFrames) {
        *cachedFrames = 0;
    }
    if (!m_rtgmc) {
        return RGY_ERR_NONE;
    }
    for (int iter = 0; !m_rtgmc->drainComplete(); iter++) {
        if (iter >= maxDrainIterations) {
            m_owner->AddMessage(RGY_LOG_ERROR, _T("KFM %s RTGMC drain did not complete after %d iterations.\n"), char_to_tstring(m_stage).c_str(), maxDrainIterations);
            return RGY_ERR_INVALID_CALL;
        }
        int drainedFrames = 0;
        auto sts = feed(nullptr, stream, {}, &drainedFrames);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (cachedFrames) {
            *cachedFrames += drainedFrames;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::KfmRtgmcLane::drainTo(int n60end, cudaStream_t stream) {
    if (!m_rtgmc) {
        return RGY_ERR_NONE;
    }
    const auto maxDrainIterations = std::max(256, m_owner ? m_owner->m_cachedSourceFrames * 4 + 256 : 256);
    for (int iter = 0; m_nextOutputN60 < n60end && !m_rtgmc->drainComplete(); iter++) {
        if (iter >= maxDrainIterations) {
            m_owner->AddMessage(RGY_LOG_ERROR, _T("KFM %s RTGMC demand drain did not reach n60=%d after %d iterations.\n"),
                char_to_tstring(m_stage).c_str(), n60end, maxDrainIterations);
            return RGY_ERR_INVALID_CALL;
        }
        auto sts = feed(nullptr, stream, {});
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_nextOutputN60 = m_submittedFrames;
    }
    return (m_nextOutputN60 >= n60end) ? RGY_ERR_NONE : RGY_ERR_MORE_DATA;
}

RGY_ERR NVEncFilterKfm::KfmRtgmcLane::ensureRange(int n60begin, int n60end, cudaStream_t stream) {
    if (!m_rtgmc || n60begin >= n60end) {
        return RGY_ERR_NONE;
    }
    n60begin = std::max(0, n60begin);
    n60end = std::max(n60begin, n60end);

    int firstMissingN60 = -1;
    for (int n60 = n60begin; n60 < n60end; n60++) {
        if (!find(n60, nullptr)) {
            firstMissingN60 = n60;
            break;
        }
    }
    if (firstMissingN60 < 0) {
        return RGY_ERR_NONE;
    }

    const int sourceBegin = n60begin >> 1;
    const bool cold = m_nextFeedSourceIndex < 0;
    // 欠けている最初のフレームが現在の出力位置より先 (末尾欠けのみ) なら
    // 巻き戻し不要で前進 feed のキャッチアップで埋まる。MORE_DATA 後の
    // リトライをフル reset 扱いにすると、source 到着待ちのたびに
    // re-priming が走ってしまう。
    const bool rewind = m_nextOutputN60 > firstMissingN60;
    // 注意: 「feed 位置が要求開始 source を越えている」ことは reset 理由にしない。
    // RTGMC はパイプライン遅延を持つため feed は出力より常に先行する。出力は
    // feed 順に必ず生成されるので、出力位置が要求以前なら前進 feed で到達できる。
    const bool feedPastRequest = false;
    const bool nextFeedTrimmed = !cold && m_owner && m_nextFeedSourceIndex < m_owner->m_cachedSourceFrames && !m_owner->findSourceByIndexExact(m_nextFeedSourceIndex);
    // 前方の需要は「現在位置からのキャッチアップ feed」と「reset + priming」の
    // 安い方を選ぶ。hot 窓超過を一律 reset にすると、60p サイクルが頻出する
    // コンテンツで数フレームの前進のたびに re-priming が走り大幅に遅くなる。
    const int sourceEndFeed = (n60end - 1) >> 1;
    const int catchupCost = !cold ? std::max(0, sourceEndFeed - m_nextFeedSourceIndex + 1) : INT_MAX;
    const int resetCost = sourceEndFeed - std::max(0, sourceBegin - (m_rtgmc ? m_rtgmc->requiredPrimingSourceFrames() : 0)) + 1;
    const bool farJump = !cold && catchupCost > resetCost;
    if (cold || rewind || feedPastRequest || farJump || nextFeedTrimmed) {
        m_resetCounts[cold ? 0 : (rewind ? 1 : (feedPastRequest ? 2 : (farJump ? 3 : 4)))]++;
        m_rtgmc->resetTemporalState();
        m_cache.clear();
        m_cacheCopyEvent = RGYCudaEvent();
        const int primingFrames = m_rtgmc->requiredPrimingSourceFrames();
        const int primeStart = std::max(0, sourceBegin - primingFrames);
        m_nextFeedSourceIndex = primeStart;
        m_submittedFrames = primeStart * 2;
        m_nextOutputN60 = m_submittedFrames;
        m_hotUntilSourceIndex = -1;
    }

    m_cacheFloorN60 = n60begin;
    while (m_nextOutputN60 < n60end) {
        if (!m_owner) {
            return RGY_ERR_INVALID_CALL;
        }
        if (m_nextFeedSourceIndex >= m_owner->m_cachedSourceFrames) {
            if (m_owner->m_analyzerFinalized) {
                return drainTo(n60end, stream);
            }
            return RGY_ERR_MORE_DATA;
        }
        const auto *source = m_owner->findSourceByIndexExact(m_nextFeedSourceIndex);
        if (!source || !source->frame || !source->frame->frame.ptr[0]) {
            if (m_owner->m_analyzerFinalized) {
                return drainTo(n60end, stream);
            }
            return RGY_ERR_MORE_DATA;
        }
        std::vector<RGYCudaEvent> waitEvents;
        if (source->event.valid()) {
            waitEvents.push_back(source->event);
        }
        uint64_t intermediateGeneration = 0;
        if (sharedDeint60AnalysisLane()) {
            auto ensureSts = m_owner->ensureDeint60IntermediateForSource(source->sourceIndex, stream);
            if (ensureSts != RGY_ERR_NONE) {
                return ensureSts;
            }
            if (!m_owner->pushDeint60Intermediates(m_rtgmc, source->sourceIndex, &intermediateGeneration)) {
                m_owner->AddMessage(RGY_LOG_WARN, _T("KFM %s RTGMC skipped sourceIndex=%d because deint60 intermediates were not ready.\n"),
                    char_to_tstring(m_stage).c_str(), source->sourceIndex);
                return RGY_ERR_MORE_DATA;
            }
        }
        auto srcInfo = source->frame->frame;
        srcInfo.dataList.push_back(std::make_shared<RGYFrameDataRtgmcFrameRef>(source->frame));
        auto sts = feed(&srcInfo, stream, waitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (sharedDeint60AnalysisLane()) {
            markIntermediateGeneration(source->sourceIndex, intermediateGeneration);
        }
        m_nextFeedSourceIndex++;
        m_nextOutputN60 = m_submittedFrames;
    }
    m_hotUntilSourceIndex = std::max(m_hotUntilSourceIndex, m_nextFeedSourceIndex + HOT_KEEP_SOURCE_FRAMES - 1);
    return RGY_ERR_NONE;
}

// UCFのbefore60/after60に渡す中間データだけを、deint60で[sourceBegin, sourceEnd)について作る。
// 解析段のみを実行し(NVEncFilterRtgmc::setAnalysisOnly)、捨てるだけのdeint60の最終段(TR1以降)を省く。
// 必要なsourceがそろわない場合は何もせずに戻り、呼び出し元の従来経路(ensureDeint60IntermediateForSource)に任せる。
RGY_ERR NVEncFilterKfm::KfmRtgmcLane::feedIntermediatesOnly(int sourceBegin, int sourceEnd, cudaStream_t stream) {
    if (!m_rtgmc || !m_owner || sourceBegin >= sourceEnd) {
        return RGY_ERR_NONE;
    }
    const int primeStart = std::max(0, sourceBegin - m_rtgmc->requiredAnalysisPrimingSourceFrames());
    for (int sourceIndex = primeStart; sourceIndex < sourceEnd; sourceIndex++) {
        const auto *source = m_owner->findSourceByIndexExact(sourceIndex);
        if (!source || !source->frame || !source->frame->frame.ptr[0]) {
            return RGY_ERR_NONE;
        }
    }
    // 中間データは解析段の遅延分(KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY)だけ遅れて出る。また、before60/after60レーンは
    // 出力の遅延のため、要求範囲の後ろKFM_UCF_LANE_FEED_LOOKAHEAD個のsourceまで投入し、その中間データも要求する。
    // sourceEndで止めると、これらの中間データが出ず、従来経路(ensureDeint60IntermediateForSource)が
    // deint60をcoldからpriming込みで通常実行して作り直すことになり、Gaussありで大きく低速化していた。
    // 後続のsourceがそろっている分だけ、解析段のみで先まで投入しておく (そろわない分は従来経路で作られる)。
    int feedEnd = sourceEnd;
    while (feedEnd < sourceEnd + KFM_UCF_LANE_FEED_LOOKAHEAD + KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY) {
        const auto *source = m_owner->findSourceByIndexExact(feedEnd);
        if (!source || !source->frame || !source->frame->frame.ptr[0]) {
            break;
        }
        feedEnd++;
    }
    m_rtgmc->resetTemporalState();
    m_rtgmc->setAnalysisOnly(true);
    auto sts = RGY_ERR_NONE;
    for (int sourceIndex = primeStart; sourceIndex < feedEnd && sts == RGY_ERR_NONE; sourceIndex++) {
        const auto *source = m_owner->findSourceByIndexExact(sourceIndex);
        std::vector<RGYCudaEvent> waitEvents;
        if (source->event.valid()) {
            waitEvents.push_back(source->event);
        }
        auto srcInfo = source->frame->frame;
        srcInfo.dataList.push_back(std::make_shared<RGYFrameDataRtgmcFrameRef>(source->frame));
        sts = feed(&srcInfo, stream, waitEvents);
    }
    m_rtgmc->setAnalysisOnly(false);
    // TR1以降の時間方向の状態が不連続になったので、次にdeint60の出力が必要になったらcoldから作り直させる。
    m_nextFeedSourceIndex = -1;
    m_hotUntilSourceIndex = -1;
    return sts;
}

RGY_ERR NVEncFilterKfm::KfmRtgmcLane::feedHot(cudaStream_t stream) {
    if (!m_rtgmc || !m_owner || m_nextFeedSourceIndex < 0 || m_nextFeedSourceIndex > m_hotUntilSourceIndex) {
        return RGY_ERR_NONE;
    }
    const auto *source = m_owner->findSourceByIndexExact(m_nextFeedSourceIndex);
    if (!source || !source->frame || !source->frame->frame.ptr[0]) {
        return RGY_ERR_NONE;
    }
    std::vector<RGYCudaEvent> waitEvents;
    if (source->event.valid()) {
        waitEvents.push_back(source->event);
    }
    uint64_t intermediateGeneration = 0;
    if (sharedDeint60AnalysisLane()) {
        auto ensureSts = m_owner->ensureDeint60IntermediateForSource(source->sourceIndex, stream);
        if (ensureSts != RGY_ERR_NONE) {
            return RGY_ERR_NONE;
        }
        if (!m_owner->pushDeint60Intermediates(m_rtgmc, source->sourceIndex, &intermediateGeneration)) {
            m_owner->AddMessage(RGY_LOG_WARN, _T("KFM %s RTGMC hot feed stopped at sourceIndex=%d because deint60 intermediates were not ready.\n"),
                char_to_tstring(m_stage).c_str(), source->sourceIndex);
            return RGY_ERR_NONE;
        }
    }
    auto srcInfo = source->frame->frame;
    srcInfo.dataList.push_back(std::make_shared<RGYFrameDataRtgmcFrameRef>(source->frame));
    auto sts = feed(&srcInfo, stream, waitEvents);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (sharedDeint60AnalysisLane()) {
        markIntermediateGeneration(source->sourceIndex, intermediateGeneration);
    }
    m_nextFeedSourceIndex++;
    m_nextOutputN60 = m_submittedFrames;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::KfmRtgmcLane::cacheFrame(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    if (!m_owner || !m_stage || !m_stage[0] || !m_cacheLabel || !m_owner->m_staticFlag) {
        return RGY_ERR_INVALID_CALL;
    }

    if (m_owner && (m_rtgmc == m_owner->m_before60Rtgmc.get() || m_rtgmc == m_owner->m_after60Rtgmc.get()) && frame->inputFrameId >= 0) {
        // trim後の入力番号は内部のsourceIndexと異なり、複数区間では途中でも飛ぶ。
        const auto *source = m_owner->findSourceByFrame(frame);
        if (!source) {
            m_owner->AddMessage(RGY_LOG_ERROR, _T("KFM UCFの元フレームが見つかりません: inputFrameId=%d。\n"), frame->inputFrameId);
            return RGY_ERR_INVALID_CALL;
        }
        const int frameN60Base = source->sourceIndex * 2;
        if (m_submittedFrames < frameN60Base || m_submittedFrames > frameN60Base + 1) {
            m_submittedFrames = frameN60Base;
        }
    }

    KfmCachedDeint60 entry;
    entry.n60 = m_submittedFrames++;
    if (entry.n60 < m_cacheFloorN60) {
        return RGY_ERR_NONE;
    }
    entry.inputFrameId = frame->inputFrameId;
    entry.timestamp = frame->timestamp;
    entry.duration = frame->duration;
    entry.frame = m_owner->acquireKfmFrame(*frame, m_cacheLabel);
    if (!entry.frame) {
        return RGY_ERR_MEMORY_ALLOC;
    }

    auto mergeWaitEvents = wait_events;
    const int sourceIndex = entry.n60 >> 1;
    const auto *source = m_owner->findSourceByIndexExact(sourceIndex);
    if (!source) {
        m_owner->AddMessage(RGY_LOG_ERROR, _T("KFM source frame is missing for %s output n60=%d, sourceIndex=%d, inputFrameId=%d.\n"),
            char_to_tstring(m_stage).c_str(), entry.n60, sourceIndex, frame->inputFrameId);
        return RGY_ERR_INVALID_CALL;
    }
    if (source->event.valid()) {
        mergeWaitEvents.push_back(source->event);
    }

    const auto rawStage = m_dumpStaticFlag ? std::string("rtgmc60-raw") : (std::string(m_stage) + "-raw");
    auto sts = m_owner->dumpStageFrame(rawStage.c_str(), frame, entry.n60, stream, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    RGYCudaEvent staticEvent;
    sts = m_owner->analyzeStaticFlag(source->sourceIndex, stream, mergeWaitEvents, &staticEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (staticEvent.valid()) {
        mergeWaitEvents.push_back(staticEvent);
    }
    if (m_dumpStaticFlag) {
        sts = m_owner->dumpStageFrame("static-flag", &m_owner->m_staticFlag->frame, sourceIndex, stream,
            (staticEvent.valid()) ? std::vector<RGYCudaEvent>{ staticEvent } : mergeWaitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    sts = m_owner->mergeStatic(&entry.frame->frame, frame, &source->frame->frame, stream, mergeWaitEvents, &entry.event);
    if (sts != RGY_ERR_NONE) {
        m_owner->AddMessage(RGY_LOG_ERROR, _T("failed to merge/cache KFM %s frame: %s.\n"), char_to_tstring(m_stage).c_str(), get_err_mes(sts));
        return sts;
    }
    if (event && entry.event.valid()) {
        *event = entry.event;
    }
    m_owner->writeFrameInfoDump(m_stage, &entry.frame->frame);
    sts = m_owner->dumpStageFrame(m_stage, &entry.frame->frame, entry.n60, stream,
        (entry.event.valid()) ? std::vector<RGYCudaEvent>{ entry.event } : std::vector<RGYCudaEvent>());
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    m_cache.push_back(std::move(entry));
    m_owner->trimDeint60Cache(m_cache);
    return RGY_ERR_NONE;
}

const NVEncFilterKfm::KfmCachedDeint60 *NVEncFilterKfm::KfmRtgmcLane::find(int n60, std::vector<RGYCudaEvent> *wait_events) const {
    for (auto it = m_cache.rbegin(); it != m_cache.rend(); ++it) {
        if (it->n60 == n60) {
            if (wait_events && it->event.valid()) {
                wait_events->push_back(it->event);
            }
            return &(*it);
        }
    }
    return nullptr;
}

void NVEncFilterKfm::KfmRtgmcLane::trim(int n60floor, size_t cacheLimit) {
    while (!m_cache.empty() && m_cache.front().n60 < n60floor) {
        m_cache.pop_front();
    }
    while (m_cache.size() > cacheLimit && !m_cache.empty() && m_cache.front().n60 < n60floor) {
        m_cache.pop_front();
    }
}

int NVEncFilterKfm::KfmRtgmcLane::requiredPrimingSourceFrames() const {
    return m_rtgmc ? m_rtgmc->requiredPrimingSourceFrames() : 0;
}

bool NVEncFilterKfm::KfmRtgmcLane::sharedDeint60AnalysisLane() const {
    return m_owner && (m_rtgmc == m_owner->m_before60Rtgmc.get() || m_rtgmc == m_owner->m_after60Rtgmc.get());
}

void NVEncFilterKfm::KfmRtgmcLane::markIntermediateGeneration(int sourceIndex, uint64_t generation) {
    if (sourceIndex < 0) {
        return;
    }
    for (auto& entry : m_intermediateGenerations) {
        if (entry.first == sourceIndex) {
            entry.second = generation;
            return;
        }
    }
    m_intermediateGenerations.push_back(std::make_pair(sourceIndex, generation));
    while (!m_intermediateGenerations.empty() && m_intermediateGenerations.front().first + HOT_KEEP_SOURCE_FRAMES * 4 < m_nextFeedSourceIndex) {
        m_intermediateGenerations.pop_front();
    }
}

void NVEncFilterKfm::KfmRtgmcLane::rewindIfIntermediateChanged(int sourceIndex, uint64_t generation) {
    if (!m_rtgmc || sourceIndex < 0) {
        return;
    }
    const auto used = std::find_if(m_intermediateGenerations.begin(), m_intermediateGenerations.end(), [sourceIndex](const std::pair<int, uint64_t>& entry) {
        return entry.first == sourceIndex;
    });
    if (used == m_intermediateGenerations.end() || used->second == generation) {
        return;
    }
    const int rewindN60 = sourceIndex * 2;
    const bool hasGeneratedRange = std::any_of(m_cache.begin(), m_cache.end(), [rewindN60](const KfmCachedDeint60& entry) {
        return entry.n60 >= rewindN60;
    }) || m_nextFeedSourceIndex > sourceIndex;
    if (!hasGeneratedRange) {
        used->second = generation;
        return;
    }

    m_rtgmc->resetTemporalState();
    for (auto it = m_cache.begin(); it != m_cache.end();) {
        if (it->n60 >= rewindN60) {
            it = m_cache.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = m_intermediateGenerations.begin(); it != m_intermediateGenerations.end();) {
        if (it->first >= sourceIndex) {
            it = m_intermediateGenerations.erase(it);
        } else {
            ++it;
        }
    }
    const int primeStart = std::max(0, sourceIndex - requiredPrimingSourceFrames());
    m_nextFeedSourceIndex = primeStart;
    m_submittedFrames = primeStart * 2;
    m_nextOutputN60 = m_submittedFrames;
    m_hotUntilSourceIndex = -1;
}

static const char *kfmAllocStatsTagFromLabel(const TCHAR *label) {
    if (label == nullptr) {
        return "KFM SharedFramePool";
    }
    if (!_tcscmp(label, _T("deint60 cache"))) return "KFM deint60 cache";
    if (!_tcscmp(label, _T("before60"))) return "KFM before60 cache";
    if (!_tcscmp(label, _T("after60"))) return "KFM after60 cache";
    if (!_tcscmp(label, _T("padded source cache"))) return "KfmSourceSlot";
    if (!_tcscmp(label, _T("UCF fused noise limit"))) return "KFM UCF fused noise limit";
    if (!_tcscmp(label, _T("UCF noise limit"))) return "KFM UCF noise limit";
    if (!_tcscmp(label, _T("VFR delayed output"))) return "KFM VFR delayed output";
    return "KFM SharedFramePool";
}

std::shared_ptr<CUFrameBuf> NVEncFilterKfm::SharedFramePool::acquire(const RGYFrameInfo& info, const char *allocStatsTag) {
    auto resetFrameState = [](RGYFrameInfo& frame) {
        frame.timestamp = 0;
        frame.duration = 0;
        frame.picstruct = RGY_PICSTRUCT_UNKNOWN;
        frame.flags = RGY_FRAME_FLAG_NONE;
        frame.inputFrameId = -1;
        frame.dataList.clear();
    };
    auto matchesInfo = [&info](const std::shared_ptr<CUFrameBuf>& frame) {
        return frame
            && !cmpFrameInfoCspResolution(&frame->frame, &info)
            && RGY_CSP_BIT_DEPTH[frame->frame.csp] == RGY_CSP_BIT_DEPTH[info.csp];
    };
    const bool knownSize = std::any_of(m_pool.begin(), m_pool.end(), matchesInfo);
    for (auto& frame : m_pool) {
        if (frame && frame.use_count() == 1
            && matchesInfo(frame)) {
            // 外部へ渡した画像は出力リングでも保持し、参照がプールだけになってから再利用する。
            resetFrameState(frame->frame);
            return frame;
        }
    }
    if (!knownSize) {
        const auto stale = std::find_if(m_pool.begin(), m_pool.end(), [&](const std::shared_ptr<CUFrameBuf>& frame) {
            return frame && frame.use_count() == 1 && !matchesInfo(frame);
        });
        if (stale != m_pool.end()) {
            m_pool.erase(stale);
        }
    }
    auto frame = std::make_shared<CUFrameBuf>(info);
    frame->releasePtr();
    RGYCudaAllocStatsTag allocStatsTagScope(allocStatsTag);
    if (frame->alloc() != RGY_ERR_NONE) {
        return nullptr;
    }
    resetFrameState(frame->frame);
    m_pool.push_back(frame);
    return frame;
}

void NVEncFilterKfm::SharedFramePool::clear() {
    m_pool.clear();
}

std::shared_ptr<CUFrameBuf> NVEncFilterKfm::acquireKfmFrame(const RGYFrameInfo& info, const TCHAR *label) {
    if (!m_kfmFramePool) {
        m_kfmFramePool = std::make_shared<SharedFramePool>();
    }
    auto frame = m_kfmFramePool->acquire(info, kfmAllocStatsTagFromLabel(label));
    if (!frame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM %s frame.\n"), label ? label : _T("cache"));
    }
    return frame;
}

std::shared_ptr<CUFrameBuf> NVEncFilterKfm::allocKfmSourceFrame(RGYFrameInfo info, uchar4 **clean) {
    int deviceId = 0;
    int textureAlignment = 0;
    int texturePitchAlignment = 0;
    if (cudaGetDevice(&deviceId) != cudaSuccess
        || cudaDeviceGetAttribute(&textureAlignment, cudaDevAttrTextureAlignment, deviceId) != cudaSuccess
        || cudaDeviceGetAttribute(&texturePitchAlignment, cudaDevAttrTexturePitchAlignment, deviceId) != cudaSuccess
        || textureAlignment <= 0 || texturePitchAlignment <= 0) {
        return acquireKfmFrame(info, _T("padded source cache"));
    }

    info.mem_type = RGY_MEM_TYPE_GPU;
    info.singleAlloc = false;
    // 4:2:0の色差は上下2行の余白を持つため、中央のviewもテクスチャ境界に揃える。
    const int pitchAlignment = std::max({ 128, texturePitchAlignment, textureAlignment / 2 });
    size_t offsets[RGY_MAX_PLANES] = {};
    size_t frameBytes = 0;
    const int planes = RGY_CSP_PLANES[info.csp];
    for (int i = 0; i < planes; i++) {
        const auto plane = getPlane(&info, (RGY_PLANE)i);
        info.pitch[i] = ALIGN(plane.width * bytesPerPix(info.csp), pitchAlignment);
        offsets[i] = ALIGN(frameBytes, (size_t)textureAlignment);
        frameBytes = offsets[i] + (size_t)info.pitch[i] * plane.height;
    }
    frameBytes = ALIGN(frameBytes, (size_t)textureAlignment);

    // 判定値も入力と同じ寿命なので、フレームごとの追加確保を避ける。
    // 一括確保が使えない場合は判定値の保存を省略し、スーパー画像を直接計算する。
    const size_t cleanOffset = frameBytes;
    const int height = info.height - 2 * KFM_SOURCE_VPAD;
    if (clean && info.csp == RGY_CSP_YV12 && info.width >= 16 && height >= 16 && !(info.width & 7) && !(height & 7)) {
        const size_t sizeY = (size_t)(info.width >> 2) * (height >> 2);
        frameBytes = ALIGN(frameBytes + sizeY * 3 / 2 * sizeof(uchar4), (size_t)textureAlignment);
    }

    // WDDMでは確保単位の端数が積み重なるため、複数フレームの全平面を同じ領域に詰める。
    constexpr size_t framesPerSlab = 8;
    if (!m_kfmSourceSlab || m_kfmSourceSlabUsed + frameBytes > m_kfmSourceSlab->nSize - (textureAlignment - 1)) {
        auto slab = std::make_shared<CUMemBuf>(framesPerSlab * frameBytes + textureAlignment - 1, "KfmSourceSlot");
        if (slab->alloc() != RGY_ERR_NONE) {
            return acquireKfmFrame(info, _T("padded source cache"));
        }
        m_kfmSourceSlabUsed = 0;
        m_kfmSourceSlab = std::move(slab);
    }

    const auto slabBase = ALIGN(reinterpret_cast<uintptr_t>(m_kfmSourceSlab->ptr), (uintptr_t)textureAlignment);
    auto *base = reinterpret_cast<uint8_t *>(slabBase) + m_kfmSourceSlabUsed;
    for (int i = 0; i < planes; i++) {
        info.ptr[i] = base + offsets[i];
    }
    if (clean && cleanOffset < frameBytes) *clean = reinterpret_cast<uchar4 *>(base + cleanOffset);
    m_kfmSourceSlabUsed += frameBytes;
    return std::shared_ptr<CUFrameBuf>(new CUFrameBuf(info), [slab = m_kfmSourceSlab](CUFrameBuf *frame) {
        frame->releasePtr();
        delete frame;
    });
}

std::shared_ptr<NVEncFilterKfm::KfmSourceSlot> NVEncFilterKfm::acquireKfmSourceSlot(const RGYFrameInfo& sourceInfo) {
    collectRetiredKfmSourceSlots();
    auto matchSlot = [&sourceInfo](const std::shared_ptr<KfmSourceSlot>& slot) {
        return slot && slot->sourceFrame && slot->paddedFrame
            && !cmpFrameInfoCspResolution(&slot->sourceFrame->frame, &sourceInfo)
            && RGY_CSP_BIT_DEPTH[slot->sourceFrame->frame.csp] == RGY_CSP_BIT_DEPTH[sourceInfo.csp];
    };
    auto pooled = std::find_if(m_kfmSourceSlotFree.begin(), m_kfmSourceSlotFree.end(), matchSlot);
    if (pooled != m_kfmSourceSlotFree.end()) {
        auto slot = std::move(*pooled);
        m_kfmSourceSlotFree.erase(pooled);
        slot->readyEvent.reset();
        slot->cleanReady.reset();
        slot->sourceFrame->frame.dataList.clear();
        slot->paddedFrame->frame.dataList.clear();
        return slot;
    }

    auto paddedInfo = sourceInfo;
    paddedInfo.height += KFM_SOURCE_VPAD * 2;
    auto slot = std::make_shared<KfmSourceSlot>();
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    const bool cacheClean = prm && (prm->kfm.mode == VppKfmMode::VFR || prm->kfm.mode == VppKfmMode::P24)
        && prm->kfm.timing != VppKfmTiming::Strict && kfmUseFusedCleanSuper();
    auto paddedFrame = allocKfmSourceFrame(paddedInfo, cacheClean ? &slot->clean : nullptr);
    if (!paddedFrame) {
        return nullptr;
    }

    RGYFrameInfo viewInfo = sourceInfo;
    viewInfo.mem_type = RGY_MEM_TYPE_GPU;
    for (int i = 0; i < _countof(viewInfo.ptr); i++) {
        viewInfo.ptr[i] = nullptr;
        viewInfo.pitch[i] = 0;
    }
    const int planes = RGY_CSP_PLANES[sourceInfo.csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto parent = getPlane(&paddedFrame->frame, (RGY_PLANE)iplane);
        const auto view = getPlane(&sourceInfo, (RGY_PLANE)iplane);
        const int vpad = (parent.height - view.height) >> 1;
        if (!parent.ptr[0] || parent.width != view.width || parent.height != view.height + vpad * 2 || vpad <= 0) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM source slot plane size (plane %d, src %dx%d, padded %dx%d).\n"),
                iplane, view.width, view.height, parent.width, parent.height);
            return nullptr;
        }
        viewInfo.ptr[iplane] = parent.ptr[0] + parent.pitch[0] * vpad;
        viewInfo.pitch[iplane] = parent.pitch[0];
    }

    auto sourceFrame = std::shared_ptr<CUFrameBuf>(
        new CUFrameBuf(viewInfo),
        [paddedKeepAlive = paddedFrame](CUFrameBuf *frame) {
            frame->releasePtr();
            delete frame;
        });

    slot->paddedFrame = paddedFrame;
    slot->sourceFrame = sourceFrame;
    return slot;
}

RGY_ERR NVEncFilterKfm::retireKfmSourceSlot(std::shared_ptr<KfmSourceSlot>&& slot, cudaStream_t stream) {
    if (!slot) {
        return RGY_ERR_NONE;
    }
    slot->readyEvent.reset();
    auto sts = slot->readyEvent.recordSync(stream);
    if (sts != RGY_ERR_NONE) {
        sts = err_to_rgy(cudaStreamSynchronize(stream));
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        slot->readyEvent.reset();
    }
    m_kfmSourceSlotRetired.emplace_back(std::move(slot));
    collectRetiredKfmSourceSlots();
    return RGY_ERR_NONE;
}

void NVEncFilterKfm::collectRetiredKfmSourceSlots() {
    for (auto it = m_kfmSourceSlotRetired.begin(); it != m_kfmSourceSlotRetired.end();) {
        auto& slot = *it;
        // RTGMCが保持しているソースは、イベント完了後も参照が外れるまで再利用しない。
        if (slot->sourceFrame.use_count() == 1 && (!slot->readyEvent.valid() || cudaEventQuery(slot->readyEvent()) == cudaSuccess)) {
            slot->sourceFrame->frame.dataList.clear();
            slot->paddedFrame->frame.dataList.clear();
            slot->readyEvent.reset();
            m_kfmSourceSlotFree.emplace_back(std::move(slot));
            it = m_kfmSourceSlotRetired.erase(it);
        } else {
            ++it;
        }
    }
    trimFreeKfmSourceSlots();
}

void NVEncFilterKfm::trimFreeKfmSourceSlots() {
}

void NVEncFilterKfm::clearKfmSourceSlotPool(bool wait) {
    if (wait) {
        for (auto& slot : m_kfmSourceSlotRetired) {
            if (slot && slot->readyEvent() != nullptr) {
                cudaEventSynchronize(slot->readyEvent());
                slot->readyEvent.reset();
            }
        }
    }
    m_kfmSourceSlotRetired.clear();
    m_kfmSourceSlotFree.clear();
    m_kfmSourceSlab.reset();
    m_kfmSourceSlabUsed = 0;
}

RGY_ERR NVEncFilterKfm::trimSourceCache(cudaStream_t stream) {
    m_branchNrStats.maxSource = std::max(m_branchNrStats.maxSource, m_sourceCache.size());
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    const int nrFloor = prm && branchNrEnabled(*prm) ? branchNrSourceFloor() : std::numeric_limits<int>::max();
    const auto trimFloor = std::min(sourceCacheTrimFloor(), nrFloor);
    while (!m_sourceCache.empty() && m_sourceCache.front().sourceIndex < trimFloor) {
        auto sts = retireKfmSourceSlot(std::move(m_sourceCache.front().slot), stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_sourceCache.pop_front();
    }
    const auto cacheLimit = sourceCacheLimit();
    while (m_sourceCache.size() > cacheLimit && !m_sourceCache.empty() && m_sourceCache.front().sourceIndex < nrFloor) {
        auto sts = retireKfmSourceSlot(std::move(m_sourceCache.front().slot), stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_sourceCache.pop_front();
    }
    collectRetiredKfmSourceSlots();
    return RGY_ERR_NONE;
}

void NVEncFilterKfm::trimDeint60Cache(std::deque<KfmCachedDeint60>& cache) {
    const auto trimFloor = deint60CacheTrimFloor();
    while (!cache.empty() && cache.front().n60 < trimFloor) {
        cache.pop_front();
    }
    const auto cacheLimit = deint60CacheLimit();
    while (cache.size() > cacheLimit && !cache.empty()) {
        cache.pop_front();
    }
}

RGY_ERR NVEncFilterKfm::allocWorkFrameBuf(const RGYFrameInfo& frame, int frames) {
    if ((int)m_workFrameBuf.size() == frames
        && !m_workFrameBuf.empty()
        && !cmpFrameInfoCspResolution(&m_workFrameBuf[0]->frame, &frame)
        && RGY_CSP_BIT_DEPTH[m_workFrameBuf[0]->frame.csp] == RGY_CSP_BIT_DEPTH[frame.csp]) {
        bool valid = true;
        for (const auto& work : m_workFrameBuf) {
            if (!work) {
                valid = false;
                break;
            }
            for (int iplane = 0; iplane < RGY_CSP_PLANES[work->frame.csp]; iplane++) {
                if (work->frame.ptr[iplane] == nullptr) {
                    valid = false;
                    break;
                }
            }
            if (!valid) {
                break;
            }
        }
        if (valid) {
            m_workBufferIndex = 0;
            return RGY_ERR_NONE;
        }
    }
    m_workFrameBuf.clear();
    for (int i = 0; i < frames; i++) {
        auto work = std::make_unique<CUFrameBuf>(frame);
        work->releasePtr();
        RGYCudaAllocStatsTag allocStatsTagScope("KFM work frame");
        const auto sts = work->alloc();
        if (sts != RGY_ERR_NONE) {
            m_workFrameBuf.clear();
            return sts;
        }
        m_workFrameBuf.push_back(std::move(work));
    }
    m_workBufferIndex = 0;
    return RGY_ERR_NONE;
}

RGYFrameInfo *NVEncFilterKfm::nextOutputFrame() {
    if (m_frameBuf.empty()) {
        return nullptr;
    }
    auto out = &m_frameBuf[m_outputBufferIndex]->frame;
    m_outputBufferIndex = (m_outputBufferIndex + 1) % (int)m_frameBuf.size();
    return out;
}

RGYFrameInfo *NVEncFilterKfm::nextWorkFrame() {
    if (m_workFrameBuf.empty()) {
        return nullptr;
    }
    auto out = &m_workFrameBuf[m_workBufferIndex]->frame;
    m_workBufferIndex = (m_workBufferIndex + 1) % (int)m_workFrameBuf.size();
    return out;
}

RGY_ERR NVEncFilterKfm::initAnalyzer(const NVEncFilterParamKfm& prm) {
    invalidateStaticFlagCache();
    flushUcfNoiseResultDump();
    RGYKFM::KFMAnalyzeParam analyzeParam;
    analyzeParam.pastCycles = prm.kfm.pastCycles;
    m_analyzer = std::make_unique<RGYKFM::KFMAnalyze>(analyzeParam);
    m_kfmProfile = KfmProfileStats();
    m_kfmProfile.enabled = std::getenv("NVENC_KFM_PROFILE") || std::getenv("RGY_KFM_PROFILE");
    m_analyzeSourceFrames = 0;
    m_nextAnalyzeCycle = 0;
    m_nextFMCountSubmitCycle = 0;
    m_nextFMCountDumpFrame = 0;
    m_cachedSourceFrames = 0;
    m_timecodeFrameIndex = 0;
    m_hasLastAnalyzeResult = false;
    m_analyzerFinalized = false;
    m_switchTimingDumped = false;
    if (m_fpSwitchDuration) {
        fclose(m_fpSwitchDuration);
        m_fpSwitchDuration = nullptr;
    }
    m_switchDurationNext60 = 0;
    m_switchDurationPath.clear();
    m_switchTimecodePath.clear();
    m_stageDumpDir.clear();
    m_analyzerOutputResults.clear();
    m_analyzerMark60pCommitted = 0;
    m_analyzerMark60pState = true;
    m_switchSingleFrameN60.clear();
    m_stageDumpFrameCounts.clear();
    m_stageDumpFrameIndices.clear();
    m_nextSwitchN60 = 0;
    m_nextSwitchPts = 0;
    m_switchPtsOffset = 0;
    resetRffTiming();
    m_p24InputOriginPts = -1;
    m_p24InputEndPts = -1;
    m_p60LastProcessedSourceIndex = -1;
    m_p60LastRffSourceIndex = -1;
    m_p60LastRtgmcSourceIndex = -1;
    m_p60RtgmcFieldInSource = 0;
    m_hasLastSwitchTiming = false;
    m_lastSwitchStart60 = 0;
    m_lastSwitchDuration60 = 0;
    m_lastSwitchStart120 = 0;
    m_lastSwitchIsFrame24 = false;
    m_nextTelecine24Frame = 0;
    m_nextTelecine24Pts = 0;
    m_telecine24OutputDurations.clear();
    m_telecineSuperBufferIndex = 0;
    clearMaskPrefetch();
    m_cleanSuperCache.clear();
    m_cleanSuperCacheGeneration = 0;
    m_maskBranchBufferIndex = 0;
    m_patchCombeBufferIndex = 0;
    m_stageDumpMaxFrames = 0;
    m_deint60Lane.reset();
    m_before60Lane.reset();
    m_after60Lane.reset();
    m_ucfNoiseCache.clear();
    m_pendingUcfNoiseResults.clear();
    m_ucfAnalysisReady.reset();
    m_ucfNoiseResultBufPool.clear();
    m_ucfNoiseResultCache.clear();
    m_pendingUcfNoiseDump = KfmUcfNoiseDumpRecord();

    auto clearFMCountSts = clearPendingFMCounts();
    m_fmCountBufPool.clear();
    if (clearFMCountSts != RGY_ERR_NONE) {
        return clearFMCountSts;
    }

    if (m_fpResult) {
        fclose(m_fpResult);
        m_fpResult = nullptr;
    }
    if (m_fpFMCount) {
        fclose(m_fpFMCount);
        m_fpFMCount = nullptr;
    }
    if (m_fpTimecode) {
        fclose(m_fpTimecode);
        m_fpTimecode = nullptr;
    }
    if (m_fpFrameInfo) {
        fclose(m_fpFrameInfo);
        m_fpFrameInfo = nullptr;
    }
    if (m_fpContainsCombe) {
        fclose(m_fpContainsCombe);
        m_fpContainsCombe = nullptr;
    }
    if (m_fpUcfNoise) {
        fclose(m_fpUcfNoise);
        m_fpUcfNoise = nullptr;
    }
    if (prm.kfm.timecode.length() > 0) {
        if (prm.kfm.mode == VppKfmMode::P24 || prm.kfm.mode == VppKfmMode::VFR) {
            m_switchDurationPath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".duration.txt");
        }
        if (_tfopen_s(&m_fpTimecode, prm.kfm.timecode.c_str(), _T("wb")) != 0 || m_fpTimecode == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("failed to open KFM timecode dump file \"%s\".\n"), prm.kfm.timecode.c_str());
            return RGY_ERR_FILE_OPEN;
        }
        fprintf(m_fpTimecode, "# timecode format v2\n");
        AddMessage(RGY_LOG_DEBUG, _T("opened KFM timecode dump file \"%s\".\n"), prm.kfm.timecode.c_str());
    }
    if (prm.kfm.debug && prm.kfm.timecode.length() > 0) {
        const auto resultPath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".result.dat");
        if (_tfopen_s(&m_fpResult, resultPath.c_str(), _T("wb")) != 0 || m_fpResult == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("failed to open KFM result dump file \"%s\".\n"), resultPath.c_str());
            return RGY_ERR_FILE_OPEN;
        }
        AddMessage(RGY_LOG_DEBUG, _T("opened KFM result dump file \"%s\".\n"), resultPath.c_str());

        const auto fmCountPath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".fmcount.dat");
        if (_tfopen_s(&m_fpFMCount, fmCountPath.c_str(), _T("wb")) != 0 || m_fpFMCount == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("failed to open KFM FMCount dump file \"%s\".\n"), fmCountPath.c_str());
            return RGY_ERR_FILE_OPEN;
        }
        AddMessage(RGY_LOG_DEBUG, _T("opened KFM FMCount dump file \"%s\".\n"), fmCountPath.c_str());

        const auto frameInfoPath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".frameinfo.tsv");
        if (_tfopen_s(&m_fpFrameInfo, frameInfoPath.c_str(), _T("w")) != 0 || m_fpFrameInfo == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("failed to open KFM frame info dump file \"%s\".\n"), frameInfoPath.c_str());
            return RGY_ERR_FILE_OPEN;
        }
        fprintf(m_fpFrameInfo, "#stage\tidx\tinputFrameId\ttimestamp\tduration\ttime_ms\tduration_ms\twidth\theight\tcsp\tpicstruct\tflags\tpattern\tis60p\tscore\tcost\treliability\tkfm_n60\tkfm_n24\tkfm_baseType\tkfm_sourceStart\tkfm_numSourceFrames\tkfm_duration60\tkfm_duration120\tkfm_pattern\tkfm_cost\n");
        AddMessage(RGY_LOG_DEBUG, _T("opened KFM frame info dump file \"%s\".\n"), frameInfoPath.c_str());

        const auto containsCombePath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".contains_combe.tsv");
        if (_tfopen_s(&m_fpContainsCombe, containsCombePath.c_str(), _T("w")) != 0 || m_fpContainsCombe == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("failed to open KFM contains-combe dump file \"%s\".\n"), containsCombePath.c_str());
            return RGY_ERR_FILE_OPEN;
        }
        fprintf(m_fpContainsCombe, "#stage\tidx\tn60\tn24\tbaseType\tsourceStart\tnumSourceFrames\tduration60\tduration120\tcontainsCombeCount\tdurationApplied\tpattern\tcost\n");
        AddMessage(RGY_LOG_DEBUG, _T("opened KFM contains-combe dump file \"%s\".\n"), containsCombePath.c_str());

        if (prm.kfm.ucf) {
            const auto ucfNoisePath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".ucfnoise.tsv");
            if (_tfopen_s(&m_fpUcfNoise, ucfNoisePath.c_str(), _T("w")) != 0 || m_fpUcfNoise == nullptr) {
                AddMessage(RGY_LOG_ERROR, _T("failed to open KFM UCF noise dump file \"%s\".\n"), ucfNoisePath.c_str());
                return RGY_ERR_FILE_OPEN;
            }
            fprintf(m_fpUcfNoise, "frame\tplane\tnoise0\tnoise1\tnoiseR0\tnoiseR1\tdiff0\tdiff1\tclass0\tclass1\tfield_diff0\tfield_diff1\tdiff0_calc\tdiff1_calc\n");
            AddMessage(RGY_LOG_DEBUG, _T("opened KFM UCF noise dump file \"%s\".\n"), ucfNoisePath.c_str());
        }
    }
    return RGY_ERR_NONE;
}

void NVEncFilterKfm::initStageDumpConfig(const NVEncFilterParamKfm& prm) {
    UNREFERENCED_PARAMETER(prm);
    m_stageDumpDir.clear();
    m_stageDumpMaxFrames = 0;
    m_stageDumpFrameCounts.clear();
    m_stageDumpFrameIndices.clear();
    m_stageDumpTargetFrames.clear();

    const char *dumpDir = std::getenv("NVENC_KFM_DUMP_DIR");
    if (dumpDir == nullptr || dumpDir[0] == '\0') {
        return;
    }
    m_stageDumpDir = dumpDir;
    if (!CreateDirectoryRecursive(m_stageDumpDir.c_str())) {
        AddMessage(RGY_LOG_ERROR, _T("failed to create KFM stage dump directory \"%s\".\n"),
            char_to_tstring(m_stageDumpDir).c_str());
        m_stageDumpDir.clear();
        return;
    }

    const char *maxFrames = std::getenv("NVENC_KFM_DUMP_MAX_FRAMES");
    if (maxFrames != nullptr && maxFrames[0] != '\0') {
        char *endptr = nullptr;
        const auto value = std::strtol(maxFrames, &endptr, 10);
        if (endptr != maxFrames) {
            m_stageDumpMaxFrames = (int)std::min<long>(std::max<long>(0, value), std::numeric_limits<int>::max());
        }
    }
    const char *frameList = std::getenv("NVENC_KFM_DUMP_FRAME_LIST");
    if (frameList != nullptr && frameList[0] != '\0') {
        const char *p = frameList;
        while (*p != '\0') {
            char *endptr = nullptr;
            const auto value = std::strtol(p, &endptr, 10);
            if (endptr != p && value >= 0 && value <= std::numeric_limits<int>::max()) {
                m_stageDumpTargetFrames.insert((int)value);
            }
            p = endptr;
            while (*p == ',' || *p == ';' || *p == ':' || *p == ' ' || *p == '\t') {
                p++;
            }
            if (endptr == p && *p != '\0') {
                p++;
            }
        }
    }
    AddMessage(RGY_LOG_DEBUG, _T("enabled KFM stage dump directory \"%s\", max frames %d, target frames %zu.\n"),
        char_to_tstring(m_stageDumpDir).c_str(), m_stageDumpMaxFrames, m_stageDumpTargetFrames.size());
}

bool NVEncFilterKfm::stageDumpRequested(int frame24Index) const {
    return !m_stageDumpDir.empty()
        && ((m_stageDumpMaxFrames > 0 && frame24Index < m_stageDumpMaxFrames)
            || m_stageDumpTargetFrames.find(frame24Index) != m_stageDumpTargetFrames.end());
}

// KFMのプリセットと明示指定を共通に解決し、SADのスケーリングはDegrain側へ任せる。
static void kfmSetDegrainEarlySad(VppDegrain& degrain, const VppKfm& kfm) {
    static const int searchEarlySadByPreset[] = { 0, 0, 0, 0, 16, 32, 64, 64, 64, 64, 64 };
    static const int spatialEarlySadByPreset[] = { 0, 0, 0, 0, 16, 32, 64, 64, 64, 64, 64 };
    const int preset = clamp((int)kfm.preset, (int)VppRtgmcPreset::Placebo, (int)VppRtgmcPreset::Draft);
    degrain.searchEarlySad = (kfm.searchEarlySadOverride == FILTER_DEFAULT_KFM_SEARCH_EARLY_SAD_OVERRIDE)
        ? searchEarlySadByPreset[preset]
        : kfm.searchEarlySadOverride;
    degrain.spatialEarlySad = (kfm.spatialEarlySadOverride == FILTER_DEFAULT_KFM_SPATIAL_EARLY_SAD_OVERRIDE)
        ? spatialEarlySadByPreset[preset]
        : kfm.spatialEarlySadOverride;
}

RGY_ERR NVEncFilterKfm::initRtgmc(const std::shared_ptr<NVEncFilterParamKfm>& prm, std::unique_ptr<NVEncFilterRtgmc>& rtgmc, bool updateOutputParam, int useFlag, bool sharedAnalysisMode) {
    auto rtgmcParam = std::make_shared<NVEncFilterParamRtgmc>();
    rtgmcParam->rtgmc.enable = true;
    rtgmcParam->rtgmc.preset = prm->kfm.preset;
    apply_vpp_rtgmc_preset(rtgmcParam->rtgmc, prm->kfm.preset, rtgmcParam->rtgmc.tuning);
    for (auto *stagePrm : { &rtgmcParam->rtgmc.analyze, &rtgmcParam->rtgmc.tr1, &rtgmcParam->rtgmc.tr2 }) {
        kfmSetDegrainEarlySad(*stagePrm, prm->kfm);
    }
    if (useFlag > 0) {
        rtgmcParam->rtgmc.tr1.useFlag = useFlag;
        rtgmcParam->rtgmc.tr2.useFlag = useFlag;
        rtgmcParam->rtgmc.analyze.useFlag = useFlag;
    }
    rtgmcParam->frameIn = prm->frameIn;
    rtgmcParam->frameOut = prm->frameOut;
    rtgmcParam->baseFps = prm->baseFps;
    rtgmcParam->timebase = prm->timebase;
    rtgmcParam->bOutOverwrite = false;
    rtgmcParam->sharedAnalysisMode = sharedAnalysisMode;
    rtgmcParam->reuseOutputFrames = prm->kfm.ucf;
    if (rtgmcParam->rtgmc.noise.noiseProcess == 0 && rtgmcParam->rtgmc.sourceMatch == 0
        && rtgmcParam->rtgmc.inputType == 0 && rtgmcParam->rtgmc.lossless == 0) {
        // 原画を参照するのはEDIまで。KFMのプリセットでは手前の探索前処理と動き解析の半径が
        // それぞれ最大2フィールドなので、ドレインと非同期判定の余裕を含めても16入力で収まる。
        rtgmcParam->sourceCacheFrames = 16;
    }
    // 有限窓の再投入(deint60のreset)で返却済みEDI画像を再利用する。
    // 1080p 8bit YUV420の64画像分を上限予算とし、高解像度・高ビット深度では
    // 同程度のVRAM使用量になるよう保持枚数を減らす。
    constexpr size_t ediPoolRetainBudget = (size_t)64 * 1920 * 1080 * 3 / 2;
    size_t ediFrameBytes = 0;
    const int bytesPerSample = std::max(1, (RGY_CSP_BIT_DEPTH[rtgmcParam->frameIn.csp] + 7) / 8);
    for (int iplane = 0; iplane < RGY_CSP_PLANES[rtgmcParam->frameIn.csp]; iplane++) {
        const auto plane = getPlane(&rtgmcParam->frameIn, (RGY_PLANE)iplane);
        ediFrameBytes += (size_t)plane.width * plane.height * bytesPerSample;
    }
    rtgmcParam->ediPoolResetRetainFrames = std::max<size_t>(1,
        std::min<size_t>(64, ediPoolRetainBudget / std::max<size_t>(1, ediFrameBytes)));

    rtgmc = std::make_unique<NVEncFilterRtgmc>();
    auto sts = rtgmc->init(rtgmcParam, m_pLog);
    if (sts != RGY_ERR_NONE) {
        rtgmc.reset();
        return sts;
    }

    if (updateOutputParam) {
        prm->frameOut = rtgmcParam->frameOut;
        prm->baseFps = rtgmcParam->baseFps;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::initNrFilter(const std::shared_ptr<NVEncFilterParamKfm>& prm) {
    m_nrFilter.reset();
    m_nrResults = {};
    m_nrRunLastIndex.fill(-1);
    for (auto& nr : m_nrBranches) nr.reset();
    for (auto& cache : m_nrBaseCache) cache.clear();
    for (auto& pool : m_nrBasePool) pool.clear();
    for (auto& work : m_nrBaseWork) work.reset();
    for (auto& work : m_nrSuperWork) work.reset();
    m_branchNrStats = {};
    for (auto& counts : m_nrMaskCounts) counts.clear();
    resetNrFilmPlan();
    // 参照実装の固定60p経路ではNRを適用しない。
    if (!prm->kfm.nr || prm->kfm.mode == VppKfmMode::P60) {
        return RGY_ERR_NONE;
    }

    auto nrParam = std::make_shared<NVEncFilterParamDegrain>();
    nrParam->frameIn = prm->frameOut;
    nrParam->frameOut = prm->frameOut;
    nrParam->baseFps = prm->baseFps;
    nrParam->bOutOverwrite = false;
    nrParam->degrain.enable = true;
    nrParam->degrain.preset = VppDegrainPreset::Auto;
    nrParam->degrain.mode = VppDegrainMode::Degrain;
    nrParam->degrain.stage = VppDegrainStage::TR1;
    nrParam->degrain.delta = 1;
    nrParam->degrain.search = 4;
    nrParam->degrain.thsad = 300;
    nrParam->degrain.thsadc = 150;
    nrParam->degrain.thscd1 = 1600;
    nrParam->degrain.thscd2 = 130;
    nrParam->degrain.pel = 1;
    // 参照実装KFMDeint.avsiのnrblkは入力高さで切り替える。
    nrParam->degrain.blksize = (prm->frameIn.height >= 720) ? 32 : 16;
    nrParam->degrain.overlap = nrParam->degrain.blksize / 2;
    nrParam->degrain.levels = 2;
    nrParam->degrain.chroma = true;
    nrParam->degrain.binomial = 1;
    nrParam->degrain.tvRange = true;
    kfmSetDegrainEarlySad(nrParam->degrain, prm->kfm);

    if (branchNrEnabled(*prm)) {
        // resetして前・現・次の3枚だけを投入する有限窓。通常の16枚cacheは不要。
        nrParam->inputCacheSize = 3;
        nrParam->zeroCopyCache = true;
        // CUDA固有のSC判定パイプラインによる追加遅延を避け、有限窓の中央画像を即時に受け取る。
        nrParam->deferSceneChange = false;
        const int count = prm->kfm.mode == VppKfmMode::VFR ? 2 : 1;
        for (int i = 0; i < count; i++) {
            m_nrBranches[i] = std::make_unique<NVEncFilterDegrain>();
            const auto sts = m_nrBranches[i]->init(std::make_shared<NVEncFilterParamDegrain>(*nrParam), m_pLog);
            if (sts != RGY_ERR_NONE) return sts;
        }
        AddMessage(RGY_LOG_INFO, _T("KFM NR: 24p/30pの枝でUCF→NR→patchを適用（RFF原画はUCF/patchを省略）。\n"));
        return RGY_ERR_NONE;
    }
    auto nrFilter = std::make_unique<NVEncFilterDegrain>();
    auto sts = nrFilter->init(nrParam, m_pLog);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to initialize KFM NR Auto degrain(TR1) filter: %s.\n"), get_err_mes(sts));
        return sts;
    }
    AddMessage(RGY_LOG_INFO, _T("--vpp-kfm nr=true is wired to degrain preset=auto,tr=1,blksize=%d,levels=2,binomial=true,search_early_sad=%d,spatial_early_sad=%d on the final KFM output stream.\n"),
        nrParam->degrain.blksize, nrParam->degrain.searchEarlySad, nrParam->degrain.spatialEarlySad);
    m_nrFilter = std::move(nrFilter);
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::cacheSourceFrame(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events) {
    if (!frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    KfmCachedSource entry;
    entry.sourceIndex = m_cachedSourceFrames++;
    entry.inputFrameId = frame->inputFrameId;
    entry.timestamp = frame->timestamp;
    if (prm && prm->kfm.mode == VppKfmMode::P24 && frame->timestamp >= 0) {
        if (m_p24InputOriginPts < 0) {
            m_p24InputOriginPts = frame->timestamp;
            // P24のCFR時計も入力の原点にそろえ、seek後の絶対PTSを失わないようにする。
            // 通常の0原点では従来と同じ値になり、slot番号と解析用indexは相対値のまま保つ。
            m_nextSwitchPts = m_p24InputOriginPts;
            m_nextTelecine24Pts = m_p24InputOriginPts;
        }
        m_p24InputEndPts = std::max(m_p24InputEndPts, frame->timestamp + rffInputDuration(frame->flags));
    }
    entry.slot = acquireKfmSourceSlot(*frame);
    if (!entry.slot || !entry.slot->sourceFrame || !entry.slot->paddedFrame) {
        return RGY_ERR_MEMORY_ALLOC;
    }
    entry.frame = entry.slot->sourceFrame;
    entry.paddedFrame = entry.slot->paddedFrame;
    auto sts = kfmWaitEvents(stream, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = run_kfm_copy_frame(&entry.frame->frame, frame, stream, &entry.paddedFrame->frame);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to cache KFM source frame: %s.\n"), get_err_mes(sts));
        return sts;
    }
    sts = kfmRecordEvent(stream, &entry.event);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    copyFramePropWithoutRes(&entry.frame->frame, frame);
    kfmEraseRtgmcSearchLumaFrameData(&entry.frame->frame);
    m_sourceCache.push_back(std::move(entry));
    auto& cachedEntry = m_sourceCache.back();

    sts = analyzeAvailableSource(false, stream);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    cachedEntry.paddedEvent = cachedEntry.event;
    copyFramePropWithoutRes(&cachedEntry.paddedFrame->frame, &cachedEntry.frame->frame);
    cachedEntry.paddedFrame->frame.picstruct = RGY_PICSTRUCT_FRAME;
    writeFrameInfoDump("source-pad", &cachedEntry.paddedFrame->frame);

    sts = trimSourceCache(stream);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (prm && branchNrEnabled(*prm) && m_sourceCache.size() > sourceCacheLimit()) {
        AddMessage(RGY_LOG_ERROR, _T("KFM NRのsource保持上限を超過。必要なsourceを破棄せず停止する。\n"));
        return RGY_ERR_INVALID_CALL;
    }
    writeFrameInfoDump("source", frame);
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(pParam);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }
    m_pLog = pPrintMes;
    if (prm->frameOut.width <= 0 || prm->frameOut.height <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    // 実フレームだけでなく、後段フィルタと出力ヘッダへ渡す情報もプログレッシブにする。
    prm->frameOut.picstruct = RGY_PICSTRUCT_FRAME;

    if (prm->kfm.ucf) {
        AddMessage(RGY_LOG_INFO, _T("--vpp-kfm ucf=true enables the UCF debug field/crop noise pre-stage.\n"));
    }

    m_pathThrough = FILTER_PATHTHROUGH_NONE;
    m_rtgmc.reset();
    m_deint60Rtgmc.reset();
    m_before60Rtgmc.reset();
    m_after60Rtgmc.reset();
    m_deint60Lane.init(this, nullptr, "deint60", _T("deint60 cache"), true);
    m_before60Lane.init(this, nullptr, "before60", _T("before60"), false);
    m_after60Lane.init(this, nullptr, "after60", _T("after60"), false);

    // 定数noiseで前後レーンが不要な場合、中間データの長期保持とプール拡張も不要になる。
    // ステージダンプや融合の有無によらず成り立つが、実際のUCF判定で確認できた場合だけ省略する。
    const bool needUcfRtgmc = prm->kfm.ucf && !(kfmUcfNoGaussForTest() && kfmUcfConstantNoiseNeedsNoRtgmc());
    if (prm->kfm.ucf && !needUcfRtgmc) {
        AddMessage(RGY_LOG_DEBUG, _T("KFM UCF: noise is constant without Gauss; skip before60/after60 RTGMC lanes and intermediate capture.\n"));
    }
    auto sts = RGY_ERR_NONE;
    if (prm->kfm.mode == VppKfmMode::P60) {
        sts = initRtgmc(prm, m_rtgmc, true);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (needUcfRtgmc) {
            m_rtgmc->enableIntermediateCapture(true);
            sts = initRtgmc(prm, m_before60Rtgmc, false, 1, true);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            sts = initRtgmc(prm, m_after60Rtgmc, false, 2, true);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            auto sharedData = m_rtgmc->getSharedAnalysisData();
            m_before60Rtgmc->setSharedAnalysisData(sharedData);
            m_after60Rtgmc->setSharedAnalysisData(sharedData);
        }
    }

    const bool needTelecineWorkFrames = prm->kfm.mode == VppKfmMode::P24
        || prm->kfm.mode == VppKfmMode::VFR;
    const int frameBufCount = needTelecineWorkFrames ? 16 : 8;
    sts = AllocFrameBuf(prm->frameOut, frameBufCount);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM output buffer: %s.\n"), get_err_mes(sts));
        return RGY_ERR_MEMORY_ALLOC;
    }
    if (needTelecineWorkFrames || prm->kfm.mode == VppKfmMode::P60) {
        sts = allocWorkFrameBuf(prm->frameOut, frameBufCount);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM work buffer: %s.\n"), get_err_mes(sts));
            return RGY_ERR_MEMORY_ALLOC;
        }
    } else {
        m_workFrameBuf.clear();
        m_workBufferIndex = 0;
    }
    if (prm->kfm.mode == VppKfmMode::VFR
        || prm->kfm.mode == VppKfmMode::P60
        || (prm->kfm.mode == VppKfmMode::P24 && kfmDeint60BranchEnabled())
        || prm->kfm.ucf) {
        m_staticFlag = std::make_unique<CUFrameBuf>(prm->frameOut);
        m_staticFlag->releasePtr();
        RGYCudaAllocStatsTag allocStatsTagScope("KFM static flag");
        sts = m_staticFlag->alloc();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM static flag frame: %s.\n"), get_err_mes(sts));
            return RGY_ERR_MEMORY_ALLOC;
        }
    } else {
        m_staticFlag.reset();
    }
    if (prm->kfm.mode == VppKfmMode::VFR
        || (prm->kfm.mode == VppKfmMode::P24 && kfmDeint60BranchEnabled())) {
        sts = initRtgmc(prm, m_deint60Rtgmc, false);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    if (prm->kfm.mode != VppKfmMode::P60 && needUcfRtgmc) {
        NVEncFilterRtgmc::RtgmcSharedAnalysisData sharedData;
        bool useSharedAnalysisMode = false;
        if (m_deint60Rtgmc) {
            sharedData = m_deint60Rtgmc->getSharedAnalysisData();
            useSharedAnalysisMode = sharedData.analyzeFilter != nullptr;
            if (useSharedAnalysisMode) {
                m_deint60Rtgmc->enableIntermediateCapture(true);
            }
        }
        sts = initRtgmc(prm, m_before60Rtgmc, false, 1, useSharedAnalysisMode);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = initRtgmc(prm, m_after60Rtgmc, false, 2, useSharedAnalysisMode);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (useSharedAnalysisMode) {
            m_before60Rtgmc->setSharedAnalysisData(sharedData);
            m_after60Rtgmc->setSharedAnalysisData(sharedData);
        }
    }
    m_deint60Lane.init(this, m_deint60Rtgmc.get(), "deint60", _T("deint60 cache"), true);
    m_before60Lane.init(this, m_before60Rtgmc.get(), "before60", _T("before60"), false);
    m_after60Lane.init(this, m_after60Rtgmc.get(), "after60", _T("after60"), false);
    sts = initAnalyzer(*prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    initStageDumpConfig(*prm);
    for (int i = 0; i < RGY_CSP_PLANES[m_frameBuf[0]->frame.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }
    sts = initNrFilter(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (prm->kfm.mode == VppKfmMode::VFR) {
        prm->baseFps *= 2;
    } else if (prm->kfm.mode == VppKfmMode::P24) {
        prm->baseFps *= rgy_rational<int>(4, 5);
    }

    m_sourceCache.clear();
    clearKfmSourceSlotPool(true);
    m_deint60Lane.reset();
    m_before60Lane.reset();
    m_after60Lane.reset();
    m_deint60IntermediateQueue.clear();
    m_sharedOutputs.clear();
    m_outputBufferIndex = 0;
    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

int NVEncFilterKfm::requiredOutputFrames() const {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm) {
        return 0;
    }
    switch (prm->kfm.mode) {
    case VppKfmMode::VFR:
    case VppKfmMode::P24:
        return 16;
    default:
        return 0;
    }
}

size_t NVEncFilterKfm::sourceCacheLimit() const {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm) {
        return 16;
    }
    if (prm->kfm.timing == VppKfmTiming::Strict) {
        return std::numeric_limits<size_t>::max();
    }
    const size_t nrMargin = branchNrEnabled(*prm) ? 5 : 0;
    if (prm->kfm.timing == VppKfmTiming::RealtimePlus) {
        return std::max<size_t>(16, static_cast<size_t>(std::max(0, prm->kfm.pastCycles)) * 5 + KFM_REALTIMEPLUS_SOURCE_CACHE_MARGIN) + nrMargin;
    }
    if (lazyDeint60Enabled(*prm) && m_deint60Rtgmc) {
        // Lazy deint60 emits RTGMC outputs after its internal temporal delay.
        // Keep enough source frames for the delayed static-merge lookup.
        return 32 + nrMargin;
    }
    return 16 + nrMargin;
}

size_t NVEncFilterKfm::deint60CacheLimit() const {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || !m_deint60Rtgmc) {
        return 32;
    }
    if (lazyDeint60Enabled(*prm)) {
        return 32;
    }
    if (prm->kfm.timing == VppKfmTiming::Strict) {
        return std::numeric_limits<size_t>::max();
    }
    if (prm->kfm.timing == VppKfmTiming::RealtimePlus) {
        return std::max<size_t>(32, static_cast<size_t>(std::max(0, prm->kfm.pastCycles)) * 10 + KFM_REALTIMEPLUS_DEINT60_CACHE_MARGIN);
    }
    return 32;
}

int NVEncFilterKfm::sourceCacheTrimFloor() const {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm) {
        return 0;
    }
    int trimFloor = 0;
    if (prm->kfm.mode == VppKfmMode::VFR) {
        if (m_nextSwitchN60 <= 0) {
            return 0;
        }
        int lazyLookbehind = 0;
        if (lazyDeint60Enabled(*prm) && m_deint60Rtgmc) {
            lazyLookbehind = m_deint60Rtgmc->requiredPrimingSourceFrames();
            if (prm->kfm.ucf && (m_before60Rtgmc || m_after60Rtgmc)) {
                lazyLookbehind += std::max(m_before60Lane.requiredPrimingSourceFrames(), m_after60Lane.requiredPrimingSourceFrames())
                    + KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY + 4;
                if (branchNrEnabled(*prm)) {
                    // 枝NRは24p・30pの隣接出力も前後にたどる。
                    lazyLookbehind += KFM_UCF_LAZY_SOURCE_CACHE_MARGIN;
                }
            }
        }
        trimFloor = std::max(0, (m_nextSwitchN60 >> 1) - KFM_VFR_SOURCE_TRIM_LOOKBEHIND - lazyLookbehind);
    } else if (prm->kfm.mode == VppKfmMode::P24) {
        if (m_nextSwitchN60 <= 0) {
            return 0;
        }
        // RFF直通では解析24p番号とsource位置が一致しないため、実際に消費したsource位置を基準にする。
        // UCF置換ではbefore60/after60レーンのprimingに加え、その区間のdeint60中間データを作るための
        // deint60のprimingも遡って必要になる。VFRと同様にその分を残さないと、必要なsourceが先に破棄され、
        // ensureUcfRtgmcRangeがMORE_DATAのままreset(trimmed)を繰り返して出力が終端まで止まる。
        int lazyLookbehind = 0;
        if (lazyDeint60Enabled(*prm) && m_deint60Rtgmc && prm->kfm.ucf && (m_before60Rtgmc || m_after60Rtgmc)) {
            lazyLookbehind = m_deint60Rtgmc->requiredPrimingSourceFrames()
                + std::max(m_before60Lane.requiredPrimingSourceFrames(), m_after60Lane.requiredPrimingSourceFrames())
                + KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY + 4;
        }
        trimFloor = std::max(0, (m_nextSwitchN60 >> 1) - KFM_VFR_SOURCE_TRIM_LOOKBEHIND - lazyLookbehind);
    } else if (prm->kfm.mode == VppKfmMode::P60) {
        int lookbehind = KFM_VFR_SOURCE_TRIM_LOOKBEHIND;
        if (prm->kfm.ucf && (m_before60Rtgmc || m_after60Rtgmc)) {
            lookbehind += std::max(m_before60Lane.requiredPrimingSourceFrames(), m_after60Lane.requiredPrimingSourceFrames())
                + KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY + 4;
        }
        // RFFでは1 sourceから3枚出るため、60p出力番号ではなく処理済みsource位置を基準にする。
        trimFloor = std::max(0, m_p60LastProcessedSourceIndex - lookbehind);
    } else {
        return 0;
    }
    for (const auto& pending : m_pendingUcfNoiseResults) {
        if (pending.sourceIndex >= 0) {
            trimFloor = std::min(trimFloor, pending.sourceIndex);
        }
    }
    if (m_ucfNoiseCache.size() >= 3) {
        for (const auto& noise : m_ucfNoiseCache) {
            if (noise.fieldIndex >= 0) {
                trimFloor = std::min(trimFloor, noise.fieldIndex >> 1);
            }
        }
    }
    // 24p jの最古参照はmin(5*(j/4), floor((Fj-1)/2))（parity sourceとsuperの前source）。
    // Fj=10*(j/4)+fieldStart、fieldStart=-1..8。k→k-1の後退はcycle境界で最大5 source。
    // 30pは1 sourceだけ後退する。既存のUCF/RTGMC primingを再加算せず、この差分だけ残す。
    if (branchNrEnabled(*prm)) trimFloor = std::max(0, trimFloor - 5);
    return trimFloor;
}

int NVEncFilterKfm::deint60CacheTrimFloor() const {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm) {
        return 0;
    }
    if (prm->kfm.mode == VppKfmMode::VFR) {
        if (m_nextSwitchN60 <= 0) {
            return 0;
        }
        return std::max(0, m_nextSwitchN60 - KFM_VFR_DEINT60_TRIM_LOOKBEHIND);
    }
    if (prm->kfm.mode == VppKfmMode::P24) {
        if (m_nextSwitchN60 <= 0) {
            return 0;
        }
        return std::max(0, m_nextSwitchN60 - KFM_VFR_DEINT60_TRIM_LOOKBEHIND);
    }
    if (prm->kfm.mode == VppKfmMode::P60) {
        const int nominalN60 = m_p60LastProcessedSourceIndex * 2 + std::min(m_p60RtgmcFieldInSource, 1);
        return std::max(0, nominalN60 - KFM_VFR_DEINT60_TRIM_LOOKBEHIND);
    }
    return 0;
}

bool NVEncFilterKfm::lazyDeint60Enabled(const NVEncFilterParamKfm& prm) const {
    return (prm.kfm.mode == VppKfmMode::VFR || prm.kfm.mode == VppKfmMode::P24) && !kfmForceEagerRtgmc();
}

const RGYFrameInfo *NVEncFilterKfm::findDeint60Frame(int n60, std::vector<RGYCudaEvent> *wait_events) const {
    const auto *entry = findCachedDeint60Frame(m_deint60Lane, n60, wait_events);
    return entry && entry->frame ? &entry->frame->frame : nullptr;
}

const NVEncFilterKfm::KfmCachedDeint60 *NVEncFilterKfm::findCachedDeint60Frame(const KfmRtgmcLane& lane, int n60, std::vector<RGYCudaEvent> *wait_events) const {
    return lane.find(n60, wait_events);
}

const NVEncFilterKfm::KfmUcfNoiseDumpRecord *NVEncFilterKfm::findUcfNoiseResult(int sourceIndex) const {
    for (auto it = m_ucfNoiseResultCache.rbegin(); it != m_ucfNoiseResultCache.rend(); ++it) {
        if (it->sourceIndex == sourceIndex) {
            return &(*it);
        }
    }
    return nullptr;
}

RGY_ERR NVEncFilterKfm::runUcfRtgmcBranches(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events) {
    if (!m_before60Rtgmc && !m_after60Rtgmc) {
        return runUcfNoiseAnalysisFromSource(frame, stream, wait_events);
    }
    if (!frame || !frame->ptr[0]) {
        auto sts = drainUcfRtgmcBranch(m_before60Lane, stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = drainUcfRtgmcBranch(m_after60Lane, stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        return runUcfNoiseAnalysisFromSource(frame, stream, wait_events);
    }

    auto sts = runUcfRtgmcBranch(m_before60Lane, frame, stream, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = runUcfRtgmcBranch(m_after60Lane, frame, stream, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    return runUcfNoiseAnalysisFromSource(frame, stream, wait_events);
}

RGY_ERR NVEncFilterKfm::runUcfNoiseAnalysisFromSource(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events) {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || !frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    auto sts = RGY_ERR_NONE;
    const int sourceIndex = m_sourceCache.empty() ? m_cachedSourceFrames - 1 : m_sourceCache.back().sourceIndex;
    for (int parity = 0; parity < 2; parity++) {
        const int fieldIndex = sourceIndex * 2 + parity;
        const bool useFusedUcfPreprocess = kfmUseFusedUcfPreprocess() && !stageDumpRequested(fieldIndex);
        if (useFusedUcfPreprocess && kfmUcfNoGaussForTest()) {
            // Gaussなしではsrc=noiseなので、noise limitの出力は(s-s+2N)>>1=Nで一定になる。
            // フィールド画像の生成を省き、解析順序とソースの対応だけをキャッシュに残す。
            const int width = frame->width - 8;
            const int height = (frame->height >> 1) - 8;
            if (width <= 0 || height <= 0 || (width & 1) || (height & 1)) {
                AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF field/crop size from %dx%d.\n"), frame->width, frame->height);
                return RGY_ERR_INVALID_PARAM;
            }
            KfmCachedUcfNoise entry;
            entry.fieldIndex = fieldIndex;
            entry.inputFrameId = frame->inputFrameId;
            entry.timestamp = frame->timestamp;
            entry.constantNoise = true;
            m_ucfNoiseCache.push_back(std::move(entry));
            while (m_ucfNoiseCache.size() > sourceCacheLimit()) {
                m_ucfNoiseCache.pop_front();
            }
            sts = analyzeUcfNoiseDebug(stream);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            continue;
        }
        RGYFrameInfo *gaussFrame = nullptr;
        RGYCudaEvent gaussEvent;
        RGYFrameInfo *fieldFrame = nullptr;
        if (useFusedUcfPreprocess && !kfmUcfNoGaussForTest()) {
            const bool both = parity == 0 && frame->csp == RGY_CSP_YV12 && frame->width >= 26 && frame->height >= 52
                && m_stageDumpDir.empty() && !m_fpFrameInfo;
            sts = runUcfNoisePreprocessFromSource(sourceIndex, parity, frame, stream, wait_events, both);
            if (both) return sts;
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            continue;
        } else {
            RGYCudaEvent fieldEvent;
            sts = prepareUcfNoiseFieldCropFrame(&fieldFrame, sourceIndex, parity, frame, stream, wait_events, &fieldEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            std::vector<RGYCudaEvent> gaussWaitEvents;
            if (fieldEvent.valid()) {
                gaussWaitEvents.push_back(fieldEvent);
            }
            if (kfmUcfNoGaussForTest()) {
                gaussFrame = fieldFrame;
                gaussEvent = fieldEvent;
                writeFrameInfoDump("ucf-noise-gauss", gaussFrame);
                sts = dumpStageFrame("ucf-noise-gauss", gaussFrame, fieldIndex, stream, gaussWaitEvents);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            } else {
                sts = prepareUcfNoiseGaussFrame(&gaussFrame, parity, fieldFrame, stream, gaussWaitEvents, &gaussEvent);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        std::vector<RGYCudaEvent> deintWaitEvents;
        if (gaussEvent.valid()) {
            deintWaitEvents.push_back(gaussEvent);
        }
        sts = runUcfNoiseLimitStage(*prm, fieldFrame, gaussFrame, fieldIndex, stream, deintWaitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::ensureUcfRtgmcRange(KfmUcfLaneType laneType, int n60begin, int n60end, cudaStream_t stream) {
    if (laneType == KFM_UCF_LANE_NONE || n60begin >= n60end) {
        return RGY_ERR_NONE;
    }
    // eager (FORCE_EAGER or non-lazy) では intake で全フレーム feed 済みのため ensure 不要。
    // ここで ensureRange を呼ぶと進行中の eager パイプラインを resetTemporalState で
    // 破壊して再 priming が発生する (長尺の eager 実行で性能劣化と出力差の原因になる)。
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || !lazyDeint60Enabled(*prm)) {
        return RGY_ERR_NONE;
    }
    auto *lane = (laneType == KFM_UCF_LANE_BEFORE) ? &m_before60Lane : &m_after60Lane;
    if (!m_deint60Rtgmc || (laneType == KFM_UCF_LANE_BEFORE && !m_before60Rtgmc) || (laneType == KFM_UCF_LANE_AFTER && !m_after60Rtgmc)) {
        return RGY_ERR_NONE;
    }
    const int sourceBegin = std::max(0, n60begin) >> 1;
    const int primeStart = std::max(0, sourceBegin - lane->requiredPrimingSourceFrames());
    // 以前はafter60だけ、中間データを解析段の遅延分(2 source)先まで用意し、レーンの出力もsourceEnd*2まで進めていた。
    // ensureRangeは要求したn60が出るまで投入を続け、下のfindで確認するので、この先回りは不要で、
    // 置換のたびに捨てるだけのafter60とdeint60の処理が増えていた (出力は同一)。
    const int sourceEnd = std::max(primeStart, divCeil(std::max(0, n60end), 2));
    if (!m_analyzerFinalized && m_cachedSourceFrames < sourceEnd) {
        return RGY_ERR_MORE_DATA;
    }
    for (int sourceIndex = primeStart; sourceIndex < sourceEnd; sourceIndex++) {
        if (!hasDeint60Intermediate(sourceIndex)) {
            // 足りない中間データは、まず解析段だけのdeint60でまとめて作る (できなければ下の従来経路)。
            auto sts = m_deint60Lane.feedIntermediatesOnly(sourceIndex, sourceEnd, stream);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            break;
        }
    }
    for (int sourceIndex = primeStart; sourceIndex < sourceEnd; sourceIndex++) {
        if (hasDeint60Intermediate(sourceIndex)) {
            continue;
        }
        auto sts = ensureDeint60IntermediateForSource(sourceIndex, stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (!hasDeint60Intermediate(sourceIndex)) {
            AddMessage(RGY_LOG_WARN, _T("KFM UCF RTGMC could not prepare deint60 intermediates for sourceIndex=%d.\n"),
                sourceIndex);
            return RGY_ERR_MORE_DATA;
        }
    }
    auto sts = lane->ensureRange(n60begin, n60end, stream);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    for (int n60 = n60begin; n60 < n60end; n60++) {
        if (!lane->find(n60, nullptr)) {
            return RGY_ERR_MORE_DATA;
        }
    }
    return RGY_ERR_NONE;
}

void NVEncFilterKfm::captureDeint60Intermediates() {
    if (!m_deint60Rtgmc) {
        return;
    }
    // QSV入力はduration=0の場合があるため、bobと同じfps/timebaseから元の時間幅を補完する。
    // RTGMCのbaseFpsは初期化時にbob後の2倍fpsへ更新されている。
    const auto rtgmcPrm = dynamic_cast<const NVEncFilterParamRtgmc *>(m_deint60Rtgmc->GetFilterParam());
    const int64_t defaultSourceDuration = rtgmcPrm && rtgmcPrm->timebase.is_valid() && rtgmcPrm->baseFps.is_valid()
        ? std::max<int64_t>(1, (int64_t)((rtgmcPrm->timebase.inv() / rtgmcPrm->baseFps * 2).qdouble() + 0.5))
        : 1;
    // 解析段の遅延があるため、今feedしたsource番号と出力された中間データの番号は一致しない。
    // bobが保持する入力identityから元のsourceを特定し、別のfeedで出る2フィールドも同じ組へ追加する。
    for (const auto& captured : m_deint60Rtgmc->getCapturedIntermediates()) {
        const auto& info = captured.frameInfo;
        const auto source = std::find_if(m_sourceCache.begin(), m_sourceCache.end(), [&info, defaultSourceDuration](const KfmCachedSource& entry) {
            return (info.inputFrameId < 0 || entry.inputFrameId == info.inputFrameId)
                && entry.frame && entry.timestamp <= info.timestamp
                && info.timestamp < entry.timestamp + std::max<int64_t>(1, entry.frame->frame.duration == 0 ? defaultSourceDuration : entry.frame->frame.duration);
        });
        if (source == m_sourceCache.end()) {
            continue;
        }
        auto group = std::find_if(m_deint60IntermediateQueue.begin(), m_deint60IntermediateQueue.end(), [&source](const KfmMainIntermediateGroup& entry) {
            return entry.sourceIndex == source->sourceIndex;
        });
        if (group == m_deint60IntermediateQueue.end()) {
            KfmMainIntermediateGroup entry;
            entry.sourceIndex = source->sourceIndex;
            entry.generation = 1;
            m_deint60IntermediateQueue.push_back(std::move(entry));
            group = std::prev(m_deint60IntermediateQueue.end());
        }
        // 再解析で同じフィールドが出た場合は、既存データと世代を維持して不要な巻き戻しを防ぐ。
        const auto duplicate = std::find_if(group->intermediates.begin(), group->intermediates.end(), [&info](const NVEncFilterRtgmc::RtgmcCapturedIntermediate& entry) {
            return entry.frameInfo.inputFrameId == info.inputFrameId && entry.frameInfo.timestamp == info.timestamp;
        });
        if (duplicate == group->intermediates.end()) {
            group->intermediates.push_back(captured);
            std::sort(group->intermediates.begin(), group->intermediates.end(), [](const NVEncFilterRtgmc::RtgmcCapturedIntermediate& a, const NVEncFilterRtgmc::RtgmcCapturedIntermediate& b) {
                return a.frameInfo.timestamp < b.frameInfo.timestamp;
            });
        }
    }
    m_deint60Rtgmc->clearCapturedIntermediates();
    trimDeint60Intermediates();
}

bool NVEncFilterKfm::hasDeint60Intermediate(int sourceIndex, uint64_t *generation) const {
    if (generation) {
        *generation = 0;
    }
    if (sourceIndex < 0) {
        return false;
    }
    const auto it = std::find_if(m_deint60IntermediateQueue.begin(), m_deint60IntermediateQueue.end(), [sourceIndex](const KfmMainIntermediateGroup& group) {
        return group.sourceIndex == sourceIndex && group.intermediates.size() >= 2;
    });
    if (it == m_deint60IntermediateQueue.end()) {
        return false;
    }
    if (generation) {
        *generation = it->generation;
    }
    return true;
}

bool NVEncFilterKfm::hasDeint60Intermediates(int sourceBegin, int sourceEnd) const {
    for (int sourceIndex = sourceBegin; sourceIndex < sourceEnd; sourceIndex++) {
        if (!hasDeint60Intermediate(sourceIndex)) {
            return false;
        }
    }
    return true;
}

RGY_ERR NVEncFilterKfm::ensureDeint60IntermediateForSource(int sourceIndex, cudaStream_t stream) {
    if (sourceIndex < 0) {
        return RGY_ERR_NONE;
    }
    if (hasDeint60Intermediate(sourceIndex)) {
        return RGY_ERR_NONE;
    }
    if (!m_deint60Rtgmc) {
        return RGY_ERR_MORE_DATA;
    }
    purgeDeint60Intermediates(sourceIndex, sourceIndex + 1);
    auto& deint60Cache = m_deint60Lane.cache();
    for (auto it = deint60Cache.begin(); it != deint60Cache.end();) {
        if (sourceIndex * 2 <= it->n60 && it->n60 < (sourceIndex + 1) * 2) {
            it = deint60Cache.erase(it);
        } else {
            ++it;
        }
    }
    auto sts = m_deint60Lane.ensureRange(sourceIndex * 2, (sourceIndex + 1) * 2, stream);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (!hasDeint60Intermediate(sourceIndex)) {
        AddMessage(RGY_LOG_WARN, _T("KFM UCF RTGMC could not prepare deint60 intermediates for sourceIndex=%d.\n"), sourceIndex);
        return RGY_ERR_MORE_DATA;
    }
    return RGY_ERR_NONE;
}

bool NVEncFilterKfm::pushDeint60Intermediates(NVEncFilterRtgmc *rtgmc, int sourceIndex, uint64_t *generation) {
    if (generation) {
        *generation = 0;
    }
    if (!rtgmc || sourceIndex < 0) {
        return false;
    }
    for (const auto& group : m_deint60IntermediateQueue) {
        if (group.sourceIndex == sourceIndex && !group.intermediates.empty()) {
            for (const auto& captured : group.intermediates) {
                rtgmc->pushIntermediateInput(captured);
            }
            if (generation) {
                *generation = group.generation;
            }
            return true;
        }
    }
    const TCHAR *stage = (rtgmc == m_before60Rtgmc.get()) ? _T("before60") : ((rtgmc == m_after60Rtgmc.get()) ? _T("after60") : _T("unknown"));
    AddMessage(RGY_LOG_WARN, _T("KFM %s RTGMC shared-analysis intermediates missing for sourceIndex=%d; feed postponed.\n"),
        stage, sourceIndex);
    return false;
}

void NVEncFilterKfm::purgeDeint60Intermediates(int sourceBegin, int sourceEnd) {
    sourceBegin = std::max(0, sourceBegin);
    sourceEnd = std::max(sourceBegin, sourceEnd);
    for (auto it = m_deint60IntermediateQueue.begin(); it != m_deint60IntermediateQueue.end();) {
        if (sourceBegin <= it->sourceIndex && it->sourceIndex < sourceEnd) {
            m_before60Lane.rewindIfIntermediateChanged(it->sourceIndex, it->generation + 1);
            m_after60Lane.rewindIfIntermediateChanged(it->sourceIndex, it->generation + 1);
            it = m_deint60IntermediateQueue.erase(it);
        } else {
            ++it;
        }
    }
}

void NVEncFilterKfm::trimDeint60Intermediates(int outputFloor) {
    if (m_deint60IntermediateQueue.empty()) return;
    const int keepSourceFrames = std::max<int>(32, (int)sourceCacheLimit());
    const int trimFloor = std::max(outputFloor, m_cachedSourceFrames - keepSourceFrames);
    // 巻き戻しで後から追加された古い中間画像も回収する。
    m_deint60IntermediateQueue.erase(std::remove_if(m_deint60IntermediateQueue.begin(), m_deint60IntermediateQueue.end(),
        [trimFloor](const KfmMainIntermediateGroup& group) { return group.sourceIndex < trimFloor; }),
        m_deint60IntermediateQueue.end());
}

RGY_ERR NVEncFilterKfm::runUcfRtgmcBranch(KfmRtgmcLane& lane, const RGYFrameInfo *frame,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events) {
    return lane.feed(frame, stream, wait_events);
}

RGY_ERR NVEncFilterKfm::drainUcfRtgmcBranch(KfmRtgmcLane& lane, cudaStream_t stream) {
    const auto maxDrainIterations = std::max(256, m_cachedSourceFrames * 4 + 256);
    return lane.drain(stream, maxDrainIterations);
}

RGY_ERR NVEncFilterKfm::copyUcfFrame(const NVEncFilterParamKfm& prm, RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pOutputFrame || !pInputFrame) {
        return RGY_ERR_INVALID_CALL;
    }

    const auto kernelName = kfmUcfKernelName(prm.kfm.mode);
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    RGYCudaEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        auto src = getPlane(pInputFrame, (RGY_PLANE)iplane);
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
        auto sts = kfmWaitEvents(stream, waitHere);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_ucf_copy_plane(&dst, &src, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s (plane %d): %s.\n"), kernelName, iplane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, pInputFrame);
    pOutputFrame->dataList = pInputFrame->dataList;
    kfmEraseRtgmcSearchLumaFrameData(pOutputFrame);
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::createUcfGaussProgram(KfmUcfGaussProgram& program, int sourceSize, double cropSize, int targetSize, double p) {
    const double cropStart = 0.0;
    const double filterScale = (double)targetSize / cropSize;
    const double filterStep = std::min(filterScale, 1.0);
    const double filterSupport = 4.0 / filterStep;
    const int filterSize = (int)std::ceil(filterSupport * 2.0);
    if (sourceSize <= filterSupport || targetSize <= 0 || filterSize <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF gaussresize size source=%d target=%d filter=%d.\n"),
            sourceSize, targetSize, filterSize);
        return RGY_ERR_INVALID_PARAM;
    }

    std::vector<int> offset(targetSize);
    std::vector<float> coeff((size_t)targetSize * filterSize);
    double pos = (filterSize == 1) ? cropStart : cropStart + ((cropSize - targetSize) / (targetSize * 2.0));
    const double posStep = cropSize / targetSize;
    for (int i = 0; i < targetSize; i++) {
        int endPos = (int)(pos + filterSupport);
        if (endPos > sourceSize - 1) {
            endPos = sourceSize - 1;
        }
        int startPos = endPos - filterSize + 1;
        if (startPos < 0) {
            startPos = 0;
        }
        offset[i] = startPos;
        const double okPos = std::min(std::max(pos, 0.0), (double)(sourceSize - 1));
        double total = 0.0;
        for (int j = 0; j < filterSize; j++) {
            total += kfmUcfGaussValue((startPos + j - okPos) * filterStep, p);
        }
        if (total == 0.0) {
            total = 1.0;
        }
        double value = 0.0;
        for (int k = 0; k < filterSize; k++) {
            const double newValue = value + kfmUcfGaussValue((startPos + k - okPos) * filterStep, p) / total;
            coeff[(size_t)i * filterSize + k] = (float)(newValue - value);
            value = newValue;
        }
        pos += posStep;
    }
    program.sourceSize = sourceSize;
    program.targetSize = targetSize;
    program.filterSize = filterSize;
    program.offset = std::make_unique<CUMemBuf>(offset.size() * sizeof(offset[0]), "KFM UCF gauss offset");
    program.coeff = std::make_unique<CUMemBuf>(coeff.size() * sizeof(coeff[0]), "KFM UCF gauss coeff");
    auto sts = program.offset->alloc();
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = program.coeff->alloc();
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = err_to_rgy(cudaMemcpy(program.offset->ptr, offset.data(), offset.size() * sizeof(offset[0]), cudaMemcpyHostToDevice));
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = err_to_rgy(cudaMemcpy(program.coeff->ptr, coeff.data(), coeff.size() * sizeof(coeff[0]), cudaMemcpyHostToDevice));
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::prepareUcfNoiseFieldCropFrame(RGYFrameInfo **ppFieldFrame, int sourceIndex, int parity, const RGYFrameInfo *pInputFrame,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!ppFieldFrame || !pInputFrame || !pInputFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    *ppFieldFrame = nullptr;
    const int cropX = 4;
    const int cropY = 4;
    RGYFrameInfo fieldInfo = *pInputFrame;
    fieldInfo.width = pInputFrame->width - cropX * 2;
    fieldInfo.height = (pInputFrame->height >> 1) - cropY * 2;
    if (fieldInfo.width <= 0 || fieldInfo.height <= 0 || (fieldInfo.width & 1) || (fieldInfo.height & 1)) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF field/crop size from %dx%d.\n"), pInputFrame->width, pInputFrame->height);
        return RGY_ERR_INVALID_PARAM;
    }
    fieldInfo.picstruct = RGY_PICSTRUCT_FRAME;
    for (int i = 0; i < RGY_MAX_PLANES; i++) {
        fieldInfo.ptr[i] = nullptr;
        fieldInfo.pitch[i] = 0;
    }
    const int frameIndex = parity & 1;
    auto& fieldBuffer = m_ucfNoiseFieldFrames[frameIndex];
    if (!fieldBuffer
        || fieldBuffer->frame.width != fieldInfo.width
        || fieldBuffer->frame.height != fieldInfo.height
        || fieldBuffer->frame.csp != fieldInfo.csp) {
        fieldBuffer = std::make_unique<CUFrameBuf>(fieldInfo);
        fieldBuffer->releasePtr();
        RGYCudaAllocStatsTag allocStatsTagScope("KFM UCF field crop");
        const auto allocSts = fieldBuffer->alloc();
        if (allocSts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM UCF field/crop frame: %s.\n"), get_err_mes(allocSts));
            return allocSts;
        }
    }

    auto *pFieldFrame = &fieldBuffer->frame;
    const int fieldParity = parity & 1;
    const bool interleavedUV = kfmCspHasInterleavedUV(pInputFrame->csp);
    const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[pInputFrame->csp];
    const auto planes = RGY_CSP_PLANES[pFieldFrame->csp];
    RGYCudaEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto planeType = (RGY_PLANE)iplane;
        auto dst = getPlane(pFieldFrame, planeType);
        auto src = getPlane(pInputFrame, planeType);
        if (!dst.ptr[0] || !src.ptr[0]) {
            continue;
        }
        const bool chromaPlane = planeType != RGY_PLANE_Y && chromaFmt != RGY_CHROMAFMT_MONOCHROME;
        const int xShift = (chromaPlane && !interleavedUV
            && (chromaFmt == RGY_CHROMAFMT_YUV420 || chromaFmt == RGY_CHROMAFMT_YUV422)) ? 1 : 0;
        const int yShift = (chromaPlane && chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0;
        const int srcXOffset = cropX >> xShift;
        const int srcYOffset = ((cropY >> yShift) << 1) + fieldParity;
        const int srcYStep = 2;
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
        auto sts = kfmWaitEvents(stream, waitHere);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_ucf_field_crop_plane(&dst, &src, srcXOffset, srcYOffset, srcYStep, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_field_crop (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }

    copyFramePropWithoutRes(pFieldFrame, pInputFrame);
    pFieldFrame->timestamp = pInputFrame->timestamp;
    pFieldFrame->duration = pInputFrame->duration;
    pFieldFrame->inputFrameId = pInputFrame->inputFrameId;
    pFieldFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pFieldFrame->flags = RGY_FRAME_FLAG_NONE;
    pFieldFrame->dataList = pInputFrame->dataList;
    kfmEraseRtgmcSearchLumaFrameData(pFieldFrame);
    writeFrameInfoDump("ucf-field", pFieldFrame);
    auto sts = dumpStageFrame("ucf-field", pFieldFrame, sourceIndex * 2 + fieldParity, stream,
        (prevEvent.valid()) ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    *ppFieldFrame = pFieldFrame;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::prepareUcfNoiseGaussFrame(RGYFrameInfo **ppGaussFrame, int parity, const RGYFrameInfo *pInputFrame,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!ppGaussFrame || !pInputFrame || !pInputFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    *ppGaussFrame = nullptr;
    const int frameIndex = parity & 1;
    RGYFrameInfo gaussInfo = *pInputFrame;
    for (int i = 0; i < RGY_MAX_PLANES; i++) {
        gaussInfo.ptr[i] = nullptr;
        gaussInfo.pitch[i] = 0;
    }
    auto allocFrame = [&](std::unique_ptr<CUFrameBuf>& frame, const TCHAR *label) -> RGY_ERR {
        if (!frame
            || frame->frame.width != gaussInfo.width
            || frame->frame.height != gaussInfo.height
            || frame->frame.csp != gaussInfo.csp) {
            frame = std::make_unique<CUFrameBuf>(gaussInfo);
            frame->releasePtr();
            RGYCudaAllocStatsTag allocStatsTagScope("KFM UCF noise gauss");
            const auto allocSts = frame->alloc();
            if (allocSts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM UCF %s frame: %s.\n"), label, get_err_mes(allocSts));
                return allocSts;
            }
        }
        return RGY_ERR_NONE;
    };
    auto sts = allocFrame(m_ucfNoiseGaussTmpFrames[frameIndex], _T("gauss temporary"));
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = allocFrame(m_ucfNoiseGaussFrames[frameIndex], _T("gauss output"));
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    auto *pTmpFrame = &m_ucfNoiseGaussTmpFrames[frameIndex]->frame;
    auto *pGaussFrame = &m_ucfNoiseGaussFrames[frameIndex]->frame;
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    const bool interleavedUV = kfmCspHasInterleavedUV(pInputFrame->csp);
    RGYCudaEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        auto src = getPlane(pInputFrame, (RGY_PLANE)iplane);
        auto tmp = getPlane(pTmpFrame, (RGY_PLANE)iplane);
        auto dst = getPlane(pGaussFrame, (RGY_PLANE)iplane);
        if (!src.ptr[0] || !tmp.ptr[0] || !dst.ptr[0]) {
            continue;
        }
        const int chromaIndex = (iplane == 0) ? 0 : 1;
        const bool interleavedUVPlane = interleavedUV && iplane != 0;
        const int srcWidthForGauss = interleavedUVPlane ? (src.width >> 1) : src.width;
        const int dstWidthForGauss = interleavedUVPlane ? (dst.width >> 1) : dst.width;
        const double cropWidth = (pInputFrame->width > 0)
            ? (double)srcWidthForGauss + KFM_UCF_GAUSS_CROP_EPS * (double)srcWidthForGauss / pInputFrame->width
            : (double)srcWidthForGauss + KFM_UCF_GAUSS_CROP_EPS;
        const double cropHeight = (pInputFrame->height > 0)
            ? (double)src.height + KFM_UCF_GAUSS_CROP_EPS * (double)src.height / pInputFrame->height
            : (double)src.height + KFM_UCF_GAUSS_CROP_EPS;
        auto& progV = m_ucfNoiseGaussVert[frameIndex][chromaIndex];
        auto& progH = m_ucfNoiseGaussHori[frameIndex][chromaIndex];
        if (!progV.offset || progV.sourceSize != src.height || progV.targetSize != dst.height) {
            sts = createUcfGaussProgram(progV, src.height, cropHeight, dst.height, KFM_UCF_GAUSS_P);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (!progH.offset || progH.sourceSize != srcWidthForGauss || progH.targetSize != dstWidthForGauss) {
            sts = createUcfGaussProgram(progH, srcWidthForGauss, cropWidth, dstWidthForGauss, KFM_UCF_GAUSS_P);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
        sts = kfmWaitEvents(stream, waitHere);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_ucf_gaussresize_v_plane(&tmp, &src, (const int *)progV.offset->ptr, (const float *)progV.coeff->ptr, progV.filterSize, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_gaussresize_v (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        RGYCudaEvent evV;
        sts = kfmRecordEvent(stream, &evV);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = kfmWaitEvents(stream, { evV });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (interleavedUVPlane) {
            sts = run_kfm_ucf_gaussresize_h_uv_interleaved_plane(&dst, &tmp, dstWidthForGauss,
                (const int *)progH.offset->ptr, (const float *)progH.coeff->ptr, progH.filterSize, stream);
        } else {
            sts = run_kfm_ucf_gaussresize_h_plane(&dst, &tmp,
                (const int *)progH.offset->ptr, (const float *)progH.coeff->ptr, progH.filterSize, stream);
        }
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_gaussresize_h (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }

    copyFramePropWithoutRes(pGaussFrame, pInputFrame);
    pGaussFrame->timestamp = pInputFrame->timestamp;
    pGaussFrame->duration = pInputFrame->duration;
    pGaussFrame->inputFrameId = pInputFrame->inputFrameId;
    pGaussFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pGaussFrame->flags = RGY_FRAME_FLAG_NONE;
    pGaussFrame->dataList = pInputFrame->dataList;
    kfmEraseRtgmcSearchLumaFrameData(pGaussFrame);
    writeFrameInfoDump("ucf-noise-gauss", pGaussFrame);
    sts = dumpStageFrame("ucf-noise-gauss", pGaussFrame, m_timecodeFrameIndex * 2 + frameIndex, stream,
        (prevEvent.valid()) ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    *ppGaussFrame = pGaussFrame;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::runUcfNoisePreprocessFromSource(int sourceIndex, int parity, const RGYFrameInfo *pInputFrame,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, bool bothFields) {
    if (!pInputFrame || !pInputFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    const int cropX = 4;
    const int cropY = 4;
    RGYFrameInfo fieldInfo = *pInputFrame;
    fieldInfo.width = pInputFrame->width - cropX * 2;
    fieldInfo.height = (pInputFrame->height >> 1) - cropY * 2;
    if (fieldInfo.width <= 0 || fieldInfo.height <= 0 || (fieldInfo.width & 1) || (fieldInfo.height & 1)) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF field/crop size from %dx%d.\n"), pInputFrame->width, pInputFrame->height);
        return RGY_ERR_INVALID_PARAM;
    }
    fieldInfo.picstruct = RGY_PICSTRUCT_FRAME;
    fieldInfo.flags = RGY_FRAME_FLAG_NONE;
    fieldInfo.inputFrameId = pInputFrame->inputFrameId;
    fieldInfo.timestamp = pInputFrame->timestamp;
    fieldInfo.duration = pInputFrame->duration;
    writeFrameInfoDump("ucf-field", &fieldInfo);

    const int frameIndex = parity & 1;
    RGYFrameInfo gaussInfo = fieldInfo;
    for (int i = 0; i < RGY_MAX_PLANES; i++) {
        gaussInfo.ptr[i] = nullptr;
        gaussInfo.pitch[i] = 0;
    }
    // 融合前処理はnoise limitまで完了するので、キャッシュへ直接書いて中間画像のコピーを省く。
    KfmCachedUcfNoise entry;
    entry.fieldIndex = sourceIndex * 2 + frameIndex;
    entry.inputFrameId = pInputFrame->inputFrameId;
    entry.timestamp = pInputFrame->timestamp;
    entry.frame = acquireKfmFrame(gaussInfo, _T("UCF fused noise limit"));
    if (!entry.frame) {
        return RGY_ERR_MEMORY_ALLOC;
    }
    auto sts = RGY_ERR_NONE;
    KfmUcfFields fields = {};
    KfmCachedUcfNoise second;
    if (bothFields) {
        second.fieldIndex = entry.fieldIndex + 1;
        second.inputFrameId = entry.inputFrameId;
        second.timestamp = entry.timestamp;
        second.frame = acquireKfmFrame(gaussInfo, _T("UCF第2フィールド"));
        if (!second.frame) return RGY_ERR_MEMORY_ALLOC;
    }
    auto *pGaussFrame = &entry.frame->frame;
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    const bool interleavedUV = kfmCspHasInterleavedUV(pInputFrame->csp);
    const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[pInputFrame->csp];
    const int fieldParity = parity & 1;
    // 全プレーンを同じストリームへ投入し、入力待機と完了通知はフィールドごとに1回にする。
    sts = kfmWaitEvents(stream, wait_events);
    if (sts != RGY_ERR_NONE) return sts;
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto planeType = (RGY_PLANE)iplane;
        auto src = getPlane(pInputFrame, planeType);
        auto dst = getPlane(pGaussFrame, planeType);
        if (!src.ptr[0] || !dst.ptr[0]) {
            continue;
        }
        const bool chromaPlane = planeType != RGY_PLANE_Y && chromaFmt != RGY_CHROMAFMT_MONOCHROME;
        const int xShift = (chromaPlane && !interleavedUV
            && (chromaFmt == RGY_CHROMAFMT_YUV420 || chromaFmt == RGY_CHROMAFMT_YUV422)) ? 1 : 0;
        const int yShift = (chromaPlane && chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0;
        const int srcXOffset = cropX >> xShift;
        const int srcYOffset = ((cropY >> yShift) << 1) + fieldParity;
        const int srcYStep = 2;
        const int chromaIndex = (iplane == 0) ? 0 : 1;
        const bool interleavedUVPlane = interleavedUV && iplane != 0;
        const int dstWidthForGauss = interleavedUVPlane ? (dst.width >> 1) : dst.width;
        const double cropWidth = (fieldInfo.width > 0)
            ? (double)dstWidthForGauss + KFM_UCF_GAUSS_CROP_EPS * (double)dstWidthForGauss / fieldInfo.width
            : (double)dstWidthForGauss + KFM_UCF_GAUSS_CROP_EPS;
        const double cropHeight = (fieldInfo.height > 0)
            ? (double)dst.height + KFM_UCF_GAUSS_CROP_EPS * (double)dst.height / fieldInfo.height
            : (double)dst.height + KFM_UCF_GAUSS_CROP_EPS;
        auto& progV = m_ucfNoiseGaussVert[frameIndex][chromaIndex];
        auto& progH = m_ucfNoiseGaussHori[frameIndex][chromaIndex];
        if (!progV.offset || progV.sourceSize != dst.height || progV.targetSize != dst.height) {
            sts = createUcfGaussProgram(progV, dst.height, cropHeight, dst.height, KFM_UCF_GAUSS_P);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (!progH.offset || progH.sourceSize != dstWidthForGauss || progH.targetSize != dstWidthForGauss) {
            sts = createUcfGaussProgram(progH, dstWidthForGauss, cropWidth, dstWidthForGauss, KFM_UCF_GAUSS_P);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (progV.filterSize != 9 || progH.filterSize != 9) return RGY_ERR_UNSUPPORTED;
        if (bothFields) {
            const auto dst2 = getPlane(&second.frame->frame, planeType);
            fields.plane[iplane] = { { dst.ptr[0], dst2.ptr[0] }, { dst.pitch[0], dst2.pitch[0] },
                src.ptr[0], src.pitch[0], dst.width, dst.height, srcXOffset, srcYOffset,
                (const int *)progV.offset->ptr, (const int *)progH.offset->ptr,
                (const float *)progV.coeff->ptr, (const float *)progH.coeff->ptr };
            continue;
        }
        RGYFrameInfo dstPair, srcPair;
        bool pairChroma = false;
        if (iplane == 1 && planes == 3 && !interleavedUV
            && (chromaFmt == RGY_CHROMAFMT_YUV420 || chromaFmt == RGY_CHROMAFMT_YUV422 || chromaFmt == RGY_CHROMAFMT_YUV444)) {
            dstPair = getPlane(pGaussFrame, RGY_PLANE_V);
            srcPair = getPlane(pInputFrame, RGY_PLANE_V);
            pairChroma = dstPair.ptr[0] && srcPair.ptr[0]
                && dstPair.width == dst.width && dstPair.height == dst.height
                && srcPair.width == src.width && srcPair.height == src.height;
        }
        sts = run_kfm_ucf_preprocess(&dst, &src, srcXOffset, srcYOffset, srcYStep, interleavedUVPlane ? 2 : 1,
            (const int *)progV.offset->ptr, (const float *)progV.coeff->ptr, (const int *)progH.offset->ptr, (const float *)progH.coeff->ptr,
            KFM_UCF_NOISE_LIMIT_NMIN, KFM_UCF_NOISE_LIMIT_RANGE, stream, pairChroma ? &dstPair : nullptr, pairChroma ? &srcPair : nullptr);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_field_crop_gaussresize_v (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        if (pairChroma) iplane++;
    }
    if (bothFields) {
        sts = run_kfm_ucf_fields(fields, KFM_UCF_NOISE_LIMIT_NMIN, KFM_UCF_NOISE_LIMIT_RANGE, stream);
        if (sts != RGY_ERR_NONE) return sts;
    }
    sts = kfmRecordEvent(stream, &entry.event);
    if (sts != RGY_ERR_NONE) return sts;

    copyFramePropWithoutRes(pGaussFrame, &fieldInfo);
    pGaussFrame->dataList = pInputFrame->dataList;
    kfmEraseRtgmcSearchLumaFrameData(pGaussFrame);
    writeFrameInfoDump("ucf-noise-gauss", pGaussFrame);
    sts = dumpStageFrame("ucf-noise-gauss", pGaussFrame, sourceIndex * 2 + frameIndex, stream,
        { entry.event });
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    writeFrameInfoDump("ucf-noise-clip", pGaussFrame);
    if (bothFields) {
        second.event = entry.event;
        copyFramePropWithoutRes(&second.frame->frame, pGaussFrame);
        second.frame->frame.dataList = pGaussFrame->dataList;
        m_ucfNoiseCache.push_back(std::move(entry));
        while (m_ucfNoiseCache.size() > sourceCacheLimit()) m_ucfNoiseCache.pop_front();
        sts = analyzeUcfNoiseDebug(stream);
        if (sts != RGY_ERR_NONE) return sts;
        entry = std::move(second);
    }
    m_ucfNoiseCache.push_back(std::move(entry));
    while (m_ucfNoiseCache.size() > sourceCacheLimit()) {
        m_ucfNoiseCache.pop_front();
    }
    return analyzeUcfNoiseDebug(stream);
}

RGY_ERR NVEncFilterKfm::runUcfNoiseLimitStage(const NVEncFilterParamKfm& prm, const RGYFrameInfo *pSrcFrame, const RGYFrameInfo *pNoiseFrame,
    int fieldIndex, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events) {
    UNREFERENCED_PARAMETER(prm);
    if (!pSrcFrame || !pNoiseFrame || !pSrcFrame->ptr[0] || !pNoiseFrame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    if (pSrcFrame->width != pNoiseFrame->width || pSrcFrame->height != pNoiseFrame->height || pSrcFrame->csp != pNoiseFrame->csp) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF noise limit input pair (src %dx%d %s, noise %dx%d %s).\n"),
            pSrcFrame->width, pSrcFrame->height, RGY_CSP_NAMES[pSrcFrame->csp],
            pNoiseFrame->width, pNoiseFrame->height, RGY_CSP_NAMES[pNoiseFrame->csp]);
        return RGY_ERR_INVALID_PARAM;
    }
    KfmCachedUcfNoise entry;
    entry.fieldIndex = fieldIndex;
    entry.inputFrameId = pSrcFrame->inputFrameId;
    entry.timestamp = pSrcFrame->timestamp;
    entry.frame = acquireKfmFrame(*pSrcFrame, _T("UCF noise limit"));
    if (!entry.frame) {
        return RGY_ERR_MEMORY_ALLOC;
    }

    auto *pOutputFrame = &entry.frame->frame;
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    RGYCudaEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        auto src = getPlane(pSrcFrame, (RGY_PLANE)iplane);
        auto noise = getPlane(pNoiseFrame, (RGY_PLANE)iplane);
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
        auto sts = kfmWaitEvents(stream, waitHere);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_ucf_noise_limit_plane(&dst, &src, &noise, KFM_UCF_NOISE_LIMIT_NMIN, KFM_UCF_NOISE_LIMIT_RANGE, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_noise_limit (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }

    copyFramePropWithoutRes(pOutputFrame, pSrcFrame);
    pOutputFrame->dataList = pSrcFrame->dataList;
    kfmEraseRtgmcSearchLumaFrameData(pOutputFrame);
    writeFrameInfoDump("ucf-noise-clip", pOutputFrame);
    auto sts = dumpStageFrame("ucf-noise-clip", pOutputFrame, fieldIndex, stream,
        (prevEvent.valid()) ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (prevEvent.valid()) {
        entry.event = prevEvent;
    }
    m_ucfNoiseCache.push_back(std::move(entry));
    while (m_ucfNoiseCache.size() > sourceCacheLimit()) {
        m_ucfNoiseCache.pop_front();
    }
    return analyzeUcfNoiseDebug(stream);
}

RGY_ERR NVEncFilterKfm::runDeint60Branch(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, int *cachedFrames) {
    return m_deint60Lane.feed(frame, stream, wait_events, cachedFrames);
}

RGY_ERR NVEncFilterKfm::drainDeint60Branch(cudaStream_t stream, int *cachedFrames) {
    const auto maxDrainIterations = std::max(256, m_cachedSourceFrames * 4 + 256);
    return m_deint60Lane.drain(stream, maxDrainIterations, cachedFrames);
}

const NVEncFilterKfm::KfmCachedSource *NVEncFilterKfm::findSourceByFrame(const RGYFrameInfo *frame) const {
    if (!frame) {
        return nullptr;
    }
    for (auto it = m_sourceCache.rbegin(); it != m_sourceCache.rend(); ++it) {
        if (it->inputFrameId == frame->inputFrameId && it->timestamp == frame->timestamp) {
            return &(*it);
        }
    }
    for (auto it = m_sourceCache.rbegin(); it != m_sourceCache.rend(); ++it) {
        if (it->inputFrameId == frame->inputFrameId) {
            return &(*it);
        }
    }
    return nullptr;
}

const RGYFrameInfo *NVEncFilterKfm::findSourceFrame(const RGYFrameInfo *frame, std::vector<RGYCudaEvent> *wait_events) {
    const auto *source = findSourceByFrame(frame);
    if (!source) {
        return nullptr;
    }
    if (wait_events && source->event.valid()) {
        wait_events->push_back(source->event);
    }
    return &source->frame->frame;
}

const NVEncFilterKfm::KfmCachedSource *NVEncFilterKfm::findSourceByIndex(int sourceIndex) const {
    if (m_sourceCache.empty()) {
        return nullptr;
    }
    const int clampedIndex = clamp(sourceIndex, m_sourceCache.front().sourceIndex, m_sourceCache.back().sourceIndex);
    for (auto it = m_sourceCache.rbegin(); it != m_sourceCache.rend(); ++it) {
        if (it->sourceIndex == clampedIndex) {
            return &(*it);
        }
    }
    return nullptr;
}

const NVEncFilterKfm::KfmCachedSource *NVEncFilterKfm::findSourceByIndexExact(int sourceIndex) const {
    for (auto it = m_sourceCache.rbegin(); it != m_sourceCache.rend(); ++it) {
        if (it->sourceIndex == sourceIndex) {
            return &(*it);
        }
    }
    return nullptr;
}

bool NVEncFilterKfm::isRffProgressiveCandidate(const KfmCachedSource *source) const {
    if (!source || !source->frame || source->frame->frame.picstruct != RGY_PICSTRUCT_FRAME) {
        return false;
    }
    const auto flags = source->frame->frame.flags;
    const auto fieldOrder = flags & (RGY_FRAME_FLAG_RFF_TFF | RGY_FRAME_FLAG_RFF_BFF);
    return fieldOrder == RGY_FRAME_FLAG_RFF_TFF || fieldOrder == RGY_FRAME_FLAG_RFF_BFF;
}

bool NVEncFilterKfm::isRffProgressiveSource(int sourceIndex, bool drain) const {
    const auto *current = findSourceByIndexExact(sourceIndex);
    if (!isRffProgressiveCandidate(current)) {
        return false;
    }
    const auto hasRffPair = [&](const KfmCachedSource *first, const KfmCachedSource *second) {
        return isRffProgressiveCandidate(first) && isRffProgressiveCandidate(second)
            && ((first->frame->frame.flags | second->frame->frame.flags) & RGY_FRAME_FLAG_RFF) != 0;
    };
    const auto *prev = findSourceByIndexExact(sourceIndex - 1);
    if (hasRffPair(prev, current)) {
        return true;
    }
    const auto *next = findSourceByIndexExact(sourceIndex + 1);
    if (hasRffPair(current, next)) {
        return true;
    }
    return drain && !next && prev && isRffProgressiveCandidate(prev);
}

bool NVEncFilterKfm::isRffTimestampContinuous(const KfmCachedSource *prev, const KfmCachedSource *current) const {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || !prev || !current || prev->timestamp < 0 || current->timestamp < 0 || current->timestamp <= prev->timestamp) {
        return false;
    }
    const int fields = (prev->frame->frame.flags & RGY_FRAME_FLAG_RFF) ? 3 : 2;
    const int64_t numerator = static_cast<int64_t>(prm->timebase.d()) * 1001 * fields;
    const int64_t denominator = static_cast<int64_t>(prm->timebase.n()) * 60000;
    if (denominator <= 0) {
        return false;
    }
    const int64_t expected = (numerator + denominator / 2) / denominator;
    const int64_t tolerance = std::max<int64_t>(1, expected / 200);
    return std::llabs((current->timestamp - prev->timestamp) - expected) <= tolerance;
}

int64_t NVEncFilterKfm::rffInputDuration(RGY_FRAME_FLAGS flags) const {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm) {
        return 1;
    }
    const int fields = (flags & RGY_FRAME_FLAG_RFF) ? 3 : 2;
    const int64_t numerator = static_cast<int64_t>(prm->timebase.d()) * 1001 * fields;
    const int64_t denominator = static_cast<int64_t>(prm->timebase.n()) * 60000;
    return denominator > 0 ? std::max<int64_t>(1, (numerator + denominator / 2) / denominator) : 1;
}

int64_t NVEncFilterKfm::rffFieldOffset(int64_t fieldIndex) const {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || fieldIndex <= 0) {
        return 0;
    }
    const int64_t numerator = static_cast<int64_t>(prm->timebase.d()) * 1001;
    const int64_t denominator = static_cast<int64_t>(prm->timebase.n()) * 60000;
    return denominator > 0 ? (fieldIndex * numerator + denominator / 2) / denominator : fieldIndex;
}

int64_t NVEncFilterKfm::rffFilmOffset(int64_t frameIndex) const {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || frameIndex <= 0) {
        return 0;
    }
    const int64_t numerator = static_cast<int64_t>(prm->timebase.d()) * 1001;
    const int64_t denominator = static_cast<int64_t>(prm->timebase.n()) * 24000;
    return denominator > 0 ? (frameIndex * numerator + denominator / 2) / denominator : frameIndex;
}

int64_t NVEncFilterKfm::p24SlotAtInputPts(int64_t inputPts) const {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || m_p24InputOriginPts < 0 || inputPts <= m_p24InputOriginPts) {
        return 0;
    }
    const int64_t relativePts = inputPts - m_p24InputOriginPts;
    const long double slotEstimate = static_cast<long double>(relativePts)
        * static_cast<long double>(prm->timebase.n()) * 24000.0L
        / (static_cast<long double>(prm->timebase.d()) * 1001.0L);
    const int64_t estimatedSlot = std::max<int64_t>(0, static_cast<int64_t>(std::llround(slotEstimate)));
    int64_t bestSlot = estimatedSlot;
    int64_t bestDistance = std::llabs(rffFilmOffset(bestSlot) - relativePts);
    for (int delta = -1; delta <= 1; delta += 2) {
        const int64_t candidate = estimatedSlot + delta;
        if (candidate < 0) {
            continue;
        }
        const int64_t distance = std::llabs(rffFilmOffset(candidate) - relativePts);
        if (distance < bestDistance) {
            bestSlot = candidate;
            bestDistance = distance;
        }
    }
    return bestSlot;
}

void NVEncFilterKfm::resetRffTiming() {
    m_rffPrevSourceIndex = -1;
    m_rffPrevInputPts = -1;
    m_rffPrevFlags = RGY_FRAME_FLAG_NONE;
    m_rffAnchorOutputPts = 0;
    m_rffRunIndex = 0;
    m_rffLastOutputPts = -1;
}

RGY_ERR NVEncFilterKfm::planRffDirect24(KfmRffDirectOutput& direct, int sourceIndex, int start60, int64_t nextOutputPts, bool useInputTimestamp) const {
    direct = KfmRffDirectOutput();
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    const auto *source = findSourceByIndexExact(sourceIndex);
    if (!prm || !source || !source->frame || !source->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }

    // 先読みは計画だけを作り、出力clockやcadenceの状態はcommit時まで変更しない。
    const auto *prevSource = findSourceByIndexExact(sourceIndex - 1);
    const bool adjacentRff = m_rffPrevSourceIndex + 1 == sourceIndex;
    direct.anchorOutputPts = m_rffAnchorOutputPts;
    direct.runIndex = m_rffRunIndex;
    if (adjacentRff && isRffTimestampContinuous(prevSource, source)) {
        direct.runIndex++;
    } else if (useInputTimestamp && adjacentRff && m_rffLastOutputPts >= 0 && m_rffPrevInputPts >= 0 && source->timestamp >= 0) {
        direct.anchorOutputPts = source->timestamp + (m_rffLastOutputPts - m_rffPrevInputPts);
        direct.runIndex = 0;
    } else {
        direct.anchorOutputPts = useInputTimestamp && source->timestamp >= 0 ? std::max(source->timestamp, nextOutputPts) : nextOutputPts;
        direct.runIndex = 0;
    }
    direct.outputPts = direct.anchorOutputPts + rffFilmOffset(direct.runIndex);
    if (direct.outputPts < nextOutputPts) {
        direct.outputPts = nextOutputPts;
        direct.anchorOutputPts = direct.outputPts;
        direct.runIndex = 0;
    }
    direct.outputDuration = std::max<int64_t>(1, rffFilmOffset(direct.runIndex + 1) - rffFilmOffset(direct.runIndex));
    direct.sourceIndex = sourceIndex;
    direct.inputPts = source->timestamp;
    direct.inputFlags = source->frame->frame.flags;
    direct.inputDuration = rffInputDuration(direct.inputFlags);
    direct.timing.start60 = start60;
    direct.timing.start120 = start60 * 2;
    direct.timing.sourceIndex = sourceIndex;
    direct.timing.baseType = KFM_FRAME_RFF_24;
    direct.timing.sourceStart = sourceIndex;
    direct.timing.numSourceFrames = 1;
    direct.timing.duration60 = 2;
    direct.timing.duration120 = 5;
    direct.timing.isFrame24 = true;
    direct.timing.isFrame60 = false;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::applyRffDirect24Properties(RGYFrameInfo *output, const KfmRffDirectOutput& direct) const {
    const auto *source = findSourceByIndexExact(direct.sourceIndex);
    if (!output || !source || !source->frame || !source->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }

    // NR後の完成画像にも、元の直通と同じ入力由来metadataと出力時刻を適用する。
    copyFramePropWithoutRes(output, &source->frame->frame);
    output->timestamp = direct.outputPts;
    output->duration = direct.outputDuration;
    output->picstruct = RGY_PICSTRUCT_FRAME;
    output->flags = (RGY_FRAME_FLAGS)(output->flags & ~(RGY_FRAME_FLAG_RFF | RGY_FRAME_FLAG_RFF_COPY | RGY_FRAME_FLAG_RFF_TFF | RGY_FRAME_FLAG_RFF_BFF));
    attachSwitchFrameData(output, direct.timing, nullptr);
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::prepareRffDirect24(KfmRffDirectOutput& direct, RGYFrameInfo *output, int sourceIndex, int start60, int64_t nextOutputPts, bool useInputTimestamp,
    cudaStream_t stream, const std::vector<RGYCudaEvent>& waitEvents, RGYCudaEvent *event) {
    direct = KfmRffDirectOutput();
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    const auto *source = findSourceByIndexExact(sourceIndex);
    if (!prm || !output || !source || !source->frame || !source->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }

    auto copyWaitEvents = waitEvents;
    if (source->event.valid()) {
        copyWaitEvents.push_back(source->event);
    }
    auto sts = kfmCopyFrame(output, &source->frame->frame, nullptr, stream, copyWaitEvents, event);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM RFF output frame: %s.\n"), get_err_mes(sts));
        return sts;
    }
    sts = planRffDirect24(direct, sourceIndex, start60, nextOutputPts, useInputTimestamp);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = applyRffDirect24Properties(output, direct);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    writeFrameInfoDump("rff-direct", output, nullptr);
    return RGY_ERR_NONE;
}

void NVEncFilterKfm::commitRffDirect24(const KfmRffDirectOutput& direct, int64_t nextOutputPts) {
    m_rffAnchorOutputPts = direct.anchorOutputPts;
    m_rffRunIndex = direct.runIndex;
    m_rffPrevSourceIndex = direct.sourceIndex;
    m_rffPrevInputPts = direct.inputPts;
    m_rffPrevFlags = direct.inputFlags;
    m_rffLastOutputPts = direct.outputPts;
    if (direct.inputPts >= 0) {
        m_switchPtsOffset = nextOutputPts - (direct.inputPts + direct.inputDuration);
    }
    m_hasLastSwitchTiming = false;
}

RGY_ERR NVEncFilterKfm::dumpStageFrame(const char *stage, const RGYFrameInfo *frame, int frame24Index,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events) {
    if (!stage || !frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    const std::string stageKey(stage);
    auto& frameCount = m_stageDumpFrameCounts[stageKey];
    const int dumpIndex = (frame24Index >= 0) ? frame24Index : frameCount;
    if (!stageDumpRequested(dumpIndex)) {
        return RGY_ERR_NONE;
    }
    auto *dumpedFrameIndices = (frame24Index >= 0) ? &m_stageDumpFrameIndices[stageKey] : nullptr;
    if (dumpedFrameIndices && dumpedFrameIndices->find(frame24Index) != dumpedFrameIndices->end()) {
        return RGY_ERR_NONE;
    }
    const int bitdepth = RGY_CSP_BIT_DEPTH[frame->csp];
    const bool isYuv420 = RGY_CSP_CHROMA_FORMAT[frame->csp] == RGY_CHROMAFMT_YUV420;
    const bool isMono = RGY_CSP_PLANES[frame->csp] == 1 || RGY_CSP_CHROMA_FORMAT[frame->csp] == RGY_CHROMAFMT_MONOCHROME;
    if (bitdepth > 8 || (!isYuv420 && !isMono)) {
        if (frameCount == 0) {
            AddMessage(RGY_LOG_WARN, _T("KFM stage dump skipped for unsupported csp %s at stage %s.\n"),
                RGY_CSP_NAMES[frame->csp], char_to_tstring(stage).c_str());
        }
        return RGY_ERR_NONE;
    }

    const auto planeY = getPlane(frame, RGY_PLANE_Y);
    if (!planeY.ptr[0] || planeY.width <= 0 || planeY.height <= 0) {
        return RGY_ERR_NONE;
    }
    auto sts = kfmWaitEvents(stream, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    std::vector<uint8_t> hostY((size_t)planeY.width * planeY.height);
    RGYFrameInfo hostPlaneY(planeY.width, planeY.height, RGY_CSP_Y8, 8, frame->picstruct, RGY_MEM_TYPE_CPU);
    hostPlaneY.ptr[0] = hostY.data();
    hostPlaneY.pitch[0] = planeY.width;
    sts = copyPlaneAsync(&hostPlaneY, &planeY, stream);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to read KFM stage dump Y plane (%s): %s.\n"),
            char_to_tstring(stage).c_str(), get_err_mes(sts));
        return sts;
    }

    const int chromaWidth = (hostPlaneY.width + 1) >> 1;
    const int chromaHeight = (hostPlaneY.height + 1) >> 1;
    std::vector<uint8_t> hostU((size_t)chromaWidth * chromaHeight, 128);
    std::vector<uint8_t> hostV((size_t)chromaWidth * chromaHeight, 128);
    std::vector<uint8_t> hostUV;
    if (isYuv420 && !isMono) {
        if (kfmCspHasInterleavedUV(frame->csp)) {
            const auto planeUV = getPlane(frame, RGY_PLANE_U);
            if (planeUV.ptr[0]) {
                hostUV.resize((size_t)planeUV.width * planeUV.height);
                RGYFrameInfo hostPlaneUV(planeUV.width, planeUV.height, RGY_CSP_Y8, 8, frame->picstruct, RGY_MEM_TYPE_CPU);
                hostPlaneUV.ptr[0] = hostUV.data();
                hostPlaneUV.pitch[0] = planeUV.width;
                sts = copyPlaneAsync(&hostPlaneUV, &planeUV, stream);
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to read KFM stage dump UV plane (%s): %s.\n"),
                        char_to_tstring(stage).c_str(), get_err_mes(sts));
                    return sts;
                }
            }
        } else {
            const auto planeU = getPlane(frame, RGY_PLANE_U);
            const auto planeV = getPlane(frame, RGY_PLANE_V);
            if (planeU.ptr[0] && planeV.ptr[0] && planeU.width == chromaWidth && planeU.height == chromaHeight && planeV.width == chromaWidth && planeV.height == chromaHeight) {
                RGYFrameInfo hostPlaneU(chromaWidth, chromaHeight, RGY_CSP_Y8, 8, frame->picstruct, RGY_MEM_TYPE_CPU);
                RGYFrameInfo hostPlaneV(chromaWidth, chromaHeight, RGY_CSP_Y8, 8, frame->picstruct, RGY_MEM_TYPE_CPU);
                hostPlaneU.ptr[0] = hostU.data();
                hostPlaneV.ptr[0] = hostV.data();
                hostPlaneU.pitch[0] = chromaWidth;
                hostPlaneV.pitch[0] = chromaWidth;
                sts = copyPlaneAsync(&hostPlaneU, &planeU, stream);
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to read KFM stage dump U plane (%s): %s.\n"),
                        char_to_tstring(stage).c_str(), get_err_mes(sts));
                    return sts;
                }
                sts = copyPlaneAsync(&hostPlaneV, &planeV, stream);
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to read KFM stage dump V plane (%s): %s.\n"),
                        char_to_tstring(stage).c_str(), get_err_mes(sts));
                    return sts;
                }
            }
        }
    }

    sts = err_to_rgy(cudaStreamSynchronize(stream));
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM stage dump readback (%s): %s.\n"),
            char_to_tstring(stage).c_str(), get_err_mes(sts));
        return sts;
    }
    if (!hostUV.empty()) {
        for (int y = 0; y < chromaHeight; y++) {
            const auto *src = hostUV.data() + (size_t)y * chromaWidth * 2;
            auto *dstU = hostU.data() + (size_t)y * chromaWidth;
            auto *dstV = hostV.data() + (size_t)y * chromaWidth;
            for (int x = 0; x < chromaWidth; x++) {
                dstU[x] = src[x * 2 + 0];
                dstV[x] = src[x * 2 + 1];
            }
        }
    }

    const auto path = PathCombineS(m_stageDumpDir, kfmStageDumpName(stage));
    std::ofstream dump(path, std::ios::out | std::ios::binary | (frameCount == 0 ? std::ios::trunc : std::ios::app));
    if (!dump) {
        AddMessage(RGY_LOG_ERROR, _T("failed to open KFM stage dump \"%s\".\n"), char_to_tstring(path).c_str());
        return RGY_ERR_FILE_OPEN;
    }
    if (frameCount == 0) {
        dump << "YUV4MPEG2 W" << hostPlaneY.width << " H" << hostPlaneY.height << " F30000:1001 Ip A0:0 "
             << (isMono ? "Cmono" : "C420jpeg") << "\n";
    }
    dump << "FRAME\n";
    for (int y = 0; y < hostPlaneY.height; y++) {
        dump.write(reinterpret_cast<const char *>(hostPlaneY.ptr[0] + (size_t)y * hostPlaneY.pitch[0]), hostPlaneY.width);
    }
    if (!isMono) {
        dump.write(reinterpret_cast<const char *>(hostU.data()), hostU.size());
        dump.write(reinterpret_cast<const char *>(hostV.data()), hostV.size());
    }
    if (!dump) {
        AddMessage(RGY_LOG_ERROR, _T("failed to write KFM stage dump \"%s\".\n"), char_to_tstring(path).c_str());
        return RGY_ERR_FILE_OPEN;
    }
    frameCount++;
    if (dumpedFrameIndices) {
        dumpedFrameIndices->insert(frame24Index);
    }
    return RGY_ERR_NONE;
}

void NVEncFilterKfm::finalizeAnalyzerResults(VppKfmTiming timing) {
    if (!m_analyzer || m_analyzerFinalized) {
        return;
    }
    const auto resultCount = static_cast<size_t>(m_nextAnalyzeCycle);
    {
        KfmProfileScope profile(m_kfmProfile, m_kfmProfile.analyzerTrailing, m_analyzer->param().cycleRange);
        m_analyzer->analyzeTrailingCycles(m_analyzer->param().cycleRange);
    }
    if (timing == VppKfmTiming::Strict) {
        writeAnalyzerResultsFinal(resultCount, true);
    } else if (timing == VppKfmTiming::RealtimePlus) {
        appendAnalyzerResults(resultCount, true, true);
    } else {
        writeAnalyzerResultsFinal(resultCount, false);
    }
    m_analyzerFinalized = true;
}

std::vector<RGYKFM::KFMResult> NVEncFilterKfm::analyzerResultsSnapshot(bool mark60p) const {
    std::vector<RGYKFM::KFMResult> results;
    if (!m_analyzer) {
        return results;
    }
    {
        const auto& srcResults = m_analyzer->results();
        KfmProfileScope profile(m_kfmProfile, m_kfmProfile.snapshotCopy, (int)srcResults.size());
        results = srcResults;
    }
    if (!mark60p || results.empty()) {
        return results;
    }
    {
        KfmProfileScope profile(m_kfmProfile, m_kfmProfile.snapshotMark60p, (int)results.size());
        for (auto& result : results) {
            result.is60p = false;
        }
        const auto& param = m_analyzer->param();
        bool is60p = true;
        for (int i = 0; i < static_cast<int>(results.size()); ++i) {
            auto& cur = results[i];
            if (is60p) {
                if (cur.cost < param.th24) {
                    if (cur.reliability < param.rel24) {
                        is60p = false;
                    }
                } else {
                    cur.is60p = true;
                }
            } else {
                if (cur.cost >= param.th60) {
                    is60p = true;
                    for (int t = i; t >= 0; --t) {
                        auto& prev = results[t];
                        if (prev.cost < param.th24) {
                            if (prev.reliability < param.rel24) {
                                break;
                            }
                        } else {
                            prev.is60p = true;
                        }
                    }
                }
            }
        }
    }
    return results;
}

void NVEncFilterKfm::writeFMCountDump(const std::array<RGYKFM::FMCount, 18>& counts, int cycle) {
    if (!m_fpFMCount) {
        return;
    }
    const int firstCountFrame = cycle * 5 - 2;
    while (m_nextFMCountDumpFrame < m_cachedSourceFrames) {
        const int windowIndex = m_nextFMCountDumpFrame - firstCountFrame;
        if (windowIndex < 0) {
            m_nextFMCountDumpFrame++;
            continue;
        }
        if (windowIndex >= KFM_FMCOUNT_PAIRS) {
            break;
        }
        fwrite(&counts[windowIndex * 2], sizeof(RGYKFM::FMCount), 2, m_fpFMCount);
        m_nextFMCountDumpFrame++;
    }
    fflush(m_fpFMCount);
}

void NVEncFilterKfm::writeAnalyzerResult(const RGYKFM::KFMResult& result, bool dump) {
    m_lastAnalyzeResult = result;
    m_hasLastAnalyzeResult = true;
    m_analyzerOutputResults.push_back(result);
    if (dump && m_fpResult) {
        fwrite(&result, sizeof(result), 1, m_fpResult);
        fflush(m_fpResult);
    }
}

void NVEncFilterKfm::appendAnalyzerResults(size_t resultCount, bool dump, bool mark60p) {
    if (!m_analyzer) {
        return;
    }
    KfmProfileScope profile(m_kfmProfile, m_kfmProfile.appendAnalyzer, (int)resultCount);
    const auto& results = m_analyzer->results();
    resultCount = std::min(resultCount, results.size());
    if (resultCount <= m_analyzerOutputResults.size()) {
        return;
    }
    const auto committed = m_analyzerOutputResults.size();
    std::vector<RGYKFM::KFMResult> pending;
    bool mark60pStateAtResultCount = m_analyzerMark60pState;
    if (mark60p) {
        const auto& param = m_analyzer->param();
        auto advanceMark60pState = [&](bool state, const RGYKFM::KFMResult& result) {
            if (state) {
                if (result.cost < param.th24 && result.reliability < param.rel24) state = false;
            } else if (result.cost >= param.th60) {
                state = true;
            }
            return state;
        };
        if (m_analyzerMark60pCommitted != committed) {
            m_analyzerMark60pState = true;
            for (size_t i = 0; i < committed && i < m_analyzerOutputResults.size(); ++i) {
                m_analyzerMark60pState = advanceMark60pState(m_analyzerMark60pState, m_analyzerOutputResults[i]);
            }
            m_analyzerMark60pCommitted = committed;
        }
        {
            KfmProfileScope snapshotProfile(m_kfmProfile, m_kfmProfile.snapshotCopy, (int)(results.size() - committed));
            pending.assign(results.begin() + committed, results.end());
        }
        {
            KfmProfileScope markProfile(m_kfmProfile, m_kfmProfile.snapshotMark60p, (int)pending.size());
            for (auto& result : pending) result.is60p = false;
            bool is60p = m_analyzerMark60pState;
            const auto appendCount = resultCount - committed;
            for (size_t i = 0; i < pending.size(); ++i) {
                auto& cur = pending[i];
                if (is60p) {
                    if (cur.cost < param.th24) {
                        if (cur.reliability < param.rel24) is60p = false;
                    } else {
                        cur.is60p = true;
                    }
                } else if (cur.cost >= param.th60) {
                    is60p = true;
                    for (int t = (int)i; t >= 0; --t) {
                        auto& prev = pending[t];
                        if (prev.cost < param.th24) {
                            if (prev.reliability < param.rel24) break;
                        } else {
                            prev.is60p = true;
                        }
                    }
                }
                if (i + 1 == appendCount) mark60pStateAtResultCount = is60p;
            }
        }
    }
    {
        KfmProfileScope writeProfile(m_kfmProfile, m_kfmProfile.appendWrite, (int)(resultCount - m_analyzerOutputResults.size()));
        while (m_analyzerOutputResults.size() < resultCount) {
            const auto outputIndex = m_analyzerOutputResults.size();
            const auto& result = mark60p ? pending[outputIndex - committed] : results[outputIndex];
            m_analyzerOutputResults.push_back(result);
            m_lastAnalyzeResult = result;
            m_hasLastAnalyzeResult = true;
            if (dump && m_fpResult) {
                fwrite(&result, sizeof(result), 1, m_fpResult);
            }
        }
        if (dump && m_fpResult) {
            fflush(m_fpResult);
        }
    }
    if (mark60p) {
        m_analyzerMark60pCommitted = resultCount;
        m_analyzerMark60pState = mark60pStateAtResultCount;
    }
}

void NVEncFilterKfm::writeAnalyzerResultsFinal(size_t resultCount, bool mark60p) {
    if (!m_analyzer) {
        return;
    }
    KfmProfileScope profile(m_kfmProfile, m_kfmProfile.writeFinal, (int)resultCount);
    const auto results = analyzerResultsSnapshot(mark60p);
    resultCount = std::min(resultCount, results.size());
    if (resultCount == 0) {
        return;
    }
    if (m_fpResult) {
        if (fseek(m_fpResult, 0, SEEK_SET) != 0) {
            AddMessage(RGY_LOG_WARN, _T("failed to seek KFM result dump file.\n"));
        } else {
            fwrite(results.data(), sizeof(results[0]), resultCount, m_fpResult);
            fflush(m_fpResult);
        }
    }
    m_analyzerOutputResults.assign(results.begin(), results.begin() + resultCount);
    m_lastAnalyzeResult = results[resultCount - 1];
    m_hasLastAnalyzeResult = true;
    m_analyzerMark60pCommitted = resultCount;
    m_analyzerMark60pState = true;
    for (size_t i = 0; i < resultCount; ++i) {
        const auto& result = m_analyzerOutputResults[i];
        if (m_analyzerMark60pState) {
            if (result.cost < m_analyzer->param().th24 && result.reliability < m_analyzer->param().rel24) {
                m_analyzerMark60pState = false;
            }
        } else if (result.cost >= m_analyzer->param().th60) {
            m_analyzerMark60pState = true;
        }
    }
}

void NVEncFilterKfm::writeFrameTimecode(const RGYFrameInfo *frame) {
    if (!m_fpTimecode || !frame || frame->timestamp < 0) {
        return;
    }
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || !prm->timebase.is_valid()) {
        return;
    }
    const auto timeMs = (double)frame->timestamp * prm->timebase.qdouble() * 1000.0;
    if (prm->kfm.mode == VppKfmMode::VFR) {
        const auto timeMsInt = (int64_t)std::floor(timeMs + 0.5 - 1.0e-9);
        fprintf(m_fpTimecode, "%lld\n", (lls)timeMsInt);
    } else {
        fprintf(m_fpTimecode, "%.6lf\n", timeMs);
    }
    fflush(m_fpTimecode);
}

bool NVEncFilterKfm::deriveSwitchTimingAt(KfmSwitchTiming& timing, int n60, int total60) const {
    return deriveSwitchTimingAtWithSingleFrames(timing, n60, total60, m_switchSingleFrameN60);
}

bool NVEncFilterKfm::deriveSwitchTimingAtWithSingleFrames(KfmSwitchTiming& timing, int n60, int total60, const std::set<int>& singleFrames) const {
    timing = KfmSwitchTiming();
    if (!m_analyzer || m_analyzerOutputResults.empty() || total60 <= 0 || n60 < 0 || n60 >= total60) {
        return false;
    }
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    const auto timingMode = prm ? prm->kfm.timing : VppKfmTiming::Realtime;
    const auto thswitch = prm ? prm->kfm.thswitch : 0.5f;
    const auto resultAt = [&](int cycle) -> const RGYKFM::KFMResult& {
        return m_analyzerOutputResults[clamp(cycle, 0, (int)m_analyzerOutputResults.size() - 1)];
    };
    const auto frameInfoAt = [&](int n60, const RGYKFM::KFMResult& fm) {
        KfmSwitchTiming info;
        info.start60 = n60;
        info.start120 = n60 * 2;
        info.duration60 = 1;
        info.duration120 = 2;
        info.sourceStart = n60;
        info.sourceIndex = n60;
        info.numSourceFrames = 1;
        info.baseType = KFM_FRAME_60;
        info.frame24Index = -1;
        info.isFrame24 = false;
        info.isFrame60 = true;

        const bool force60 = (thswitch >= 0.0f)
            && ((timingMode == VppKfmTiming::Realtime && fm.cost > thswitch)
                || (timingMode != VppKfmTiming::Realtime && fm.is60p != 0));
        if (force60) {
            return info;
        }
        if (RGYKFM::PulldownPatterns::is30p(fm.pattern)) {
            info.baseType = KFM_FRAME_30;
            info.sourceStart = n60 >> 1;
            info.sourceIndex = info.sourceStart;
            info.isFrame60 = false;
            return info;
        }
        const auto f = m_analyzer->patterns().getFrame60(fm.pattern, n60);
        int frameIndex = f.frameIndex + f.fieldShift;
        int n24 = f.cycleIndex * 4 + frameIndex;
        if (frameIndex < 0) {
            n24 = f.cycleIndex * 4 - 1;
            if (n24 < 0) {
                info.baseType = KFM_FRAME_60;
                info.sourceStart = n60 >> 1;
                info.sourceIndex = info.sourceStart;
                info.isFrame60 = true;
                return info;
            }
        } else if (frameIndex >= 4) {
            const auto next = m_analyzer->patterns().getFrame24(resultAt(n60 / 10 + 1).pattern, 0);
            n24 = f.cycleIndex * 4 + (next.fieldStartIndex > 0 ? 3 : 4);
        }
        info.baseType = KFM_FRAME_24;
        info.frame24Index = n24;
        info.sourceStart = n24;
        info.sourceIndex = n24;
        info.isFrame24 = false;
        info.isFrame60 = false;
        return info;
    };

    auto deriveFromStart = [&](int current) {
        auto info = frameInfoAt(current, resultAt(current / 10));
        const bool forceSingle = (info.baseType == KFM_FRAME_24 || info.baseType == KFM_FRAME_30) && singleFrames.find(current) != singleFrames.end();
        const int maxDuration = forceSingle ? 1 : info.baseType == KFM_FRAME_24 ? 4 : info.baseType == KFM_FRAME_30 ? 2 : 1;
        int duration = maxDuration;
        for (int i = 1; i < maxDuration; i++) {
            if (current + i >= total60) {
                duration = i;
                info.isFrame24 = info.baseType == KFM_FRAME_24;
                break;
            }
            const auto next = frameInfoAt(current + i, resultAt((current + i) / 10));
            if (next.baseType != info.baseType || next.sourceIndex != info.sourceIndex) {
                duration = i;
                info.isFrame24 = info.baseType == KFM_FRAME_24;
                break;
            }
        }
        info.duration60 = duration;
        info.duration120 = duration * 2;
        info.numSourceFrames = std::max(1, divCeil(duration, 2));
        return info;
    };

    for (int current = n60; current >= std::max(0, n60 - 3); --current) {
        auto info = deriveFromStart(current);
        if (info.start60 <= n60 && n60 < info.start60 + info.duration60) {
            if (info.start60 < n60) {
                const auto consumed60 = n60 - info.start60;
                info.start60 = n60;
                info.start120 += consumed60 * 2;
                info.duration60 = std::max(1, info.duration60 - consumed60);
                info.duration120 = info.duration60 * 2;
                info.numSourceFrames = std::max(1, divCeil(info.duration60, 2));
            }
            timing = info;
            return true;
        }
    }
    return false;
}

bool NVEncFilterKfm::deriveTelecine24TimingAt(KfmSwitchTiming& timing, int n60, int total60, bool afterRff) const {
    timing = KfmSwitchTiming();
    if (!m_analyzer || m_analyzerOutputResults.empty() || total60 <= 0 || n60 < 0 || n60 >= total60) {
        return false;
    }
    const int analyzedFrames = static_cast<int>(m_analyzerOutputResults.size()) * 4;
    const int cycle = n60 / 10;
    const int firstCandidate = std::max(0, cycle * 4 - 2);
    const int lastCandidate = std::min(analyzedFrames, (cycle + 2) * 4 + 2);
    for (int frame24Index = firstCandidate; frame24Index < lastCandidate; frame24Index++) {
        const int resultIndex = frame24Index / 4;
        const auto& result = m_analyzerOutputResults[resultIndex];
        RGYKFM::Frame24Info info;
        try {
            info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
        } catch (...) {
            continue;
        }
        const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
        const int endField = firstField + info.numFields;
        if (endField <= n60 || (afterRff && firstField < n60)) {
            continue;
        }
        timing.start60 = n60;
        timing.start120 = n60 * 2;
        timing.sourceIndex = (firstField & ~1) >> 1;
        timing.frame24Index = frame24Index;
        timing.baseType = KFM_FRAME_24;
        timing.sourceStart = timing.sourceIndex;
        timing.numSourceFrames = std::max(1, ((endField - 1) >> 1) - timing.sourceIndex + 1);
        timing.duration60 = std::max(1, endField - n60);
        timing.duration120 = timing.duration60 * 2;
        timing.isFrame24 = true;
        timing.isFrame60 = false;
        return true;
    }
    return false;
}

int64_t NVEncFilterKfm::sourceFrameDuration(const KfmCachedSource *source) const {
    if (!source || !source->frame) {
        return 1;
    }
    const auto duration = source->frame->frame.duration;
    if (duration > 0) {
        return duration;
    }
    const auto *next = findSourceByIndexExact(source->sourceIndex + 1);
    if (next && next->timestamp > source->timestamp) {
        return next->timestamp - source->timestamp;
    }
    const auto *prev = findSourceByIndexExact(source->sourceIndex - 1);
    if (prev && source->timestamp > prev->timestamp) {
        return source->timestamp - prev->timestamp;
    }
    return 1;
}

void NVEncFilterKfm::markSwitchSingleFrameN60Range(int start60, int duration60) {
    for (int i = 0; i < duration60; i++) {
        const int n60 = start60 + i;
        m_switchSingleFrameN60.insert(n60);
    }
    m_branchNrStats.maxSingleLive = std::max(m_branchNrStats.maxSingleLive, m_switchSingleFrameN60.size());
}

void NVEncFilterKfm::applyCombedSingleFrameDuration(KfmSwitchTiming& timing) {
    markSwitchSingleFrameN60Range(timing.start60, timing.duration60);
    timing.duration60 = 1;
    timing.duration120 = 2;
    timing.numSourceFrames = 1;
}

int NVEncFilterKfm::telecine24PatchN60(int frame24Index) const {
    if (!m_analyzer || m_analyzerOutputResults.empty() || frame24Index < 0) return -1;
    try {
        static const int fields[4] = { 1, 3, 6, 8 };
        const auto& result = m_analyzerOutputResults[clamp(frame24Index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
        const auto film = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
        return clamp(fields[frame24Index & 3], film.fieldStartIndex, film.fieldStartIndex + film.numFields - 1) + film.cycleIndex * 10;
    } catch (...) {
        return -1;
    }
}

bool NVEncFilterKfm::switchSingleFrameDurationEnabled() const {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    return prm && prm->kfm.thswitch >= 0.0f && !kfmDisableCCDuration();
}

void NVEncFilterKfm::appendSwitchTimingDump(int end60) {
    if (m_switchTimingDumped || m_switchDurationPath.empty()) return;
    if (!m_fpSwitchDuration && (_tfopen_s(&m_fpSwitchDuration, m_switchDurationPath.c_str(), _T("wb")) != 0 || !m_fpSwitchDuration)) {
        AddMessage(RGY_LOG_WARN, _T("KFM duration dumpを開けません: \"%s\"。\n"), m_switchDurationPath.c_str());
        m_switchTimingDumped = true;
        return;
    }
    while (m_switchDurationNext60 < end60) {
        KfmSwitchTiming timing;
        if (!deriveSwitchTimingAt(timing, m_switchDurationNext60, m_cachedSourceFrames * 2)
            || timing.start60 + timing.duration60 > end60) break;
        fprintf(m_fpSwitchDuration, "%d\n", timing.duration60);
        m_switchDurationNext60 += timing.duration60;
    }
}

void NVEncFilterKfm::trimSwitchSingleFrames() {
    const int floor = std::max(0, m_nextSwitchN60 - 3);
    // 旧duration診断はEOFで全区間を再導出していた。古いsingle判定を捨てる前に同じ列を逐次保存する。
    appendSwitchTimingDump(floor);
    const int keep = !m_switchDurationPath.empty() && !m_switchTimingDumped
        ? std::min(floor, std::max(0, m_switchDurationNext60 - 3)) : floor;
    m_switchSingleFrameN60.erase(m_switchSingleFrameN60.begin(), m_switchSingleFrameN60.lower_bound(keep));
}

void NVEncFilterKfm::writeSwitchTimingDump() {
    if (m_switchTimingDumped || m_switchDurationPath.empty()) return;
    appendSwitchTimingDump(m_cachedSourceFrames * 2);
    if (m_fpSwitchDuration) {
        fclose(m_fpSwitchDuration);
        m_fpSwitchDuration = nullptr;
    }
    m_switchTimingDumped = true;
}

void NVEncFilterKfm::writeTelecine24DurationDump() {
    if (m_switchTimingDumped || m_switchDurationPath.empty() || !m_analyzer) {
        return;
    }
    FILE *fp = nullptr;
    if (_tfopen_s(&fp, m_switchDurationPath.c_str(), _T("wb")) != 0 || fp == nullptr) {
        AddMessage(RGY_LOG_WARN, _T("failed to open KFM duration dump file \"%s\".\n"), m_switchDurationPath.c_str());
        return;
    }
    for (const auto duration60 : m_telecine24OutputDurations) {
        fprintf(fp, "%d\n", std::max(1, duration60));
    }
    fclose(fp);
    m_switchTimingDumped = true;
    AddMessage(RGY_LOG_DEBUG, _T("wrote KFM duration dump file \"%s\".\n"), m_switchDurationPath.c_str());
}

void NVEncFilterKfm::writeFrameInfoDump(const char *stage, const RGYFrameInfo *frame, const RGYKFM::KFMResult *result) {
    if (!m_fpFrameInfo || !stage || !frame) {
        return;
    }
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    const auto timebase = (prm && prm->timebase.is_valid()) ? prm->timebase.qdouble() : 0.0;
    const auto timeMs = (frame->timestamp >= 0 && timebase > 0.0) ? (double)frame->timestamp * timebase * 1000.0 : -1.0;
    const auto durationMs = (frame->duration >= 0 && timebase > 0.0) ? (double)frame->duration * timebase * 1000.0 : -1.0;
    const auto *r = result ? result : (m_hasLastAnalyzeResult ? &m_lastAnalyzeResult : nullptr);
    fprintf(m_fpFrameInfo, "%s\t%d\t%d\t%lld\t%lld\t%.6lf\t%.6lf\t%d\t%d\t%d\t%d\t%d",
        stage,
        m_timecodeFrameIndex,
        frame->inputFrameId,
        (long long)frame->timestamp,
        (long long)frame->duration,
        timeMs,
        durationMs,
        frame->width,
        frame->height,
        (int)frame->csp,
        (int)frame->picstruct,
        (int)frame->flags);
    if (r) {
        fprintf(m_fpFrameInfo, "\t%d\t%d\t%.6f\t%.6f\t%.6f",
            r->pattern, r->is60p, r->score, r->cost, r->reliability);
    } else {
        fprintf(m_fpFrameInfo, "\t-1\t0\t0.000000\t0.000000\t0.000000");
    }
    auto switchData = std::find_if(frame->dataList.begin(), frame->dataList.end(), [](const std::shared_ptr<RGYFrameData>& data) {
        return data && data->dataType() == RGY_FRAME_DATA_KFM_SWITCH;
    });
    if (switchData != frame->dataList.end()) {
        const auto kfm = std::dynamic_pointer_cast<RGYFrameDataKfmSwitch>(*switchData);
        fprintf(m_fpFrameInfo, "\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.6f\n",
            kfm->n60(), kfm->n24(), kfm->baseType(), kfm->sourceStart(), kfm->numSourceFrames(),
            kfm->duration60(), kfm->duration120(), kfm->pattern(), kfm->cost());
    } else {
        fprintf(m_fpFrameInfo, "\t-1\t-1\t-1\t-1\t0\t0\t0\t-1\t0.000000\n");
    }
    fflush(m_fpFrameInfo);
}

void NVEncFilterKfm::writeContainsCombeDump(const char *stage, const KfmSwitchTiming& timing, uint32_t containsCombeCount, bool durationApplied, const RGYKFM::KFMResult *result) {
    if (!m_fpContainsCombe || !stage) {
        return;
    }
    fprintf(m_fpContainsCombe, "%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%u\t%d\t%d\t%.6f\n",
        stage,
        m_timecodeFrameIndex,
        timing.start60,
        timing.frame24Index,
        timing.baseType,
        timing.sourceStart,
        timing.numSourceFrames,
        timing.duration60,
        timing.duration120,
        containsCombeCount,
        durationApplied ? 1 : 0,
        result ? result->pattern : -1,
        result ? result->cost : 0.0f);
    fflush(m_fpContainsCombe);
}

void NVEncFilterKfm::attachSwitchFrameData(RGYFrameInfo *frame, const KfmSwitchTiming& timing, const RGYKFM::KFMResult *result) const {
    if (!frame) {
        return;
    }
    frame->dataList.erase(std::remove_if(frame->dataList.begin(), frame->dataList.end(), [](const std::shared_ptr<RGYFrameData>& data) {
        return data && data->dataType() == RGY_FRAME_DATA_KFM_SWITCH;
    }), frame->dataList.end());
    frame->dataList.push_back(std::make_shared<RGYFrameDataKfmSwitch>(
        timing.start60, timing.frame24Index, timing.baseType, timing.sourceStart, timing.numSourceFrames,
        timing.duration60, timing.duration120, result ? result->pattern : -1, result ? result->cost : 0.0f));
}

int NVEncFilterKfm::telecine24FrameCount(bool drain) const {
    if (m_analyzerOutputResults.empty()) {
        return 0;
    }
    const int analyzedFrames = (int)m_analyzerOutputResults.size() * 4;
    const int totalFields = m_cachedSourceFrames * 2;
    // 出力済みフレームのsourceはtrim済みなので、先頭から再検査しない。
    int readyFrames = std::min(m_nextTelecine24Frame, analyzedFrames);
    for (int frame24Index = readyFrames; frame24Index < analyzedFrames; frame24Index++) {
        const auto& result = m_analyzerOutputResults[frame24Index / 4];
        RGYKFM::Frame24Info info;
        try {
            info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
        } catch (...) {
            break;
        }
        const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
        if (totalFields > 0 && firstField >= totalFields) {
            break;
        }
        if (drain) {
            readyFrames++;
            continue;
        }
        const int lastField = firstField + info.numFields - 1;
        const int firstSource = (firstField & ~1) >> 1;
        const int lastSource = std::max(firstSource, lastField >> 1);
        const auto *first = firstSource < 0 ? findSourceByIndex(firstSource) : findSourceByIndexExact(firstSource);
        const auto *last = lastSource < 0 ? findSourceByIndex(lastSource) : findSourceByIndexExact(lastSource);
        if (!first || !last) {
            break;
        }
        readyFrames++;
    }
    return readyFrames;
}

void NVEncFilterKfm::invalidateStaticFlagCache() {
    m_staticFlagCacheValid = false;
    m_staticFlagCacheEvent = RGYCudaEvent();
}

RGY_ERR NVEncFilterKfm::clearStaticFlag(cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    invalidateStaticFlagCache();
    if (!m_staticFlag) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto planes = RGY_CSP_PLANES[m_staticFlag->frame.csp];
    RGYCudaEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        auto plane = getPlane(&m_staticFlag->frame, (RGY_PLANE)iplane);
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
        auto sts = kfmWaitEvents(stream, waitHere);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_zero_plane(&plane, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_zero (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::analyzeStaticFlag(int sourceIndex, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!m_staticFlag) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto *cur = findSourceByIndex(sourceIndex);
    if (!cur || !cur->frame || !cur->frame->frame.ptr[0] || !cur->paddedFrame || !cur->paddedFrame->frame.ptr[0]) {
        return clearStaticFlag(stream, wait_events, event);
    }
    for (auto& frame : m_staticWorkFrames) {
        if (!frame
            || frame->frame.width != m_staticFlag->frame.width
            || frame->frame.height != m_staticFlag->frame.height
            || frame->frame.csp != m_staticFlag->frame.csp) {
            frame = std::make_unique<CUFrameBuf>(m_staticFlag->frame);
            frame->releasePtr();
            const auto sts = frame->alloc();
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM static work frame: %s.\n"), get_err_mes(sts));
                return RGY_ERR_MEMORY_ALLOC;
            }
        }
    }

    const RGYFrameInfo *staticSources[7];
    std::array<int, 3> cacheKey = { sourceIndex, 0, 0 };
    std::vector<RGYCudaEvent> sourceWaitEvents = wait_events;
    for (int offset = -3; offset <= 3; offset++) {
        const auto *src = findSourceByIndex(sourceIndex + offset);
        if (!src || !src->frame || !src->frame->frame.ptr[0]) {
            return clearStaticFlag(stream, wait_events, event);
        }
        staticSources[offset + 3] = &src->frame->frame;
        if (offset == -3) cacheKey[1] = src->sourceIndex;
        if (offset == 3) cacheKey[2] = src->sourceIndex;
        if (src->event.valid()) {
            sourceWaitEvents.push_back(src->event);
        }
    }
    if (m_staticFlagCacheValid && m_staticFlagCacheKey == cacheKey) {
        if (event) *event = m_staticFlagCacheEvent;
        return RGY_ERR_NONE;
    }
    // 途中で失敗した場合は上書き中の結果を再利用しない。
    invalidateStaticFlagCache();
    if (cur->paddedEvent.valid()) {
        sourceWaitEvents.push_back(cur->paddedEvent);
    }

    const auto planes = RGY_CSP_PLANES[m_staticFlag->frame.csp];
    if (m_staticFlag->frame.csp == RGY_CSP_YV12) {
        auto sts = kfmWaitEvents(stream, sourceWaitEvents);
        if (sts != RGY_ERR_NONE) return sts;
        sts = run_kfm_static_420(&m_staticFlag->frame, staticSources, m_stageDumpDir.empty(), stream);
        if (sts != RGY_ERR_UNSUPPORTED) {
            if (sts != RGY_ERR_NONE) return sts;
            sts = kfmRecordEvent(stream, &m_staticFlagCacheEvent);
            if (sts != RGY_ERR_NONE) return sts;
            m_staticFlagCacheKey = cacheKey;
            m_staticFlagCacheValid = true;
            if (event) *event = m_staticFlagCacheEvent;
            return RGY_ERR_NONE;
        }
    }
    const auto runCalcCombe = [&](RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const std::vector<RGYCudaEvent>& waits, RGYCudaEvent *outEvent) -> RGY_ERR {
        RGYCudaEvent prevEvent;
        for (int iplane = 0; iplane < planes; iplane++) {
            auto dst = getPlane(dstFrame, (RGY_PLANE)iplane);
            auto src = getPlane(srcFrame, (RGY_PLANE)iplane);
            const int srcYOffset = (src.height - dst.height) >> 1;
            if (src.width != dst.width || src.height != dst.height + srcYOffset * 2 || srcYOffset < 2) {
                AddMessage(RGY_LOG_ERROR, _T("invalid KFM static padded source plane size (plane %d, dst %dx%d, src %dx%d, offset %d).\n"),
                    iplane, dst.width, dst.height, src.width, src.height, srcYOffset);
                return RGY_ERR_INVALID_PARAM;
            }
            const int width4 = dst.width >> 2;
            if (width4 <= 0 || (dst.width & 3) != 0) {
                return RGY_ERR_INVALID_PARAM;
            }
            const auto waitHere = (iplane == 0)
                ? waits
                : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
            auto sts = kfmWaitEvents(stream, waitHere);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            sts = run_kfm_static_calc_combe_plane(&dst, &src, srcYOffset, stream);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_calc_combe (plane %d): %s.\n"), iplane, get_err_mes(sts));
                return sts;
            }
            sts = kfmRecordEvent(stream, &prevEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (outEvent && prevEvent.valid()) {
            *outEvent = prevEvent;
        }
        return RGY_ERR_NONE;
    };
    const auto runTemporalMinDiff3 = [&](RGYFrameInfo *dstFrame, int centerIndex, const std::vector<RGYCudaEvent>& waits, RGYCudaEvent *outEvent) -> RGY_ERR {
        std::array<const KfmCachedSource *, 7> src = {};
        for (int i = 0; i < (int)src.size(); i++) {
            src[i] = findSourceByIndex(centerIndex + i - 3);
            if (!src[i] || !src[i]->frame || !src[i]->frame->frame.ptr[0]) {
                return RGY_ERR_MORE_DATA;
            }
        }
        RGYCudaEvent prevEvent;
        for (int iplane = 0; iplane < planes; iplane++) {
            auto dst = getPlane(dstFrame, (RGY_PLANE)iplane);
            auto src0 = getPlane(&src[0]->frame->frame, (RGY_PLANE)iplane);
            auto src1 = getPlane(&src[1]->frame->frame, (RGY_PLANE)iplane);
            auto src2 = getPlane(&src[2]->frame->frame, (RGY_PLANE)iplane);
            auto src3 = getPlane(&src[3]->frame->frame, (RGY_PLANE)iplane);
            auto src4 = getPlane(&src[4]->frame->frame, (RGY_PLANE)iplane);
            auto src5 = getPlane(&src[5]->frame->frame, (RGY_PLANE)iplane);
            auto src6 = getPlane(&src[6]->frame->frame, (RGY_PLANE)iplane);
            const int width4 = dst.width >> 2;
            if (width4 <= 0 || (dst.width & 3) != 0
                || src0.width != dst.width || src1.width != dst.width || src2.width != dst.width
                || src3.width != dst.width || src4.width != dst.width || src5.width != dst.width || src6.width != dst.width
                || src0.height != dst.height || src1.height != dst.height || src2.height != dst.height
                || src3.height != dst.height || src4.height != dst.height || src5.height != dst.height || src6.height != dst.height) {
                AddMessage(RGY_LOG_ERROR, _T("invalid KFM temporal min-diff source plane size (plane %d).\n"), iplane);
                return RGY_ERR_INVALID_PARAM;
            }
            const auto waitHere = (iplane == 0)
                ? waits
                : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
            auto sts = kfmWaitEvents(stream, waitHere);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            sts = run_kfm_temporal_min_diff5_3_plane(&dst, &src0, &src1, &src2, &src3, &src4, &src5, &src6, stream);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_temporal_min_diff5_3 (plane %d): %s.\n"), iplane, get_err_mes(sts));
                return sts;
            }
            sts = kfmRecordEvent(stream, &prevEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (outEvent && prevEvent.valid()) {
            *outEvent = prevEvent;
        }
        return RGY_ERR_NONE;
    };
    const auto runMergeUV = [&](RGYFrameInfo *frame, const std::vector<RGYCudaEvent>& waits, RGYCudaEvent *outEvent) -> RGY_ERR {
        if (planes < 3) {
            if (outEvent && !waits.empty()) {
                *outEvent = waits.back();
            }
            return RGY_ERR_NONE;
        }
        auto y = getPlane(frame, RGY_PLANE_Y);
        auto u = getPlane(frame, RGY_PLANE_U);
        auto v = getPlane(frame, RGY_PLANE_V);
        auto sts = kfmWaitEvents(stream, waits);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_merge_uv_coefs_plane(&y, &u, &v, 1, 1, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_merge_uv_coefs: %s.\n"), get_err_mes(sts));
            return sts;
        }
        return kfmRecordEvent(stream, outEvent);
    };
    const auto runExtend = [&](RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const std::vector<RGYCudaEvent>& waits, RGYCudaEvent *outEvent) -> RGY_ERR {
        auto dst = getPlane(dstFrame, RGY_PLANE_Y);
        auto src = getPlane(srcFrame, RGY_PLANE_Y);
        const int width4 = dst.width >> 2;
        if (width4 <= 0 || (dst.width & 3) != 0) {
            return RGY_ERR_INVALID_PARAM;
        }
        auto sts = kfmWaitEvents(stream, waits);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_extend_coefs_plane(&dst, &src, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_extend_coefs: %s.\n"), get_err_mes(sts));
            return sts;
        }
        return kfmRecordEvent(stream, outEvent);
    };

    RGYCudaEvent combEvent;
    auto sts = runCalcCombe(&m_staticWorkFrames[0]->frame, &cur->paddedFrame->frame, sourceWaitEvents, &combEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    auto phaseWait = (combEvent.valid()) ? std::vector<RGYCudaEvent>{ combEvent } : std::vector<RGYCudaEvent>();
    RGYCudaEvent mergeUvEvent;
    sts = runMergeUV(&m_staticWorkFrames[0]->frame, phaseWait, &mergeUvEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    phaseWait = (mergeUvEvent.valid()) ? std::vector<RGYCudaEvent>{ mergeUvEvent } : phaseWait;
    RGYCudaEvent flagcEvent;
    sts = runExtend(&m_staticFlag->frame, &m_staticWorkFrames[0]->frame, phaseWait, &flagcEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    RGYCudaEvent prevEvent;
    sts = runTemporalMinDiff3(&m_staticWorkFrames[4]->frame, sourceIndex, sourceWaitEvents, &prevEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    phaseWait = (prevEvent.valid()) ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>();
    RGYCudaEvent temporalMergeUvEvent;
    sts = runMergeUV(&m_staticWorkFrames[4]->frame, phaseWait, &temporalMergeUvEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    phaseWait = (temporalMergeUvEvent.valid()) ? std::vector<RGYCudaEvent>{ temporalMergeUvEvent } : phaseWait;
    RGYCudaEvent flagdEvent;
    sts = runExtend(&m_staticWorkFrames[0]->frame, &m_staticWorkFrames[4]->frame, phaseWait, &flagdEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    auto flagcY = getPlane(&m_staticFlag->frame, RGY_PLANE_Y);
    auto flagdY = getPlane(&m_staticWorkFrames[0]->frame, RGY_PLANE_Y);
    std::vector<RGYCudaEvent> andWaitEvents;
    if (flagcEvent.valid()) {
        andWaitEvents.push_back(flagcEvent);
    }
    if (flagdEvent.valid()) {
        andWaitEvents.push_back(flagdEvent);
    }
    sts = kfmWaitEvents(stream, andWaitEvents);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    RGYCudaEvent andEvent;
    sts = run_kfm_and_coefs_plane(&flagcY, &flagdY, 1.0f / 30.0f, 1.0f / 15.0f, stream);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_and_coefs: %s.\n"), get_err_mes(sts));
        return sts;
    }
    sts = kfmRecordEvent(stream, &andEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    if (planes >= 3) {
        auto flagU = getPlane(&m_staticFlag->frame, RGY_PLANE_U);
        auto flagV = getPlane(&m_staticFlag->frame, RGY_PLANE_V);
        auto applyWait = (andEvent.valid()) ? std::vector<RGYCudaEvent>{ andEvent } : std::vector<RGYCudaEvent>();
        sts = kfmWaitEvents(stream, applyWait);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_apply_uv_coefs_420_plane(&flagU, &flagV, &flagcY, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_apply_uv_coefs_420: %s.\n"), get_err_mes(sts));
            return sts;
        }
        RGYCudaEvent applyEvent;
        sts = kfmRecordEvent(stream, &applyEvent);
        if (sts != RGY_ERR_NONE) return sts;
        m_staticFlagCacheKey = cacheKey;
        m_staticFlagCacheEvent = applyEvent;
        m_staticFlagCacheValid = true;
        if (event) *event = applyEvent;
        return RGY_ERR_NONE;
    }
    m_staticFlagCacheKey = cacheKey;
    m_staticFlagCacheEvent = andEvent;
    m_staticFlagCacheValid = true;
    if (event && andEvent.valid()) {
        *event = andEvent;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::mergeStatic(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeint60Frame, const RGYFrameInfo *pSourceFrame,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pOutputFrame || !pDeint60Frame || !pSourceFrame || !m_staticFlag) {
        return RGY_ERR_INVALID_CALL;
    }

    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    RGYCudaEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        auto src60 = getPlane(pDeint60Frame, (RGY_PLANE)iplane);
        auto src30 = getPlane(pSourceFrame, (RGY_PLANE)iplane);
        // 4:2:0の静止判定はUV共通なのでVにもUの判定結果を使う。
        const auto plane = pOutputFrame->csp == RGY_CSP_YV12 && iplane == (int)RGY_PLANE_V ? RGY_PLANE_U : (RGY_PLANE)iplane;
        auto flag = getPlane(&m_staticFlag->frame, plane);
        const int width4 = dst.width >> 2;
        if (width4 <= 0 || (dst.width & 3) != 0) {
            AddMessage(RGY_LOG_ERROR, _T("KFM mode=60 requires plane width to be multiple of 4 (plane %d, width %d).\n"), iplane, dst.width);
            return RGY_ERR_INVALID_PARAM;
        }
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
        auto sts = kfmWaitEvents(stream, waitHere);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_merge_static_plane(&dst, &src60, &src30, &flag, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_merge_static (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, pDeint60Frame);
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::renderTelecine24(RGYFrameInfo *pOutputFrame, int frame24Index, bool drain,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event, const RGYFrameInfo *super) {
    if (!pOutputFrame || !m_analyzer) {
        return RGY_ERR_INVALID_CALL;
    }
    if (frame24Index < 0 || m_analyzerOutputResults.empty()
        || (!drain && frame24Index / 4 >= (int)m_analyzerOutputResults.size())
        || (drain && frame24Index / 4 > (int)m_analyzerOutputResults.size())) {
        return RGY_ERR_MORE_DATA;
    }
    const auto& result = m_analyzerOutputResults[clamp(frame24Index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
    RGYKFM::Frame24Info info;
    try {
        info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
    } catch (const std::exception& e) {
        AddMessage(RGY_LOG_ERROR, _T("failed to resolve KFM 24p frame %d: %s.\n"), frame24Index, char_to_tstring(e.what()).c_str());
        return RGY_ERR_INVALID_CALL;
    }
    const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
    const int firstSource = (firstField & ~1) >> 1;
    const int paritySourceIndex = (frame24Index / 4) * 5;
    const auto *paritySource = (drain || paritySourceIndex < 0) ? findSourceByIndex(paritySourceIndex) : findSourceByIndexExact(paritySourceIndex);
    if (!paritySource || !paritySource->frame || !paritySource->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }
    std::array<const KfmCachedSource *, 3> src = {};
    for (int i = 0; i < (int)src.size(); i++) {
        const int sourceIndex = firstSource + i;
        src[i] = (drain || sourceIndex < 0) ? findSourceByIndex(sourceIndex) : findSourceByIndexExact(sourceIndex);
        if (!src[i] || !src[i]->paddedFrame || !src[i]->paddedFrame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
    }

    std::vector<RGYCudaEvent> sourceWaitEvents = wait_events;
    for (const auto *s : src) {
        if (s->paddedEvent.valid()) {
            sourceWaitEvents.push_back(s->paddedEvent);
        }
    }

    RGYCudaEvent prevEvent;
    if (super) {
        const RGYFrameInfo *frames[] = { &src[0]->paddedFrame->frame, &src[1]->paddedFrame->frame, &src[2]->paddedFrame->frame };
        auto sts = kfmWaitEvents(stream, sourceWaitEvents);
        if (sts != RGY_ERR_NONE) return sts;
        sts = run_kfm_weave_remove_420(pOutputFrame, super, frames, firstField, info.numFields,
            kfmFrameParity(&paritySource->frame->frame), kfmFrameParity(&src[0]->frame->frame),
            KFM_REMOVE_COMBE_THRESH_Y, KFM_REMOVE_COMBE_THRESH_C, stream);
        if (sts != RGY_ERR_NONE) return sts;
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) return sts;
    } else {
        const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
        for (int iplane = 0; iplane < planes; iplane++) {
            auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
            auto src0 = getPlane(&src[0]->paddedFrame->frame, (RGY_PLANE)iplane);
            auto src1 = getPlane(&src[1]->paddedFrame->frame, (RGY_PLANE)iplane);
            auto src2 = getPlane(&src[2]->paddedFrame->frame, (RGY_PLANE)iplane);
            const int srcYOffset = (src0.height - dst.height) >> 1;
            if (src0.width != dst.width || src1.width != dst.width || src2.width != dst.width
                || src0.height != src1.height || src0.height != src2.height
                || src0.height != dst.height + srcYOffset * 2 || srcYOffset < 0) {
                AddMessage(RGY_LOG_ERROR, _T("invalid KFM 24p padded source plane size (plane %d, dst %dx%d, src %dx%d/%dx%d/%dx%d, offset %d).\n"),
                    iplane, dst.width, dst.height, src0.width, src0.height, src1.width, src1.height, src2.width, src2.height, srcYOffset);
                return RGY_ERR_INVALID_PARAM;
            }
            const auto waitHere = (iplane == 0)
                ? sourceWaitEvents
                : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
            auto sts = kfmWaitEvents(stream, waitHere);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            sts = run_kfm_telecine_weave_plane(&dst, &src0, &src1, &src2, srcYOffset,
                firstField, info.numFields, kfmFrameParity(&paritySource->frame->frame), stream);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_telecine_weave (plane %d): %s.\n"), iplane, get_err_mes(sts));
                return sts;
            }
            sts = kfmRecordEvent(stream, &prevEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
    }
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, &src[0]->frame->frame);
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    const auto sourceDuration = sourceFrameDuration(src[0]);
    pOutputFrame->duration = std::max<int64_t>(1, (sourceDuration * 5 + 2) / 4);
    if (m_nextTelecine24Frame == frame24Index) {
        pOutputFrame->timestamp = m_nextTelecine24Pts;
    }
    KfmSwitchTiming timing;
    timing.start60 = firstField;
    timing.start120 = firstField * 2;
    timing.sourceIndex = src[0]->sourceIndex;
    timing.frame24Index = frame24Index;
    timing.baseType = KFM_FRAME_24;
    timing.sourceStart = firstSource;
    timing.numSourceFrames = 3;
    const int totalFields = m_cachedSourceFrames * 2;
    const int availableFields = (totalFields > firstField) ? std::min(info.numFields, totalFields - firstField) : info.numFields;
    timing.duration60 = std::max(1, availableFields);
    timing.duration120 = timing.duration60 * 2;
    timing.isFrame24 = true;
    timing.isFrame60 = false;
    attachSwitchFrameData(pOutputFrame, timing, &result);
    writeFrameInfoDump("deint24", pOutputFrame, &result);
    const auto dumpSts = dumpStageFrame("deint24", pOutputFrame, frame24Index, stream,
        (prevEvent.valid()) ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::renderDoubleWeaveFrame(RGYFrameInfo *pOutputFrame, int firstField, int fieldCount, bool drain,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pOutputFrame || firstField < 0 || fieldCount <= 0 || fieldCount > 6) {
        return RGY_ERR_INVALID_CALL;
    }

    const int fieldBase = firstField & ~1;
    const int firstSource = fieldBase >> 1;
    const int lastField = firstField + fieldCount - 1;
    const int lastSourceOffset = std::max(0, ((lastField & ~1) - fieldBase) >> 1);

    auto sourceAt = [this, drain](const int sourceIndex) -> const KfmCachedSource * {
        return drain ? findSourceByIndex(sourceIndex) : findSourceByIndexExact(sourceIndex);
    };

    std::array<const KfmCachedSource *, 3> src = {};
    for (int i = 0; i < (int)src.size(); i++) {
        const int sourceIndex = firstSource + std::min(i, lastSourceOffset);
        src[i] = sourceAt(sourceIndex);
        if (!src[i] || !src[i]->paddedFrame || !src[i]->paddedFrame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
    }

    std::vector<RGYCudaEvent> sourceWaitEvents = wait_events;
    for (const auto *s : src) {
        if (s->paddedEvent.valid()) {
            sourceWaitEvents.push_back(s->paddedEvent);
        }
    }

    RGYCudaEvent prevEvent;
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        auto src0 = getPlane(&src[0]->paddedFrame->frame, (RGY_PLANE)iplane);
        auto src1 = getPlane(&src[1]->paddedFrame->frame, (RGY_PLANE)iplane);
        auto src2 = getPlane(&src[2]->paddedFrame->frame, (RGY_PLANE)iplane);
        const int srcYOffset = (src0.height - dst.height) >> 1;
        if (src0.width != dst.width || src1.width != dst.width || src2.width != dst.width
            || src0.height != src1.height || src0.height != src2.height
            || src0.height != dst.height + srcYOffset * 2 || srcYOffset < 0) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF24 DoubleWeave padded source plane size (plane %d, dst %dx%d, src %dx%d/%dx%d/%dx%d, offset %d).\n"),
                iplane, dst.width, dst.height, src0.width, src0.height, src1.width, src1.height, src2.width, src2.height, srcYOffset);
            return RGY_ERR_INVALID_PARAM;
        }
        const auto waitHere = (iplane == 0)
            ? sourceWaitEvents
            : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
        auto sts = kfmWaitEvents(stream, waitHere);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_telecine_weave_plane(&dst, &src0, &src1, &src2, srcYOffset,
            firstField, fieldCount, kfmFrameParity(&src[0]->frame->frame), stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_telecine_weave (UCF24 DoubleWeave, plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, &src[0]->frame->frame);
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    KfmSwitchTiming timing;
    timing.start60 = firstField;
    timing.start120 = firstField * 2;
    timing.sourceIndex = firstSource;
    timing.frame24Index = firstField;
    timing.baseType = KFM_FRAME_UCF;
    timing.sourceStart = firstSource;
    timing.numSourceFrames = lastSourceOffset + 1;
    timing.duration60 = fieldCount;
    timing.duration120 = fieldCount * 2;
    timing.isFrame24 = false;
    timing.isFrame60 = false;
    attachSwitchFrameData(pOutputFrame, timing, nullptr);
    writeFrameInfoDump("ucf24-dweave", pOutputFrame);
    const auto dumpSts = dumpStageFrame("ucf24-dweave", pOutputFrame, firstField, stream,
        (prevEvent.valid()) ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::renderCleanSuperFields(RGYFrameInfo *pOutputFrame, int firstSuperField, int lastSuperField, int propSourceIndex, int outputFrameId, bool drain,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pOutputFrame) {
        return RGY_ERR_INVALID_CALL;
    }
    if (firstSuperField > lastSuperField) {
        return RGY_ERR_INVALID_PARAM;
    }

    const bool interleavedUV = kfmCspHasInterleavedUV(pOutputFrame->csp);
    const int targetPlanes = (RGY_CSP_PLANES[pOutputFrame->csp] >= 3) ? 3 : (interleavedUV ? 3 : 1);
    RGYCudaEvent prevEvent;

    auto sourceAt = [this, drain](const int sourceIndex) -> const KfmCachedSource * {
        return (drain || sourceIndex < 0) ? findSourceByIndex(sourceIndex) : findSourceByIndexExact(sourceIndex);
    };

    auto renderRawSuper = [&](const int bufIndex, const int sourceIndex, const RGY_PLANE plane, const int pixelStep, const int pixelOffset,
                              const int rawPitch, const int gridWidth, const int gridHeight,
                              const std::vector<RGYCudaEvent>& baseWaitEvents, RGYCudaEvent *rawEvent) -> RGY_ERR {
        const auto *src0 = sourceAt(sourceIndex);
        const auto *src1 = sourceAt(sourceIndex + 1);
        if (!src0 || !src0->frame || !src0->frame->frame.ptr[0]
            || !src1 || !src1->frame || !src1->frame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
        auto src0Plane = getPlane(&src0->frame->frame, plane);
        auto src1Plane = getPlane(&src1->frame->frame, plane);
        if (!src0Plane.ptr[0] || !src1Plane.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
        if (src0Plane.width != src1Plane.width || src0Plane.height != src1Plane.height) {
            return RGY_ERR_INVALID_CALL;
        }
        const int srcLogicalWidth = src0Plane.width / pixelStep;
        const int srcGridWidth = srcLogicalWidth >> 2;
        const int srcGridHeight = src0Plane.height >> 2;
        if (srcLogicalWidth <= 0 || (srcLogicalWidth & 3) != 0 || srcGridWidth != gridWidth || srcGridHeight != gridHeight) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM telecine-super raw source size (source %d, plane %d, logical %dx%d, grid %dx%d, expected %dx%d).\n"),
                sourceIndex, (int)plane, srcLogicalWidth, src0Plane.height, srcGridWidth, srcGridHeight, gridWidth, gridHeight);
            return RGY_ERR_INVALID_PARAM;
        }

        const size_t rawBytes = (size_t)rawPitch * gridHeight * 2;
        if (!m_telecineSuperRaw[bufIndex] || m_telecineSuperRaw[bufIndex]->nSize < rawBytes) {
            auto raw = std::make_unique<CUMemBuf>(rawBytes, "KFM telecine super raw");
            const auto allocSts = raw->alloc();
            if (allocSts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM telecine-super raw buffer %d: %s.\n"), bufIndex, get_err_mes(allocSts));
                return allocSts;
            }
            m_telecineSuperRaw[bufIndex] = std::move(raw);
        }

        std::vector<RGYCudaEvent> clearWaitEvents = baseWaitEvents;
        if (src0->event.valid()) {
            clearWaitEvents.push_back(src0->event);
        }
        if (src1->event.valid()) {
            clearWaitEvents.push_back(src1->event);
        }

        auto sts = kfmWaitEvents(stream, clearWaitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = err_to_rgy(cudaMemsetAsync(m_telecineSuperRaw[bufIndex]->ptr, 0, rawBytes, stream));
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to clear KFM telecine-super raw buffer %d: %s.\n"), bufIndex, get_err_mes(sts));
            return sts;
        }
        RGYCudaEvent clearEvent;
        sts = kfmRecordEvent(stream, &clearEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }

        sts = kfmWaitEvents(stream, { clearEvent });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_analyze_plane((uint8_t *)m_telecineSuperRaw[bufIndex]->ptr, rawPitch,
            &src0Plane, &src1Plane, gridWidth, gridHeight, kfmFrameParity(&src0->frame->frame),
            pixelStep, pixelOffset, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_analyze (telecine-super raw, source %d): %s.\n"), sourceIndex, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, rawEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        return RGY_ERR_NONE;
    };

    auto getSuperSourcePlanes = [&](const int sourceIndex, const RGY_PLANE plane, const int pixelStep,
                                    const int gridWidth, const int gridHeight,
                                    RGYFrameInfo *src0Plane, RGYFrameInfo *src1Plane,
                                    const KfmCachedSource **src0, const KfmCachedSource **src1) -> RGY_ERR {
        *src0 = sourceAt(sourceIndex);
        *src1 = sourceAt(sourceIndex + 1);
        if (!*src0 || !(*src0)->frame || !(*src0)->frame->frame.ptr[0]
            || !*src1 || !(*src1)->frame || !(*src1)->frame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
        *src0Plane = getPlane(&(*src0)->frame->frame, plane);
        *src1Plane = getPlane(&(*src1)->frame->frame, plane);
        if (!src0Plane->ptr[0] || !src1Plane->ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
        if (src0Plane->width != src1Plane->width || src0Plane->height != src1Plane->height) {
            return RGY_ERR_INVALID_CALL;
        }
        const int srcLogicalWidth = src0Plane->width / pixelStep;
        const int srcGridWidth = srcLogicalWidth >> 2;
        const int srcGridHeight = src0Plane->height >> 2;
        if (srcLogicalWidth <= 0 || (srcLogicalWidth & 3) != 0 || srcGridWidth != gridWidth || srcGridHeight != gridHeight) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM telecine-super source size (source %d, plane %d, logical %dx%d, grid %dx%d, expected %dx%d).\n"),
                sourceIndex, (int)plane, srcLogicalWidth, src0Plane->height, srcGridWidth, srcGridHeight, gridWidth, gridHeight);
            return RGY_ERR_INVALID_PARAM;
        }
        return RGY_ERR_NONE;
    };

    auto renderCleanSuperFused = [&](const int prevSourceIndex, const int curSourceIndex, const RGY_PLANE plane, const int pixelStep, const int pixelOffset,
                                     RGYFrameInfo& dst, const int widthPairs, const int logicalHeight, const int field,
                                     const int cleanThresh, const int maxMode,
                                     const int dstStep, const int dstOffset,
                                     const std::vector<RGYCudaEvent>& baseWaitEvents, RGYCudaEvent *cleanEvent) -> RGY_ERR {
        RGYFrameInfo prevSrc0Plane, prevSrc1Plane, curSrc0Plane, curSrc1Plane;
        const KfmCachedSource *prevSrc0 = nullptr, *prevSrc1 = nullptr, *curSrc0 = nullptr, *curSrc1 = nullptr;
        auto sts = getSuperSourcePlanes(prevSourceIndex, plane, pixelStep, widthPairs, logicalHeight,
            &prevSrc0Plane, &prevSrc1Plane, &prevSrc0, &prevSrc1);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = getSuperSourcePlanes(curSourceIndex, plane, pixelStep, widthPairs, logicalHeight,
            &curSrc0Plane, &curSrc1Plane, &curSrc0, &curSrc1);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }

        std::vector<RGYCudaEvent> cleanWaitEvents = baseWaitEvents;
        for (const auto *src : { prevSrc0, prevSrc1, curSrc0, curSrc1 }) {
            if (src && src->event.valid()) {
                cleanWaitEvents.push_back(src->event);
            }
        }
        sts = kfmWaitEvents(stream, cleanWaitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_clean_super_direct_max_plane(&dst,
            &prevSrc0Plane, &prevSrc1Plane, kfmFrameParity(&prevSrc0->frame->frame),
            &curSrc0Plane, &curSrc1Plane, kfmFrameParity(&curSrc0->frame->frame),
            widthPairs, logicalHeight, field & 1, cleanThresh, maxMode,
            dstStep, dstOffset, pixelStep, pixelOffset, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_clean_super_direct_max (field %d, plane %d): %s.\n"), field, (int)plane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, cleanEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        return RGY_ERR_NONE;
    };

    const bool useFusedCleanSuper = kfmUseFusedCleanSuper();

    // 1～2フィールドの全入力が保存済みなら、3プレーンの合成を1回で済ませる。
    const auto cached = [&](int field) -> const KfmSourceSlot * {
        const int index = kfmFloorDiv2(field);
        const auto *cur = sourceAt(index);
        if (!cur || !cur->slot || !cur->slot->cleanReady() || cur->sourceIndex != index
            || cur->frame->frame.width != pOutputFrame->width * 2 || cur->frame->frame.height != pOutputFrame->height * 4) return nullptr;
        const auto *prev = sourceAt(index - 1);
        const auto *next = sourceAt(index + 1);
        return (prev && prev->sourceIndex == index - 1 && next && next->sourceIndex == index + 1) ? cur->slot.get() : nullptr;
    };
    const auto *first = useFusedCleanSuper && pOutputFrame->csp == RGY_CSP_YV12 && lastSuperField - firstSuperField <= 1
        ? cached(firstSuperField) : nullptr;
    const auto *last = first && firstSuperField != lastSuperField ? cached(lastSuperField) : first;
    if (first && last) {
        auto waits = wait_events;
        waits.push_back(first->cleanReady);
        if (first != last) waits.push_back(last->cleanReady);
        auto sts = kfmWaitEvents(stream, waits);
        if (sts != RGY_ERR_NONE) return sts;
        sts = run_kfm_clean_super_cached(pOutputFrame, first->clean,
            firstSuperField == lastSuperField ? nullptr : last->clean, firstSuperField & 1, stream);
        if (sts != RGY_ERR_NONE) return sts;
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) return sts;
    }
    const int remainingPlanes = first && last ? 0 : targetPlanes;
    for (int iplane = 0; iplane < remainingPlanes; iplane++) {
        const bool interleavedChroma = interleavedUV && iplane > 0;
        const auto plane = interleavedChroma ? RGY_PLANE_U : (RGY_PLANE)iplane;
        auto dst = getPlane(pOutputFrame, plane);
        if (!dst.ptr[0]) {
            continue;
        }
        const int dstStep = interleavedChroma ? 2 : 1;
        const int dstOffset = interleavedChroma ? iplane - 1 : 0;
        const int logicalWidth = dst.width / dstStep;
        const int logicalHeight = dst.height;
        const int widthPairs = logicalWidth >> 1;
        if (logicalWidth <= 0 || logicalHeight <= 0 || (logicalWidth & 1) != 0) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM telecine-super output plane size (plane %d, logical %dx%d).\n"),
                iplane, logicalWidth, logicalHeight);
            return RGY_ERR_INVALID_PARAM;
        }

        const int rawPitch = widthPairs * (int)sizeof(uchar2);
        const int gridHeight = logicalHeight;
        const int cleanThresh = (iplane > 0) ? KFM_CLEAN_THRESH_C : KFM_CLEAN_THRESH_Y;
        const int pixelStep = interleavedChroma ? 2 : 1;
        const int pixelOffset = interleavedChroma ? iplane - 1 : 0;
        bool firstWrite = true;
        for (int field = firstSuperField; field <= lastSuperField; field++) {
            const int curSourceIndex = kfmFloorDiv2(field);
            const int prevSourceIndex = kfmFloorDiv2(field - 1);
            std::vector<RGYCudaEvent> fieldWaitEvents = wait_events;
            if (prevEvent.valid()) {
                fieldWaitEvents.push_back(prevEvent);
            }

            RGYCudaEvent cleanEvent;
            auto sts = RGY_ERR_NONE;
            if (useFusedCleanSuper) {
                sts = renderCleanSuperFused(prevSourceIndex, curSourceIndex, plane, pixelStep, pixelOffset, dst,
                    widthPairs, logicalHeight, field, cleanThresh, firstWrite ? 0 : 1, dstStep, dstOffset, fieldWaitEvents, &cleanEvent);
            } else {
                RGYCudaEvent rawPrevEvent;
                sts = renderRawSuper(0, prevSourceIndex, plane, pixelStep, pixelOffset, rawPitch, widthPairs, gridHeight, fieldWaitEvents, &rawPrevEvent);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                RGYCudaEvent rawCurEvent;
                sts = renderRawSuper(1, curSourceIndex, plane, pixelStep, pixelOffset, rawPitch, widthPairs, gridHeight, fieldWaitEvents, &rawCurEvent);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }

                sts = kfmWaitEvents(stream, { rawPrevEvent, rawCurEvent });
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                sts = run_kfm_clean_separated_super_max_plane(&dst,
                    (const uint8_t *)m_telecineSuperRaw[0]->ptr,
                    (const uint8_t *)m_telecineSuperRaw[1]->ptr,
                    rawPitch,
                    widthPairs, logicalHeight,
                    field & 1,
                    cleanThresh,
                    firstWrite ? 0 : 1,
                    dstStep, dstOffset, stream);
                if (sts == RGY_ERR_NONE) {
                    sts = kfmRecordEvent(stream, &cleanEvent);
                }
            }
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at KFM clean super render (field %d, plane %d): %s.\n"), field, iplane, get_err_mes(sts));
                return sts;
            }
            prevEvent = cleanEvent;
            firstWrite = false;
        }
    }

    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    const auto *propSource = sourceAt(propSourceIndex);
    if (propSource && propSource->frame) {
        copyFramePropWithoutRes(pOutputFrame, &propSource->frame->frame);
    }
    pOutputFrame->inputFrameId = outputFrameId;
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::renderTelecineSuper24(RGYFrameInfo *pOutputFrame, int frame24Index, bool drain,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pOutputFrame || !m_analyzer) {
        return RGY_ERR_INVALID_CALL;
    }
    if (frame24Index < 0 || m_analyzerOutputResults.empty()
        || (!drain && frame24Index / 4 >= (int)m_analyzerOutputResults.size())
        || (drain && frame24Index / 4 > (int)m_analyzerOutputResults.size())) {
        return RGY_ERR_MORE_DATA;
    }
    const auto& result = m_analyzerOutputResults[clamp(frame24Index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
    RGYKFM::Frame24Info info;
    try {
        info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
    } catch (const std::exception& e) {
        AddMessage(RGY_LOG_ERROR, _T("failed to resolve KFM 24p super frame %d: %s.\n"), frame24Index, char_to_tstring(e.what()).c_str());
        return RGY_ERR_INVALID_CALL;
    }
    const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
    const int firstSource = (firstField & ~1) >> 1;
    const int lastField = firstField + info.numFields - 2;
    RGYCudaEvent superEvent;
    auto sts = renderCleanSuperFields(pOutputFrame, firstField, lastField, firstSource, frame24Index, drain, stream, wait_events, &superEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (event && superEvent.valid()) {
        *event = superEvent;
    }
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    writeFrameInfoDump("telecine-super", pOutputFrame, &result);
    const auto dumpSts = dumpStageFrame("telecine-super", pOutputFrame, frame24Index, stream,
        (superEvent.valid()) ? std::vector<RGYCudaEvent>{ superEvent } : std::vector<RGYCudaEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::renderSuper30(RGYFrameInfo *pOutputFrame, int frame30Index, bool drain,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pOutputFrame) {
        return RGY_ERR_INVALID_CALL;
    }
    RGYCudaEvent superEvent;
    const int field = frame30Index * 2;
    auto sts = renderCleanSuperFields(pOutputFrame, field, field, frame30Index, frame30Index, drain, stream, wait_events, &superEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (event && superEvent.valid()) {
        *event = superEvent;
    }
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    writeFrameInfoDump("super30", pOutputFrame);
    const auto dumpSts = dumpStageFrame("super30", pOutputFrame, frame30Index, stream,
        (superEvent.valid()) ? std::vector<RGYCudaEvent>{ superEvent } : std::vector<RGYCudaEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::getCachedCleanSuper(KfmCleanSuperMode mode, int frameIndex, RGYFrameInfo *pFallbackFrame, RGYFrameInfo **ppOutputFrame,
    bool drain, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pFallbackFrame || !ppOutputFrame) {
        return RGY_ERR_INVALID_CALL;
    }
    *ppOutputFrame = pFallbackFrame;
    const bool cacheEnabled = kfmUseCleanSuperCache() && m_stageDumpDir.empty() && m_fpFrameInfo == nullptr;
    if (!cacheEnabled) {
        return (mode == KFM_CLEAN_SUPER_24)
            ? renderTelecineSuper24(pFallbackFrame, frameIndex, drain, stream, wait_events, event)
            : renderSuper30(pFallbackFrame, frameIndex, drain, stream, wait_events, event);
    }

    KfmCleanSuperCacheKey key;
    key.mode = mode;
    key.frameIndex = frameIndex;
    key.width = pFallbackFrame->width;
    key.height = pFallbackFrame->height;
    key.csp = pFallbackFrame->csp;
    if (mode == KFM_CLEAN_SUPER_24) {
        if (!m_analyzer || frameIndex < 0 || m_analyzerOutputResults.empty()
            || (!drain && frameIndex / 4 >= (int)m_analyzerOutputResults.size())
            || (drain && frameIndex / 4 > (int)m_analyzerOutputResults.size())) {
            return RGY_ERR_MORE_DATA;
        }
        try {
            const auto& result = m_analyzerOutputResults[clamp(frameIndex / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
            const auto info = m_analyzer->patterns().getFrame24(result.pattern, frameIndex);
            key.firstField = info.cycleIndex * 10 + info.fieldStartIndex;
            key.lastField = key.firstField + info.numFields - 2;
            key.propSourceIndex = (key.firstField & ~1) >> 1;
        } catch (const std::exception& e) {
            AddMessage(RGY_LOG_ERROR, _T("failed to resolve KFM 24p clean-super cache key %d: %s.\n"), frameIndex, char_to_tstring(e.what()).c_str());
            return RGY_ERR_INVALID_CALL;
        }
    } else if (mode == KFM_CLEAN_SUPER_30) {
        key.firstField = frameIndex * 2;
        key.lastField = key.firstField;
        key.propSourceIndex = frameIndex;
    } else {
        return RGY_ERR_INVALID_PARAM;
    }

    for (auto& entry : m_cleanSuperCache) {
        if (entry.key == key && entry.frame) {
            entry.lastUsed = ++m_cleanSuperCacheGeneration;
            m_kfmProfile.cleanSuperCacheHits++;
            m_kfmProfile.cleanSuperCacheAvoidedFields += key.lastField - key.firstField + 1;
            *ppOutputFrame = &entry.frame->frame;
            if (event) {
                *event = entry.readyEvent;
            }
            return RGY_ERR_NONE;
        }
    }

    m_kfmProfile.cleanSuperCacheMisses++;
    KfmCleanSuperCacheEntry newEntry;
    newEntry.key = key;
    newEntry.frame = acquireKfmFrame(*pFallbackFrame, _T("clean super cache"));
    if (!newEntry.frame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM clean-super cache frame.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    auto sts = (mode == KFM_CLEAN_SUPER_24)
        ? renderTelecineSuper24(&newEntry.frame->frame, frameIndex, drain, stream, wait_events, &newEntry.readyEvent)
        : renderSuper30(&newEntry.frame->frame, frameIndex, drain, stream, wait_events, &newEntry.readyEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    newEntry.lastUsed = ++m_cleanSuperCacheGeneration;
    if (m_cleanSuperCache.size() >= KFM_CLEAN_SUPER_CACHE_SIZE) {
        const auto oldest = std::min_element(m_cleanSuperCache.begin(), m_cleanSuperCache.end(), [](const auto& a, const auto& b) {
            return a.lastUsed < b.lastUsed;
        });
        m_cleanSuperCache.erase(oldest);
    }
    m_cleanSuperCache.push_back(std::move(newEntry));
    auto& cached = m_cleanSuperCache.back();
    *ppOutputFrame = &cached.frame->frame;
    if (event) {
        *event = cached.readyEvent;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::removeCombeFields(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeintFrame, const RGYFrameInfo *pTelecineSuperFrame,
    int firstField, int fieldCount, int stageFrameIndex, const char *stageName,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pOutputFrame || !pDeintFrame || !pTelecineSuperFrame
        || fieldCount <= 0 || fieldCount > 6 || !stageName) {
        return RGY_ERR_INVALID_CALL;
    }
    const int fieldBase = firstField & ~1;
    const int firstSource = kfmFloorDiv2(fieldBase);
    const int lastField = firstField + fieldCount - 1;
    const int lastSourceOffset = std::max(0, ((lastField & ~1) - fieldBase) >> 1);
    const auto *paritySource = findSourceByIndex(firstSource);
    if (!paritySource || !paritySource->frame || !paritySource->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }
    std::array<const KfmCachedSource *, 3> teleSrc = {};
    for (int i = 0; i < (int)teleSrc.size(); i++) {
        const int sourceIndex = firstSource + std::min(i, lastSourceOffset);
        teleSrc[i] = findSourceByIndex(sourceIndex);
        if (!teleSrc[i] || !teleSrc[i]->paddedFrame || !teleSrc[i]->paddedFrame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
    }
    std::vector<RGYCudaEvent> sourceWaitEvents = wait_events;
    for (const auto *s : teleSrc) {
        if (s->paddedEvent.valid()) {
            sourceWaitEvents.push_back(s->paddedEvent);
        }
    }

    RGYCudaEvent prevEvent;
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        auto src = getPlane(pDeintFrame, (RGY_PLANE)iplane);
        auto combe = getPlane(pTelecineSuperFrame, (RGY_PLANE)iplane);
        auto telePlane0 = getPlane(&teleSrc[0]->paddedFrame->frame, (RGY_PLANE)iplane);
        auto telePlane1 = getPlane(&teleSrc[1]->paddedFrame->frame, (RGY_PLANE)iplane);
        auto telePlane2 = getPlane(&teleSrc[2]->paddedFrame->frame, (RGY_PLANE)iplane);
        const int teleSrcYOffset = (telePlane0.height - dst.height) >> 1;
        if (telePlane0.width != dst.width || telePlane1.width != dst.width || telePlane2.width != dst.width
            || telePlane0.height != telePlane1.height || telePlane0.height != telePlane2.height
            || telePlane0.height != dst.height + teleSrcYOffset * 2 || teleSrcYOffset < 0) {
            AddMessage(RGY_LOG_ERROR, _T("invalid padded source plane size (plane %d, dst %dx%d, src %dx%d/%dx%d/%dx%d, offset %d).\n"),
                iplane, dst.width, dst.height, telePlane0.width, telePlane0.height, telePlane1.width, telePlane1.height, telePlane2.width, telePlane2.height, teleSrcYOffset);
            return RGY_ERR_INVALID_PARAM;
        }
        const auto waitHere = (iplane == 0)
            ? sourceWaitEvents
            : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
        auto sts = kfmWaitEvents(stream, waitHere);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        const bool chroma = iplane > 0;
        const int threshold = (chroma ? KFM_REMOVE_COMBE_THRESH_C : KFM_REMOVE_COMBE_THRESH_Y) * kfmDepthScale(dst.csp);
        sts = run_kfm_remove_combe_binomial_plane(&dst, &src, &combe,
            &telePlane0, &telePlane1, &telePlane2,
            threshold,
            1, 0, 1, 0,
            teleSrcYOffset, firstField, fieldCount, kfmFrameParity(&paritySource->frame->frame), stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_remove_combe_binomial (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, pDeintFrame);
    pOutputFrame->dataList = pDeintFrame->dataList;
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    writeFrameInfoDump(stageName, pOutputFrame);
    const auto dumpSts = dumpStageFrame(stageName, pOutputFrame, stageFrameIndex, stream,
        (prevEvent.valid()) ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::removeCombe24(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeint24Frame, const RGYFrameInfo *pTelecineSuperFrame, int frame24Index,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pOutputFrame || !pDeint24Frame || !pTelecineSuperFrame || !m_analyzer) {
        return RGY_ERR_INVALID_CALL;
    }
    if (frame24Index < 0 || m_analyzerOutputResults.empty()
        || frame24Index / 4 > (int)m_analyzerOutputResults.size()) {
        return RGY_ERR_MORE_DATA;
    }
    const auto& result = m_analyzerOutputResults[clamp(frame24Index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
    RGYKFM::Frame24Info info;
    try {
        info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
    } catch (const std::exception& e) {
        AddMessage(RGY_LOG_ERROR, _T("failed to resolve KFM 24p frame %d: %s.\n"), frame24Index, char_to_tstring(e.what()).c_str());
        return RGY_ERR_INVALID_CALL;
    }
    const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
    return removeCombeFields(pOutputFrame, pDeint24Frame, pTelecineSuperFrame,
        firstField, info.numFields, frame24Index, "remove-combe", stream, wait_events, event);
}

RGY_ERR NVEncFilterKfm::patchCombe(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pBaseFrame, const RGYFrameInfo *pPatchFrame, const RGYFrameInfo *pMaskFrame,
    int frameIndex, const char *stageName, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pOutputFrame || !pBaseFrame || !pPatchFrame || !pMaskFrame) {
        return RGY_ERR_INVALID_CALL;
    }
    RGYCudaEvent prevEvent;
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        auto base = getPlane(pBaseFrame, (RGY_PLANE)iplane);
        auto patch = getPlane(pPatchFrame, (RGY_PLANE)iplane);
        auto mask = getPlane(pMaskFrame, (RGY_PLANE)iplane);
        if (dst.width != base.width || dst.height != base.height
            || dst.width != patch.width || dst.height != patch.height
            || dst.width != mask.width || dst.height != mask.height) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM patch-combe plane size (plane %d).\n"), iplane);
            return RGY_ERR_INVALID_PARAM;
        }
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent.valid() ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
        auto sts = kfmWaitEvents(stream, waitHere);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_patch_combe_plane(&dst, &base, &patch, &mask, 0, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_patch_combe (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, pBaseFrame);
    pOutputFrame->dataList = pBaseFrame->dataList;
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    const char *stage = (stageName && stageName[0]) ? stageName : "patch-combe";
    writeFrameInfoDump(stage, pOutputFrame);
    const auto dumpSts = dumpStageFrame(stage, pOutputFrame, frameIndex, stream,
        (prevEvent.valid()) ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::ensureMaskBranchFrames(RGYFrameInfo **ppSwitchFlagFrame, RGYFrameInfo **ppContainsCombeFrame, RGYFrameInfo **ppCombeMaskFrame,
    const RGYFrameInfo *pTelecineSuperFrame, const TCHAR *stageLabel) {
    if (!ppSwitchFlagFrame || !ppContainsCombeFrame || !ppCombeMaskFrame || !pTelecineSuperFrame) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto superY = getPlane(pTelecineSuperFrame, RGY_PLANE_Y);
    const int innerWidth = superY.width >> 2;
    const int innerHeight = superY.height >> 1;
    if (innerWidth <= 0 || innerHeight <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM %s mask source size (%dx%d).\n"), stageLabel ? stageLabel : _T(""), superY.width, superY.height);
        return RGY_ERR_INVALID_PARAM;
    }

    const int index = m_maskBranchBufferIndex++ & 3;
    auto switchInfo = prm->frameOut;
    switchInfo.width = innerWidth + 8;
    switchInfo.height = innerHeight + 4;
    switchInfo.csp = RGY_CSP_Y8;
    switchInfo.bitdepth = RGY_CSP_BIT_DEPTH[RGY_CSP_Y8];
    if (!m_switchFlagFrames[index]
        || m_switchFlagFrames[index]->frame.width != switchInfo.width
        || m_switchFlagFrames[index]->frame.height != switchInfo.height
        || m_switchFlagFrames[index]->frame.csp != switchInfo.csp) {
        auto frame = std::make_unique<CUFrameBuf>(switchInfo);
        frame->releasePtr();
        RGYCudaAllocStatsTag allocStatsTagScope("KFM switch flag frame");
        const auto sts = frame->alloc();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM %s switch-flag-min frame: %s.\n"), stageLabel ? stageLabel : _T(""), get_err_mes(sts));
            return sts;
        }
        m_switchFlagFrames[index] = std::move(frame);
    }

    auto containsInfo = switchInfo;
    containsInfo.width = 4;
    containsInfo.height = 1;
    if (!m_containsCombeFrames[index]
        || m_containsCombeFrames[index]->frame.width != containsInfo.width
        || m_containsCombeFrames[index]->frame.height != containsInfo.height
        || m_containsCombeFrames[index]->frame.csp != containsInfo.csp) {
        auto frame = std::make_unique<CUFrameBuf>(containsInfo);
        frame->releasePtr();
        RGYCudaAllocStatsTag allocStatsTagScope("KFM contains combe frame");
        const auto sts = frame->alloc();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM %s contains-combe frame: %s.\n"), stageLabel ? stageLabel : _T(""), get_err_mes(sts));
            return sts;
        }
        m_containsCombeFrames[index] = std::move(frame);
    }

    auto combeInfo = prm->frameOut;
    if (!m_combeMaskFrames[index]
        || m_combeMaskFrames[index]->frame.width != combeInfo.width
        || m_combeMaskFrames[index]->frame.height != combeInfo.height
        || m_combeMaskFrames[index]->frame.csp != combeInfo.csp) {
        auto frame = std::make_unique<CUFrameBuf>(combeInfo);
        frame->releasePtr();
        RGYCudaAllocStatsTag allocStatsTagScope("KFM combe mask frame");
        const auto sts = frame->alloc();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM %s combe-mask-min frame: %s.\n"), stageLabel ? stageLabel : _T(""), get_err_mes(sts));
            return sts;
        }
        m_combeMaskFrames[index] = std::move(frame);
    }

    *ppSwitchFlagFrame = &m_switchFlagFrames[index]->frame;
    *ppContainsCombeFrame = &m_containsCombeFrames[index]->frame;
    *ppCombeMaskFrame = &m_combeMaskFrames[index]->frame;
    return RGY_ERR_NONE;
}

void NVEncFilterKfm::clearMaskPrefetch() {
    // リセットでホスト側の読み戻し先が再利用される前に転送を完了させる。
    for (auto& entry : m_maskPrefetch) {
        resolveContainsCombeCount(entry.readback, nullptr);
    }
    m_maskPrefetch.clear();
}

RGY_ERR NVEncFilterKfm::resolveContainsCombeCount(KfmContainsCombeReadback& readback, uint32_t *containsCombeCount) {
    KfmProfileScope profile(m_kfmProfile, m_kfmProfile.containsCombeWait);
    if (!readback.submitted) {
        if (containsCombeCount) {
            *containsCombeCount = 0;
        }
        return RGY_ERR_NONE;
    }
    if (readback.event() != nullptr) {
        const auto waitSts = err_to_rgy(cudaEventSynchronize(readback.event()));
        if (waitSts != RGY_ERR_NONE) {
            readback.submitted = false;
            AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM contains-combe count readback: %s.\n"), get_err_mes(waitSts));
            return waitSts;
        }
    }
    readback.count = *readback.countHost;
    readback.countHost.reset();
    if (containsCombeCount) {
        *containsCombeCount = readback.count;
    }
    readback.submitted = false;
    readback.event.reset();
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::renderMaskBranch(RGYFrameInfo *pSwitchFlagFrame, RGYFrameInfo *pContainsCombeFrame, RGYFrameInfo *pCombeMaskFrame,
    const RGYFrameInfo *pTelecineSuperPrevFrame, const RGYFrameInfo *pTelecineSuperFrame, const RGYFrameInfo *pTelecineSuperNextFrame,
    const char *switchFlagStage, const char *containsCombeStage, const char *combeMaskStage, bool generateCombeMask,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event, KfmContainsCombeReadback *containsCombeReadback) {
    if (!pSwitchFlagFrame || !pContainsCombeFrame || (generateCombeMask && !pCombeMaskFrame)
        || !pTelecineSuperPrevFrame || !pTelecineSuperFrame || !pTelecineSuperNextFrame) {
        return RGY_ERR_INVALID_CALL;
    }
    if (containsCombeReadback) {
        containsCombeReadback->count = 0;
        containsCombeReadback->event.reset();
        containsCombeReadback->submitted = false;
    }
    const auto superPrevY = getPlane(pTelecineSuperPrevFrame, RGY_PLANE_Y);
    const auto superY = getPlane(pTelecineSuperFrame, RGY_PLANE_Y);
    const auto superNextY = getPlane(pTelecineSuperNextFrame, RGY_PLANE_Y);
    const bool superInterleavedUV = kfmCspHasInterleavedUV(pTelecineSuperFrame->csp);
    const auto superPrevUV = (RGY_CSP_PLANES[pTelecineSuperPrevFrame->csp] > 1) ? getPlane(pTelecineSuperPrevFrame, RGY_PLANE_U) : RGYFrameInfo();
    const auto superUV = (RGY_CSP_PLANES[pTelecineSuperFrame->csp] > 1) ? getPlane(pTelecineSuperFrame, RGY_PLANE_U) : RGYFrameInfo();
    const auto superNextUV = (RGY_CSP_PLANES[pTelecineSuperNextFrame->csp] > 1) ? getPlane(pTelecineSuperNextFrame, RGY_PLANE_U) : RGYFrameInfo();
    const auto superPrevV = (!superInterleavedUV && RGY_CSP_PLANES[pTelecineSuperPrevFrame->csp] > 2) ? getPlane(pTelecineSuperPrevFrame, RGY_PLANE_V) : superPrevUV;
    const auto superV = (!superInterleavedUV && RGY_CSP_PLANES[pTelecineSuperFrame->csp] > 2) ? getPlane(pTelecineSuperFrame, RGY_PLANE_V) : superUV;
    const auto superNextV = (!superInterleavedUV && RGY_CSP_PLANES[pTelecineSuperNextFrame->csp] > 2) ? getPlane(pTelecineSuperNextFrame, RGY_PLANE_V) : superNextUV;
    auto switchY = getPlane(pSwitchFlagFrame, RGY_PLANE_Y);
    const int superYPitch = superY.pitch[0];
    if (superPrevY.pitch[0] != superYPitch || superNextY.pitch[0] != superYPitch) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM switch-flag pitch mismatch (Y plane: prev %d, cur %d, next %d).\n"),
            superPrevY.pitch[0], superYPitch, superNextY.pitch[0]);
        return RGY_ERR_INVALID_PARAM;
    }
    const int superUVPitch = superUV.ptr[0] ? superUV.pitch[0] : superYPitch;
    const int superVPitch = superV.ptr[0] ? superV.pitch[0] : superUVPitch;
    if (superUV.ptr[0]) {
        if (superPrevUV.pitch[0] != superUVPitch || superNextUV.pitch[0] != superUVPitch) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM switch-flag pitch mismatch (UV plane: prev %d, cur %d, next %d).\n"),
                superPrevUV.pitch[0], superUVPitch, superNextUV.pitch[0]);
            return RGY_ERR_INVALID_PARAM;
        }
        if (!superInterleavedUV && RGY_CSP_PLANES[pTelecineSuperFrame->csp] > 2) {
            if (superPrevV.pitch[0] != superVPitch || superNextV.pitch[0] != superVPitch) {
                AddMessage(RGY_LOG_ERROR, _T("invalid KFM switch-flag pitch mismatch (U/V plane: prev %d/%d, cur %d/%d, next %d/%d).\n"),
                    superPrevUV.pitch[0], superPrevV.pitch[0], superUVPitch, superV.pitch[0], superNextUV.pitch[0], superNextV.pitch[0]);
                return RGY_ERR_INVALID_PARAM;
            }
        }
    }
    const int innerWidth = superY.width >> 2;
    const int innerHeight = superY.height >> 1;
    const int combeWidth = superY.width >> 1;
    const int combeHeight = superY.height;
    const int combeCWidth = superUV.ptr[0] ? (superInterleavedUV ? (superUV.width >> 2) : (superUV.width >> 1)) : 0;
    const int combeCHeight = superUV.ptr[0] ? superUV.height : 0;
    if (switchY.width != innerWidth + 8 || switchY.height != innerHeight + 4) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM switch-flag-min size (super %dx%d, flag %dx%d).\n"),
            superY.width, superY.height, switchY.width, switchY.height);
        return RGY_ERR_INVALID_PARAM;
    }
    if (superPrevY.width != superY.width || superPrevY.height != superY.height
        || superNextY.width != superY.width || superNextY.height != superY.height
        || combeWidth <= 0 || combeHeight <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM switch-flag super triplet size.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const int maskDumpFrameIndex = pTelecineSuperFrame->inputFrameId >= 0 ? pTelecineSuperFrame->inputFrameId : m_timecodeFrameIndex;

    const int combeYPitch = combeWidth;
    const int combeCPitch = std::max(1, combeCWidth);
    const int flagPitch = switchY.width;
    const size_t combeYBytes = (size_t)combeYPitch * combeHeight;
    const size_t combeCBytes = (size_t)combeCPitch * std::max(1, combeCHeight);
    const size_t flagBytes = (size_t)flagPitch * switchY.height;
    const std::array<size_t, 4> workBytes = { std::max(combeYBytes, flagBytes), std::max(combeCBytes, flagBytes), flagBytes, flagBytes };
    for (int i = 0; i < (int)workBytes.size(); i++) {
        if (!m_switchFlagWork[i] || m_switchFlagWork[i]->nSize < workBytes[i]) {
            auto work = std::make_unique<CUMemBuf>(workBytes[i], "KFM switch flag work");
            const auto allocSts = work->alloc();
            if (allocSts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM switch-flag work buffer %d: %s.\n"), i, get_err_mes(allocSts));
                return allocSts;
            }
            m_switchFlagWork[i] = std::move(work);
        }
    }

    auto workWaitEvents = wait_events;
    if (m_switchFlagWorkEvent.valid()) {
        workWaitEvents.push_back(m_switchFlagWorkEvent);
    }

    auto dumpSwitchWorkFrame = [&](const char *stage, const std::unique_ptr<CUMemBuf>& work, int width, int height, int pitch) -> RGY_ERR {
        if (!stageDumpRequested(maskDumpFrameIndex) || !work) {
            return RGY_ERR_NONE;
        }
        auto sts = run_kfm_copy_u8_buffer_to_plane(&switchY, (const uint8_t *)work->ptr, pitch, width, height, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_copy_u8_buffer_to_plane (%s): %s.\n"), char_to_tstring(stage).c_str(), get_err_mes(sts));
            return sts;
        }
        RGYCudaEvent copyEvent;
        sts = kfmRecordEvent(stream, &copyEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        return dumpStageFrame(stage, pSwitchFlagFrame, maskDumpFrameIndex, stream, { copyEvent });
    };

    auto sts = kfmWaitEvents(stream, workWaitEvents);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    RGYCudaEvent switchEvent;
    if (!stageDumpRequested(maskDumpFrameIndex) && kfmUseFusedSwitchFlagBinaryExtend()) {
        sts = run_kfm_switch_flag_from_super((uint8_t *)m_switchFlagWork[2]->ptr, flagPitch,
            (uint8_t *)m_switchFlagWork[3]->ptr, flagPitch,
            &superPrevY, &superY, &superNextY,
            superPrevUV.ptr[0] ? &superPrevUV : nullptr,
            superUV.ptr[0] ? &superUV : nullptr,
            superNextUV.ptr[0] ? &superNextUV : nullptr,
            superPrevV.ptr[0] ? &superPrevV : nullptr,
            superV.ptr[0] ? &superV : nullptr,
            superNextV.ptr[0] ? &superNextV : nullptr,
            combeWidth, combeHeight,
            combeCWidth, combeCHeight,
            superUV.ptr[0] ? 1 : 0,
            superInterleavedUV ? 1 : 0, &switchY, KFM_SWITCH_FLAG_THRESH_Y, KFM_SWITCH_FLAG_THRESH_C, stream);
        if (sts != RGY_ERR_NONE) return sts;
        sts = kfmRecordEvent(stream, &switchEvent);
    } else {
        sts = run_kfm_switch_flag_combe_min((uint8_t *)m_switchFlagWork[0]->ptr, combeYPitch,
            (uint8_t *)m_switchFlagWork[1]->ptr, combeCPitch,
            &superPrevY, &superY, &superNextY,
            superPrevUV.ptr[0] ? &superPrevUV : nullptr,
            superUV.ptr[0] ? &superUV : nullptr,
            superNextUV.ptr[0] ? &superNextUV : nullptr,
            superPrevV.ptr[0] ? &superPrevV : nullptr,
            superV.ptr[0] ? &superV : nullptr,
            superNextV.ptr[0] ? &superNextV : nullptr,
            combeWidth, combeHeight,
            combeCWidth, combeCHeight,
            superUV.ptr[0] ? 1 : 0,
            superInterleavedUV ? 1 : 0, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_combe_min: %s.\n"), get_err_mes(sts));
            return sts;
        }
        sts = run_kfm_switch_flag_from_combe_min((uint8_t *)m_switchFlagWork[2]->ptr, flagPitch,
            (uint8_t *)m_switchFlagWork[3]->ptr, flagPitch,
            (const uint8_t *)m_switchFlagWork[0]->ptr, combeYPitch,
            (const uint8_t *)m_switchFlagWork[1]->ptr, combeCPitch,
            switchY.width, switchY.height,
            innerWidth, innerHeight,
            combeWidth, combeHeight,
            combeCWidth, combeCHeight, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_from_combe_min: %s.\n"), get_err_mes(sts));
            return sts;
        }
        // 中間処理とダンプ用のコピーは同じストリームで順に実行する。
        const auto dumpPair = [&](int idx, const char *nameY, const char *nameC) {
            auto err = dumpSwitchWorkFrame(nameY, m_switchFlagWork[idx], switchY.width, switchY.height, flagPitch);
            if (err != RGY_ERR_NONE) return err;
            return dumpSwitchWorkFrame(nameC, m_switchFlagWork[idx + 1], switchY.width, switchY.height, flagPitch);
        };
        sts = dumpPair(2, "switch-from-combe-y", "switch-from-combe-c");
        if (sts != RGY_ERR_NONE) return sts;
        for (int pass = 0; pass < 2; pass++) {
            const int dst = pass * 2, src = 2 - dst;
            sts = run_kfm_switch_flag_box3x3_min(
                (uint8_t *)m_switchFlagWork[dst]->ptr, (uint8_t *)m_switchFlagWork[dst + 1]->ptr,
                (const uint8_t *)m_switchFlagWork[src]->ptr, (const uint8_t *)m_switchFlagWork[src + 1]->ptr,
                flagPitch, switchY.width, switchY.height, innerWidth, innerHeight, stream);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("KFM切替フラグの平滑化に失敗しました(段%d): %s。\n"), pass + 1, get_err_mes(sts));
                return sts;
            }
            sts = pass == 0 ? dumpPair(dst, "switch-box1-y", "switch-box1-c") : dumpPair(dst, "switch-box2-y", "switch-box2-c");
            if (sts != RGY_ERR_NONE) return sts;
        }
        if (kfmUseFusedSwitchFlagBinaryExtend()) {
            sts = run_kfm_switch_flag_binary_extend_hv_min(&switchY,
                (const uint8_t *)m_switchFlagWork[2]->ptr, flagPitch,
                (const uint8_t *)m_switchFlagWork[3]->ptr, flagPitch,
                innerWidth, innerHeight,
                KFM_SWITCH_FLAG_THRESH_Y, KFM_SWITCH_FLAG_THRESH_C, stream);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_binary_extend_hv_min: %s.\n"), get_err_mes(sts));
                return sts;
            }
            sts = kfmRecordEvent(stream, &switchEvent);
        } else {
            sts = run_kfm_switch_flag_binary_min(&switchY,
                (const uint8_t *)m_switchFlagWork[2]->ptr, flagPitch,
                (const uint8_t *)m_switchFlagWork[3]->ptr, flagPitch,
                innerWidth, innerHeight,
                KFM_SWITCH_FLAG_THRESH_Y, KFM_SWITCH_FLAG_THRESH_C, stream);
            }
    if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_binary_min: %s.\n"), get_err_mes(sts));
            return sts;
        }
        RGYCudaEvent binaryEvent;
        sts = kfmRecordEvent(stream, &binaryEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = kfmWaitEvents(stream, { binaryEvent });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_switch_flag_extend_h_min((uint8_t *)m_switchFlagWork[0]->ptr, flagPitch, &switchY,
            innerWidth, innerHeight, 4, 2, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_extend_h_min: %s.\n"), get_err_mes(sts));
            return sts;
        }
        RGYCudaEvent extendHEvent;
        sts = kfmRecordEvent(stream, &extendHEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = kfmWaitEvents(stream, { extendHEvent });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_switch_flag_extend_v_min(&switchY, (const uint8_t *)m_switchFlagWork[0]->ptr, flagPitch,
            innerWidth, innerHeight, 4, 2, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_extend_v_min: %s.\n"), get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &switchEvent);
    }
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    m_switchFlagWorkEvent = switchEvent;

    if (!m_containsCombeCount || m_containsCombeCount->nSize < sizeof(uint32_t)) {
        auto count = std::make_unique<CUMemBuf>(sizeof(uint32_t));
        const auto allocSts = count->alloc();
        if (allocSts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM contains-combe count buffer: %s.\n"), get_err_mes(allocSts));
            return allocSts;
        }
        m_containsCombeCount = std::move(count);
    }
    auto containsY = getPlane(pContainsCombeFrame, RGY_PLANE_Y);
    sts = run_kfm_contains_combe(&switchY, &containsY, (uint32_t *)m_containsCombeCount->ptr, stream);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("KFMのコーム数集計に失敗しました: %s。\n"), get_err_mes(sts));
        return sts;
    }
    auto cleanupContainsCombeReadback = [&]() {
        if (!containsCombeReadback) {
            return RGY_ERR_NONE;
        }
        return resolveContainsCombeCount(*containsCombeReadback, nullptr);
    };
    if (containsCombeReadback) {
        containsCombeReadback->count = 0;
        // 読み戻しが未解決のバッファを避け、pinnedメモリの毎フレーム確保も避ける。
        const auto hostIt = std::find_if(m_containsCombeReadbackPool.begin(), m_containsCombeReadbackPool.end(),
            [](const std::shared_ptr<uint32_t>& buf) { return buf.use_count() == 1; });
        if (hostIt != m_containsCombeReadbackPool.end()) {
            containsCombeReadback->countHost = *hostIt;
        } else {
            uint32_t *host = nullptr;
            sts = err_to_rgy(cudaMallocHost(reinterpret_cast<void **>(&host), sizeof(uint32_t)));
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("KFMのコーム数読み戻し用ホストメモリを確保できません: %s.\n"), get_err_mes(sts));
                return sts;
            }
            containsCombeReadback->countHost = std::shared_ptr<uint32_t>(host, cudahost_deleter());
            m_containsCombeReadbackPool.push_back(containsCombeReadback->countHost);
        }
        sts = err_to_rgy(cudaMemcpyAsync(containsCombeReadback->countHost.get(), m_containsCombeCount->ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to submit KFM contains-combe count readback: %s.\n"), get_err_mes(sts));
            return sts;
        }
        sts = containsCombeReadback->event.recordSync(stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to record KFM contains-combe count readback event: %s.\n"), get_err_mes(sts));
            const auto syncSts = err_to_rgy(cudaStreamSynchronize(stream));
            if (syncSts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM contains-combe count readback after event error: %s.\n"), get_err_mes(syncSts));
                return syncSts;
            }
            return sts;
        }
        containsCombeReadback->submitted = true;
    }

    RGYCudaEvent markEvent;
    sts = kfmRecordEvent(stream, &markEvent);
    if (sts != RGY_ERR_NONE) {
        auto readSts = cleanupContainsCombeReadback();
        if (readSts != RGY_ERR_NONE) {
            return readSts;
        }
        return sts;
    }

    copyFramePropWithoutRes(pSwitchFlagFrame, pTelecineSuperFrame);
    copyFramePropWithoutRes(pContainsCombeFrame, pTelecineSuperFrame);
    pSwitchFlagFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pContainsCombeFrame->picstruct = RGY_PICSTRUCT_FRAME;
    writeFrameInfoDump(switchFlagStage, pSwitchFlagFrame);
    auto dumpSts = dumpStageFrame(switchFlagStage, pSwitchFlagFrame, maskDumpFrameIndex, stream, { switchEvent });
    if (dumpSts != RGY_ERR_NONE) {
        auto readSts = cleanupContainsCombeReadback();
        if (readSts != RGY_ERR_NONE) {
            return readSts;
        }
        return dumpSts;
    }
    writeFrameInfoDump(containsCombeStage, pContainsCombeFrame);
    dumpSts = dumpStageFrame(containsCombeStage, pContainsCombeFrame, maskDumpFrameIndex, stream, { markEvent });
    if (dumpSts != RGY_ERR_NONE) {
        auto readSts = cleanupContainsCombeReadback();
        if (readSts != RGY_ERR_NONE) {
            return readSts;
        }
        return dumpSts;
    }
    if (!generateCombeMask) {
        if (event && markEvent.valid()) {
            *event = markEvent;
        }
        return RGY_ERR_NONE;
    }

    RGYCudaEvent prevEvent = markEvent;
    const int planes = RGY_CSP_PLANES[pCombeMaskFrame->csp];
    const bool interleavedUV = kfmCspHasInterleavedUV(pCombeMaskFrame->csp);
    for (int iplane = 0; iplane < planes; iplane++) {
        const bool interleavedChroma = interleavedUV && iplane > 0;
        const auto plane = interleavedChroma ? RGY_PLANE_U : (RGY_PLANE)iplane;
        auto dst = getPlane(pCombeMaskFrame, plane);
        const int step = interleavedChroma ? 2 : 1;
        const int offset = interleavedChroma ? iplane - 1 : 0;
        const int logicalWidth = dst.width / step;
        const int logicalHeight = dst.height;
        const int scaleX = logicalWidth / innerWidth;
        const int scaleY = logicalHeight / innerHeight;
        const int shiftX = kfmPow2Shift(scaleX);
        const int shiftY = kfmPow2Shift(scaleY);
        if (logicalWidth <= 0 || logicalHeight <= 0 || logicalWidth != innerWidth * scaleX || logicalHeight != innerHeight * scaleY || shiftX < 0 || shiftY < 0) {
            AddMessage(RGY_LOG_ERROR, _T("unsupported KFM combe-mask-min scale (plane %d, dst %dx%d, flag inner %dx%d).\n"),
                iplane, logicalWidth, logicalHeight, innerWidth, innerHeight);
            auto readSts = cleanupContainsCombeReadback();
            if (readSts != RGY_ERR_NONE) {
                return readSts;
            }
            return RGY_ERR_INVALID_PARAM;
        }
        sts = kfmWaitEvents(stream, { prevEvent });
        if (sts != RGY_ERR_NONE) {
            auto readSts = cleanupContainsCombeReadback();
            if (readSts != RGY_ERR_NONE) {
                return readSts;
            }
            return sts;
        }
        sts = run_kfm_combe_mask_resize_bilinear_min_plane(&dst, &switchY,
            step, offset,
            scaleX, shiftX,
            scaleY, shiftY,
            innerWidth, innerHeight, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_combe_mask_resize_bilinear_min (plane %d): %s.\n"), iplane, get_err_mes(sts));
            auto readSts = cleanupContainsCombeReadback();
            if (readSts != RGY_ERR_NONE) {
                return readSts;
            }
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            auto readSts = cleanupContainsCombeReadback();
            if (readSts != RGY_ERR_NONE) {
                return readSts;
            }
            return sts;
        }
    }

    copyFramePropWithoutRes(pCombeMaskFrame, pTelecineSuperFrame);
    pCombeMaskFrame->picstruct = RGY_PICSTRUCT_FRAME;
    writeFrameInfoDump(combeMaskStage, pCombeMaskFrame);
    dumpSts = dumpStageFrame(combeMaskStage, pCombeMaskFrame, maskDumpFrameIndex, stream,
        (prevEvent.valid()) ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        auto readSts = cleanupContainsCombeReadback();
        if (readSts != RGY_ERR_NONE) {
            return readSts;
        }
        return dumpSts;
    }
    m_kfmProfile.fullCombeMaskGenerated++;
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::renderCombeMask(RGYFrameInfo *pCombeMaskFrame, const RGYFrameInfo *pSwitchFlagFrame,
    const RGYFrameInfo *pTelecineSuperFrame, const char *combeMaskStage,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!pCombeMaskFrame || !pSwitchFlagFrame || !pTelecineSuperFrame) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto switchY = getPlane(pSwitchFlagFrame, RGY_PLANE_Y);
    const int innerWidth = switchY.width - 8;
    const int innerHeight = switchY.height - 4;
    if (innerWidth <= 0 || innerHeight <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM combe-mask-min source size (%dx%d).\n"), switchY.width, switchY.height);
        return RGY_ERR_INVALID_PARAM;
    }

    RGYCudaEvent prevEvent;
    auto maskWaitEvents = wait_events;
    const int planes = RGY_CSP_PLANES[pCombeMaskFrame->csp];
    const bool interleavedUV = kfmCspHasInterleavedUV(pCombeMaskFrame->csp);
    for (int iplane = 0; iplane < planes; iplane++) {
        const bool interleavedChroma = interleavedUV && iplane > 0;
        const auto plane = interleavedChroma ? RGY_PLANE_U : (RGY_PLANE)iplane;
        auto dst = getPlane(pCombeMaskFrame, plane);
        const int step = interleavedChroma ? 2 : 1;
        const int offset = interleavedChroma ? iplane - 1 : 0;
        const int logicalWidth = dst.width / step;
        const int logicalHeight = dst.height;
        const int scaleX = logicalWidth / innerWidth;
        const int scaleY = logicalHeight / innerHeight;
        const int shiftX = kfmPow2Shift(scaleX);
        const int shiftY = kfmPow2Shift(scaleY);
        if (logicalWidth <= 0 || logicalHeight <= 0 || logicalWidth != innerWidth * scaleX || logicalHeight != innerHeight * scaleY || shiftX < 0 || shiftY < 0) {
            AddMessage(RGY_LOG_ERROR, _T("unsupported KFM combe-mask-min scale (plane %d, dst %dx%d, flag inner %dx%d).\n"),
                iplane, logicalWidth, logicalHeight, innerWidth, innerHeight);
            return RGY_ERR_INVALID_PARAM;
        }
        auto sts = kfmWaitEvents(stream, maskWaitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_combe_mask_resize_bilinear_min_plane(&dst, &switchY,
            step, offset,
            scaleX, shiftX,
            scaleY, shiftY,
            innerWidth, innerHeight, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_combe_mask_resize_bilinear_min (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &prevEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        maskWaitEvents = { prevEvent };
    }

    copyFramePropWithoutRes(pCombeMaskFrame, pTelecineSuperFrame);
    pCombeMaskFrame->picstruct = RGY_PICSTRUCT_FRAME;
    writeFrameInfoDump(combeMaskStage, pCombeMaskFrame);
    const int maskDumpFrameIndex = pTelecineSuperFrame->inputFrameId >= 0 ? pTelecineSuperFrame->inputFrameId : m_timecodeFrameIndex;
    const auto dumpSts = dumpStageFrame(combeMaskStage, pCombeMaskFrame, maskDumpFrameIndex, stream,
        (prevEvent.valid()) ? std::vector<RGYCudaEvent>{ prevEvent } : std::vector<RGYCudaEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    m_kfmProfile.fullCombeMaskGenerated++;
    if (event && prevEvent.valid()) {
        *event = prevEvent;
    }
    return RGY_ERR_NONE;
}

bool NVEncFilterKfm::branchNrEnabled(const NVEncFilterParamKfm& prm) const {
    return prm.kfm.nr && prm.kfm.debugStage == VppKfmDebugStage::None
        && (prm.kfm.mode == VppKfmMode::VFR || prm.kfm.mode == VppKfmMode::P24);
}

int NVEncFilterKfm::branchNrSourceFloor() const {
    // 全21 pattern/4位相のk-1 baseで、現在n60/2から最古raw sourceへの後退は最大6枚。
    // 既存の基本lookbehind=8で覆い、隣接baseの追加5枚も残す。UCF primingは既存floorで扱う。
    return std::max(0, (m_nextSwitchN60 >> 1) - KFM_VFR_SOURCE_TRIM_LOOKBEHIND - 5);
}

RGY_ERR NVEncFilterKfm::getNrBase(int branch, int index, bool drain, cudaStream_t stream,
    std::shared_ptr<CUFrameBuf>& frame, RGYCudaEvent& event) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || index < 0 || branch < 0 || branch > 1) return RGY_ERR_INVALID_PARAM;
    int imageIndex = index;
    bool rffImage = false;
    if (branch == 0 && prm->kfm.rff) {
        if (index < m_nrFilmOffset) return RGY_ERR_INVALID_CALL;
        if (index - m_nrFilmOffset >= (int)m_nrFilmImages.size()) return RGY_ERR_MORE_DATA;
        const auto plan = m_nrFilmImages[index - m_nrFilmOffset];
        imageIndex = plan.index;
        rffImage = plan.baseType == KFM_FRAME_RFF_24;
    }
    for (const auto& entry : m_nrBaseCache[branch]) {
        if (entry.index == index) {
            frame = entry.frame;
            event = entry.event;
            m_branchNrStats.baseHits++;
            return RGY_ERR_NONE;
        }
    }
    // cacheの所有権を外し、現在の窓がまだ参照していないbufferだけを再利用する。
    if (m_nrBaseCache[branch].size() >= 3) m_nrBaseCache[branch].pop_front();
    std::shared_ptr<CUFrameBuf> candidate;
    RGYCudaEvent reuseReady;
    for (auto& pooled : m_nrBasePool[branch]) {
        if (pooled.use_count() == 1) {
            candidate = pooled;
            // 前の窓による全readerはここより前に同じin-order queueへ投入済み。
            // markerを次のwriterにも待たせ、in-flightの読取りを上書きしない。
            const auto sts = kfmRecordEvent(stream, &reuseReady);
            if (sts != RGY_ERR_NONE) return sts;
            m_branchNrStats.baseReuses++;
            break;
        }
    }
    if (!candidate) {
        // cacheは前・現・次の3枚。ジャンプ時に現在窓の一時参照が残る最大2枚も許す。
        if (m_nrBasePool[branch].size() >= 5) return RGY_ERR_INVALID_CALL;
        candidate = std::shared_ptr<CUFrameBuf>(kfmCreateFrameBuffer(prm->frameOut));
        if (!candidate) return RGY_ERR_MEMORY_ALLOC;
        m_nrBasePool[branch].push_back(candidate);
        m_branchNrStats.baseAllocations++;
    }
    resetKfmFrameState(candidate->frame);
    auto allocate = [&](std::unique_ptr<CUFrameBuf>& target, bool super) -> RGY_ERR {
        if (!target) {
            auto info = prm->frameOut;
            if (super) { info.width = std::max(1, info.width >> 1); info.height = std::max(1, info.height >> 2); }
            target = kfmCreateFrameBuffer(info);
        }
        return target ? RGY_ERR_NONE : RGY_ERR_MEMORY_ALLOC;
    };
    for (auto& scratch : m_nrBaseWork) {
        const auto sts = allocate(scratch, false);
        if (sts != RGY_ERR_NONE) return sts;
    }
    auto sts = allocate(m_nrSuperWork[0], true);
    if (sts != RGY_ERR_NONE) return sts;
    auto raw = &m_nrBaseWork[0]->frame;
    std::vector<RGYCudaEvent> waits;
    if (reuseReady.valid()) waits.push_back(reuseReady);
    RGYCudaEvent ready;
    RGYKFM::Frame24Info film = {};
    if (branch == 0 && !rffImage) {
        const auto savedFrame = m_nextTelecine24Frame;
        const auto savedPts = m_nextTelecine24Pts;
        sts = renderTelecine24(raw, imageIndex, drain, stream, waits, &ready);
        m_nextTelecine24Frame = savedFrame;
        m_nextTelecine24Pts = savedPts;
        if (sts != RGY_ERR_NONE) return sts;
        if (ready.valid()) waits.push_back(ready);
        RGYFrameInfo *super = &m_nrSuperWork[0]->frame;
        RGYCudaEvent superEvent;
        sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, imageIndex, super, &super, drain, stream, waits, &superEvent);
        if (sts != RGY_ERR_NONE) return sts;
        if (superEvent.valid()) waits.push_back(superEvent);
        sts = removeCombe24(&candidate->frame, raw, super, imageIndex, stream, waits, &ready);
        if (sts != RGY_ERR_NONE) return sts;
        const auto& result = m_analyzerOutputResults[clamp(imageIndex / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
        film = m_analyzer->patterns().getFrame24(result.pattern, imageIndex);
    } else {
        const auto *source = findSourceByIndexExact(imageIndex);
        if (!source || !source->frame) return RGY_ERR_MORE_DATA;
        if (source->event.valid()) waits.push_back(source->event);
        sts = kfmCopyFrame(&candidate->frame, &source->frame->frame, nullptr, stream, waits, &ready);
        if (sts != RGY_ERR_NONE) return sts;
        copyFramePropWithoutRes(&candidate->frame, &source->frame->frame);
    }
    if (prm->kfm.ucf && !rffImage) {
        const int noiseEnd = branch == 0 ? ((film.cycleIndex * 10 + film.fieldStartIndex + film.numFields - 2) >> 1) + 1 : index;
        sts = resolveUcfNoiseResults(noiseEnd, stream);
        if (sts != RGY_ERR_NONE) return sts;
        const auto selection = branch == 0 ? planUcfDecomb24Frame(film) : planUcfDecomb30Frame(index);
        if (selection.type == KFM_UCF24_SELECT_FRAME && selection.n60 >= 0) {
            sts = ensureUcfRtgmcRange(selection.lane, selection.n60, selection.n60 + 1, stream);
            if (sts != RGY_ERR_NONE) return sts;
        }
        waits.clear();
        if (ready.valid()) waits.push_back(ready);
        const RGYFrameInfo *selected = &candidate->frame;
        if (branch == 0) selected = selectUcfDecomb24Frame(film, &candidate->frame, &waits).frame;
        else selected = selectUcfDecomb30Frame(index, &candidate->frame, &waits);
        if (selection.type == KFM_UCF24_SELECT_FRAME && selected && selected != &candidate->frame) {
            sts = kfmCopyFrame(&candidate->frame, selected, nullptr, stream, waits, &ready);
            if (sts != RGY_ERR_NONE) return sts;
        } else if (branch == 0 && selection.type == KFM_UCF24_SELECT_DWEAVE && selection.n60 >= 0) {
            // 元のrawはcandidateへ合成済み。同じscratchをDWEAVE用に再利用できる。
            auto weave = &m_nrBaseWork[0]->frame;
            sts = renderDoubleWeaveFrame(weave, selection.n60, 2, drain, stream, waits, &ready);
            if (sts != RGY_ERR_NONE) return sts;
            waits = { ready };
            auto super = &m_nrSuperWork[0]->frame;
            RGYCudaEvent superEvent;
            sts = renderCleanSuperFields(super, selection.n60, selection.n60, selection.n60 >> 1, selection.n60,
                drain, stream, waits, &superEvent);
            if (sts != RGY_ERR_NONE) return sts;
            waits.push_back(superEvent);
            sts = removeCombeFields(&candidate->frame, weave, super, selection.n60, 2, selection.n60,
                "nr-ucf24-dweave-remove-combe", stream, waits, &ready);
            if (sts != RGY_ERR_NONE) return sts;
        }
    }
    candidate->frame.picstruct = RGY_PICSTRUCT_FRAME;
    candidate->frame.flags = RGY_FRAME_FLAG_NONE;
    // 別の枝のMVや探索画像をNRへ持ち込まず、元映像の動的HDR情報だけを残す。
    auto& dataList = candidate->frame.dataList;
    dataList.erase(std::remove_if(dataList.begin(), dataList.end(), [](const auto& data) {
        return !data || (data->dataType() != RGY_FRAME_DATA_HDR10PLUS && data->dataType() != RGY_FRAME_DATA_DOVIRPU);
    }), dataList.end());
    candidate->frame.inputFrameId = index;
    if (branch == 0 && prm->kfm.rff) {
        candidate->frame.timestamp = rffFilmOffset(index);
        candidate->frame.duration = std::max<int64_t>(1, rffFilmOffset(index + 1) - rffFilmOffset(index));
    }
    if (rffImage) m_branchNrStats.rffBaseDraws++;
    m_nrBaseCache[branch].push_back({ index, candidate, ready });
    while (m_nrBaseCache[branch].size() > 3) m_nrBaseCache[branch].pop_front();
    frame = candidate;
    event = ready;
    m_branchNrStats.baseDraws++;
    return RGY_ERR_NONE;
}

void NVEncFilterKfm::resetNrFilmPlan() {
    m_nrFilmImages.clear();
    m_nrFilmNormalKeys.clear();
    m_nrFilmRffKeys.clear();
    m_nrFilmOffset = 0;
    m_nrFilmRetiredNormal = m_nrFilmRetiredRff = m_nrFilmLastNormal = -1;
    m_nrFilmNormalCount = m_nrFilmRffCount = 0;
    m_nrFilmPeak = 0;
    m_nrFilmCursor = KfmNrFilmCursor();
}

int NVEncFilterKfm::nrFilmImageKey(int baseType, int index) const {
    const auto& keys = baseType == KFM_FRAME_RFF_24 ? m_nrFilmRffKeys : m_nrFilmNormalKeys;
    const auto found = keys.find(index);
    return found != keys.end() ? found->second : -1;
}

void NVEncFilterKfm::trimNrFilmPlan(int keepK) {
    // live n60から13 source前より古い画像だけを退役させる。現在窓の最大後退6 sourceを覆う。
    // floor直前の1画像は境界の前隣接として残し、resolve中は要求k-1も明示的に保護する。
    const int floor = branchNrSourceFloor();
    while (m_nrFilmImages.size() > 1
        && m_nrFilmImages[0].lastSource < floor && m_nrFilmImages[1].lastSource < floor
        && (keepK < 0 || m_nrFilmOffset < keepK)) {
        const auto old = m_nrFilmImages.front();
        const bool rff = old.baseType == KFM_FRAME_RFF_24;
        auto& keys = rff ? m_nrFilmRffKeys : m_nrFilmNormalKeys;
        auto& retired = rff ? m_nrFilmRetiredRff : m_nrFilmRetiredNormal;
        keys.erase(old.index);
        retired = std::max(retired, old.index);
        m_nrFilmImages.pop_front();
        m_nrFilmOffset++;
    }
}

RGY_ERR NVEncFilterKfm::appendNrFilmImage(int baseType, int index, int keepK) {
    if (index < 0) return RGY_ERR_INVALID_PARAM;
    const bool rff = baseType == KFM_FRAME_RFF_24;
    auto& keys = rff ? m_nrFilmRffKeys : m_nrFilmNormalKeys;
    if (keys.find(index) != keys.end()) return RGY_ERR_NONE;
    // floorを越えて退役した物理画像への後退は、別kへの再登録で隠さず検出する。
    const int retired = rff ? m_nrFilmRetiredRff : m_nrFilmRetiredNormal;
    if (index <= retired) {
        AddMessage(RGY_LOG_ERROR, _T("NR filmの退役済み画像が再要求されました (type=%d, image=%d, retired=%d)。\n"), baseType, index, retired);
        return RGY_ERR_INVALID_CALL;
    }
    int lastSource = index;
    if (!rff) {
        if (!m_analyzer || m_analyzerOutputResults.empty()) return RGY_ERR_MORE_DATA;
        try {
            const auto& result = m_analyzerOutputResults[clamp(index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
            const auto info = m_analyzer->patterns().getFrame24(result.pattern, index);
            lastSource = std::max(0, (info.cycleIndex * 10 + info.fieldStartIndex + info.numFields - 1) >> 1);
        } catch (...) { return RGY_ERR_INVALID_CALL; }
        m_nrFilmLastNormal = std::max(m_nrFilmLastNormal, index);
        m_nrFilmNormalCount++;
    } else {
        m_nrFilmRffCount++;
    }
    keys[index] = m_nrFilmOffset + (int)m_nrFilmImages.size();
    m_nrFilmImages.push_back({ baseType, index, lastSource });
    trimNrFilmPlan(keepK);
    m_nrFilmPeak = std::max(m_nrFilmPeak, m_nrFilmImages.size());
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::appendNrFilmCoverage(const KfmSwitchTiming& timing, bool drain, int keepK) {
    if (!m_analyzer || m_analyzerOutputResults.empty()) return RGY_ERR_MORE_DATA;
    const int count = m_cachedSourceFrames / 5 * 4 + m_cachedSourceFrames % 5;
    const int begin = std::max(0, (timing.start60 / 10 - 1) * 4);
    const int end = std::min(count, ((timing.start60 + timing.duration60) / 10 + 2) * 4);
    std::vector<int> images;
    for (int j = begin; j < end; j++) {
        if (!drain && j / 4 >= (int)m_analyzerOutputResults.size()) continue;
        const auto& result = m_analyzerOutputResults[clamp(j / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
        try {
            const auto info = m_analyzer->patterns().getFrame24(result.pattern, j);
            const int first = info.cycleIndex * 10 + info.fieldStartIndex;
            const int total = m_cachedSourceFrames * 2;
            const int beginField = drain ? clamp(first, 0, std::max(0, total - 1)) : std::max(0, first);
            const int endField = drain ? clamp(first + info.numFields, beginField + 1, total) : std::max(beginField + 1, first + info.numFields);
            if (beginField < timing.start60 + timing.duration60 && endField > timing.start60) images.push_back(j);
        } catch (...) { return RGY_ERR_INVALID_CALL; }
    }
    // 選択n60がcanonical範囲を外れる位相でも、実画像のキーを近傍へ置き換えない。
    if (timing.baseType == KFM_FRAME_24) images.push_back(timing.frame24Index);
    std::sort(images.begin(), images.end());
    for (const int j : images) {
        const auto sts = appendNrFilmImage(KFM_FRAME_24, j, keepK);
        if (sts != RGY_ERR_NONE) return sts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::advanceNrFilmPlan(bool drain, cudaStream_t stream, int keepK) {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || !m_analyzer) return RGY_ERR_INVALID_CALL;
    auto& cursor = m_nrFilmCursor;
    if (cursor.complete) return RGY_ERR_NONE;
    // timing導出は現在位置から最大3 fieldだけ過去を読む。再試行に必要な範囲だけ残す。
    cursor.singleFrames.erase(cursor.singleFrames.begin(), cursor.singleFrames.lower_bound(std::max(0, cursor.n60 - 3)));
    const int total = m_cachedSourceFrames * 2;
    const int available = drain ? total : std::min(total, (int)m_analyzerOutputResults.size() * 10);
    auto finish = [&]() -> RGY_ERR {
        // 未出力の通常末尾はfilmの隣接として残す。hold画像を足す処理ではない。
        if (m_cachedSourceFrames > 0 && (!isRffProgressiveSource(m_cachedSourceFrames - 1, true) || cursor.lastBaseType == KFM_FRAME_24)) {
            const int count = m_cachedSourceFrames / 5 * 4 + m_cachedSourceFrames % 5;
            // 最後のRFF原画より前へ未選択weaveを復活させない。末尾の通常領域だけを補完する。
            const int afterRffField = (cursor.lastRffSource + 1) * 2;
            const int begin = std::max(m_nrFilmLastNormal + 1, std::max(0, (afterRffField / 10 - 1) * 4));
            for (int j = begin; j < count; j++) {
                try {
                    const auto& result = m_analyzerOutputResults[clamp(j / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
                    const auto info = m_analyzer->patterns().getFrame24(result.pattern, j);
                    if (cursor.lastRffSource >= 0 && info.cycleIndex * 10 + info.fieldStartIndex < afterRffField) continue;
                } catch (...) { return RGY_ERR_INVALID_CALL; }
                const auto sts = appendNrFilmImage(KFM_FRAME_24, j, keepK);
                if (sts != RGY_ERR_NONE) return sts;
            }
        }
        cursor.n60 = total;
        cursor.complete = true;
        return RGY_ERR_NONE;
    };
    if (cursor.n60 >= available) {
        if (drain && cursor.n60 >= total) return finish();
        return RGY_ERR_MORE_DATA;
    }
    if (m_analyzerOutputResults.empty()) return RGY_ERR_MORE_DATA;
    if ((cursor.n60 & 1) == 0 && isRffProgressiveSource(cursor.n60 >> 1, drain)) {
        if (!drain && cursor.n60 + 2 >= available) return RGY_ERR_MORE_DATA;
        const auto sts = appendNrFilmImage(KFM_FRAME_RFF_24, cursor.n60 >> 1, keepK);
        if (sts != RGY_ERR_NONE) return sts;
        cursor.lastRffSource = cursor.n60 >> 1;
        cursor.lastBaseType = KFM_FRAME_RFF_24;
        cursor.n60 += 2;
        cursor.slot++;
        return RGY_ERR_NONE;
    }
    KfmSwitchTiming timing;
    if (prm->kfm.mode == VppKfmMode::VFR) {
        if (!deriveSwitchTimingAtWithSingleFrames(timing, cursor.n60, available, cursor.singleFrames)) return RGY_ERR_MORE_DATA;
        if (!drain && timing.start60 + timing.duration60 >= available) return RGY_ERR_MORE_DATA;
        if (timing.baseType == KFM_FRAME_24 || timing.baseType == KFM_FRAME_30) {
            uint32_t count = 0;
            const auto sts = prepareNrMask(timing.baseType == KFM_FRAME_24 ? 0 : 1,
                timing.baseType == KFM_FRAME_24 ? timing.frame24Index : timing.sourceIndex, drain, false, stream, count, nullptr, nullptr);
            if (sts != RGY_ERR_NONE) return sts;
            if (count > 0 && (switchSingleFrameDurationEnabled() || (kfmDeint60BranchEnabled() && m_deint60Rtgmc))) {
                for (int n = timing.start60; n < timing.start60 + timing.duration60; n++) {
                    cursor.singleFrames.insert(n);
                }
                m_branchNrStats.maxSinglePlan = std::max(m_branchNrStats.maxSinglePlan, cursor.singleFrames.size());
                timing.duration60 = 1;
                timing.duration120 = 2;
                timing.numSourceFrames = 1;
            }
        }
        const auto sts = appendNrFilmCoverage(timing, drain, keepK);
        if (sts != RGY_ERR_NONE) return sts;
        cursor.n60 += timing.duration60;
        cursor.lastBaseType = timing.baseType;
        return RGY_ERR_NONE;
    }
    const bool afterRff = cursor.lastRffSource >= 0 && cursor.n60 == (cursor.lastRffSource + 1) * 2;
    if (!deriveTelecine24TimingAt(timing, cursor.n60, available, afterRff)) {
        if (!drain) return RGY_ERR_MORE_DATA;
        try {
            const int j = (int)m_analyzerOutputResults.size() * 4;
            const auto info = m_analyzer->patterns().getFrame24(m_analyzerOutputResults.back().pattern, j);
            timing.start60 = cursor.n60;
            timing.frame24Index = j;
            timing.sourceIndex = (info.cycleIndex * 10 + info.fieldStartIndex) >> 1;
            timing.duration60 = available - cursor.n60;
            timing.baseType = KFM_FRAME_24;
        } catch (...) { return finish(); }
    }
    int nextRff = -1;
    for (int n = (cursor.n60 + 2) & ~1; n <= timing.start60 + timing.duration60; n += 2) {
        if (isRffProgressiveSource(n >> 1, drain)) { nextRff = n; break; }
    }
    if (nextRff >= 0) {
        const auto* source = findSourceByIndexExact(nextRff >> 1);
        const int64_t target = source && source->timestamp >= 0 ? p24SlotAtInputPts(source->timestamp) : cursor.slot + 1;
        if (cursor.slot >= target) { cursor.n60 = nextRff; return RGY_ERR_NONE; }
        if (nextRff < timing.start60 + timing.duration60 || target - cursor.slot > 1) {
            // 境界holdは画像列へ登録しない。私有slotだけ進め、同じ境界の補完をまとめる。
            cursor.slot = std::max<int64_t>(cursor.slot + 1, target);
            cursor.n60 = nextRff;
            return RGY_ERR_NONE;
        }
    }
    if (drain && nextRff < 0 && timing.start60 + timing.duration60 >= available
        && m_p24InputEndPts >= m_p24InputOriginPts && cursor.slot >= p24SlotAtInputPts(m_p24InputEndPts)) {
        return finish();
    }
    if (!drain && timing.start60 + timing.duration60 >= available) return RGY_ERR_MORE_DATA;
    // 通常領域の位相変更で出力されないcanonical jも、NRの隣接として残す。
    // RFF直後だけはafterRffでskipしたweaveを復活させず、最初の選択jから新しい通常領域を始める。
    const int begin = cursor.lastRffSource < 0 || cursor.lastBaseType == KFM_FRAME_24
        ? std::min(timing.frame24Index, m_nrFilmLastNormal + 1) : timing.frame24Index;
    for (int j = begin; j <= timing.frame24Index; j++) {
        const auto sts = appendNrFilmImage(KFM_FRAME_24, j, keepK);
        if (sts != RGY_ERR_NONE) return sts;
    }
    cursor.n60 += timing.duration60;
    cursor.lastBaseType = KFM_FRAME_24;
    cursor.slot++;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::ensureNrFilmPlanThrough(int n60, bool drain, cudaStream_t stream) {
    trimNrFilmPlan();
    while (!m_nrFilmCursor.complete && m_nrFilmCursor.n60 <= n60) {
        const int beforeN60 = m_nrFilmCursor.n60;
        const int64_t beforeSlot = m_nrFilmCursor.slot;
        const auto sts = advanceNrFilmPlan(drain, stream);
        if (sts != RGY_ERR_NONE) return sts;
        // 成功はsource消費、境界slot補完、EOF確定のいずれか。入力長による固定回数制限は置かない。
        if (!m_nrFilmCursor.complete && m_nrFilmCursor.n60 <= beforeN60 && m_nrFilmCursor.slot <= beforeSlot) return RGY_ERR_INVALID_CALL;
        // 長い60p区間でもlive位置より古い潜在画像を溜め続けない。
        trimNrFilmPlan();
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::resolveNrFilmWindow(const KfmSwitchTiming& timing, bool drain, cudaStream_t stream,
    int& index, int& length) {
    auto sts = ensureNrFilmPlanThrough(timing.start60, drain, stream);
    if (sts != RGY_ERR_NONE) return sts;
    const int image = timing.baseType == KFM_FRAME_RFF_24 ? timing.sourceIndex : timing.frame24Index;
    index = nrFilmImageKey(timing.baseType, image);
    if (index < 0) {
        AddMessage(RGY_LOG_ERROR, _T("NR film計画に画像キーがありません (type=%d, image=%d, n60=%d)。\n"), timing.baseType, image, timing.start60);
        return RGY_ERR_INVALID_CALL;
    }
    while (index + 1 >= m_nrFilmOffset + (int)m_nrFilmImages.size() && !m_nrFilmCursor.complete) {
        const int beforeN60 = m_nrFilmCursor.n60;
        const int64_t beforeSlot = m_nrFilmCursor.slot;
        sts = advanceNrFilmPlan(drain, stream, std::max(0, index - 1));
        if (sts != RGY_ERR_NONE) return sts;
        if (!m_nrFilmCursor.complete && m_nrFilmCursor.n60 <= beforeN60 && m_nrFilmCursor.slot <= beforeSlot) return RGY_ERR_INVALID_CALL;
    }
    length = m_nrFilmOffset + (int)m_nrFilmImages.size();
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::prepareNrMask(int branch, int index, bool drain, bool needMask, cudaStream_t stream,
    uint32_t& count, RGYFrameInfo **mask, RGYCudaEvent *event) {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || branch < 0 || branch > 1 || index < 0) return RGY_ERR_INVALID_PARAM;
    count = 0;
    if (mask) *mask = nullptr;
    if (event) *event = RGYCudaEvent();
    const bool useCache = prm->kfm.rff;
    bool found = false;
    if (useCache) {
        for (const auto& entry : m_nrMaskCounts[branch]) {
            if (entry.index == index) { count = entry.count; found = true; break; }
        }
    }
    const bool forceFullMask = !kfmUseLazyCombeMask() || m_fpFrameInfo != nullptr || stageDumpRequested(index);
    const bool canPatch = kfmDeint60BranchEnabled() && m_deint60Rtgmc;
    if (found && (!needMask || (!forceFullMask && (!canPatch || count == 0)))) {
        if (needMask) m_kfmProfile.fullCombeMaskAvoided++;
        return RGY_ERR_NONE;
    }
    auto sts = RGY_ERR_NONE;
    const int length = branch == 0
        ? (prm->kfm.rff ? (int)m_analyzerOutputResults.size() * 4 : m_cachedSourceFrames / 5 * 4 + m_cachedSourceFrames % 5)
        : m_cachedSourceFrames;
    std::array<RGYFrameInfo *, 3> supers = {};
    std::vector<RGYCudaEvent> maskWaits;
    for (int i = 0; i < 3; i++) {
        const int neighbor = index + i - 1;
        if (neighbor < 0 || (drain && neighbor >= length && (i != 1 || !prm->kfm.rff))) continue;
        if (!m_nrSuperWork[i]) {
            auto info = prm->frameOut;
            info.width = std::max(1, info.width >> 1);
            info.height = std::max(1, info.height >> 2);
            m_nrSuperWork[i] = kfmCreateFrameBuffer(info);
            if (!m_nrSuperWork[i]) return RGY_ERR_MEMORY_ALLOC;
        }
        supers[i] = &m_nrSuperWork[i]->frame;
        RGYCudaEvent ready;
        sts = getCachedCleanSuper(branch == 0 ? KFM_CLEAN_SUPER_24 : KFM_CLEAN_SUPER_30,
            neighbor, supers[i], &supers[i], drain, stream, {}, &ready);
        if (sts != RGY_ERR_NONE) return sts;
        if (ready.valid()) maskWaits.push_back(ready);
    }
    if (!supers[1]) return RGY_ERR_INVALID_CALL;
    if (!supers[0]) supers[0] = supers[1];
    if (!supers[2]) supers[2] = supers[1];
    RGYFrameInfo *flag = nullptr, *contains = nullptr, *fullMask = nullptr;
    sts = ensureMaskBranchFrames(&flag, &contains, &fullMask, supers[1], branch == 0 ? _T("24p") : _T("30p"));
    if (sts != RGY_ERR_NONE) return sts;
    KfmContainsCombeReadback readback;
    RGYCudaEvent maskEvent;
    // 旧24/30p経路と同じく、patch不要ならfull maskを生成しない。診断出力時は従来どおり生成する。
    bool fullMaskGenerated = needMask && (forceFullMask || (found && count > 0 && canPatch));
    sts = renderMaskBranch(flag, contains, fullMask, supers[0], supers[1], supers[2],
        "nr-switch-flag", "nr-contains-combe", "nr-combe-mask", fullMaskGenerated, stream, maskWaits, &maskEvent, found ? nullptr : &readback);
    if (sts != RGY_ERR_NONE) return sts;
    if (!found) {
        KfmProfileScope profile(m_kfmProfile, m_kfmProfile.nrMaskWait);
        sts = resolveContainsCombeCount(readback, &count);
    }
    if (sts != RGY_ERR_NONE) return sts;
    if (useCache && !found) {
        m_nrMaskCounts[branch].push_back({ index, count });
        while (m_nrMaskCounts[branch].size() > 64) m_nrMaskCounts[branch].pop_front();
    }
    if (needMask && canPatch && count > 0 && !fullMaskGenerated) {
        RGYCudaEvent fullMaskEvent;
        sts = renderCombeMask(fullMask, flag, supers[1], "nr-combe-mask", stream, { maskEvent }, &fullMaskEvent);
        if (sts != RGY_ERR_NONE) return sts;
        maskEvent = fullMaskEvent;
        fullMaskGenerated = true;
    }
    if (needMask && !fullMaskGenerated) m_kfmProfile.fullCombeMaskAvoided++;
    if (mask && fullMaskGenerated) *mask = fullMask;
    if (event) *event = maskEvent;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::renderBranchNr(RGYFrameInfo **output, KfmSwitchTiming& timing, bool drain, bool fixed24,
    cudaStream_t stream, RGYCudaEvent *event) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm || !output) return RGY_ERR_INVALID_PARAM;
    const int branch = timing.baseType == KFM_FRAME_24 || timing.baseType == KFM_FRAME_RFF_24 ? 0 : 1;
    const int imageIndex = timing.baseType == KFM_FRAME_24 ? timing.frame24Index : timing.sourceIndex;
    int index = imageIndex;
    int length = branch == 0 ? m_cachedSourceFrames / 5 * 4 + m_cachedSourceFrames % 5 : m_cachedSourceFrames;
    if (!m_nrBranches[branch]) return RGY_ERR_INVALID_CALL;
    if (branch == 0 && prm->kfm.rff) {
        const auto sts = resolveNrFilmWindow(timing, drain, stream, index, length);
        if (sts != RGY_ERR_NONE) return sts;
    } else if (index < 0 || index >= length || (!drain && index + 1 >= length)) {
        return RGY_ERR_MORE_DATA;
    }
    auto& result = m_nrResults[branch];
    if (!result.frame || result.index != index) {
        const bool continuous = m_nrRunLastIndex[branch] >= 0 && index == m_nrRunLastIndex[branch] + 1;
        // 借用したNR出力は次の同枝mutationで書き換わる。失敗時にも旧keyで返さない。
        result = {};
        m_nrRunLastIndex[branch] = -1;
        auto& nr = m_nrBranches[branch];
        if (!continuous) {
            // 旧zero-copy cacheがbaseをpinしたまま新しい3枚を確保しない。
            nr->resetTemporalState();
            m_branchNrStats.nrResets++;
        }
        std::array<std::shared_ptr<CUFrameBuf>, 3> bases;
        std::array<RGYCudaEvent, 3> ready;
        std::array<RGYFrameInfo, 3> inputViews;
        const int begin = continuous ? 2 : index > 0 ? 0 : 1;
        const int end = index + 1 < length ? 3 : 2;
        for (int i = begin; i < end; i++) {
            const auto beforeDraws = m_branchNrStats.baseDraws;
            const auto sts = getNrBase(branch, index + i - 1, drain, stream, bases[i], ready[i]);
            if (i != 1) m_branchNrStats.neighborDraws += m_branchNrStats.baseDraws - beforeDraws;
            if (sts != RGY_ERR_NONE) return sts;
            // base自身のdataListには付けず、cacheへの受渡しviewだけで所有者を渡す。
            inputViews[i] = bases[i]->frame;
            inputViews[i].dataList.push_back(std::make_shared<RGYFrameDataDegrainInputRef>(bases[i]));
        }
        if (continuous) {
            m_branchNrStats.continuousFeeds++;
        } else {
            for (int i = begin; i <= 1; i++) {
                const auto sts = nr->feedFrameOnly(&inputViews[i], stream, { ready[i] });
                if (sts != RGY_ERR_NONE) return sts;
            }
        }
        RGYFrameInfo *nrOutput[2] = {};
        int count = 0;
        RGYCudaEvent nrEvent;
        auto sts = kfmWaitEvents(stream, end == 3 ? std::vector<RGYCudaEvent>{ ready[2] } : std::vector<RGYCudaEvent>{});
        if (sts != RGY_ERR_NONE) return sts;
        sts = nr->filter(end == 3 ? &inputViews[2] : nullptr, nrOutput, &count, stream);
        if (sts == RGY_ERR_NONE) sts = kfmRecordEvent(stream, &nrEvent);
        if (sts != RGY_ERR_NONE) return sts;
        if (count != 1 || !nrOutput[0] || nrOutput[0]->inputFrameId != index) {
            AddMessage(RGY_LOG_ERROR, _T("KFM枝NRの出力が中央画像と一致しません(branch=%d, index=%d, count=%d, outputId=%d)。\n"),
                branch, index, count, nrOutput[0] ? nrOutput[0]->inputFrameId : -1);
            return RGY_ERR_INVALID_CALL;
        }
        // 同kはfilterを呼ばず保持される。workへの読取りは次filterの書込みより先に
        // 同じin-order queueへ投入するため、中間の所有画像へのコピーは不要。
        result.frame = nrOutput[0];
        result.event = nrEvent;
        result.index = index;
        m_nrRunLastIndex[branch] = index;
        m_branchNrStats.nrFrames++;
    } else {
        m_branchNrStats.resultHits++;
    }
    auto out = nextWorkFrame();
    if (!out) return RGY_ERR_INVALID_CALL;
    RGYCudaEvent outEvent;
    auto sts = kfmCopyFrame(out, result.frame, nullptr, stream, { result.event }, &outEvent);
    if (sts != RGY_ERR_NONE) return sts;
    copyFramePropWithoutRes(out, result.frame);
    // NR内部の連続kを外へ漏らさず、通常画像の識別番号を維持する。
    if (branch == 0) out->inputFrameId = imageIndex;
    if (timing.baseType == KFM_FRAME_RFF_24) {
        *output = out;
        if (event) *event = outEvent;
        return RGY_ERR_NONE;
    }
    RGYFrameInfo *mask = nullptr;
    RGYCudaEvent maskEvent;
    uint32_t count = 0;
    sts = prepareNrMask(branch, imageIndex, drain, true, stream, count, &mask, &maskEvent);
    if (sts != RGY_ERR_NONE) return sts;
    const bool patch = kfmDeint60BranchEnabled() && m_deint60Rtgmc && count > 0;
    int patchN60 = timing.start60;
    if (count > 0 && !fixed24 && (switchSingleFrameDurationEnabled() || (kfmDeint60BranchEnabled() && m_deint60Rtgmc))) {
        applyCombedSingleFrameDuration(timing);
    }
    if (patch && fixed24) {
        patchN60 = telecine24PatchN60(imageIndex);
    }
    if (patch && patchN60 >= 0) {
        sts = lazyDeint60Enabled(*prm) ? m_deint60Lane.ensureRange(patchN60, patchN60 + 1, stream) : RGY_ERR_NONE;
        if (sts != RGY_ERR_NONE) return sts;
        std::vector<RGYCudaEvent> waits{ outEvent, maskEvent };
        const auto *deint60 = findDeint60Frame(patchN60, &waits);
        if (!deint60) return RGY_ERR_MORE_DATA;
        auto patched = nextWorkFrame();
        if (!patched) return RGY_ERR_INVALID_CALL;
        sts = patchCombe(patched, out, deint60, mask, imageIndex, "nr-patch-combe", stream, waits, &outEvent);
        if (sts != RGY_ERR_NONE) return sts;
        out = patched;
    }
    *output = out;
    if (event) *event = outEvent;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::runNrFilter(RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrame,
    cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (!ppOutputFrame) {
        return RGY_ERR_INVALID_PARAM;
    }
    *ppOutputFrame = nullptr;
    if (!m_nrFilter) {
        *ppOutputFrame = pInputFrame;
        return RGY_ERR_NONE;
    }

    auto sts = kfmWaitEvents(stream, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    RGYFrameInfo *nrOutFrames[2] = {};
    int nrOutNum = 0;
    sts = m_nrFilter->filter(pInputFrame, nrOutFrames, &nrOutNum, stream);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to run KFM NR Auto degrain filter: %s.\n"), get_err_mes(sts));
        return sts;
    }
    if (nrOutNum > 1) {
        AddMessage(RGY_LOG_ERROR, _T("KFM NR Auto degrain returned unexpected output count %d.\n"), nrOutNum);
        return RGY_ERR_INVALID_CALL;
    }
    *ppOutputFrame = (nrOutNum > 0) ? nrOutFrames[0] : nullptr;
    if (*ppOutputFrame) {
        sts = kfmRecordEvent(stream, event);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::emitOutputFrame(RGYFrameInfo *pFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    cudaStream_t stream, const RGYCudaEvent &frameEvent, RGYCudaEvent *event, RGYFrameInfo *reservedOutputFrame) {
    if (!pFrame || !ppOutputFrames || !pOutputFrameNum) {
        return RGY_ERR_INVALID_PARAM;
    }
    if (reservedOutputFrame && (m_nrFilter || reservedOutputFrame != pFrame)) {
        return RGY_ERR_INVALID_CALL;
    }
    RGYFrameInfo *emitFrame = pFrame;
    RGYCudaEvent nrEvent;
    if (m_nrFilter) {
        std::vector<RGYCudaEvent> nrWaitEvents;
        if (frameEvent.valid()) {
            nrWaitEvents.push_back(frameEvent);
        }
        auto sts = runNrFilter(pFrame, &emitFrame, stream, nrWaitEvents, &nrEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (!emitFrame) {
            if (event && nrEvent.valid()) {
                *event = nrEvent;
            }
            return RGY_ERR_NONE;
        }
    }
    auto outputFrame = reservedOutputFrame ? reservedOutputFrame : nextOutputFrame();
    if (!outputFrame || !outputFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    std::vector<RGYCudaEvent> copyWaitEvents;
    if (nrEvent.valid()) {
        copyWaitEvents.push_back(nrEvent);
    } else if (frameEvent.valid()) {
        copyWaitEvents.push_back(frameEvent);
    }
    RGYCudaEvent outputEvent;
    if (outputFrame != emitFrame) {
        auto sts = kfmWaitEvents(stream, copyWaitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_copy_frame(outputFrame, emitFrame, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM output frame: %s.\n"), get_err_mes(sts));
            return sts;
        }
        sts = kfmRecordEvent(stream, &outputEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        copyFramePropWithoutRes(outputFrame, emitFrame);
    } else if (!copyWaitEvents.empty()) {
        outputEvent = copyWaitEvents.back();
    }
    kfmEraseInternalFrameData(outputFrame);
    if (event) {
        if (outputEvent.valid()) {
            *event = outputEvent;
        }
    }
    ppOutputFrames[(*pOutputFrameNum)++] = outputFrame;
    writeFrameInfoDump("output", outputFrame);
    writeFrameTimecode(outputFrame);
    m_timecodeFrameIndex++;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::queueVfrOutputFrame(const RGYFrameInfo *pFrame, cudaStream_t stream, const RGYCudaEvent &frameEvent) {
    if (!pFrame || !pFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    KfmPendingVfrOutput pending;
    RGYFrameInfo *pendingFrame = nullptr;
    if (m_nrFilter) {
        pending.frame = acquireKfmFrame(*pFrame, _T("VFR delayed output"));
        if (!pending.frame) {
            return RGY_ERR_MEMORY_ALLOC;
        }
        pendingFrame = &pending.frame->frame;
    } else {
        pending.outputFrameIndex = m_outputBufferIndex;
        const auto duplicate = std::find_if(m_pendingVfrOutputs.begin(), m_pendingVfrOutputs.end(), [&pending](const KfmPendingVfrOutput& queued) {
            return queued.outputFrameIndex == pending.outputFrameIndex;
        });
        if (duplicate != m_pendingVfrOutputs.end()) {
            AddMessage(RGY_LOG_ERROR, _T("KFM VFR出力バッファ枠%dは予約済みです。\n"), pending.outputFrameIndex);
            return RGY_ERR_INVALID_CALL;
        }
        if (!m_sharedOutputs.empty()) {
            auto& slot = m_sharedOutputs[pending.outputFrameIndex];
            if (pFrame == &slot.info) {
                pending.event = frameEvent;
                nextOutputFrame();
                m_pendingVfrOutputs.push_back(std::move(pending));
                return RGY_ERR_NONE;
            }
            slot.owner.reset();
        }
        // 完成画像を持つwork枠と予約済みoutput枠の所有権を交換する。
        // pending中は出力枠に画像を保持し、完了イベントもコピーせず引き継ぐ。
        const auto work = std::find_if(m_workFrameBuf.begin(), m_workFrameBuf.end(), [pFrame](const auto& frame) {
            return frame && &frame->frame == pFrame;
        });
        if (work != m_workFrameBuf.end()) {
            std::swap(*work, m_frameBuf[pending.outputFrameIndex]);
            pendingFrame = nextOutputFrame();
            pending.event = frameEvent;
            m_pendingVfrOutputs.push_back(std::move(pending));
            return RGY_ERR_NONE;
        }
        pendingFrame = nextOutputFrame();
        if (!pendingFrame || !pendingFrame->ptr[0]) {
            return RGY_ERR_INVALID_CALL;
        }
    }
    std::vector<RGYCudaEvent> copyWaitEvents;
    if (frameEvent.valid()) {
        copyWaitEvents.push_back(frameEvent);
    }
    auto sts = kfmWaitEvents(stream, copyWaitEvents);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = run_kfm_copy_frame(pendingFrame, pFrame, stream);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM VFR delayed output frame: %s.\n"), get_err_mes(sts));
        return sts;
    }
    sts = kfmRecordEvent(stream, &pending.event);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    copyFramePropWithoutRes(pendingFrame, pFrame);
    m_pendingVfrOutputs.push_back(std::move(pending));
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::emitPendingVfrOutput(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    cudaStream_t stream, RGYCudaEvent *event) {
    if (m_pendingVfrOutputs.empty()) {
        return RGY_ERR_NONE;
    }
    auto pending = std::move(m_pendingVfrOutputs.front());
    m_pendingVfrOutputs.pop_front();
    if (pending.outputFrameIndex >= 0) {
        if (pending.outputFrameIndex >= (int)m_frameBuf.size() || !m_frameBuf[pending.outputFrameIndex]) {
            return RGY_ERR_INVALID_CALL;
        }
        auto outputFrame = !m_sharedOutputs.empty() && m_sharedOutputs[pending.outputFrameIndex].owner
            ? &m_sharedOutputs[pending.outputFrameIndex].info : &m_frameBuf[pending.outputFrameIndex]->frame;
        return emitOutputFrame(outputFrame, ppOutputFrames, pOutputFrameNum, stream, pending.event, event, outputFrame);
    }
    if (!pending.frame || !pending.frame->frame.ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return emitOutputFrame(&pending.frame->frame, ppOutputFrames, pOutputFrameNum, stream, pending.event, event);
}

RGY_ERR NVEncFilterKfm::emitPendingVfrOutputs(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    cudaStream_t stream, RGYCudaEvent *event, int keepFrames) {
    keepFrames = std::max(0, keepFrames);
    const int maxOutputFrames = std::min<int>((int)m_frameBuf.size(), KFM_MAX_OUTPUT_FRAMES);
    while ((int)m_pendingVfrOutputs.size() > keepFrames && *pOutputFrameNum < maxOutputFrames) {
        const int outputFrameNumBefore = *pOutputFrameNum;
        auto sts = emitPendingVfrOutput(ppOutputFrames, pOutputFrameNum, stream, event);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (*pOutputFrameNum == outputFrameNumBefore) {
            break;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::drainNrFilter(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    cudaStream_t stream, RGYCudaEvent *event) {
    if (!m_nrFilter || !ppOutputFrames || !pOutputFrameNum) {
        return RGY_ERR_NONE;
    }
    RGYFrameInfo *emitFrame = nullptr;
    RGYCudaEvent nrEvent;
    auto sts = runNrFilter(nullptr, &emitFrame, stream, {}, &nrEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (!emitFrame) {
        return RGY_ERR_NONE;
    }
    if (event && nrEvent.valid()) {
        *event = nrEvent;
    }
    kfmEraseInternalFrameData(emitFrame);
    ppOutputFrames[(*pOutputFrameNum)++] = emitFrame;
    writeFrameInfoDump("output", emitFrame);
    writeFrameTimecode(emitFrame);
    m_timecodeFrameIndex++;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::processMainRtgmcOutputs(const NVEncFilterParamKfm& prm, RGYFrameInfo **rtgmcOutFrames, int rtgmcOutNum, bool drain,
    RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event) {
    if (rtgmcOutNum <= 0) {
        return RGY_ERR_NONE;
    }
    auto sts = RGY_ERR_NONE;
    for (int i = 0; i < rtgmcOutNum; i++) {
        const auto *sourceEntry = findSourceByFrame(rtgmcOutFrames[i]);
        if (!sourceEntry || !sourceEntry->frame || !sourceEntry->frame->frame.ptr[0]) {
            AddMessage(RGY_LOG_ERROR, _T("KFM source frame is missing for output inputFrameId=%d.\n"), rtgmcOutFrames[i]->inputFrameId);
            return RGY_ERR_INVALID_CALL;
        }
        m_p60LastProcessedSourceIndex = std::max(m_p60LastProcessedSourceIndex, sourceEntry->sourceIndex);
        if (m_p60LastRtgmcSourceIndex != sourceEntry->sourceIndex) {
            m_p60LastRtgmcSourceIndex = sourceEntry->sourceIndex;
            m_p60RtgmcFieldInSource = 0;
        } else {
            m_p60RtgmcFieldInSource++;
        }
        const int nominalN60 = sourceEntry->sourceIndex * 2 + std::min(m_p60RtgmcFieldInSource, 1);
        if (prm.kfm.mode == VppKfmMode::P60 && prm.kfm.rff && isRffProgressiveSource(sourceEntry->sourceIndex, drain)) {
            if (m_p60LastRffSourceIndex == sourceEntry->sourceIndex) {
                continue;
            }
            m_p60LastRffSourceIndex = sourceEntry->sourceIndex;
            if (prm.kfm.ucf) {
                sts = resolveUcfNoiseResults(sourceEntry->sourceIndex + 3, stream);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
            const auto& sourceFrame = sourceEntry->frame->frame;
            const int outputFields = (sourceFrame.flags & RGY_FRAME_FLAG_RFF) ? 3 : 2;
            const int64_t basePts = sourceFrame.timestamp >= 0 ? sourceFrame.timestamp : rtgmcOutFrames[i]->timestamp;
            for (int field = 0; field < outputFields; field++) {
                auto out = nextWorkFrame();
                if (!out) {
                    return RGY_ERR_INVALID_CALL;
                }
                auto directWaitEvents = wait_events;
                if (sourceEntry->event.valid()) {
                    directWaitEvents.push_back(sourceEntry->event);
                }
                auto directSts = kfmWaitEvents(stream, directWaitEvents);
                if (directSts != RGY_ERR_NONE) {
                    return directSts;
                }
                directSts = run_kfm_copy_frame(out, &sourceFrame, stream);
                if (directSts != RGY_ERR_NONE) {
                    return directSts;
                }
                RGYCudaEvent directEvent;
                directSts = kfmRecordEvent(stream, &directEvent);
                if (directSts != RGY_ERR_NONE) {
                    return directSts;
                }
                copyFramePropWithoutRes(out, &sourceFrame);
                out->timestamp = basePts + rffFieldOffset(field);
                out->duration = std::max<int64_t>(1, rffFieldOffset(field + 1) - rffFieldOffset(field));
                out->picstruct = RGY_PICSTRUCT_FRAME;
                out->flags = (RGY_FRAME_FLAGS)(out->flags & ~(RGY_FRAME_FLAG_RFF | RGY_FRAME_FLAG_RFF_COPY | RGY_FRAME_FLAG_RFF_TFF | RGY_FRAME_FLAG_RFF_BFF));
                directSts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, stream, directEvent, event);
                if (directSts != RGY_ERR_NONE) {
                    return directSts;
                }
            }
            continue;
        }
        auto out = nextWorkFrame();
        if (!out) {
            return RGY_ERR_INVALID_CALL;
        }
        auto frameWaitEvents = wait_events;
        if (sourceEntry->event.valid()) {
            frameWaitEvents.push_back(sourceEntry->event);
        }
        // RTGMCの出力は入力より遅れるため、合成する原画を中心に静止判定する。
        RGYCudaEvent staticEvent;
        sts = analyzeStaticFlag(sourceEntry->sourceIndex, stream, frameWaitEvents, &staticEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (staticEvent.valid()) {
            frameWaitEvents.push_back(staticEvent);
        }
        const auto source = &sourceEntry->frame->frame;
        RGYCudaEvent mergeEvent;
        sts = mergeStatic(out, rtgmcOutFrames[i], source, stream, frameWaitEvents, &mergeEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (prm.kfm.ucf) {
            auto ucfOut = nextWorkFrame();
            if (!ucfOut) {
                return RGY_ERR_INVALID_CALL;
            }
            std::vector<RGYCudaEvent> ucfWaitEvents = frameWaitEvents;
            if (mergeEvent.valid()) {
                ucfWaitEvents.push_back(mergeEvent);
            }
            sts = resolveUcfNoiseResults((nominalN60 >> 1) + 3, stream);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            const auto *ucfInput = selectUcfDecomb60Frame(nominalN60, out, &ucfWaitEvents);
            RGYCudaEvent ucfEvent;
            sts = copyUcfFrame(prm, ucfOut, ucfInput, stream, ucfWaitEvents, &ucfEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            copyFramePropWithoutRes(ucfOut, out);
            sts = emitOutputFrame(ucfOut, ppOutputFrames, pOutputFrameNum, stream, ucfEvent, event);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        } else {
            sts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, stream, mergeEvent, event);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::drainMainRtgmcBranch(const NVEncFilterParamKfm& prm, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    cudaStream_t stream, RGYCudaEvent *event) {
    if (!m_rtgmc) {
        return RGY_ERR_NONE;
    }
    const auto maxDrainIterations = std::max(256, m_cachedSourceFrames * 4 + 256);
    for (int iter = 0; *pOutputFrameNum == 0 && !m_rtgmc->drainComplete(); iter++) {
        if (iter >= maxDrainIterations) {
            AddMessage(RGY_LOG_ERROR, _T("KFM main RTGMC drain did not complete after %d iterations.\n"), maxDrainIterations);
            return RGY_ERR_INVALID_CALL;
        }
        int rtgmcOutNum = 0;
        RGYFrameInfo *rtgmcOutFrames[8] = { 0 };
        RGYCudaEvent rtgmcEvent;
        auto sts = m_rtgmc->filter(nullptr, rtgmcOutFrames, &rtgmcOutNum, stream, {}, &rtgmcEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        std::vector<RGYCudaEvent> processWaitEvents;
        if (rtgmcEvent.valid()) {
            processWaitEvents.push_back(rtgmcEvent);
        }
        sts = processMainRtgmcOutputs(prm, rtgmcOutFrames, rtgmcOutNum, true, ppOutputFrames, pOutputFrameNum, stream, processWaitEvents, event);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::analyzeUcfNoiseDebug(cudaStream_t stream) {
    if (m_ucfNoiseCache.size() < 3) {
        return RGY_ERR_NONE;
    }
    while (m_ucfNoiseCache.size() >= 3) {
        const auto& noise0 = m_ucfNoiseCache[0];
        const auto& noise1 = m_ucfNoiseCache[1];
        const auto& noise2 = m_ucfNoiseCache[2];
        if (noise0.fieldIndex < 0 || (noise0.fieldIndex & 1) != 0
            || noise1.fieldIndex != noise0.fieldIndex + 1
            || noise2.fieldIndex != noise0.fieldIndex + 2) {
            m_ucfNoiseCache.pop_front();
            continue;
        }
        const int sourceIndex = noise0.fieldIndex >> 1;
        const auto *source0 = findSourceByIndexExact(sourceIndex);
        const auto *source1 = findSourceByIndexExact(sourceIndex + 1);
        if (!source0 || !source1 || !source0->paddedFrame || !source1->paddedFrame) {
            break;
        }
        auto sts = submitUcfNoiseResult(noise0, noise1, noise2, *source0, *source1, stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_ucfNoiseCache.pop_front();
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::KfmPendingUcfNoiseResult::Batch::readback(cudaStream_t stream) {
    auto sts = err_to_rgy(cudaMemcpyAsync(buf->ptrHost, buf->ptrDevice, sizeof(RGYKFM::NoiseResult) * 2 * count, cudaMemcpyDeviceToHost, stream));
    if (sts != RGY_ERR_NONE) return sts;
    // CPUから参照するので、ストリームの記録だけではなく転送完了イベントを用意する。
    return ready.recordSync(stream);
}

RGY_ERR NVEncFilterKfm::submitUcfNoiseResult(const KfmCachedUcfNoise& noise0, const KfmCachedUcfNoise& noise1, const KfmCachedUcfNoise& noise2,
    const KfmCachedSource& source0, const KfmCachedSource& source1, cudaStream_t stream) {
    if ((!noise0.frame && !noise0.constantNoise) || (!noise1.frame && !noise1.constantNoise)
        || (!noise2.frame && !noise2.constantNoise) || !source0.paddedFrame || !source1.paddedFrame) {
        return RGY_ERR_INVALID_CALL;
    }

    KfmPendingUcfNoiseResult pending;
    pending.sourceIndex = noise0.fieldIndex >> 1;
    pending.meta.srcw = source0.frame->frame.width;
    pending.meta.srch = source0.frame->frame.height;
    pending.meta.srcUVw = pending.meta.srcw >> 1;
    pending.meta.srcUVh = pending.meta.srch >> 1;
    // 定数noiseでも、判定の正規化とデバッグ出力に使うcrop後の寸法は従来どおり保持する。
    auto noiseInfo = noise0.frame ? noise0.frame->frame : source0.frame->frame;
    if (noise0.constantNoise) {
        noiseInfo.width -= 8;
        noiseInfo.height = (noiseInfo.height >> 1) - 8;
        noiseInfo.singleAlloc = false;
    }
    const auto noiseY = getPlane(&noiseInfo, RGY_PLANE_Y);
    const auto noiseUV = (RGY_CSP_PLANES[noiseInfo.csp] > 1) ? getPlane(&noiseInfo, RGY_PLANE_U) : RGYFrameInfo();
    pending.meta.noisew = noiseY.width;
    pending.meta.noiseh = noiseY.height;
    pending.meta.noiseUVw = noiseUV.ptr[0] ? (kfmCspHasInterleavedUV(noiseInfo.csp) ? (noiseUV.width >> 1) : noiseUV.width) : 0;
    pending.meta.noiseUVh = noiseUV.ptr[0] ? noiseUV.height : 0;

    // ダンプ対象の境界で実画像と定数のエントリが混在しても、Gaussなしのnoise和はすべて0。
    const bool constantNoise = noise0.constantNoise || noise1.constantNoise || noise2.constantNoise;
    if (constantNoise || (kfmUseFusedUcfPreprocess() && !stageDumpRequested(noise0.fieldIndex))) {
        const int planes = RGY_CSP_PLANES[noiseInfo.csp];
        const auto noisePlane = [&](const KfmCachedUcfNoise& noise, RGY_PLANE plane) {
            RGYFrameInfo info;
            info.csp = noiseInfo.csp;
            return constantNoise ? info : getPlane(&noise.frame->frame, plane);
        };
        auto sts = kfmWaitEvents(stream, { noise0.event, noise1.event, noise2.event, source0.paddedEvent, source1.paddedEvent, m_ucfAnalysisReady });
        if (sts != RGY_ERR_NONE) return sts;
        using Batch = KfmPendingUcfNoiseResult::Batch;
        if (!m_pendingUcfNoiseResults.empty()) pending.batch = m_pendingUcfNoiseResults.back().batch;
        if (!pending.batch || pending.batch->resolved || pending.batch->count == Batch::capacity) {
            pending.batch = std::make_shared<Batch>();
            pending.batch->buf = acquireUcfNoiseResultBuf(sizeof(RGYKFM::NoiseResult) * 2 * Batch::capacity);
            if (!pending.batch->buf) return RGY_ERR_MEMORY_ALLOC;
        }
        auto& batch = *pending.batch;
        const int base = 2 * batch.count;
        auto *result = (RGYKFM::NoiseResult *)batch.buf->ptrDevice + base;
        sts = err_to_rgy(cudaMemsetAsync(result, 0, 2 * sizeof(*result), stream));
        if (sts != RGY_ERR_NONE) return sts;
        for (int i = 0; i < planes; i++) {
            const auto plane = (RGY_PLANE)i;
            const auto n0 = noisePlane(noise0, plane);
            const auto n1 = noisePlane(noise1, plane);
            const auto n2 = noisePlane(noise2, plane);
            const auto d0 = getPlane(&source0.paddedFrame->frame, plane);
            const auto d1 = getPlane(&source1.paddedFrame->frame, plane);
            const int vpad = KFM_SOURCE_VPAD >> ((i != 0 && RGY_CSP_CHROMA_FORMAT[d0.csp] == RGY_CHROMAFMT_YUV420) ? 1 : 0);
            const int height = d0.height - 2 * vpad;
            const int nw4 = (n0.width & 3) ? 0 : n0.width >> 2;
            const int dw4 = (d0.width & 3) ? 0 : d0.width >> 2;
            if (std::max(nw4, dw4) <= 0 || std::max(n0.height, height) <= 0) continue;
            sts = run_kfm_ucf_analyze_fused(result, i == 0 ? 0 : 1, &n0, &n1, &n2, &d0, &d1, nw4, dw4, height, vpad, stream);
            if (sts != RGY_ERR_NONE) return sts;
        }
        m_ucfAnalysisReady.recordStream(stream);
        pending.segments.push_back({base, 1, 0});
        pending.segments.push_back({base + 1, 1, 1});
        // 満杯なら先行転送し、端数は最初に結果が必要になった時点でまとめて転送する。
        if (++batch.count == Batch::capacity) {
            sts = batch.readback(stream);
            if (sts != RGY_ERR_NONE) return sts;
        } else {
            batch.ready.recordStream(stream);
        }
        m_pendingUcfNoiseResults.push_back(std::move(pending));
        return RGY_ERR_NONE;
    }

    std::vector<RGYCudaEvent> events;
    int partialCount = 0;
    const int localX = 32;
    const int localY = 8;
    const auto reservePartials = [&](int width4, int height) {
        return divCeil(width4, localX) * divCeil(height, localY);
    };
    const auto addPartialCount = [&](const RGYFrameInfo *frame, bool diff) {
        const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[frame->csp];
        const int planes = RGY_CSP_PLANES[frame->csp];
        for (int iplane = 0; iplane < planes; iplane++) {
            const auto plane = getPlane(frame, (RGY_PLANE)iplane);
            const int width4 = plane.width >> 2;
            const bool chromaPlane = iplane != 0 && chromaFmt != RGY_CHROMAFMT_MONOCHROME;
            const int yShift = (chromaPlane && chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0;
            const int vpad = KFM_SOURCE_VPAD >> yShift;
            const int height = diff ? plane.height - vpad * 2 : plane.height;
            if (width4 > 0 && height > 0 && (plane.width & 3) == 0) {
                partialCount += reservePartials(width4, height);
            }
        }
    };
    addPartialCount(&noise0.frame->frame, false);
    addPartialCount(&source0.paddedFrame->frame, true);
    if (partialCount <= 0) {
        RGYKFM::NoiseResult results[2] = {};
        pushUcfNoiseResultDump(pending.sourceIndex, results, pending.meta);
        return RGY_ERR_NONE;
    }
    const size_t requiredBytes = sizeof(RGYKFM::NoiseResult) * (size_t)partialCount;
    pending.resultBuf = acquireUcfNoiseResultBuf(requiredBytes);
    if (!pending.resultBuf) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM UCF noise result buffer.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }

    int offset = 0;
    const auto launchNoise = [&](RGY_PLANE planeType, int resultPlane, std::vector<RGYCudaEvent> waitEvents) -> RGY_ERR {
        auto p0 = getPlane(&noise0.frame->frame, planeType);
        auto p1 = getPlane(&noise1.frame->frame, planeType);
        auto p2 = getPlane(&noise2.frame->frame, planeType);
        const int width4 = p0.width >> 2;
        if (!p0.ptr[0] || !p1.ptr[0] || !p2.ptr[0] || width4 <= 0 || p0.height <= 0 || (p0.width & 3) != 0) {
            return RGY_ERR_NONE;
        }
        if (p0.width != p1.width || p0.width != p2.width || p0.height != p1.height || p0.height != p2.height) {
            return RGY_ERR_INVALID_PARAM;
        }
        const int count = reservePartials(width4, p0.height);
        auto sts = kfmWaitEvents(stream, waitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_ucf_analyze_noise_partial((RGYKFM::NoiseResult *)pending.resultBuf->ptrDevice, offset, &p0, &p1, &p2, width4, p0.height, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_analyze_noise_partial (plane %d): %s.\n"), (int)planeType, get_err_mes(sts));
            return sts;
        }
        RGYCudaEvent event;
        sts = kfmRecordEvent(stream, &event);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        pending.segments.push_back({ offset, count, resultPlane });
        offset += count;
        if (event.valid()) {
            events.push_back(event);
        }
        return RGY_ERR_NONE;
    };
    const auto launchDiff = [&](RGY_PLANE planeType, int resultPlane, std::vector<RGYCudaEvent> waitEvents) -> RGY_ERR {
        auto p0 = getPlane(&source0.paddedFrame->frame, planeType);
        auto p1 = getPlane(&source1.paddedFrame->frame, planeType);
        const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[source0.paddedFrame->frame.csp];
        const bool chromaPlane = planeType != RGY_PLANE_Y && chromaFmt != RGY_CHROMAFMT_MONOCHROME;
        const int yShift = (chromaPlane && chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0;
        const int vpad = KFM_SOURCE_VPAD >> yShift;
        const int height = p0.height - vpad * 2;
        const int width4 = p0.width >> 2;
        if (!p0.ptr[0] || !p1.ptr[0] || width4 <= 0 || height <= 0 || (p0.width & 3) != 0) {
            return RGY_ERR_NONE;
        }
        if (p0.width != p1.width || p0.height != p1.height) {
            return RGY_ERR_INVALID_PARAM;
        }
        const int count = reservePartials(width4, height);
        auto sts = kfmWaitEvents(stream, waitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = run_kfm_ucf_analyze_diff_partial((RGYKFM::NoiseResult *)pending.resultBuf->ptrDevice, offset, &p0, &p1, width4, height, vpad, stream);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_analyze_diff_partial (plane %d): %s.\n"), (int)planeType, get_err_mes(sts));
            return sts;
        }
        RGYCudaEvent event;
        sts = kfmRecordEvent(stream, &event);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        pending.segments.push_back({ offset, count, resultPlane });
        offset += count;
        if (event.valid()) {
            events.push_back(event);
        }
        return RGY_ERR_NONE;
    };

    std::vector<RGYCudaEvent> noiseWaits;
    if (noise0.event.valid()) noiseWaits.push_back(noise0.event);
    if (noise1.event.valid()) noiseWaits.push_back(noise1.event);
    if (noise2.event.valid()) noiseWaits.push_back(noise2.event);
    auto sts = launchNoise(RGY_PLANE_Y, 0, noiseWaits);
    if (sts != RGY_ERR_NONE) return sts;
    const bool interleavedUV = kfmCspHasInterleavedUV(noise0.frame->frame.csp);
    if (interleavedUV) {
        sts = launchNoise(RGY_PLANE_U, 1, noiseWaits);
        if (sts != RGY_ERR_NONE) return sts;
    } else if (RGY_CSP_PLANES[noise0.frame->frame.csp] >= 3) {
        sts = launchNoise(RGY_PLANE_U, 1, noiseWaits);
        if (sts != RGY_ERR_NONE) return sts;
        sts = launchNoise(RGY_PLANE_V, 1, noiseWaits);
        if (sts != RGY_ERR_NONE) return sts;
    }

    std::vector<RGYCudaEvent> diffWaits;
    if (source0.paddedEvent.valid()) diffWaits.push_back(source0.paddedEvent);
    if (source1.paddedEvent.valid()) diffWaits.push_back(source1.paddedEvent);
    sts = launchDiff(RGY_PLANE_Y, 0, diffWaits);
    if (sts != RGY_ERR_NONE) return sts;
    if (interleavedUV) {
        sts = launchDiff(RGY_PLANE_U, 1, diffWaits);
        if (sts != RGY_ERR_NONE) return sts;
    } else if (RGY_CSP_PLANES[source0.paddedFrame->frame.csp] >= 3) {
        sts = launchDiff(RGY_PLANE_U, 1, diffWaits);
        if (sts != RGY_ERR_NONE) return sts;
        sts = launchDiff(RGY_PLANE_V, 1, diffWaits);
        if (sts != RGY_ERR_NONE) return sts;
    }

    sts = kfmWaitEvents(stream, events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = err_to_rgy(cudaMemcpyAsync(pending.resultBuf->ptrHost, pending.resultBuf->ptrDevice, pending.resultBuf->nSize, cudaMemcpyDeviceToHost, stream));
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM UCF noise result buffer: %s.\n"), get_err_mes(sts));
        return sts;
    }
    sts = pending.event.recordSync(stream);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    m_pendingUcfNoiseResults.push_back(std::move(pending));
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::resolveUcfNoiseResult(KfmPendingUcfNoiseResult& pending, cudaStream_t stream) {
    if (pending.batch && !pending.batch->resolved) {
        auto& batch = *pending.batch;
        if (!batch.ready()) {
            auto sts = batch.ready.waitOnStream(stream);
            if (sts != RGY_ERR_NONE) return sts;
            sts = batch.readback(stream);
            if (sts != RGY_ERR_NONE) return sts;
        }
        const auto sts = batch.ready.synchronize();
        if (sts != RGY_ERR_NONE) return sts;
        batch.resolved = true;
    }
    const auto& buf = pending.batch ? pending.batch->buf : pending.resultBuf;
    if (!buf) return RGY_ERR_NULL_PTR;
    if (pending.event()) {
        const auto sts = pending.event.synchronize();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM UCF noise result copy event: %s.\n"), get_err_mes(sts));
            return sts;
        }
    }
    const auto *partials = reinterpret_cast<const RGYKFM::NoiseResult *>(buf->ptrHost);
    if (!partials) {
        return RGY_ERR_NULL_PTR;
    }
    RGYKFM::NoiseResult results[2] = {};
    for (const auto& segment : pending.segments) {
        auto& result = results[segment.plane];
        for (int i = 0; i < segment.count; i++) {
            const auto& partial = partials[segment.offset + i];
            result.noise0 += partial.noise0;
            result.noise1 += partial.noise1;
            result.noiseR0 += partial.noiseR0;
            result.noiseR1 += partial.noiseR1;
            result.diff0 += partial.diff0;
            result.diff1 += partial.diff1;
        }
    }
    pushUcfNoiseResultDump(pending.sourceIndex, results, pending.meta);
    if (pending.batch && pending.batch.use_count() == 1) releaseUcfNoiseResultBuf(std::move(pending.batch->buf));
    releaseUcfNoiseResultBuf(std::move(pending.resultBuf));
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::resolveUcfNoiseResults(int sourceIndex, cudaStream_t stream) {
    while (!m_pendingUcfNoiseResults.empty() && m_pendingUcfNoiseResults.front().sourceIndex <= sourceIndex) {
        auto sts = resolveUcfNoiseResult(m_pendingUcfNoiseResults.front(), stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_pendingUcfNoiseResults.pop_front();
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::resolveAllUcfNoiseResults(cudaStream_t stream) {
    while (!m_pendingUcfNoiseResults.empty()) {
        auto sts = resolveUcfNoiseResult(m_pendingUcfNoiseResults.front(), stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_pendingUcfNoiseResults.pop_front();
    }
    return RGY_ERR_NONE;
}

std::unique_ptr<CUMemBufPair> NVEncFilterKfm::acquireUcfNoiseResultBuf(size_t requiredBytes) {
    auto it = std::find_if(m_ucfNoiseResultBufPool.begin(), m_ucfNoiseResultBufPool.end(),
        [requiredBytes](const std::unique_ptr<CUMemBufPair>& buf) {
            return buf && buf->nSize >= requiredBytes;
        });
    if (it != m_ucfNoiseResultBufPool.end()) {
        auto buf = std::move(*it);
        m_ucfNoiseResultBufPool.erase(it);
        return buf;
    }
    auto buf = std::make_unique<CUMemBufPair>(requiredBytes);
    const auto sts = buf->alloc();
    if (sts != RGY_ERR_NONE) {
        return nullptr;
    }
    return buf;
}

void NVEncFilterKfm::releaseUcfNoiseResultBuf(std::unique_ptr<CUMemBufPair>&& buf) {
    if (!buf) {
        return;
    }
    static constexpr size_t KFM_UCF_NOISE_RESULT_BUF_POOL_MAX = 16;
    m_ucfNoiseResultBufPool.push_back(std::move(buf));
    while (m_ucfNoiseResultBufPool.size() > KFM_UCF_NOISE_RESULT_BUF_POOL_MAX) {
        m_ucfNoiseResultBufPool.pop_front();
    }
}

RGY_ERR NVEncFilterKfm::clearPendingFMCounts() {
    m_previousFMCounts = {};
    m_previousFMCountCycle = -1;
    if (m_pendingFMCounts.empty()) {
        return RGY_ERR_NONE;
    }

    RGY_ERR sts = RGY_ERR_NONE;
    for (auto& pending : m_pendingFMCounts) {
        if (pending.event() != nullptr) {
            const auto waitSts = err_to_rgy(cudaEventSynchronize(pending.event()));
            if (waitSts != RGY_ERR_NONE && sts == RGY_ERR_NONE) {
                sts = waitSts;
            }
        }
        pending.countBuf.reset();
    }
    m_pendingFMCounts.clear();
    return sts;
}

RGY_ERR NVEncFilterKfm::submitFMCounts(int cycle, bool drain, cudaStream_t stream) {
    if (std::find_if(m_pendingFMCounts.begin(), m_pendingFMCounts.end(), [cycle](const KfmPendingFMCount& pending) {
        return pending.cycle == cycle;
    }) != m_pendingFMCounts.end()) {
        return RGY_ERR_NONE;
    }
    const int firstSourceIndex = cycle * 5 - 3;
    const int lastSourceIndex = firstSourceIndex + KFM_FMCOUNT_SOURCE_FRAMES - 1;
    if (!drain && m_cachedSourceFrames <= lastSourceIndex) {
        return RGY_ERR_MORE_DATA;
    }
    if (m_cachedSourceFrames <= 0 || m_sourceCache.empty()) {
        return RGY_ERR_MORE_DATA;
    }

    std::array<const KfmCachedSource *, KFM_FMCOUNT_SOURCE_FRAMES> src = {};
    for (int i = 0; i < KFM_FMCOUNT_SOURCE_FRAMES; i++) {
        src[i] = findSourceByIndex(firstSourceIndex + i);
        if (!src[i] || !src[i]->frame || !src[i]->frame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
    }

    const size_t countBytes = sizeof(RGYKFM::FMCount) * KFM_FMCOUNT_PAIRS * 2;
    KfmPendingFMCount pending;
    pending.cycle = cycle;
    pending.countParity = kfmFrameParity(&src[3]->frame->frame);
    pending.completeWindow = !drain;
    for (int i = 0; i < 6; i++) {
        pending.tailSourceIndices[i] = src[i + 5]->sourceIndex;
    }
    // 周期は5フレームずつ進むため、先頭4組は直前周期の末尾4組と同じ画像を読む。
    // 全入力が揃う通常経路でparityも同じ場合だけ再利用し、drainでは全組を計算する。
    if (!drain && !m_pendingFMCounts.empty()) {
        const auto& previous = m_pendingFMCounts.back();
        pending.reusePrevious = previous.cycle + 1 == cycle
            && previous.completeWindow && previous.countParity == pending.countParity;
        // cache端へのクランプで別画像になる場合は、要求番号が重なっても再計算する。
        for (int i = 0; pending.reusePrevious && i < 6; i++) {
            pending.reusePrevious = src[i]->sourceIndex == previous.tailSourceIndices[i];
        }
    }
    if (!m_fmCountBufPool.empty()) {
        pending.countBuf = std::move(m_fmCountBufPool.front());
        m_fmCountBufPool.pop_front();
    }
    RGY_ERR sts = RGY_ERR_NONE;
    if (!pending.countBuf) {
        pending.countBuf = std::make_unique<CUMemBufPair>(countBytes);
        sts = pending.countBuf->alloc();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM FMCount buffer: %s.\n"), get_err_mes(sts));
            return sts;
        }
    }
    sts = err_to_rgy(cudaMemsetAsync(pending.countBuf->ptrDevice, 0, countBytes, stream));
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to clear KFM FMCount buffer: %s.\n"), get_err_mes(sts));
        return sts;
    }

    // 連続する組は入力2枚を共有する。全プレーンを同じストリームで処理するので入力ごとに1度だけ待つ。
    const int firstPair = pending.reusePrevious ? 4 : 0;
    std::vector<RGYCudaEvent> countWaitEvents;
    for (int i = firstPair; i < KFM_FMCOUNT_SOURCE_FRAMES; i++) {
        if (src[i]->event.valid()) {
            countWaitEvents.push_back(src[i]->event);
        }
    }
    sts = kfmWaitEvents(stream, countWaitEvents);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    std::array<KfmSourceSlot *, KFM_FMCOUNT_PAIRS> written = {};
    for (int pair = firstPair; pair < KFM_FMCOUNT_PAIRS; pair++) {
        const auto csp = src[pair + 1]->frame->frame.csp;
        const bool interleavedUV = kfmCspHasInterleavedUV(csp);
        const int targetPlanes = (RGY_CSP_PLANES[csp] >= 3) ? 3 : (interleavedUV ? 3 : 1);
        const int countParity = kfmFrameParity(&src[3]->frame->frame);
        const auto& center = *src[pair + 1];
        const auto& frame = center.frame->frame;
        const size_t sizeY = (size_t)(frame.width >> 2) * (frame.height >> 2);
        auto *slot = center.slot.get();
        uchar4 *clean = nullptr;
        // 前後がクランプされず、色差も4画素単位で処理できる場合だけ保存する。
        if (slot && slot->clean && !slot->cleanReady()
            && src[pair]->sourceIndex == center.sourceIndex - 1 && src[pair + 2]->sourceIndex == center.sourceIndex + 1) {
            clean = slot->clean;
        }
        // 8bitの4:2:0ではYUVの判定を同時に起動し、各プレーンの結果を同じ組へ加算する。
        if (csp == RGY_CSP_YV12 && !(frame.width & 7) && !(frame.height & 7)
            && src[pair]->frame->frame.csp == csp && src[pair + 2]->frame->frame.csp == csp) {
            const auto& prev = src[pair]->frame->frame;
            sts = run_kfm_analyze_420(reinterpret_cast<RGYKFM::FMCount *>(pending.countBuf->ptrDevice) + pair * 2,
                &prev, &frame, &src[pair + 2]->frame->frame, kfmFrameParity(&prev), kfmFrameParity(&frame), countParity,
                KFM_THRESH_MOVE_Y, KFM_THRESH_MOVE_C, KFM_THRESH_SHIMA_Y, KFM_THRESH_SHIMA_C,
                KFM_CLEAN_THRESH_Y, KFM_CLEAN_THRESH_C, clean, stream);
            if (sts != RGY_ERR_UNSUPPORTED) {
                if (sts != RGY_ERR_NONE) return sts;
                if (clean) written[pair] = slot;
                continue;
            }
        }
        for (int iplane = 0; iplane < targetPlanes; iplane++) {
            const bool interleavedChroma = interleavedUV && iplane > 0;
            const auto plane = interleavedChroma ? RGY_PLANE_U : (RGY_PLANE)iplane;
            const int pixelStep = interleavedChroma ? 2 : 1;
            const int pixelOffset = interleavedChroma ? iplane - 1 : 0;
            const auto prevSrc0 = getPlane(&src[pair + 0]->frame->frame, plane);
            const auto prevSrc1 = getPlane(&src[pair + 1]->frame->frame, plane);
            const auto curSrc0 = prevSrc1;
            const auto curSrc1 = getPlane(&src[pair + 2]->frame->frame, plane);
            if (!prevSrc0.ptr[0] || !prevSrc1.ptr[0] || !curSrc1.ptr[0]) {
                clean = nullptr;
                continue;
            }
            if (prevSrc0.width != prevSrc1.width || prevSrc0.height != prevSrc1.height
                || prevSrc0.width != curSrc1.width || prevSrc0.height != curSrc1.height) {
                return RGY_ERR_INVALID_CALL;
            }

            const int gridWidth = (prevSrc0.width / pixelStep) >> 2;
            const int gridHeight = prevSrc0.height >> 2;
            if (gridWidth < 2 || gridHeight < 2) {
                clean = nullptr;
                continue;
            }

            const bool chroma = iplane > 0;
            const int threshMove = chroma ? KFM_THRESH_MOVE_C : KFM_THRESH_MOVE_Y;
            const int threshShima = chroma ? KFM_THRESH_SHIMA_C : KFM_THRESH_SHIMA_Y;
            const int cleanThresh = chroma ? KFM_CLEAN_THRESH_C : KFM_CLEAN_THRESH_Y;
            const int dstOffset = pair * 2;
            sts = run_kfm_analyze_count_cmflags_clean(
                reinterpret_cast<RGYKFM::FMCount *>(pending.countBuf->ptrDevice),
                dstOffset,
                &prevSrc0, &prevSrc1, &curSrc0, &curSrc1,
                gridWidth - 1, gridHeight - 1,
                kfmFrameParity(&src[pair + 0]->frame->frame),
                kfmFrameParity(&src[pair + 1]->frame->frame),
                countParity,
                pixelStep, pixelOffset,
                threshMove, threshShima, threshShima * 3, cleanThresh,
                (clean && iplane > 0) ? clean + sizeY + (iplane - 1) * (sizeY / 4) : clean, stream);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_analyze_count_cmflags_clean (pair %d, plane %d): %s.\n"), pair, iplane, get_err_mes(sts));
                return sts;
            }
        }
        if (clean) written[pair] = slot;
    }
    sts = err_to_rgy(cudaMemcpyAsync(pending.countBuf->ptrHost, pending.countBuf->ptrDevice, countBytes, cudaMemcpyDeviceToHost, stream));
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM FMCount buffer: %s.\n"), get_err_mes(sts));
        return sts;
    }
    sts = pending.event.recordSync(stream);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    for (auto *slot : written) {
        if (slot) slot->cleanReady = pending.event;
    }
    m_pendingFMCounts.push_back(std::move(pending));
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::readbackFMCounts(std::array<RGYKFM::FMCount, 18>& counts, int cycle, bool drain, cudaStream_t stream) {
    UNREFERENCED_PARAMETER(stream);
    if (m_pendingFMCounts.empty() || m_pendingFMCounts.front().cycle != cycle) {
        return RGY_ERR_MORE_DATA;
    }
    if (!drain && m_nextFMCountSubmitCycle - cycle <= KFM_FMCOUNT_ASYNC_DELAY_CYCLES) {
        return RGY_ERR_MORE_DATA;
    }

    auto& pending = m_pendingFMCounts.front();
    counts = {};
    auto& fmCountBuf = pending.countBuf;
    if (!fmCountBuf) {
        AddMessage(RGY_LOG_ERROR, _T("KFM FMCount pending buffer is missing.\n"));
        return RGY_ERR_NULL_PTR;
    }
    if (pending.event() != nullptr) {
        const auto waitSts = err_to_rgy(cudaEventSynchronize(pending.event()));
        if (waitSts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM FMCount copy event: %s.\n"), get_err_mes(waitSts));
            return waitSts;
        }
    }
    const auto *gpuCounts = reinterpret_cast<const RGYKFM::FMCount *>(fmCountBuf->ptrHost);
    if (!gpuCounts) {
        AddMessage(RGY_LOG_ERROR, _T("failed to access KFM FMCount buffer.\n"));
        return RGY_ERR_NULL_PTR;
    }
    // 読み戻しは周期順なので、直前周期の解決済み整数カウントを同期追加なしで補える。
    if (pending.reusePrevious && m_previousFMCountCycle + 1 != pending.cycle) {
        AddMessage(RGY_LOG_ERROR, _T("KFM previous FMCount cycle is missing.\n"));
        return RGY_ERR_INVALID_CALL;
    }
    for (int pair = 0; pair < KFM_FMCOUNT_PAIRS; pair++) {
        const int countFrameIndex = pending.cycle * 5 - 3 + pair + 1;
        if (countFrameIndex >= 0) {
            counts[pair * 2 + 0] = gpuCounts[pair * 2 + 0];
            counts[pair * 2 + 1] = gpuCounts[pair * 2 + 1];
        }
    }
    if (pending.reusePrevious) {
        std::copy_n(m_previousFMCounts.begin() + 10, 8, counts.begin());
    }
    const int firstSourceIndex = pending.cycle * 5 - 3;
    const int firstValidPair = std::max(0, -(firstSourceIndex + 1));
    if (firstValidPair > 0 && firstValidPair < KFM_FMCOUNT_PAIRS) {
        for (int pair = 0; pair < firstValidPair; pair++) {
            counts[pair * 2 + 0] = counts[firstValidPair * 2 + 0];
            counts[pair * 2 + 1] = counts[firstValidPair * 2 + 1];
        }
    }
    m_previousFMCounts = counts;
    m_previousFMCountCycle = pending.cycle;
    if (m_fmCountBufPool.size() < 4) {
        // 読み戻しイベントの完了後なので、次の周期で安全に再利用できる。
        m_fmCountBufPool.push_back(std::move(pending.countBuf));
    }
    m_pendingFMCounts.pop_front();
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterKfm::analyzeAvailableSource(bool drain, cudaStream_t stream) {
    if (!m_analyzer || m_cachedSourceFrames <= 0) {
        return RGY_ERR_NONE;
    }
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    // 固定60pは通常出力でKFMパターン判定を参照しないため、dump時だけ解析する。
    if (prm && prm->kfm.mode == VppKfmMode::P60 && m_fpFMCount == nullptr && m_fpResult == nullptr) {
        return RGY_ERR_NONE;
    }

    const int readyCycles = drain
        ? divCeil(m_cachedSourceFrames, 5)
        : (m_cachedSourceFrames >= 8 ? ((m_cachedSourceFrames - 8) / 5 + 1) : 0);
    const auto timing = prm ? prm->kfm.timing : VppKfmTiming::Realtime;
    while (m_nextFMCountSubmitCycle < readyCycles) {
        KfmProfileScope profile(m_kfmProfile, m_kfmProfile.submitFMCounts, m_nextFMCountSubmitCycle);
        auto sts = submitFMCounts(m_nextFMCountSubmitCycle, drain, stream);
        if (sts == RGY_ERR_MORE_DATA) {
            break;
        }
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_nextFMCountSubmitCycle++;
    }

    if (m_nextAnalyzeCycle >= readyCycles) {
        if (drain && timing != VppKfmTiming::Realtime) {
            finalizeAnalyzerResults(timing);
        }
        return RGY_ERR_NONE;
    }

    const auto *frame = m_sourceCache.empty() ? nullptr : &m_sourceCache.back().frame->frame;
    if (!frame) {
        return RGY_ERR_NONE;
    }
    while (m_nextAnalyzeCycle < readyCycles) {
        std::array<RGYKFM::FMCount, KFM_FMCOUNT_COUNT> counts = {};
        auto sts = RGY_ERR_NONE;
        {
            KfmProfileScope profile(m_kfmProfile, m_kfmProfile.readbackFMCounts, m_nextAnalyzeCycle);
            sts = readbackFMCounts(counts, m_nextAnalyzeCycle, drain, stream);
        }
        if (sts == RGY_ERR_MORE_DATA) {
            return RGY_ERR_NONE;
        }
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        writeFMCountDump(counts, m_nextAnalyzeCycle);
        try {
            KfmProfileScope profile(m_kfmProfile, m_kfmProfile.analyzeCpu, m_nextAnalyzeCycle);
            if (timing == VppKfmTiming::Realtime) {
                const auto result = m_analyzer->realtimeFromCounts(counts.data(), frame->width, frame->height);
                writeAnalyzerResult(result, true);
            } else {
                m_analyzer->analyzeCycleFromCounts(counts.data(), frame->width, frame->height);
                if (timing == VppKfmTiming::RealtimePlus) {
                    const auto resultCount = m_analyzer->results().size();
                    const auto delay = static_cast<size_t>(std::max(0, m_analyzer->param().pastCycles));
                    appendAnalyzerResults(resultCount > delay ? resultCount - delay : 0, true, true);
                }
            }
        } catch (const std::exception& e) {
            AddMessage(RGY_LOG_ERROR, _T("failed to analyze KFM cycle %d: %s.\n"), m_nextAnalyzeCycle, char_to_tstring(e.what()).c_str());
            return RGY_ERR_INVALID_CALL;
        }
        m_nextAnalyzeCycle++;
    }
    if (drain && timing != VppKfmTiming::Realtime) {
        finalizeAnalyzerResults(timing);
    }
    return RGY_ERR_NONE;
}

void NVEncFilterKfm::flushUcfNoiseResultDump() {
    if (m_pendingUcfNoiseDump.valid) {
        writeUcfNoiseResultDump(m_pendingUcfNoiseDump, nullptr);
        m_pendingUcfNoiseDump = KfmUcfNoiseDumpRecord();
    }
}

void NVEncFilterKfm::pushUcfNoiseResultDump(int sourceIndex, const RGYKFM::NoiseResult (&results)[2], const RGYKFM::UCFNoiseMeta& meta) {
    KfmUcfNoiseDumpRecord record;
    record.sourceIndex = sourceIndex;
    record.results[0] = results[0];
    record.results[1] = results[1];
    record.meta = meta;
    record.valid = true;

    m_ucfNoiseResultCache.push_back(record);
    auto neededByPending = [this](int sourceIndex) {
        for (const auto& pending : m_pendingUcfNoiseResults) {
            if (sourceIndex == pending.sourceIndex || sourceIndex == pending.sourceIndex + 1) {
                return true;
            }
        }
        return false;
    };
    while (m_ucfNoiseResultCache.size() > sourceCacheLimit() && !neededByPending(m_ucfNoiseResultCache.front().sourceIndex)) {
        m_ucfNoiseResultCache.pop_front();
    }

    if (m_fpUcfNoise) {
        if (m_pendingUcfNoiseDump.valid) {
            writeUcfNoiseResultDump(m_pendingUcfNoiseDump, &record);
        }
        m_pendingUcfNoiseDump = record;
    }
}

void NVEncFilterKfm::writeUcfNoiseResultDump(const KfmUcfNoiseDumpRecord& record, const KfmUcfNoiseDumpRecord *nextRecord) {
    if (!m_fpUcfNoise) {
        return;
    }
    KfmUcfCalcDumpInfo calc0 = {};
    KfmUcfCalcDumpInfo calc1 = {};
    bool hasCalc0 = false;
    bool hasCalc1 = false;
    try {
        calc0 = kfmUcfCalcDumpInfo(record.meta, record.results, nullptr, false);
        hasCalc0 = true;
        if (nextRecord) {
            calc1 = kfmUcfCalcDumpInfo(record.meta, record.results, nextRecord->results, true);
            hasCalc1 = true;
        }
    } catch (const std::exception& e) {
        AddMessage(RGY_LOG_WARN, _T("failed to calculate KFM UCF classification dump for frame %d: %s.\n"), record.sourceIndex, char_to_tstring(e.what()).c_str());
    }
    static const char *planeNames[2] = { "Y", "UV" };
    for (int i = 0; i < 2; i++) {
        const auto& r = record.results[i];
        fprintf(m_fpUcfNoise, "%d\t%s\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%s\t%s\t",
            record.sourceIndex, planeNames[i],
            (unsigned long long)r.noise0,
            (unsigned long long)r.noise1,
            (unsigned long long)r.noiseR0,
            (unsigned long long)r.noiseR1,
            (unsigned long long)r.diff0,
            (unsigned long long)r.diff1,
            hasCalc0 ? calc0.classification : "",
            hasCalc1 ? calc1.classification : "");
        if (hasCalc0) {
            fprintf(m_fpUcfNoise, "%.12g", calc0.fieldDiff);
        }
        fprintf(m_fpUcfNoise, "\t");
        if (hasCalc1) {
            fprintf(m_fpUcfNoise, "%.12g", calc1.fieldDiff);
        }
        fprintf(m_fpUcfNoise, "\t");
        if (hasCalc0) {
            fprintf(m_fpUcfNoise, "%.12g", calc0.diff);
        }
        fprintf(m_fpUcfNoise, "\t");
        if (hasCalc1) {
            fprintf(m_fpUcfNoise, "%.12g", calc1.diff);
        }
        fprintf(m_fpUcfNoise, "\n");
    }
    fflush(m_fpUcfNoise);
}

const RGYFrameInfo *NVEncFilterKfm::selectUcfDecomb30Frame(int sourceIndex, const RGYFrameInfo *deint30, std::vector<RGYCudaEvent> *wait_events) const {
    if (!deint30 || sourceIndex < 0) {
        return deint30;
    }
    const auto selection = planUcfDecomb30Frame(sourceIndex);
    const KfmRtgmcLane *lane = nullptr;
    if (selection.lane == KFM_UCF_LANE_BEFORE) {
        lane = &m_before60Lane;
    } else if (selection.lane == KFM_UCF_LANE_AFTER) {
        lane = &m_after60Lane;
    }
    if (selection.type == KFM_UCF24_SELECT_FRAME && lane && selection.n60 >= 0) {
        const auto *entry = findCachedDeint60Frame(*lane, selection.n60, wait_events);
        return (entry && entry->frame && entry->frame->frame.ptr[0]) ? &entry->frame->frame : deint30;
    }
    return deint30;
}

NVEncFilterKfm::KfmUcf24Selection NVEncFilterKfm::planUcfDecomb30Frame(int sourceIndex) const {
    KfmUcf24Selection selection;
    if (sourceIndex < 0) {
        return selection;
    }
    const auto *noise = findUcfNoiseResult(sourceIndex);
    if (!noise || !noise->valid) {
        return selection;
    }

    RGYKFM::DecombUCFParam param;
    RGYKFM::DECOMB_UCF_RESULT result = RGYKFM::DECOMB_UCF_CLEAN_1;
    try {
        result = RGYKFM::CalcDecombUCF(&noise->meta, &param, noise->results, nullptr, false);
    } catch (...) {
        return selection;
    }

    const int n60 = sourceIndex * 2;
    if (result == RGYKFM::DECOMB_UCF_USE_0) {
        selection.type = KFM_UCF24_SELECT_FRAME;
        selection.lane = KFM_UCF_LANE_BEFORE;
        selection.n60 = n60;
        return selection;
    }
    if (result == RGYKFM::DECOMB_UCF_USE_1) {
        selection.type = KFM_UCF24_SELECT_FRAME;
        selection.lane = KFM_UCF_LANE_AFTER;
        selection.n60 = n60 + 1;
        return selection;
    }
    return selection;
}

bool NVEncFilterKfm::getUcf60FieldDiff(int nstart, double (&diff)[4]) const {
    for (int i = 0; i < 4; i++) {
        const int n = nstart + i;
        const auto *noise = findUcfNoiseResult(n / 2);
        if (!noise || !noise->valid || noise->meta.srcw <= 0 || noise->meta.srch <= 0) {
            return false;
        }
        const double pixels = (double)noise->meta.srcw * noise->meta.srch;
        const uint64_t diffY = (n & 1) ? noise->results[0].diff1 : noise->results[0].diff0;
        const uint64_t diffUV = (n & 1) ? noise->results[1].diff1 : noise->results[1].diff0;
        diff[i] = (double)(diffY + diffUV) / (6.0 * pixels) * 100.0;
    }
    return true;
}

NVEncFilterKfm::KfmUcf60Flag NVEncFilterKfm::calcUcf60Flag(int n60) const {
    static const RGYKFM::DECOMB_UCF_RESULT replaceResults[2] = {
        RGYKFM::DECOMB_UCF_USE_0,
        RGYKFM::DECOMB_UCF_USE_1,
    };
    static constexpr double UCF60_SC_THRESH = 256.0;
    static constexpr double UCF60_DUP_THRESH = 2.5;

    RGYKFM::DecombUCFParam param;
    int useFrame = n60;
    bool isDirty = false;
    for (int i = 0; i < 2; i++) {
        const int n = n60 + i - 1;
        const auto *noise0 = findUcfNoiseResult(n / 2);
        const auto *noise1 = findUcfNoiseResult(n / 2 + 1);
        if (!noise0 || !noise0->valid || !noise1 || !noise1->valid) {
            continue;
        }

        RGYKFM::DECOMB_UCF_RESULT result = RGYKFM::DECOMB_UCF_CLEAN_1;
        try {
            result = RGYKFM::CalcDecombUCF(&noise0->meta, &param, noise0->results, noise1->results, (n & 1) != 0);
        } catch (...) {
            continue;
        }

        if (result == replaceResults[i]) {
            double diff[4] = {};
            if (i == 0) {
                if (getUcf60FieldDiff(n60 - 3, diff)) {
                    const double sc = diff[3] / (std::max(diff[0], diff[1]) + 0.0001);
                    if (sc > UCF60_DUP_THRESH && diff[3] > UCF60_SC_THRESH) {
                        useFrame = n60 - 1;
                    }
                }
            } else {
                if (getUcf60FieldDiff(n60 - 1, diff)) {
                    const double sc = diff[0] / (std::max(diff[2], diff[3]) + 0.0001);
                    if (sc > UCF60_DUP_THRESH && diff[0] > UCF60_SC_THRESH) {
                        useFrame = n60 + 1;
                    }
                }
            }
        } else if (result == RGYKFM::DECOMB_UCF_NOISY) {
            isDirty = true;
        }
    }

    if (useFrame == n60 && isDirty) {
        return KFM_UCF60_NR;
    }
    if (useFrame < n60) {
        return KFM_UCF60_PREV;
    }
    if (useFrame > n60) {
        return KFM_UCF60_NEXT;
    }
    return KFM_UCF60_NONE;
}

const RGYFrameInfo *NVEncFilterKfm::selectUcfDecomb60Frame(int n60, const RGYFrameInfo *deint60, std::vector<RGYCudaEvent> *wait_events) const {
    if (!deint60 || n60 < 0) {
        return deint60;
    }
    const auto selection = planUcfDecomb60Frame(n60);
    const KfmRtgmcLane *lane = nullptr;
    if (selection.lane == KFM_UCF_LANE_BEFORE) {
        lane = &m_before60Lane;
    } else if (selection.lane == KFM_UCF_LANE_AFTER) {
        lane = &m_after60Lane;
    }
    if (lane && selection.n60 >= 0) {
        const auto *entry = findCachedDeint60Frame(*lane, selection.n60, wait_events);
        return (entry && entry->frame && entry->frame->frame.ptr[0]) ? &entry->frame->frame : deint60;
    }
    return deint60;
}

NVEncFilterKfm::KfmUcf60Selection NVEncFilterKfm::planUcfDecomb60Frame(int n60) const {
    KfmUcf60Selection selection;
    if (n60 < 0) {
        return selection;
    }
    const auto centerFlag = calcUcf60Flag(n60);
    KfmUcf60Flag sideFlag = KFM_UCF60_NONE;
    for (int i = -1; i <= 1; i += 2) {
        const auto flag = calcUcf60Flag(n60 + i);
        if (flag == KFM_UCF60_PREV || flag == KFM_UCF60_NEXT) {
            if (i == -1) {
                sideFlag = KFM_UCF60_NEXT;
            } else {
                sideFlag = KFM_UCF60_PREV;
            }
        }
    }

    if (centerFlag == KFM_UCF60_PREV) {
        selection.lane = KFM_UCF_LANE_BEFORE;
        selection.n60 = n60 - 1;
    } else if (centerFlag == KFM_UCF60_NEXT) {
        selection.lane = KFM_UCF_LANE_AFTER;
        selection.n60 = n60 + 1;
    } else if (sideFlag == KFM_UCF60_PREV) {
        selection.lane = KFM_UCF_LANE_BEFORE;
        selection.n60 = n60;
    } else if (sideFlag == KFM_UCF60_NEXT) {
        selection.lane = KFM_UCF_LANE_AFTER;
        selection.n60 = n60;
    }
    return selection;
}

NVEncFilterKfm::KfmUcf24Selection NVEncFilterKfm::selectUcfDecomb24Frame(const RGYKFM::Frame24Info& frameInfo, const RGYFrameInfo *deint24, std::vector<RGYCudaEvent> *wait_events) const {
    auto selection = planUcfDecomb24Frame(frameInfo);
    selection.frame = deint24;
    if (selection.type != KFM_UCF24_SELECT_FRAME || selection.n60 < 0) {
        return selection;
    }
    const KfmRtgmcLane *lane = nullptr;
    if (selection.lane == KFM_UCF_LANE_BEFORE) {
        lane = &m_before60Lane;
    } else if (selection.lane == KFM_UCF_LANE_AFTER) {
        lane = &m_after60Lane;
    }
    if (lane) {
        const auto *entry = findCachedDeint60Frame(*lane, selection.n60, wait_events);
        if (entry && entry->frame && entry->frame->frame.ptr[0]) {
            selection.frame = &entry->frame->frame;
        }
    }
    return selection;
}

NVEncFilterKfm::KfmUcf24Selection NVEncFilterKfm::planUcfDecomb24Frame(const RGYKFM::Frame24Info& frameInfo) const {
    KfmUcf24Selection selection;
    if (frameInfo.numFields <= 0 || frameInfo.numFields > 6) {
        return selection;
    }

    bool cleanField[6] = { true, true, true, true, true, true };
    RGYKFM::DecombUCFParam param;
    for (int i = 0; i < frameInfo.numFields - 1; i++) {
        const int n60 = frameInfo.cycleIndex * 10 + frameInfo.fieldStartIndex + i;
        const auto *noise0 = findUcfNoiseResult(n60 / 2);
        const auto *noise1 = findUcfNoiseResult(n60 / 2 + 1);
        if (!noise0 || !noise0->valid || !noise1 || !noise1->valid) {
            return selection;
        }

        RGYKFM::DECOMB_UCF_RESULT result = RGYKFM::DECOMB_UCF_CLEAN_1;
        try {
            result = RGYKFM::CalcDecombUCF(&noise0->meta, &param, noise0->results, noise1->results, (n60 & 1) != 0);
        } catch (...) {
            return selection;
        }

        if (result == RGYKFM::DECOMB_UCF_USE_0) {
            cleanField[i + 1] = false;
        } else if (result == RGYKFM::DECOMB_UCF_USE_1) {
            cleanField[i + 0] = false;
        } else if (result == RGYKFM::DECOMB_UCF_NOISY) {
            cleanField[i + 0] = false;
            cleanField[i + 1] = false;
        }
    }

    const bool hasDirty = std::find(cleanField, cleanField + frameInfo.numFields, false) != cleanField + frameInfo.numFields;
    if (!hasDirty) {
        return selection;
    }
    for (int i = 0; i < frameInfo.numFields - 1; i++) {
        if (cleanField[i] && cleanField[i + 1]) {
            selection.type = KFM_UCF24_SELECT_DWEAVE;
            selection.n60 = frameInfo.cycleIndex * 10 + frameInfo.fieldStartIndex + i;
            selection.frame = nullptr;
            return selection;
        }
    }
    if (frameInfo.numFields <= 2) {
        const int n60start = frameInfo.cycleIndex * 10 + frameInfo.fieldStartIndex;
        if (cleanField[0]) {
            selection.type = KFM_UCF24_SELECT_FRAME;
            selection.lane = KFM_UCF_LANE_BEFORE;
            selection.n60 = n60start;
            return selection;
        }
        if (cleanField[1]) {
            selection.type = KFM_UCF24_SELECT_FRAME;
            selection.lane = KFM_UCF_LANE_AFTER;
            selection.n60 = n60start + 1;
            return selection;
        }
    }
    return selection;
}

RGY_ERR NVEncFilterKfm::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) {
    const auto prm = std::dynamic_pointer_cast<NVEncFilterParamKfm>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_CALL;
    }

    if (m_rtgmc) {
        auto sts = cacheSourceFrame(pInputFrame, stream, {});
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
            sts = analyzeAvailableSource(true, stream);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        int rtgmcOutNum = 0;
        RGYFrameInfo *rtgmcOutFrames[8] = { 0 };
        RGYCudaEvent rtgmcEvent;
        sts = m_rtgmc->filter(const_cast<RGYFrameInfo *>(pInputFrame), rtgmcOutFrames, &rtgmcOutNum, stream, {}, &rtgmcEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (prm->kfm.ucf) {
            for (auto &captured : m_rtgmc->getCapturedIntermediates()) {
                if (m_before60Rtgmc) m_before60Rtgmc->pushIntermediateInput(captured);
                if (m_after60Rtgmc) m_after60Rtgmc->pushIntermediateInput(captured);
            }
            m_rtgmc->clearCapturedIntermediates();
            sts = runUcfRtgmcBranches(pInputFrame, stream, {});
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
                sts = resolveAllUcfNoiseResults(stream);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        *pOutputFrameNum = 0;
        std::vector<RGYCudaEvent> processWaitEvents;
        if (rtgmcEvent.valid()) {
            processWaitEvents.push_back(rtgmcEvent);
        }
        sts = processMainRtgmcOutputs(*prm, rtgmcOutFrames, rtgmcOutNum, pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr,
            ppOutputFrames, pOutputFrameNum, stream, processWaitEvents, nullptr);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if ((pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) && *pOutputFrameNum == 0 && !m_rtgmc->drainComplete()) {
            sts = drainMainRtgmcBranch(*prm, ppOutputFrames, pOutputFrameNum, stream, nullptr);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if ((pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) && *pOutputFrameNum == 0 && m_rtgmc->drainComplete()) {
            sts = drainNrFilter(ppOutputFrames, pOutputFrameNum, stream, nullptr);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        return RGY_ERR_NONE;
    }

    if (prm->kfm.mode == VppKfmMode::VFR) {
        if (!m_deint60IntermediateQueue.empty() && lazyDeint60Enabled(*prm) && !branchNrEnabled(*prm)) {
            // 出力済み区間は前後レーンの巻き戻しに使う近傍だけを残す。
            // その場で作り直した古い画像を消費前に捨てないよう、入力呼び出しの境界で回収する。
            const int priming = std::max(m_before60Lane.requiredPrimingSourceFrames(), m_after60Lane.requiredPrimingSourceFrames());
            const int lookbehind = KFM_VFR_SOURCE_TRIM_LOOKBEHIND + priming + KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY;
            trimDeint60Intermediates((m_nextSwitchN60 >> 1) - lookbehind);
        }
        auto sts = RGY_ERR_NONE;
        if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
            sts = analyzeAvailableSource(true, stream);
        } else {
            sts = cacheSourceFrame(pInputFrame, stream, {});
        }
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        const bool lazyDeint60 = lazyDeint60Enabled(*prm);
        sts = lazyDeint60
            ? ((pInputFrame && pInputFrame->ptr[0]) ? m_deint60Lane.feedHot(stream) : RGY_ERR_NONE)
            : ((pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) ? drainDeint60Branch(stream) : runDeint60Branch(pInputFrame, stream, {}));
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (!lazyDeint60 && prm->kfm.ucf && m_deint60Rtgmc) {
            for (auto &captured : m_deint60Rtgmc->getCapturedIntermediates()) {
                if (m_before60Rtgmc) m_before60Rtgmc->pushIntermediateInput(captured);
                if (m_after60Rtgmc) m_after60Rtgmc->pushIntermediateInput(captured);
            }
            m_deint60Rtgmc->clearCapturedIntermediates();
        }
        if (prm->kfm.ucf) {
            sts = lazyDeint60
                ? runUcfNoiseAnalysisFromSource(pInputFrame, stream, {})
                : runUcfRtgmcBranches(pInputFrame, stream, {});
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
                sts = resolveAllUcfNoiseResults(stream);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }

        const auto ensureFrame = [&](std::unique_ptr<CUFrameBuf>& frame, const RGYFrameInfo& info, const TCHAR *label) -> RGY_ERR {
            if (!frame
                || frame->frame.width != info.width
                || frame->frame.height != info.height
                || frame->frame.csp != info.csp) {
                auto newFrame = std::make_unique<CUFrameBuf>(info);
                newFrame->releasePtr();
                const auto allocSts = newFrame->alloc();
                if (allocSts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM %s frame: %s.\n"), label, get_err_mes(allocSts));
                    return allocSts;
                }
                frame = std::move(newFrame);
            }
            return RGY_ERR_NONE;
        };
        const auto copyFrameWithEvent = [&](RGYFrameInfo *dst, const RGYFrameInfo *src, const std::vector<RGYCudaEvent>& waitEvents, RGYCudaEvent *copyEvent, const TCHAR *label) -> RGY_ERR {
            auto copySts = kfmWaitEvents(stream, waitEvents);
            if (copySts != RGY_ERR_NONE) {
                return copySts;
            }
            copySts = run_kfm_copy_frame(dst, src, stream);
            if (copySts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM VFR %s frame: %s.\n"), label, get_err_mes(copySts));
                return copySts;
            }
            return kfmRecordEvent(stream, copyEvent);
        };
        auto ensureDeint60Range = [&](int n60begin, int n60end) -> RGY_ERR {
            return lazyDeint60 ? m_deint60Lane.ensureRange(n60begin, n60end, stream) : RGY_ERR_NONE;
        };

        *pOutputFrameNum = 0;
        const bool drain = pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr;
        const int rawAvailableN60 = drain
            ? m_cachedSourceFrames * 2
            : std::min(m_cachedSourceFrames * 2, static_cast<int>(m_analyzerOutputResults.size()) * 10);
        const auto findPrefetch = [&](KfmCleanSuperMode mode, int index) {
            return std::find_if(m_maskPrefetch.begin(), m_maskPrefetch.end(), [=](const KfmMaskPrefetch& entry) {
                return entry.mode == mode && entry.index == index;
            });
        };
        const auto prefetchMasks = [&]() -> RGY_ERR {
            if (!kfmUseLazyCombeMask() || !kfmUseCleanSuperCache() || branchNrEnabled(*prm)
                || prm->kfm.debugStage != VppKfmDebugStage::None || m_fpFrameInfo || !m_stageDumpDir.empty()
                || (!switchSingleFrameDurationEnabled() && !(kfmDeint60BranchEnabled() && m_deint60Rtgmc))) {
                return RGY_ERR_NONE;
            }
            while (!m_maskPrefetch.empty() && m_maskPrefetch.front().start60 < m_nextSwitchN60) {
                auto err = resolveContainsCombeCount(m_maskPrefetch.front().readback, nullptr);
                if (err != RGY_ERR_NONE) return err;
                m_maskPrefetch.pop_front();
            }
            // 1件あたり前後を含む3枚を参照する。通常のキャッシュを追い出さない範囲で先行投入する。
            int scan = m_nextSwitchN60;
            const int analyzed = (int)m_analyzerOutputResults.size() * 4;
            for (int step = 0; step < 32 && m_maskPrefetch.size() < KFM_CLEAN_SUPER_CACHE_SIZE / 3; step++) {
                if (prm->kfm.rff && !(scan & 1) && isRffProgressiveSource(scan / 2, drain)) {
                    scan += 2;
                    continue;
                }
                KfmSwitchTiming timing;
                if (!deriveSwitchTimingAt(timing, scan, rawAvailableN60)) break;
                scan = timing.start60 + std::max(1, timing.duration60);
                const bool film = timing.baseType == KFM_FRAME_24;
                if (!film && timing.baseType != KFM_FRAME_30) continue;
                const auto mode = film ? KFM_CLEAN_SUPER_24 : KFM_CLEAN_SUPER_30;
                const int index = film ? timing.frame24Index : timing.sourceIndex;
                if (index < 0 || (film && index + 1 >= analyzed)) break;
                if (findPrefetch(mode, index) != m_maskPrefetch.end()) continue;
                auto info = prm->frameOut;
                info.width >>= 1;
                info.height >>= 2;
                RGYFrameInfo *super[3] = {};
                std::vector<RGYCudaEvent> waits;
                for (int i = 0; i < 3; i++) {
                    RGYCudaEvent ready;
                    auto err = getCachedCleanSuper(mode, std::max(0, index + i - 1), &info, &super[i],
                        i == 0 || drain, stream, {}, &ready);
                    if (err == RGY_ERR_MORE_DATA) return RGY_ERR_NONE;
                    if (err != RGY_ERR_NONE) return err;
                    if (ready.valid()) waits.push_back(ready);
                }
                KfmMaskPrefetch entry;
                entry.start60 = timing.start60;
                entry.index = index;
                entry.mode = mode;
                info.width = (info.width >> 2) + 8;
                info.height = (info.height >> 1) + 4;
                info.csp = RGY_CSP_Y8;
                info.bitdepth = 8;
                entry.flag = acquireKfmFrame(info, _T("切替フラグ先読み"));
                info.width = 4;
                info.height = 1;
                entry.contains = acquireKfmFrame(info, _T("コーム判定先読み"));
                if (!entry.flag || !entry.contains) return RGY_ERR_MEMORY_ALLOC;
                auto err = renderMaskBranch(&entry.flag->frame, &entry.contains->frame, nullptr,
                    super[0], super[1], super[2], "switch-flag-min", "contains-combe", "combe-mask-min",
                    false, stream, waits, &entry.ready, &entry.readback);
                if (err != RGY_ERR_NONE) {
                    resolveContainsCombeCount(entry.readback, nullptr);
                    return err;
                }
                m_maskPrefetch.push_back(std::move(entry));
            }
            return RGY_ERR_NONE;
        };
        sts = prefetchMasks();
        if (sts != RGY_ERR_NONE) return sts;
        const int vfrTailHold60 = switchSingleFrameDurationEnabled() ? 8 : 4;
        const int availableN60 = drain ? rawAvailableN60 : std::max(0, rawAvailableN60 - vfrTailHold60);
        const int vfrOutputDelay = switchSingleFrameDurationEnabled() ? 1 : 0;
        // NR無効時はpendingも出力枠を使う。同じ呼出しで返す画像を周回して上書きしないよう、その分を残す。
        const int reservedOutputFrames = m_nrFilter ? 0 : vfrOutputDelay;
        const int maxOutputFrames = std::min<int>((int)m_frameBuf.size() - reservedOutputFrames, KFM_MAX_OUTPUT_FRAMES);
        auto emitReadyPending = [&](int keepFrames) -> RGY_ERR {
            KfmProfileScope profile(m_kfmProfile, m_kfmProfile.emitPending, (int)m_pendingVfrOutputs.size());
            return emitPendingVfrOutputs(ppOutputFrames, pOutputFrameNum, stream, nullptr, keepFrames);
        };
        sts = emitReadyPending(drain ? 0 : vfrOutputDelay);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        while (*pOutputFrameNum < maxOutputFrames) {
            trimSwitchSingleFrames();
            if (branchNrEnabled(*prm) && prm->kfm.rff) {
                sts = ensureNrFilmPlanThrough(m_nextSwitchN60, drain, stream);
                if (sts == RGY_ERR_MORE_DATA) break;
                if (sts != RGY_ERR_NONE) return sts;
            }
            if (prm->kfm.rff && (m_nextSwitchN60 & 1) == 0) {
                const int rffSourceIndex = m_nextSwitchN60 >> 1;
                if (isRffProgressiveSource(rffSourceIndex, drain)) {
                    if (!drain && m_nextSwitchN60 + 2 >= availableN60) {
                        break;
                    }
                    RGYFrameInfo *out = nullptr;
                    KfmRffDirectOutput direct;
                    RGYCudaEvent outputEvent;
                    if (branchNrEnabled(*prm)) {
                        sts = planRffDirect24(direct, rffSourceIndex, m_nextSwitchN60, m_nextSwitchPts, true);
                        if (sts == RGY_ERR_NONE) {
                            auto timing = direct.timing;
                            sts = renderBranchNr(&out, timing, drain, false, stream, &outputEvent);
                        }
                        if (sts == RGY_ERR_NONE) sts = applyRffDirect24Properties(out, direct);
                        if (sts == RGY_ERR_NONE) writeFrameInfoDump("rff-direct", out, nullptr);
                    } else {
                        out = nextWorkFrame();
                        if (!out) return RGY_ERR_INVALID_CALL;
                        sts = prepareRffDirect24(direct, out, rffSourceIndex, m_nextSwitchN60, m_nextSwitchPts, true, stream, {}, &outputEvent);
                    }
                    if (sts == RGY_ERR_MORE_DATA) {
                        break;
                    }
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    sts = queueVfrOutputFrame(out, stream, outputEvent);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }

                    m_nextSwitchPts = out->timestamp + out->duration;
                    commitRffDirect24(direct, m_nextSwitchPts);
                    m_nextSwitchN60 += 2;
                    sts = emitReadyPending(drain ? 0 : vfrOutputDelay);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    continue;
                }
            }
            KfmSwitchTiming outputTiming;
            {
                KfmProfileScope profile(m_kfmProfile, m_kfmProfile.deriveTimings, m_nextSwitchN60);
                if (!deriveSwitchTimingAt(outputTiming, m_nextSwitchN60, availableN60)) {
                    break;
                }
            }
            if (!drain && outputTiming.start60 + outputTiming.duration60 >= availableN60) {
                break;
            }
            const auto rawStart120 = [](const KfmSwitchTiming& timing) {
                return static_cast<int64_t>(timing.start60) * 2;
            };
            auto sourcePtsFrom120 = [&](const int64_t pos120) {
                if (m_sourceCache.empty()) {
                    return pos120;
                }
                const int64_t sourceIndex = pos120 >> 2;
                const int offset120 = static_cast<int>(pos120 & 3);
                const auto *source = findSourceByIndex(static_cast<int>(sourceIndex));
                const auto duration = sourceFrameDuration(source);
                if (!source || source->timestamp < 0) {
                    return (duration * pos120 + 2) / 4;
                }
                const int64_t sourceOffset120 = (sourceIndex - source->sourceIndex) * 4 + offset120;
                return source->timestamp + (duration * sourceOffset120 + 2) / 4;
            };
            const auto canUse120Cadence = [](bool prevIsFrame24, int prevDuration60, const KfmSwitchTiming& cur) {
                return prevIsFrame24 && cur.isFrame24
                    && prevDuration60 >= 2 && cur.duration60 >= 2
                    && prevDuration60 + cur.duration60 == 5;
            };
            int64_t outputStart120 = rawStart120(outputTiming);
            if (prm->kfm.is120
                && m_hasLastSwitchTiming
                && m_lastSwitchStart60 + m_lastSwitchDuration60 == outputTiming.start60
                && canUse120Cadence(m_lastSwitchIsFrame24, m_lastSwitchDuration60, outputTiming)) {
                outputStart120 = m_lastSwitchStart120 + 5;
            }
            int64_t nextStart120 = outputStart120 + outputTiming.duration60 * 2;
            KfmSwitchTiming nextTiming;
            if (deriveSwitchTimingAt(nextTiming, outputTiming.start60 + outputTiming.duration60, availableN60)) {
                nextStart120 = rawStart120(nextTiming);
                if (prm->kfm.is120 && canUse120Cadence(outputTiming.isFrame24, outputTiming.duration60, nextTiming)) {
                    nextStart120 = outputStart120 + 5;
                }
            }
            outputTiming.start120 = static_cast<int>(outputStart120);
            if (nextStart120 > outputStart120) {
                outputTiming.duration120 = static_cast<int>(nextStart120 - outputStart120);
            }
            const int copySourceIndex = outputTiming.baseType == KFM_FRAME_60 ? (outputTiming.start60 >> 1) : outputTiming.sourceIndex;
            const auto *source = findSourceByIndex(copySourceIndex);
            const auto *switchResult = &m_analyzerOutputResults[clamp(outputTiming.start60 / 10, 0, (int)m_analyzerOutputResults.size() - 1)];
            RGYCudaEvent outputEvent;
            RGYFrameInfo *out = nullptr;
            if (branchNrEnabled(*prm) && (outputTiming.baseType == KFM_FRAME_24 || outputTiming.baseType == KFM_FRAME_30)) {
                sts = renderBranchNr(&out, outputTiming, drain, false, stream, &outputEvent);
                if (sts == RGY_ERR_MORE_DATA) break;
                if (sts != RGY_ERR_NONE) return sts;
            } else if (outputTiming.baseType == KFM_FRAME_24) {
                const auto savedWorkBufferIndex = m_workBufferIndex;
                const auto savedTelecineSuperBufferIndex = m_telecineSuperBufferIndex;
                auto deint24 = nextWorkFrame();
                out = nextWorkFrame();
                if (!deint24 || !out) {
                    return RGY_ERR_INVALID_CALL;
                }

                const int superIndex = m_telecineSuperBufferIndex++ & 1;
                if (!m_telecineSuperFrames[superIndex]) {
                    auto superInfo = prm->frameOut;
                    superInfo.width = std::max(1, superInfo.width >> 1);
                    superInfo.height = std::max(1, superInfo.height >> 2);
                    sts = ensureFrame(m_telecineSuperFrames[superIndex], superInfo, _T("telecine-super"));
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                }
                auto super24 = &m_telecineSuperFrames[superIndex]->frame;

                // clean-superはsource cacheから直接作り、deint24画像を入力にしない。
                // count/readbackを先に投入し、その待ちにweaveとcombe除去を重ねる。
                std::vector<RGYCudaEvent> superWaitEvents;
                RGYCudaEvent superEvent;
                sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, outputTiming.frame24Index, super24, &super24, drain, stream, superWaitEvents, &superEvent);
                if (sts == RGY_ERR_MORE_DATA) {
                    m_workBufferIndex = savedWorkBufferIndex;
                    m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }

                std::vector<RGYCudaEvent> removeWaitEvents = superWaitEvents;
                if (superEvent.valid()) {
                    removeWaitEvents.push_back(superEvent);
                }
                RGYFrameInfo *superPrev24 = super24;
                RGYFrameInfo *superNext24 = super24;
                std::vector<RGYCudaEvent> maskWaitEvents = removeWaitEvents;
                auto ensureNeighborSuper = [&](int index, RGYFrameInfo **frame) -> RGY_ERR {
                    sts = ensureFrame(m_telecineSuperNeighborFrames[index], *super24, _T("telecine-super neighbor"));
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    *frame = &m_telecineSuperNeighborFrames[index]->frame;
                    return RGY_ERR_NONE;
                };
                if (outputTiming.frame24Index > 0) {
                    RGYCudaEvent prevSuperEvent;
                    sts = ensureNeighborSuper(0, &superPrev24);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, outputTiming.frame24Index - 1, superPrev24, &superPrev24, true, stream, superWaitEvents, &prevSuperEvent);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    if (prevSuperEvent.valid()) {
                        maskWaitEvents.push_back(prevSuperEvent);
                    }
                }
                const int analyzed24Frames = (int)m_analyzerOutputResults.size() * 4;
                if (outputTiming.frame24Index + 1 < analyzed24Frames) {
                    RGYCudaEvent nextSuperEvent;
                    sts = ensureNeighborSuper(1, &superNext24);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, outputTiming.frame24Index + 1, superNext24, &superNext24, drain, stream, superWaitEvents, &nextSuperEvent);
                    if (sts == RGY_ERR_MORE_DATA) {
                        m_workBufferIndex = savedWorkBufferIndex;
                        m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                        break;
                    } else if (sts != RGY_ERR_NONE) {
                        return sts;
                    } else if (nextSuperEvent.valid()) {
                        maskWaitEvents.push_back(nextSuperEvent);
                    }
                } else if (!drain) {
                    m_workBufferIndex = savedWorkBufferIndex;
                    m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                    break;
                }
                RGYFrameInfo *switchFlag = nullptr;
                RGYFrameInfo *containsCombe = nullptr;
                RGYFrameInfo *combeMask = nullptr;
                sts = ensureMaskBranchFrames(&switchFlag, &containsCombe, &combeMask, super24, _T("24p"));
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                RGYCudaEvent maskEvent;
                uint32_t containsCombeCount = 0;
                KfmContainsCombeReadback containsCombeReadback;
                const bool patchCombe24Enabled = kfmDeint60BranchEnabled() && outputTiming.frame24Index >= 0 && m_deint60Rtgmc && m_analyzer;
                const bool needsContainsCombeCount = switchSingleFrameDurationEnabled() || patchCombe24Enabled;
                const int maskDumpFrameIndex = super24->inputFrameId >= 0 ? super24->inputFrameId : m_timecodeFrameIndex;
                bool fullCombeMaskGenerated = !kfmUseLazyCombeMask()
                    || prm->kfm.debugStage == VppKfmDebugStage::CombeMask
                    || m_fpFrameInfo != nullptr
                    || stageDumpRequested(maskDumpFrameIndex);
                KfmMaskPrefetch prefetched;
                auto pendingMask = findPrefetch(KFM_CLEAN_SUPER_24, outputTiming.frame24Index);
                if (!fullCombeMaskGenerated && needsContainsCombeCount && pendingMask != m_maskPrefetch.end()) {
                    prefetched = std::move(*pendingMask);
                    m_maskPrefetch.erase(pendingMask);
                    switchFlag = &prefetched.flag->frame;
                    containsCombe = &prefetched.contains->frame;
                    maskEvent = prefetched.ready;
                    containsCombeReadback = std::move(prefetched.readback);
                } else {
                    sts = renderMaskBranch(switchFlag, containsCombe, combeMask, superPrev24, super24, superNext24,
                        "switch-flag-min", "contains-combe", "combe-mask-min", fullCombeMaskGenerated, stream, maskWaitEvents, &maskEvent,
                        needsContainsCombeCount ? &containsCombeReadback : nullptr);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                }
                if (fullCombeMaskGenerated && maskEvent.valid()) {
                    removeWaitEvents.push_back(maskEvent);
                }
                auto resolveContainsCombeDuration = [&]() -> RGY_ERR {
                    auto readSts = resolveContainsCombeCount(containsCombeReadback, needsContainsCombeCount ? &containsCombeCount : nullptr);
                    if (readSts != RGY_ERR_NONE) {
                        return readSts;
                    }
                    writeContainsCombeDump("24p", outputTiming, containsCombeCount, containsCombeCount > 0, switchResult);
                    if (containsCombeCount > 0) {
                        applyCombedSingleFrameDuration(outputTiming);
                    }
                    return RGY_ERR_NONE;
                };
                const auto savedTelecine24Frame = m_nextTelecine24Frame;
                const auto savedTelecine24Pts = m_nextTelecine24Pts;
                RGYCudaEvent deintEvent;
                const bool fuse24 = prm->kfm.debugStage == VppKfmDebugStage::None && m_stageDumpDir.empty() && !m_fpFrameInfo
                    && out->csp == RGY_CSP_YV12 && super24->csp == RGY_CSP_YV12 && !(out->width & 7) && !(out->height & 7);
                sts = fuse24
                    ? renderTelecine24(out, outputTiming.frame24Index, drain, stream, removeWaitEvents, &deintEvent, super24)
                    : renderTelecine24(deint24, outputTiming.frame24Index, drain, stream, {}, &deintEvent);
                m_nextTelecine24Frame = savedTelecine24Frame;
                m_nextTelecine24Pts = savedTelecine24Pts;
                if (sts == RGY_ERR_MORE_DATA) {
                    const auto cleanupSts = resolveContainsCombeCount(containsCombeReadback, nullptr);
                    if (cleanupSts != RGY_ERR_NONE) { return cleanupSts; }
                    m_workBufferIndex = savedWorkBufferIndex;
                    m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    resolveContainsCombeCount(containsCombeReadback, nullptr);
                    return sts;
                }
                if (deintEvent.valid()) {
                    removeWaitEvents.push_back(deintEvent);
                }

                if (auto debugOut = kfmDebugStageFrame(prm->kfm.debugStage, switchFlag, containsCombe, combeMask)) {
                    copyFramePropWithoutRes(debugOut, deint24);
                    debugOut->picstruct = RGY_PICSTRUCT_FRAME;
                    debugOut->flags = RGY_FRAME_FLAG_NONE;
                    out = debugOut;
                    outputEvent = maskEvent;
                    sts = resolveContainsCombeDuration();
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    if (!fullCombeMaskGenerated) {
                        m_kfmProfile.fullCombeMaskAvoided++;
                    }
                } else {
                    if (fuse24) {
                        outputEvent = deintEvent;
                    } else {
                        sts = removeCombe24(out, deint24, super24, outputTiming.frame24Index, stream, removeWaitEvents, &outputEvent);
                    }
                    if (sts != RGY_ERR_NONE) {
                        resolveContainsCombeCount(containsCombeReadback, nullptr);
                        return sts;
                    }
                    sts = resolveContainsCombeDuration();
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    const int patchN60 = patchCombe24Enabled ? outputTiming.start60 : -1;
                    if (patchN60 >= 0 && containsCombeCount > 0) {
                        std::vector<RGYCudaEvent> patchWaitEvents = removeWaitEvents;
                        if (outputEvent.valid()) {
                            patchWaitEvents.push_back(outputEvent);
                        }
                        sts = ensureDeint60Range(patchN60, patchN60 + 1);
                        if (sts == RGY_ERR_MORE_DATA) {
                            m_workBufferIndex = savedWorkBufferIndex;
                            m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        const auto *deint60 = findDeint60Frame(patchN60, &patchWaitEvents);
                        if (deint60 && deint60->ptr[0]) {
                            if (!fullCombeMaskGenerated) {
                                RGYCudaEvent fullMaskEvent;
                                sts = renderCombeMask(combeMask, switchFlag, super24, "combe-mask-min", stream, { maskEvent }, &fullMaskEvent);
                                if (sts != RGY_ERR_NONE) {
                                    return sts;
                                }
                                fullCombeMaskGenerated = true;
                                if (fullMaskEvent.valid()) {
                                    patchWaitEvents.push_back(fullMaskEvent);
                                }
                            }
                            const int patchIndex = m_patchCombeBufferIndex++ & 3;
                            sts = ensureFrame(m_patchCombeFrames[patchIndex], prm->frameOut, _T("patch-combe"));
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                            RGYCudaEvent patchEvent;
                            sts = patchCombe(&m_patchCombeFrames[patchIndex]->frame, out, deint60, combeMask,
                                outputTiming.frame24Index, "patch-combe", stream, patchWaitEvents, &patchEvent);
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                            out = &m_patchCombeFrames[patchIndex]->frame;
                            outputEvent = patchEvent;
                        }
                    }
                    if (!fullCombeMaskGenerated) {
                        m_kfmProfile.fullCombeMaskAvoided++;
                    }
                }
                if (prm->kfm.ucf && m_analyzer && !m_analyzerOutputResults.empty() && outputTiming.frame24Index >= 0) {
                    try {
                        const int frame24Cycle = outputTiming.frame24Index / 4;
                        const auto& ucfResult = m_analyzerOutputResults[clamp(frame24Cycle, 0, (int)m_analyzerOutputResults.size() - 1)];
                        const auto frameInfo = m_analyzer->patterns().getFrame24(ucfResult.pattern, outputTiming.frame24Index);
                        std::vector<RGYCudaEvent> ucfWaitEvents;
                        if (outputEvent.valid()) {
                            ucfWaitEvents.push_back(outputEvent);
                        }
                        const int lastUcfN60 = frameInfo.cycleIndex * 10 + frameInfo.fieldStartIndex + frameInfo.numFields - 2;
                        sts = resolveUcfNoiseResults((lastUcfN60 >> 1) + 1, stream);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        const auto ucf24Plan = planUcfDecomb24Frame(frameInfo);
                        if (ucf24Plan.type == KFM_UCF24_SELECT_FRAME && ucf24Plan.n60 >= 0) {
                            sts = ensureUcfRtgmcRange(ucf24Plan.lane, ucf24Plan.n60, ucf24Plan.n60 + 1, stream);
                            if (sts == RGY_ERR_MORE_DATA) {
                                m_workBufferIndex = savedWorkBufferIndex;
                                m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                                break;
                            }
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                        }
                        const auto ucf24 = selectUcfDecomb24Frame(frameInfo, out, &ucfWaitEvents);
                        if (ucf24.type == KFM_UCF24_SELECT_FRAME && ucf24.frame && ucf24.frame != out) {
                            auto ucfOut = nextWorkFrame();
                            if (!ucfOut) {
                                return RGY_ERR_INVALID_CALL;
                            }
                            RGYCudaEvent ucfEvent;
                            sts = copyFrameWithEvent(ucfOut, ucf24.frame, ucfWaitEvents, &ucfEvent, _T("UCF24 frame"));
                            if (sts != RGY_ERR_NONE) {
                                AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM VFR UCF24 frame: %s.\n"), get_err_mes(sts));
                                return sts;
                            }
                            copyFramePropWithoutRes(ucfOut, out);
                            out = ucfOut;
                            outputEvent = ucfEvent;
                        } else if (ucf24.type == KFM_UCF24_SELECT_DWEAVE && ucf24.n60 >= 0) {
                            auto dweave = nextWorkFrame();
                            if (!dweave) {
                                return RGY_ERR_INVALID_CALL;
                            }
                            RGYCudaEvent dweaveEvent;
                            sts = renderDoubleWeaveFrame(dweave, ucf24.n60, 2, drain, stream, ucfWaitEvents, &dweaveEvent);
                            if (sts == RGY_ERR_MORE_DATA) {
                                sts = RGY_ERR_NONE;
                            } else if (sts != RGY_ERR_NONE) {
                                return sts;
                            } else {
                                const int ucfSuperIndex = m_telecineSuperBufferIndex++ & 1;
                                auto superInfo = prm->frameOut;
                                superInfo.width = std::max(1, superInfo.width >> 1);
                                superInfo.height = std::max(1, superInfo.height >> 2);
                                sts = ensureFrame(m_telecineSuperFrames[ucfSuperIndex], superInfo, _T("UCF24 dweave-super"));
                                if (sts != RGY_ERR_NONE) {
                                    return sts;
                                }
                                auto dweaveSuper = &m_telecineSuperFrames[ucfSuperIndex]->frame;
                                std::vector<RGYCudaEvent> dweaveSuperWaitEvents = ucfWaitEvents;
                                if (dweaveEvent.valid()) {
                                    dweaveSuperWaitEvents.push_back(dweaveEvent);
                                }
                                RGYCudaEvent dweaveSuperEvent;
                                sts = renderCleanSuperFields(dweaveSuper, ucf24.n60, ucf24.n60, ucf24.n60 >> 1, ucf24.n60, drain, stream, dweaveSuperWaitEvents, &dweaveSuperEvent);
                                if (sts == RGY_ERR_MORE_DATA) {
                                    sts = RGY_ERR_NONE;
                                } else if (sts != RGY_ERR_NONE) {
                                    return sts;
                                } else {
                                    writeFrameInfoDump("ucf24-dweave-super", dweaveSuper);
                                    sts = dumpStageFrame("ucf24-dweave-super", dweaveSuper, ucf24.n60, stream,
                                        (dweaveSuperEvent.valid()) ? std::vector<RGYCudaEvent>{ dweaveSuperEvent } : std::vector<RGYCudaEvent>());
                                    if (sts != RGY_ERR_NONE) {
                                        return sts;
                                    }
                                    auto ucfOut = nextWorkFrame();
                                    if (!ucfOut) {
                                        return RGY_ERR_INVALID_CALL;
                                    }
                                    std::vector<RGYCudaEvent> dweaveRemoveWaitEvents = ucfWaitEvents;
                                    if (dweaveEvent.valid()) {
                                        dweaveRemoveWaitEvents.push_back(dweaveEvent);
                                    }
                                    if (dweaveSuperEvent.valid()) {
                                        dweaveRemoveWaitEvents.push_back(dweaveSuperEvent);
                                    }
                                    RGYCudaEvent ucfEvent;
                                    sts = removeCombeFields(ucfOut, dweave, dweaveSuper, ucf24.n60, 2, ucf24.n60, "ucf24-dweave-remove-combe", stream, dweaveRemoveWaitEvents, &ucfEvent);
                                    if (sts != RGY_ERR_NONE) {
                                        return sts;
                                    }
                                    copyFramePropWithoutRes(ucfOut, out);
                                    out = ucfOut;
                                    outputEvent = ucfEvent;
                                }
                            }
                        }
                    } catch (...) {
                    }
                }
            } else if (outputTiming.baseType == KFM_FRAME_60) {
                std::vector<RGYCudaEvent> copyWaitEvents;
                KfmUcf60Selection ucf60Plan;
                if (prm->kfm.ucf) {
                    sts = resolveUcfNoiseResults((outputTiming.start60 >> 1) + 3, stream);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    ucf60Plan = planUcfDecomb60Frame(outputTiming.start60);
                    if (ucf60Plan.lane != KFM_UCF_LANE_NONE && ucf60Plan.n60 >= 0) {
                        sts = ensureUcfRtgmcRange(ucf60Plan.lane, ucf60Plan.n60, ucf60Plan.n60 + 1, stream);
                        if (sts == RGY_ERR_MORE_DATA) {
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                    }
                }
                sts = ensureDeint60Range(outputTiming.start60, outputTiming.start60 + outputTiming.duration60);
                if (sts == RGY_ERR_MORE_DATA) {
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                const auto *entry = findCachedDeint60Frame(m_deint60Lane, outputTiming.start60, &copyWaitEvents);
                if (!entry || !entry->frame || !entry->frame->frame.ptr[0]) {
                    break;
                }
                if (prm->kfm.ucf && ucf60Plan.n60 >= 0 && ucf60Plan.lane != KFM_UCF_LANE_NONE) {
                    const auto& lane = ucf60Plan.lane == KFM_UCF_LANE_BEFORE ? m_before60Lane : m_after60Lane;
                    const auto *selected = findCachedDeint60Frame(lane, ucf60Plan.n60, &copyWaitEvents);
                    if (selected && selected->frame && selected->frame->frame.ptr[0]) entry = selected;
                }
                const auto *deint60 = &entry->frame->frame;
                if (!m_nrFilter && !m_frameBuf.empty()) {
                    if (m_sharedOutputs.empty()) m_sharedOutputs.resize(m_frameBuf.size());
                    auto& slot = m_sharedOutputs[m_outputBufferIndex];
                    slot.owner = entry->frame;
                    slot.info = *deint60;
                    out = &slot.info;
                    outputEvent = entry->event;
                } else {
                    out = nextWorkFrame();
                    if (!out) return RGY_ERR_INVALID_CALL;
                    sts = copyFrameWithEvent(out, deint60, copyWaitEvents, &outputEvent, _T("deint60 output"));
                    if (sts != RGY_ERR_NONE) return sts;
                    copyFramePropWithoutRes(out, deint60);
                }
            } else if (outputTiming.baseType == KFM_FRAME_30) {
                if (!source || !source->frame || !source->frame->frame.ptr[0]) {
                    break;
                }
                std::vector<RGYCudaEvent> deintWaitEvents;
                if (source->event.valid()) {
                    deintWaitEvents.push_back(source->event);
                }
                const bool canZeroCopy30 = !m_nrFilter && !m_frameBuf.empty();
                RGYFrameInfo shared30;
                RGYFrameInfo *deint30 = nullptr;
                out = nullptr;
                RGYCudaEvent deintEvent;
                auto prepareDeint30 = [&]() -> RGY_ERR {
                    if (deint30) { return RGY_ERR_NONE; }
                    if (canZeroCopy30) {
                        // メタデータだけを複製し、画像と完了イベントは入力から引き継ぐ。
                        shared30 = source->frame->frame;
                        deint30 = &shared30;
                        deintEvent = source->event;
                    } else {
                        deint30 = nextWorkFrame();
                        if (!deint30) { return RGY_ERR_INVALID_CALL; }
                        auto copySts = copyFrameWithEvent(deint30, &source->frame->frame, deintWaitEvents, &deintEvent, _T("deint30 source"));
                        if (copySts != RGY_ERR_NONE) { return copySts; }
                        copyFramePropWithoutRes(deint30, &source->frame->frame);
                    }
                    deint30->picstruct = RGY_PICSTRUCT_FRAME;
                    deint30->flags = RGY_FRAME_FLAG_NONE;
                    attachSwitchFrameData(deint30, outputTiming, switchResult);
                    writeFrameInfoDump("deint30", deint30, switchResult);
                    return RGY_ERR_NONE;
                };

                const int superIndex = m_telecineSuperBufferIndex++ & 1;
                if (!m_telecineSuperFrames[superIndex]) {
                    auto superInfo = prm->frameOut;
                    superInfo.width = std::max(1, superInfo.width >> 1);
                    superInfo.height = std::max(1, superInfo.height >> 2);
                    sts = ensureFrame(m_telecineSuperFrames[superIndex], superInfo, _T("super30"));
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                }
                RGYFrameInfo *super30 = &m_telecineSuperFrames[superIndex]->frame;
                RGYCudaEvent superEvent;
                const auto superSts = getCachedCleanSuper(KFM_CLEAN_SUPER_30, outputTiming.sourceIndex, super30, &super30, drain, stream, deintWaitEvents, &superEvent);
                if (superSts != RGY_ERR_NONE && superSts != RGY_ERR_MORE_DATA) {
                    return superSts;
                }

                std::vector<RGYCudaEvent> copyWaitEvents;
                const bool patchCombe30Enabled = kfmDeint60BranchEnabled() && m_deint60Rtgmc;
                bool patched30 = false;
                if (superSts == RGY_ERR_NONE) {
                    std::vector<RGYCudaEvent> maskWaitEvents;
                    if (superEvent.valid()) {
                        maskWaitEvents.push_back(superEvent);
                    }
                    RGYFrameInfo *superPrev30 = super30;
                    RGYFrameInfo *superNext30 = super30;
                    auto ensureNeighborSuper = [&](int index, RGYFrameInfo **frame) -> RGY_ERR {
                        sts = ensureFrame(m_telecineSuperNeighborFrames[index], *super30, _T("super30 neighbor"));
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        *frame = &m_telecineSuperNeighborFrames[index]->frame;
                        return RGY_ERR_NONE;
                    };
                    if (outputTiming.sourceIndex > 0) {
                        RGYFrameInfo *candidatePrev30 = nullptr;
                        RGYCudaEvent prevSuperEvent;
                        sts = ensureNeighborSuper(0, &candidatePrev30);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        sts = getCachedCleanSuper(KFM_CLEAN_SUPER_30, outputTiming.sourceIndex - 1, candidatePrev30, &candidatePrev30, true, stream, deintWaitEvents, &prevSuperEvent);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        superPrev30 = candidatePrev30;
                        if (prevSuperEvent.valid()) {
                            maskWaitEvents.push_back(prevSuperEvent);
                        }
                    }
                    {
                        RGYFrameInfo *candidateNext30 = nullptr;
                        RGYCudaEvent nextSuperEvent;
                        sts = ensureNeighborSuper(1, &candidateNext30);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        sts = getCachedCleanSuper(KFM_CLEAN_SUPER_30, outputTiming.sourceIndex + 1, candidateNext30, &candidateNext30, drain, stream, deintWaitEvents, &nextSuperEvent);
                        if (sts != RGY_ERR_NONE && sts != RGY_ERR_MORE_DATA) {
                            return sts;
                        }
                        if (sts == RGY_ERR_NONE) {
                            superNext30 = candidateNext30;
                            if (nextSuperEvent.valid()) {
                                maskWaitEvents.push_back(nextSuperEvent);
                            }
                        }
                    }
                    RGYFrameInfo *switchFlag = nullptr;
                    RGYFrameInfo *containsCombe = nullptr;
                    RGYFrameInfo *combeMask = nullptr;
                    sts = ensureMaskBranchFrames(&switchFlag, &containsCombe, &combeMask, super30, _T("30p"));
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    RGYCudaEvent maskEvent;
                    uint32_t containsCombeCount = 0;
                    KfmContainsCombeReadback containsCombeReadback;
                    const bool needsContainsCombeCount = switchSingleFrameDurationEnabled() || patchCombe30Enabled;
                    const int maskDumpFrameIndex = super30->inputFrameId >= 0 ? super30->inputFrameId : m_timecodeFrameIndex;
                    bool fullCombeMaskGenerated = !kfmUseLazyCombeMask()
                        || m_fpFrameInfo != nullptr
                        || stageDumpRequested(maskDumpFrameIndex);
                    KfmMaskPrefetch prefetched;
                    auto pendingMask = findPrefetch(KFM_CLEAN_SUPER_30, outputTiming.sourceIndex);
                    if (!fullCombeMaskGenerated && needsContainsCombeCount && pendingMask != m_maskPrefetch.end()) {
                        prefetched = std::move(*pendingMask);
                        m_maskPrefetch.erase(pendingMask);
                        switchFlag = &prefetched.flag->frame;
                        containsCombe = &prefetched.contains->frame;
                        maskEvent = prefetched.ready;
                        containsCombeReadback = std::move(prefetched.readback);
                    } else {
                        sts = renderMaskBranch(switchFlag, containsCombe, combeMask, superPrev30, super30, superNext30,
                            "switch-flag30-min", "contains-combe30", "combe-mask30-min", fullCombeMaskGenerated, stream, maskWaitEvents, &maskEvent,
                            needsContainsCombeCount ? &containsCombeReadback : nullptr);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                    }
                    if (fullCombeMaskGenerated && maskEvent.valid()) {
                        copyWaitEvents.push_back(maskEvent);
                    }
                    sts = prepareDeint30();
                    if (sts != RGY_ERR_NONE) {
                        resolveContainsCombeCount(containsCombeReadback, nullptr);
                        return sts;
                    }
                    if (deintEvent.valid()) {
                        copyWaitEvents.push_back(deintEvent);
                    }
                    sts = resolveContainsCombeCount(containsCombeReadback, needsContainsCombeCount ? &containsCombeCount : nullptr);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    writeContainsCombeDump("30p", outputTiming, containsCombeCount, containsCombeCount > 0, switchResult);
                    if (containsCombeCount > 0) {
                        applyCombedSingleFrameDuration(outputTiming);
                    }
                    if (patchCombe30Enabled && containsCombeCount > 0) {
                        // patchCombeは全planeを描画するため、出力の事前コピーは不要。
                        std::vector<RGYCudaEvent> patchWaitEvents = copyWaitEvents;
                        if (outputEvent.valid()) {
                            patchWaitEvents.push_back(outputEvent);
                        }
                        const int patchN60 = outputTiming.start60;
                        sts = ensureDeint60Range(patchN60, patchN60 + 1);
                        if (sts == RGY_ERR_MORE_DATA) {
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        const auto *deint60 = findDeint60Frame(patchN60, &patchWaitEvents);
                        if (!deint60 || !deint60->ptr[0]) {
                            break;
                        }
                        if (!fullCombeMaskGenerated) {
                            RGYCudaEvent fullMaskEvent;
                            sts = renderCombeMask(combeMask, switchFlag, super30, "combe-mask30-min", stream, { maskEvent }, &fullMaskEvent);
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                            fullCombeMaskGenerated = true;
                            if (fullMaskEvent.valid()) {
                                patchWaitEvents.push_back(fullMaskEvent);
                            }
                        }
                        out = nextWorkFrame();
                        if (!out) { return RGY_ERR_INVALID_CALL; }
                        sts = patchCombe(out, deint30, deint60, combeMask, outputTiming.sourceIndex, "patch-combe30", stream, patchWaitEvents, &outputEvent);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        copyFramePropWithoutRes(out, deint30);
                        patched30 = true;
                    }
                    if (!fullCombeMaskGenerated) {
                        m_kfmProfile.fullCombeMaskAvoided++;
                    }
                }
                if (!patched30) {
                    if (!deint30) {
                        sts = prepareDeint30();
                        if (sts != RGY_ERR_NONE) { return sts; }
                        if (deintEvent.valid()) { copyWaitEvents.push_back(deintEvent); }
                    }
                    const RGYFrameInfo *ucf30 = deint30;
                    auto owner30 = source->frame;
                    if (prm->kfm.ucf) {
                        sts = resolveUcfNoiseResults(outputTiming.sourceIndex, stream);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        const auto ucf30Plan = planUcfDecomb30Frame(outputTiming.sourceIndex);
                        if (ucf30Plan.type == KFM_UCF24_SELECT_FRAME && ucf30Plan.n60 >= 0) {
                            sts = ensureUcfRtgmcRange(ucf30Plan.lane, ucf30Plan.n60, ucf30Plan.n60 + 1, stream);
                            if (sts == RGY_ERR_MORE_DATA) {
                                break;
                            }
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                        }
                        if (canZeroCopy30) {
                            const auto lane = ucf30Plan.lane == KFM_UCF_LANE_BEFORE ? &m_before60Lane
                                : ucf30Plan.lane == KFM_UCF_LANE_AFTER ? &m_after60Lane : nullptr;
                            if (ucf30Plan.type == KFM_UCF24_SELECT_FRAME && lane && ucf30Plan.n60 >= 0) {
                                const auto *entry = findCachedDeint60Frame(*lane, ucf30Plan.n60, nullptr);
                                if (entry && entry->frame && entry->frame->frame.ptr[0]) {
                                    owner30 = entry->frame;
                                    deintEvent = entry->event;
                                }
                            }
                        } else {
                            ucf30 = selectUcfDecomb30Frame(outputTiming.sourceIndex, deint30, &copyWaitEvents);
                        }
                    }
                    if (canZeroCopy30) {
                        if (m_sharedOutputs.empty()) m_sharedOutputs.resize(m_frameBuf.size());
                        auto& slot = m_sharedOutputs[m_outputBufferIndex];
                        slot.owner = owner30;
                        slot.info = owner30->frame;
                        out = &slot.info;
                        outputEvent = deintEvent;
                    } else if (ucf30 == deint30) {
                        // 完成済みの同じwork画像はコピーせず、既存のpending/output枠へ移管する。
                        out = deint30;
                        outputEvent = deintEvent;
                    } else {
                        out = nextWorkFrame();
                        if (!out) { return RGY_ERR_INVALID_CALL; }
                        sts = copyFrameWithEvent(out, ucf30, copyWaitEvents, &outputEvent, _T("deint30 output"));
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        copyFramePropWithoutRes(out, ucf30);
                    }
                }
            } else {
                if (!source || !source->frame || !source->frame->frame.ptr[0]) {
                    break;
                }
                std::vector<RGYCudaEvent> copyWaitEvents;
                if (source->event.valid()) {
                    copyWaitEvents.push_back(source->event);
                }
                out = nextWorkFrame();
                if (!out) {
                    return RGY_ERR_INVALID_CALL;
                }
                sts = copyFrameWithEvent(out, &source->frame->frame, copyWaitEvents, &outputEvent, _T("fallback output"));
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                copyFramePropWithoutRes(out, &source->frame->frame);
            }
            if (outputTiming.duration60 == 1) {
                outputStart120 = rawStart120(outputTiming);
                outputTiming.start120 = static_cast<int>(outputStart120);
                outputTiming.duration120 = 2;
            }
            const auto outputEnd120 = static_cast<int64_t>(outputTiming.start120) + outputTiming.duration120;
            bool settlePtsOffset = m_switchPtsOffset != 0 && outputTiming.duration60 >= 2;
            const auto baseStartPts = sourcePtsFrom120(outputTiming.start120);
            const auto baseEndPts = sourcePtsFrom120(outputEnd120);
            const auto outputStartPts = baseStartPts + m_switchPtsOffset;
            auto outputEndPts = baseEndPts + (settlePtsOffset ? 0 : m_switchPtsOffset);
            const int64_t frameDurationNumerator = static_cast<int64_t>(prm->timebase.d()) * 1001;
            const int64_t frameDurationDenominator = static_cast<int64_t>(prm->timebase.n()) * 60000;
            const int64_t minOutputDuration = prm->kfm.rff && frameDurationDenominator > 0
                ? std::max<int64_t>(1, (frameDurationNumerator + frameDurationDenominator / 2) / frameDurationDenominator)
                : 1;
            out->timestamp = std::max(outputStartPts, m_nextSwitchPts);
            if (settlePtsOffset && outputEndPts - out->timestamp < minOutputDuration) {
                settlePtsOffset = false;
                outputEndPts = baseEndPts + m_switchPtsOffset;
            }
            if (outputEndPts - out->timestamp < minOutputDuration && out->timestamp > outputStartPts) {
                const auto clampedOffset = out->timestamp - outputStartPts;
                m_switchPtsOffset += clampedOffset;
                outputEndPts += clampedOffset;
            }
            out->duration = std::max<int64_t>(minOutputDuration, outputEndPts - out->timestamp);
            out->picstruct = RGY_PICSTRUCT_FRAME;
            out->flags = RGY_FRAME_FLAG_NONE;
            attachSwitchFrameData(out, outputTiming, switchResult);
            sts = queueVfrOutputFrame(out, stream, outputEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            m_nextSwitchPts = out->timestamp + out->duration;
            if (settlePtsOffset) {
                m_switchPtsOffset = 0;
            }
            m_hasLastSwitchTiming = true;
            m_lastSwitchStart60 = outputTiming.start60;
            m_lastSwitchDuration60 = outputTiming.duration60;
            m_lastSwitchStart120 = outputStart120;
            m_lastSwitchIsFrame24 = outputTiming.isFrame24;
            m_nextSwitchN60 += outputTiming.duration60;
            sts = emitReadyPending(drain ? 0 : vfrOutputDelay);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (*pOutputFrameNum == 0 && !m_pendingVfrOutputs.empty()) {
            sts = emitReadyPending(drain ? 0 : (int)m_pendingVfrOutputs.size() - 1);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (drain && *pOutputFrameNum < maxOutputFrames && !m_pendingVfrOutputs.empty()) {
            sts = emitReadyPending(0);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (drain && m_pendingVfrOutputs.empty() && m_nextSwitchN60 >= m_cachedSourceFrames * 2) {
            writeSwitchTimingDump();
            if (*pOutputFrameNum == 0) {
                sts = drainNrFilter(ppOutputFrames, pOutputFrameNum, stream, nullptr);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        return RGY_ERR_NONE;
    }

    if (prm->kfm.mode == VppKfmMode::P24) {
        auto sts = RGY_ERR_NONE;
        if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
            sts = analyzeAvailableSource(true, stream);
        } else {
            sts = cacheSourceFrame(pInputFrame, stream, {});
        }
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        const bool lazyDeint60 = lazyDeint60Enabled(*prm);
        sts = lazyDeint60
            ? ((pInputFrame && pInputFrame->ptr[0]) ? m_deint60Lane.feedHot(stream) : RGY_ERR_NONE)
            : ((pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) ? drainDeint60Branch(stream) : runDeint60Branch(pInputFrame, stream, {}));
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (prm->kfm.ucf) {
            if (!lazyDeint60 && m_deint60Rtgmc) {
                for (auto &captured : m_deint60Rtgmc->getCapturedIntermediates()) {
                    if (m_before60Rtgmc) m_before60Rtgmc->pushIntermediateInput(captured);
                    if (m_after60Rtgmc) m_after60Rtgmc->pushIntermediateInput(captured);
                }
                m_deint60Rtgmc->clearCapturedIntermediates();
            }
            // lazy時のレーンへの供給はensureUcfRtgmcRangeに任せ、古いsourceの終端出力を防ぐ。
            sts = lazyDeint60
                ? runUcfNoiseAnalysisFromSource(pInputFrame, stream, {})
                : runUcfRtgmcBranches(pInputFrame, stream, {});
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
                sts = resolveAllUcfNoiseResults(stream);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }

        *pOutputFrameNum = 0;
        const bool drain = pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr;
        const int rawAvailableN60 = drain
            ? m_cachedSourceFrames * 2
            : std::min(m_cachedSourceFrames * 2, static_cast<int>(m_analyzerOutputResults.size()) * 10);
        const int availableN60 = drain ? rawAvailableN60 : std::max(0, rawAvailableN60 - 4);
        const int maxOutputFrames = std::min<int>((int)m_frameBuf.size(), KFM_MAX_OUTPUT_FRAMES);
        auto emitTelecine24Hold = [&](int boundaryN60, const KfmSwitchTiming& timing, const char *stage) -> RGY_ERR {
            const int boundaryField = std::max(0, boundaryN60 - 1);
            if (lazyDeint60) {
                auto holdSts = m_deint60Lane.ensureRange(boundaryField, boundaryField + 1, stream);
                if (holdSts != RGY_ERR_NONE) {
                    return holdSts;
                }
            }
            std::vector<RGYCudaEvent> holdWaitEvents;
            const RGYFrameInfo *holdFrame = findDeint60Frame(boundaryField, &holdWaitEvents);
            if (!holdFrame || !holdFrame->ptr[0]) {
                const auto *source = findSourceByIndex(boundaryField >> 1);
                if (source && source->frame && source->frame->frame.ptr[0]) {
                    holdFrame = &source->frame->frame;
                    if (source->event.valid()) {
                        holdWaitEvents.push_back(source->event);
                    }
                }
            }
            if (!holdFrame || !holdFrame->ptr[0]) {
                return RGY_ERR_MORE_DATA;
            }
            auto out = nextWorkFrame();
            if (!out) {
                return RGY_ERR_INVALID_CALL;
            }
            auto holdSts = kfmWaitEvents(stream, holdWaitEvents);
            if (holdSts != RGY_ERR_NONE) {
                return holdSts;
            }
            holdSts = run_kfm_copy_frame(out, holdFrame, stream);
            if (holdSts != RGY_ERR_NONE) {
                return holdSts;
            }
            RGYCudaEvent outputEvent;
            holdSts = kfmRecordEvent(stream, &outputEvent);
            if (holdSts != RGY_ERR_NONE) {
                return holdSts;
            }
            copyFramePropWithoutRes(out, holdFrame);
            out->timestamp = m_nextSwitchPts;
            out->duration = std::max<int64_t>(1,
                rffFilmOffset(m_nextTelecine24Frame + 1) - rffFilmOffset(m_nextTelecine24Frame));
            out->picstruct = RGY_PICSTRUCT_FRAME;
            out->flags = RGY_FRAME_FLAG_NONE;
            const RGYKFM::KFMResult *result = nullptr;
            if (!m_analyzerOutputResults.empty()) {
                result = &m_analyzerOutputResults[clamp(timing.frame24Index / 4, 0, static_cast<int>(m_analyzerOutputResults.size()) - 1)];
            }
            attachSwitchFrameData(out, timing, result);
            writeFrameInfoDump(stage, out, result);
            holdSts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, stream, outputEvent, nullptr);
            if (holdSts != RGY_ERR_NONE) {
                return holdSts;
            }
            m_nextSwitchPts = out->timestamp + out->duration;
            m_nextTelecine24Pts = m_nextSwitchPts;
            m_telecine24OutputDurations.push_back(std::max(1, timing.duration60));
            m_nextTelecine24Frame++;
            return RGY_ERR_NONE;
        };
        while (*pOutputFrameNum < maxOutputFrames && m_nextSwitchN60 < availableN60) {
            if (branchNrEnabled(*prm) && prm->kfm.rff) {
                sts = ensureNrFilmPlanThrough(m_nextSwitchN60, drain, stream);
                if (sts == RGY_ERR_MORE_DATA) break;
                if (sts != RGY_ERR_NONE) return sts;
            }
            if (prm->kfm.rff && (m_nextSwitchN60 & 1) == 0) {
                const int rffSourceIndex = m_nextSwitchN60 >> 1;
                if (isRffProgressiveSource(rffSourceIndex, drain)) {
                    if (!drain && m_nextSwitchN60 + 2 >= availableN60) {
                        break;
                    }
                    RGYFrameInfo *out = nullptr;
                    KfmRffDirectOutput direct;
                    RGYCudaEvent outputEvent;
                    if (branchNrEnabled(*prm)) {
                        sts = planRffDirect24(direct, rffSourceIndex, m_nextSwitchN60, m_nextSwitchPts, false);
                        if (sts == RGY_ERR_NONE) {
                            auto timing = direct.timing;
                            sts = renderBranchNr(&out, timing, drain, true, stream, &outputEvent);
                        }
                        if (sts == RGY_ERR_NONE) sts = applyRffDirect24Properties(out, direct);
                        if (sts == RGY_ERR_NONE) writeFrameInfoDump("rff-direct", out, nullptr);
                    } else {
                        out = nextWorkFrame();
                        if (!out) return RGY_ERR_INVALID_CALL;
                        sts = prepareRffDirect24(direct, out, rffSourceIndex, m_nextSwitchN60, m_nextSwitchPts, false, stream, {}, &outputEvent);
                    }
                    if (sts == RGY_ERR_MORE_DATA) {
                        break;
                    }
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    sts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, stream, outputEvent, nullptr);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    m_nextSwitchPts = out->timestamp + out->duration;
                    m_nextTelecine24Pts = m_nextSwitchPts;
                    commitRffDirect24(direct, m_nextSwitchPts);
                    m_nextSwitchN60 += 2;
                    m_telecine24OutputDurations.push_back(direct.timing.duration60);
                    m_nextTelecine24Frame++;
                    continue;
                }
            }

            KfmSwitchTiming outputTiming;
            const bool afterRff = m_rffPrevSourceIndex >= 0 && m_nextSwitchN60 == (m_rffPrevSourceIndex + 1) * 2;
            if (!deriveTelecine24TimingAt(outputTiming, m_nextSwitchN60, availableN60, afterRff)) {
                const int remaining60 = availableN60 - m_nextSwitchN60;
                if (drain && remaining60 > 0 && !m_analyzerOutputResults.empty()) {
                    // 解析済み最終cycleの位相を延長し、未消費の末尾fieldに対応する次の24p planを生成する。
                    const int frame24Index = static_cast<int>(m_analyzerOutputResults.size()) * 4;
                    const auto& result = m_analyzerOutputResults.back();
                    try {
                        const auto info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
                        const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
                        outputTiming.start60 = m_nextSwitchN60;
                        outputTiming.start120 = m_nextSwitchN60 * 2;
                        outputTiming.sourceIndex = (firstField & ~1) >> 1;
                        outputTiming.frame24Index = frame24Index;
                        outputTiming.baseType = KFM_FRAME_24;
                        outputTiming.sourceStart = outputTiming.sourceIndex;
                        outputTiming.numSourceFrames = 1;
                        outputTiming.duration60 = remaining60;
                        outputTiming.duration120 = remaining60 * 2;
                        outputTiming.isFrame24 = true;
                        outputTiming.isFrame60 = false;
                    } catch (...) {
                        m_nextSwitchN60 = availableN60;
                        break;
                    }
                } else if (drain) {
                    m_nextSwitchN60 = availableN60;
                    break;
                } else {
                    break;
                }
            }
            int rffBoundaryN60 = -1;
            int nextRffN60 = -1;
            for (int candidateRffN60 = (m_nextSwitchN60 + 2) & ~1;
                candidateRffN60 <= outputTiming.start60 + outputTiming.duration60; candidateRffN60 += 2) {
                if (isRffProgressiveSource(candidateRffN60 >> 1, drain)) {
                    nextRffN60 = candidateRffN60;
                    break;
                }
            }
            if (nextRffN60 >= 0) {
                const auto *rffSource = findSourceByIndexExact(nextRffN60 >> 1);
                const int64_t targetSlot = rffSource && rffSource->timestamp >= 0
                    ? p24SlotAtInputPts(rffSource->timestamp)
                    : m_nextTelecine24Frame + 1;
                if (m_nextTelecine24Frame >= targetSlot) {
                    m_nextSwitchN60 = nextRffN60;
                    continue;
                }
                if (nextRffN60 < outputTiming.start60 + outputTiming.duration60
                    || targetSlot - m_nextTelecine24Frame > 1) {
                    rffBoundaryN60 = nextRffN60;
                    outputTiming.duration60 = nextRffN60 - outputTiming.start60;
                    outputTiming.duration120 = outputTiming.duration60 * 2;
                }
            }
            if (drain && nextRffN60 < 0
                && outputTiming.start60 + outputTiming.duration60 >= availableN60
                && m_p24InputEndPts >= m_p24InputOriginPts
                && m_nextTelecine24Frame >= p24SlotAtInputPts(m_p24InputEndPts)) {
                m_nextSwitchN60 = availableN60;
                break;
            }
            if (!drain && outputTiming.start60 + outputTiming.duration60 >= availableN60) {
                break;
            }
            const int frame24Index = outputTiming.frame24Index;
            if (rffBoundaryN60 >= 0) {
                sts = emitTelecine24Hold(rffBoundaryN60, outputTiming, "rff-boundary");
                if (sts == RGY_ERR_MORE_DATA) {
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                const auto *rffSource = findSourceByIndexExact(rffBoundaryN60 >> 1);
                const int64_t targetSlot = rffSource && rffSource->timestamp >= 0
                    ? p24SlotAtInputPts(rffSource->timestamp)
                    : m_nextTelecine24Frame;
                if (m_nextTelecine24Frame >= targetSlot) {
                    m_nextSwitchN60 = rffBoundaryN60;
                }
                continue;
            }
            RGYFrameInfo *out = nullptr;
            RGYCudaEvent outputEvent;
            if (branchNrEnabled(*prm)) {
                sts = renderBranchNr(&out, outputTiming, drain, true, stream, &outputEvent);
                if (sts == RGY_ERR_MORE_DATA) break;
                if (sts != RGY_ERR_NONE) return sts;
            } else {
            auto deint24 = nextWorkFrame();
            out = nextWorkFrame();
            if (!deint24 || !out) {
                return RGY_ERR_INVALID_CALL;
            }

            const int superIndex = m_telecineSuperBufferIndex++ & 1;
            if (!m_telecineSuperFrames[superIndex]) {
                auto superInfo = prm->frameOut;
                superInfo.width = std::max(1, superInfo.width >> 1);
                superInfo.height = std::max(1, superInfo.height >> 2);
                auto frame = std::make_unique<CUFrameBuf>(superInfo);
                frame->releasePtr();
                RGYCudaAllocStatsTag allocStatsTagScope("KFM telecine super frame");
                const auto allocSts = frame->alloc();
                if (allocSts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM telecine-super frame: %s.\n"), get_err_mes(allocSts));
                    return allocSts;
                }
                m_telecineSuperFrames[superIndex] = std::move(frame);
            }
            auto super24 = &m_telecineSuperFrames[superIndex]->frame;

            RGYCudaEvent deintEvent;
            sts = renderTelecine24(deint24, frame24Index, drain, stream, {}, &deintEvent);
            if (sts == RGY_ERR_MORE_DATA) {
                break;
            }
            if (sts != RGY_ERR_NONE) {
                return sts;
            }

            std::vector<RGYCudaEvent> superWaitEvents;
            if (deintEvent.valid()) {
                superWaitEvents.push_back(deintEvent);
            }
            RGYCudaEvent superEvent;
            sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, frame24Index, super24, &super24, drain, stream, superWaitEvents, &superEvent);
            if (sts == RGY_ERR_MORE_DATA) {
                break;
            }
            if (sts != RGY_ERR_NONE) {
                return sts;
            }

            std::vector<RGYCudaEvent> removeWaitEvents = superWaitEvents;
            if (superEvent.valid()) {
                removeWaitEvents.push_back(superEvent);
            }
            RGYFrameInfo *superPrev24 = super24;
            RGYFrameInfo *superNext24 = super24;
            std::vector<RGYCudaEvent> maskWaitEvents = removeWaitEvents;
            auto ensureNeighborSuper = [&](int index, RGYFrameInfo **frame) -> RGY_ERR {
                if (!m_telecineSuperNeighborFrames[index]
                    || m_telecineSuperNeighborFrames[index]->frame.width != super24->width
                    || m_telecineSuperNeighborFrames[index]->frame.height != super24->height
                    || m_telecineSuperNeighborFrames[index]->frame.csp != super24->csp) {
                    auto superInfo = *super24;
                    auto neighbor = std::make_unique<CUFrameBuf>(superInfo);
                    neighbor->releasePtr();
                    RGYCudaAllocStatsTag allocStatsTagScope("KFM telecine super neighbor");
                    const auto allocSts = neighbor->alloc();
                    if (allocSts != RGY_ERR_NONE) {
                        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM telecine-super neighbor frame: %s.\n"), get_err_mes(allocSts));
                        return allocSts;
                    }
                    m_telecineSuperNeighborFrames[index] = std::move(neighbor);
                }
                *frame = &m_telecineSuperNeighborFrames[index]->frame;
                return RGY_ERR_NONE;
            };
            if (frame24Index > 0 && !afterRff) {
                RGYCudaEvent prevSuperEvent;
                sts = ensureNeighborSuper(0, &superPrev24);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, frame24Index - 1, superPrev24, &superPrev24, true, stream, superWaitEvents, &prevSuperEvent);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                if (prevSuperEvent.valid()) {
                    maskWaitEvents.push_back(prevSuperEvent);
                }
            }
            const int nextTimingN60 = outputTiming.start60 + outputTiming.duration60;
            const bool nextIsRff = prm->kfm.rff && (nextTimingN60 & 1) == 0 && isRffProgressiveSource(nextTimingN60 >> 1, drain);
            if (!nextIsRff && frame24Index + 1 < static_cast<int>(m_analyzerOutputResults.size()) * 4) {
                RGYCudaEvent nextSuperEvent;
                sts = ensureNeighborSuper(1, &superNext24);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, frame24Index + 1, superNext24, &superNext24, drain, stream, superWaitEvents, &nextSuperEvent);
                if (sts == RGY_ERR_MORE_DATA) {
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                if (nextSuperEvent.valid()) {
                    maskWaitEvents.push_back(nextSuperEvent);
                }
            } else if (!nextIsRff && !drain) {
                break;
            }
            RGYFrameInfo *switchFlag = nullptr;
            RGYFrameInfo *containsCombe = nullptr;
            RGYFrameInfo *combeMask = nullptr;
            sts = ensureMaskBranchFrames(&switchFlag, &containsCombe, &combeMask, super24, _T("24p"));
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            RGYCudaEvent maskEvent;
            uint32_t containsCombeCount = 0;
            KfmContainsCombeReadback containsCombeReadback;
            const bool patchCombe24Enabled = kfmDeint60BranchEnabled() && m_deint60Rtgmc && m_analyzer;
            const bool needsContainsCombeCount = patchCombe24Enabled && prm->kfm.debugStage == VppKfmDebugStage::None;
            const int maskDumpFrameIndex = super24->inputFrameId >= 0 ? super24->inputFrameId : frame24Index;
            bool fullCombeMaskGenerated = !kfmUseLazyCombeMask()
                || prm->kfm.debugStage == VppKfmDebugStage::CombeMask
                || m_fpFrameInfo != nullptr
                || stageDumpRequested(maskDumpFrameIndex);
            sts = renderMaskBranch(switchFlag, containsCombe, combeMask, superPrev24, super24, superNext24,
                "switch-flag-min", "contains-combe", "combe-mask-min", fullCombeMaskGenerated,
                stream, maskWaitEvents, &maskEvent, needsContainsCombeCount ? &containsCombeReadback : nullptr);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (fullCombeMaskGenerated && maskEvent.valid()) {
                removeWaitEvents.push_back(maskEvent);
            }
            if (auto debugOut = kfmDebugStageFrame(prm->kfm.debugStage, switchFlag, containsCombe, combeMask)) {
                copyFramePropWithoutRes(debugOut, deint24);
                debugOut->picstruct = RGY_PICSTRUCT_FRAME;
                debugOut->flags = RGY_FRAME_FLAG_NONE;
                out = debugOut;
                outputEvent = maskEvent;
            } else {
                sts = removeCombe24(out, deint24, super24, frame24Index, stream, removeWaitEvents, &outputEvent);
                if (sts != RGY_ERR_NONE) {
                    resolveContainsCombeCount(containsCombeReadback, nullptr);
                    return sts;
                }
                if (needsContainsCombeCount) {
                    sts = resolveContainsCombeCount(containsCombeReadback, &containsCombeCount);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                }
                int patchN60 = -1;
                if (patchCombe24Enabled && containsCombeCount > 0) {
                    patchN60 = telecine24PatchN60(frame24Index);
                }
                if (patchN60 >= 0) {
                    if (lazyDeint60) {
                        sts = m_deint60Lane.ensureRange(patchN60, patchN60 + 1, stream);
                        if (sts == RGY_ERR_MORE_DATA) {
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                    }
                    std::vector<RGYCudaEvent> patchWaitEvents = removeWaitEvents;
                    if (outputEvent.valid()) {
                        patchWaitEvents.push_back(outputEvent);
                    }
                    if (!fullCombeMaskGenerated) {
                        RGYCudaEvent fullMaskEvent;
                        sts = renderCombeMask(combeMask, switchFlag, super24, "combe-mask-min", stream, { maskEvent }, &fullMaskEvent);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        fullCombeMaskGenerated = true;
                        if (fullMaskEvent.valid()) {
                            patchWaitEvents.push_back(fullMaskEvent);
                        }
                    }
                    const auto *deint60 = findDeint60Frame(patchN60, &patchWaitEvents);
                    if (!deint60 || !deint60->ptr[0]) {
                        break;
                    }
                    const int patchIndex = m_patchCombeBufferIndex++ & 3;
                    if (!m_patchCombeFrames[patchIndex]
                        || m_patchCombeFrames[patchIndex]->frame.width != prm->frameOut.width
                        || m_patchCombeFrames[patchIndex]->frame.height != prm->frameOut.height
                        || m_patchCombeFrames[patchIndex]->frame.csp != prm->frameOut.csp) {
                        auto frame = std::make_unique<CUFrameBuf>(prm->frameOut);
                        frame->releasePtr();
                        RGYCudaAllocStatsTag allocStatsTagScope("KFM patch combe frame");
                        const auto allocSts = frame->alloc();
                        if (allocSts != RGY_ERR_NONE) {
                            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM patch-combe frame: %s.\n"), get_err_mes(allocSts));
                            return allocSts;
                        }
                        m_patchCombeFrames[patchIndex] = std::move(frame);
                    }
                    RGYCudaEvent patchEvent;
                    sts = patchCombe(&m_patchCombeFrames[patchIndex]->frame, out, deint60, combeMask,
                        frame24Index, "patch-combe", stream, patchWaitEvents, &patchEvent);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    out = &m_patchCombeFrames[patchIndex]->frame;
                    outputEvent = patchEvent;
                }
                if (!fullCombeMaskGenerated) {
                    m_kfmProfile.fullCombeMaskAvoided++;
                }
            }
            if (prm->kfm.ucf && m_analyzer && !m_analyzerOutputResults.empty()) {
                try {
                    const int frame24Cycle = frame24Index / 4;
                    const auto& ucfResult = m_analyzerOutputResults[clamp(frame24Cycle, 0, (int)m_analyzerOutputResults.size() - 1)];
                    const auto frameInfo = m_analyzer->patterns().getFrame24(ucfResult.pattern, frame24Index);
                    std::vector<RGYCudaEvent> ucfWaitEvents;
                    if (outputEvent.valid()) {
                        ucfWaitEvents.push_back(outputEvent);
                    }
                    const int lastUcfN60 = frameInfo.cycleIndex * 10 + frameInfo.fieldStartIndex + frameInfo.numFields - 2;
                    sts = resolveUcfNoiseResults((lastUcfN60 >> 1) + 1, stream);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    const auto ucf24Plan = planUcfDecomb24Frame(frameInfo);
                    if (ucf24Plan.type == KFM_UCF24_SELECT_FRAME && ucf24Plan.n60 >= 0) {
                        sts = ensureUcfRtgmcRange(ucf24Plan.lane, ucf24Plan.n60, ucf24Plan.n60 + 1, stream);
                        if (sts == RGY_ERR_MORE_DATA) {
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                    }
                    const auto ucf24 = selectUcfDecomb24Frame(frameInfo, out, &ucfWaitEvents);
                    if (ucf24.type == KFM_UCF24_SELECT_FRAME && ucf24.frame && ucf24.frame != out) {
                        auto ucfOut = nextWorkFrame();
                        if (!ucfOut) {
                            return RGY_ERR_INVALID_CALL;
                        }
                        RGYCudaEvent ucfEvent;
                        auto copySts = kfmWaitEvents(stream, ucfWaitEvents);
                        if (copySts != RGY_ERR_NONE) {
                            return copySts;
                        }
                        copySts = run_kfm_copy_frame(ucfOut, ucf24.frame, stream);
                        if (copySts != RGY_ERR_NONE) {
                            AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM UCF24 frame: %s.\n"), get_err_mes(copySts));
                            return copySts;
                        }
                        sts = kfmRecordEvent(stream, &ucfEvent);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        copyFramePropWithoutRes(ucfOut, out);
                        out = ucfOut;
                        outputEvent = ucfEvent;
                    } else if (ucf24.type == KFM_UCF24_SELECT_DWEAVE && ucf24.n60 >= 0) {
                        auto dweave = nextWorkFrame();
                        if (!dweave) {
                            return RGY_ERR_INVALID_CALL;
                        }
                        RGYCudaEvent dweaveEvent;
                        sts = renderDoubleWeaveFrame(dweave, ucf24.n60, 2, drain, stream, ucfWaitEvents, &dweaveEvent);
                        if (sts == RGY_ERR_MORE_DATA) {
                            sts = RGY_ERR_NONE;
                        } else if (sts != RGY_ERR_NONE) {
                            return sts;
                        } else {
                            const int ucfSuperIndex = m_telecineSuperBufferIndex++ & 1;
                            if (!m_telecineSuperFrames[ucfSuperIndex]) {
                                auto superInfo = prm->frameOut;
                                superInfo.width = std::max(1, superInfo.width >> 1);
                                superInfo.height = std::max(1, superInfo.height >> 2);
                                auto frame = std::make_unique<CUFrameBuf>(superInfo);
                                frame->releasePtr();
                                RGYCudaAllocStatsTag allocStatsTagScope("KFM UCF24 dweave super");
                                const auto allocSts = frame->alloc();
                                if (allocSts != RGY_ERR_NONE) {
                                    AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM UCF24 dweave-super frame: %s.\n"), get_err_mes(allocSts));
                                    return allocSts;
                                }
                                m_telecineSuperFrames[ucfSuperIndex] = std::move(frame);
                            }
                            auto dweaveSuper = &m_telecineSuperFrames[ucfSuperIndex]->frame;
                            std::vector<RGYCudaEvent> dweaveSuperWaitEvents = ucfWaitEvents;
                            if (dweaveEvent.valid()) {
                                dweaveSuperWaitEvents.push_back(dweaveEvent);
                            }
                            RGYCudaEvent dweaveSuperEvent;
                            sts = renderCleanSuperFields(dweaveSuper, ucf24.n60, ucf24.n60, ucf24.n60 >> 1, ucf24.n60, drain, stream, dweaveSuperWaitEvents, &dweaveSuperEvent);
                            if (sts == RGY_ERR_MORE_DATA) {
                                sts = RGY_ERR_NONE;
                            } else if (sts != RGY_ERR_NONE) {
                                return sts;
                            } else {
                                writeFrameInfoDump("ucf24-dweave-super", dweaveSuper);
                                sts = dumpStageFrame("ucf24-dweave-super", dweaveSuper, ucf24.n60, stream,
                                    (dweaveSuperEvent.valid()) ? std::vector<RGYCudaEvent>{ dweaveSuperEvent } : std::vector<RGYCudaEvent>());
                                if (sts != RGY_ERR_NONE) {
                                    return sts;
                                }
                                auto ucfOut = nextWorkFrame();
                                if (!ucfOut) {
                                    return RGY_ERR_INVALID_CALL;
                                }
                                std::vector<RGYCudaEvent> dweaveRemoveWaitEvents = ucfWaitEvents;
                                if (dweaveEvent.valid()) {
                                    dweaveRemoveWaitEvents.push_back(dweaveEvent);
                                }
                                if (dweaveSuperEvent.valid()) {
                                    dweaveRemoveWaitEvents.push_back(dweaveSuperEvent);
                                }
                                RGYCudaEvent ucfEvent;
                                sts = removeCombeFields(ucfOut, dweave, dweaveSuper, ucf24.n60, 2, ucf24.n60, "ucf24-dweave-remove-combe", stream, dweaveRemoveWaitEvents, &ucfEvent);
                                if (sts != RGY_ERR_NONE) {
                                    return sts;
                                }
                                copyFramePropWithoutRes(ucfOut, out);
                                out = ucfOut;
                                outputEvent = ucfEvent;
                            }
                        }
                    }
                } catch (...) {
                }
            }
            }
            out->timestamp = m_nextSwitchPts;
            out->duration = std::max<int64_t>(1,
                rffFilmOffset(m_nextTelecine24Frame + 1) - rffFilmOffset(m_nextTelecine24Frame));
            out->picstruct = RGY_PICSTRUCT_FRAME;
            out->flags = RGY_FRAME_FLAG_NONE;
            const auto *result = &m_analyzerOutputResults[clamp(frame24Index / 4, 0, static_cast<int>(m_analyzerOutputResults.size()) - 1)];
            attachSwitchFrameData(out, outputTiming, result);
            sts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, stream, outputEvent, nullptr);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            m_nextSwitchPts = out->timestamp + out->duration;
            m_nextTelecine24Pts = m_nextSwitchPts;
            m_nextSwitchN60 += outputTiming.duration60;
            m_telecine24OutputDurations.push_back(outputTiming.duration60);
            m_nextTelecine24Frame++;
        }
        int64_t targetP24Count = m_nextTelecine24Frame;
        if (drain && m_nextSwitchN60 >= availableN60 && m_p24InputEndPts >= m_p24InputOriginPts) {
            targetP24Count = p24SlotAtInputPts(m_p24InputEndPts);
            const int64_t tailFrames = targetP24Count - m_nextTelecine24Frame;
            if (tailFrames < 0) {
                targetP24Count = m_nextTelecine24Frame;
            } else if (tailFrames > 2) {
                // TSの不連続PTSや上流のtimestamp異常で、末尾に大量の静止画を生成しない。
                AddMessage(RGY_LOG_WARN, _T("KFM P24 ignored implausible timestamp tail adjustment: %lld frames.\n"), (long long)tailFrames);
                targetP24Count = m_nextTelecine24Frame;
            }
            while (*pOutputFrameNum < maxOutputFrames && m_nextTelecine24Frame < targetP24Count) {
                KfmSwitchTiming holdTiming;
                holdTiming.start60 = availableN60;
                holdTiming.start120 = availableN60 * 2;
                holdTiming.sourceIndex = std::max(0, m_cachedSourceFrames - 1);
                holdTiming.sourceStart = holdTiming.sourceIndex;
                holdTiming.numSourceFrames = 1;
                holdTiming.duration60 = 1;
                holdTiming.duration120 = 2;
                holdTiming.baseType = KFM_FRAME_24;
                holdTiming.isFrame24 = true;
                sts = emitTelecine24Hold(availableN60, holdTiming, "p24-tail-hold");
                if (sts == RGY_ERR_MORE_DATA) {
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        if (drain && m_nextSwitchN60 >= m_cachedSourceFrames * 2 && m_nextTelecine24Frame >= targetP24Count) {
            writeTelecine24DurationDump();
            if (*pOutputFrameNum == 0) {
                sts = drainNrFilter(ppOutputFrames, pOutputFrameNum, stream, nullptr);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        if (!drain && std::getenv("NVENC_KFM_STATS") && m_cachedSourceFrames > 0 && (m_cachedSourceFrames % 1000) == 0) {
            AddMessage(RGY_LOG_INFO, _T("KFM P24 progress stats: source=%d sourceCache=%d deint60Cache=%d analyzer=%d output24=%d.\n"),
                m_cachedSourceFrames, (int)m_sourceCache.size(), (int)m_deint60Lane.cache().size(),
                (int)m_analyzerOutputResults.size(), m_nextTelecine24Frame);
        }
        return RGY_ERR_NONE;
    }

    if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
        auto sts = analyzeAvailableSource(true, stream);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        *pOutputFrameNum = 0;
        sts = drainNrFilter(ppOutputFrames, pOutputFrameNum, stream, nullptr);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        return RGY_ERR_NONE;
    }

    auto sts = cacheSourceFrame(pInputFrame, stream, {});
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (ppOutputFrames[0] == nullptr) {
        auto pOutFrame = m_frameBuf[0].get();
        ppOutputFrames[0] = &pOutFrame->frame;
    }
    *pOutputFrameNum = 1;
    sts = run_kfm_copy_frame(ppOutputFrames[0], pInputFrame, stream);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy input frame: %s.\n"), get_err_mes(sts));
        return sts;
    }
    RGYCudaEvent outputEvent;
    sts = kfmRecordEvent(stream, &outputEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    ppOutputFrames[0]->timestamp = pInputFrame->timestamp;
    ppOutputFrames[0]->duration = pInputFrame->duration;
    ppOutputFrames[0]->inputFrameId = pInputFrame->inputFrameId;
    ppOutputFrames[0]->picstruct = RGY_PICSTRUCT_FRAME;
    ppOutputFrames[0]->flags = RGY_FRAME_FLAG_NONE;
    ppOutputFrames[0]->dataList = pInputFrame->dataList;

    RGYFrameInfo *out = ppOutputFrames[0];
    *pOutputFrameNum = 0;
    sts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, stream, outputEvent, nullptr);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    return RGY_ERR_NONE;
}

void NVEncFilterKfm::logKfmProfileStats() {
    if (!m_kfmProfile.enabled) {
        return;
    }
    auto printCounter = [&](const TCHAR *name, const KfmProfileCounter& counter) {
        if (counter.calls <= 0) {
            return;
        }
        const double totalMs = counter.totalNs * 1.0e-6;
        const double avgMs = totalMs / counter.calls;
        const double maxMs = counter.maxNs * 1.0e-6;
        AddMessage(RGY_LOG_INFO,
            _T("KFM profile %-18s: calls=%lld total=%.3f ms avg=%.6f ms max=%.3f ms maxItems=%d.\n"),
            name, (long long)counter.calls, totalMs, avgMs, maxMs, counter.maxItems);
    };
    AddMessage(RGY_LOG_INFO, _T("KFM profile summary is enabled by NVENC_KFM_PROFILE/RGY_KFM_PROFILE.\n"));
    printCounter(_T("submitFMCounts"), m_kfmProfile.submitFMCounts);
    printCounter(_T("readbackFMCounts"), m_kfmProfile.readbackFMCounts);
    printCounter(_T("analyzeCpu"), m_kfmProfile.analyzeCpu);
    printCounter(_T("trailing"), m_kfmProfile.analyzerTrailing);
    printCounter(_T("appendAnalyzer"), m_kfmProfile.appendAnalyzer);
    printCounter(_T("snapshotCopy"), m_kfmProfile.snapshotCopy);
    printCounter(_T("snapshotMark60p"), m_kfmProfile.snapshotMark60p);
    printCounter(_T("appendWrite"), m_kfmProfile.appendWrite);
    printCounter(_T("writeFinal"), m_kfmProfile.writeFinal);
    printCounter(_T("deriveTimings"), m_kfmProfile.deriveTimings);
    printCounter(_T("emitPending"), m_kfmProfile.emitPending);
    printCounter(_T("vfrScheduler"), m_kfmProfile.vfrScheduler);
    printCounter(_T("containsCombeWait"), m_kfmProfile.containsCombeWait);
    printCounter(_T("nrMaskWait"), m_kfmProfile.nrMaskWait);
    const auto cleanSuperCacheAccesses = m_kfmProfile.cleanSuperCacheHits + m_kfmProfile.cleanSuperCacheMisses;
    if (cleanSuperCacheAccesses > 0) {
        AddMessage(RGY_LOG_INFO,
            _T("KFM profile cleanSuperCache   : hits=%lld misses=%lld hitRate=%.2f pct avoidedFields=%lld.\n"),
            (long long)m_kfmProfile.cleanSuperCacheHits,
            (long long)m_kfmProfile.cleanSuperCacheMisses,
            100.0 * m_kfmProfile.cleanSuperCacheHits / cleanSuperCacheAccesses,
            (long long)m_kfmProfile.cleanSuperCacheAvoidedFields);
    }
    const auto fullCombeMaskDecisions = m_kfmProfile.fullCombeMaskGenerated + m_kfmProfile.fullCombeMaskAvoided;
    if (fullCombeMaskDecisions > 0) {
        AddMessage(RGY_LOG_INFO,
            _T("KFM profile fullCombeMask     : generated=%lld avoided=%lld avoidRate=%.2f pct.\n"),
            (long long)m_kfmProfile.fullCombeMaskGenerated,
            (long long)m_kfmProfile.fullCombeMaskAvoided,
            100.0 * m_kfmProfile.fullCombeMaskAvoided / fullCombeMaskDecisions);
    }
}

void NVEncFilterKfm::close() {
    flushUcfNoiseResultDump();
    if (std::getenv("NVENC_KFM_STATS") && (m_branchNrStats.nrFrames || m_branchNrStats.baseDraws)) {
        AddMessage(RGY_LOG_INFO, _T("KFM NR統計: base描画=%lld 隣接先行描画=%lld baseCacheHit=%lld resultCacheHit=%lld NR中央=%lld 追加base=%lld source保持最大=%llu 保持上限=%llu。\n"),
            (long long)m_branchNrStats.baseDraws, (long long)m_branchNrStats.neighborDraws, (long long)m_branchNrStats.baseHits,
            (long long)m_branchNrStats.resultHits, (long long)m_branchNrStats.nrFrames,
            (long long)(m_branchNrStats.baseDraws - m_branchNrStats.nrFrames),
            (unsigned long long)m_branchNrStats.maxSource, (unsigned long long)sourceCacheLimit());
        AddMessage(RGY_LOG_INFO, _T("KFM single判定保持最大: live=%llu film=%llu。\n"),
            (unsigned long long)m_branchNrStats.maxSingleLive, (unsigned long long)m_branchNrStats.maxSinglePlan);
        AddMessage(RGY_LOG_INFO, _T("KFM NR run再利用: continuousFeed=%lld reset=%lld。\n"),
            (long long)m_branchNrStats.continuousFeeds, (long long)m_branchNrStats.nrResets);
        AddMessage(RGY_LOG_INFO, _T("KFM NR base pool: GPU確保=%lld 再利用=%lld。\n"),
            (long long)m_branchNrStats.baseAllocations, (long long)m_branchNrStats.baseReuses);
        if (m_nrFilmNormalCount || m_nrFilmRffCount) {
            AddMessage(RGY_LOG_INFO, _T("KFM NR film計画: 通常=%lld RFF=%lld RFF原画描画=%lld 保持最大=%llu。\n"),
                (long long)m_nrFilmNormalCount, (long long)m_nrFilmRffCount, (long long)m_branchNrStats.rffBaseDraws,
                (unsigned long long)m_nrFilmPeak);
        }
    }
    m_nrResults = {};
    m_nrRunLastIndex.fill(-1);
    for (auto& nr : m_nrBranches) nr.reset();
    for (auto& cache : m_nrBaseCache) cache.clear();
    for (auto& pool : m_nrBasePool) pool.clear();
    for (auto& counts : m_nrMaskCounts) counts.clear();
    resetNrFilmPlan();
    for (auto& work : m_nrBaseWork) work.reset();
    for (auto& work : m_nrSuperWork) work.reset();
    m_branchNrStats = {};
    logKfmProfileStats();
    AddMessage(RGY_LOG_DEBUG, _T("KFM RTGMC feed count: deint60=%lld, before60=%lld, after60=%lld.\n"),
        (long long)m_deint60Lane.feedCount(), (long long)m_before60Lane.feedCount(), (long long)m_after60Lane.feedCount());
    const auto& deint60Resets = m_deint60Lane.resetCounts();
    AddMessage(RGY_LOG_DEBUG, _T("KFM RTGMC deint60 resets: cold=%lld rewind=%lld feedPast=%lld farJump=%lld trimmed=%lld.\n"),
        (long long)deint60Resets[0], (long long)deint60Resets[1], (long long)deint60Resets[2], (long long)deint60Resets[3], (long long)deint60Resets[4]);
    m_rtgmc.reset();
    m_deint60Rtgmc.reset();
    m_before60Rtgmc.reset();
    m_after60Rtgmc.reset();
    m_nrFilter.reset();
    m_analyzer.reset();
    m_sourceCache.clear();
    clearKfmSourceSlotPool(true);
    m_deint60Lane.init(this, nullptr, "deint60", _T("deint60 cache"), true);
    m_before60Lane.init(this, nullptr, "before60", _T("before60"), false);
    m_after60Lane.init(this, nullptr, "after60", _T("after60"), false);
    m_ucfNoiseCache.clear();
    clearMaskPrefetch();
    m_cleanSuperCache.clear();
    m_cleanSuperCacheGeneration = 0;
    if (m_kfmFramePool) {
        m_kfmFramePool->clear();
    }
    m_pendingUcfNoiseResults.clear();
    m_ucfAnalysisReady.reset();
    m_ucfNoiseResultBufPool.clear();
    m_ucfNoiseResultCache.clear();
    m_pendingVfrOutputs.clear();
    invalidateStaticFlagCache();
    m_staticFlag.reset();
    for (auto& frame : m_staticWorkFrames) {
        frame.reset();
    }
    for (auto& flag : m_analyzeFlags) {
        flag.reset();
    }
    if (auto clearFMCountSts = clearPendingFMCounts(); clearFMCountSts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to clear KFM pending FMCount buffers: %s.\n"), get_err_mes(clearFMCountSts));
    }
    m_fmCountBufPool.clear();
    for (auto& raw : m_telecineSuperRaw) {
        raw.reset();
    }
    for (auto& frame : m_telecineSuperFrames) {
        frame.reset();
    }
    for (auto& frame : m_telecineSuperNeighborFrames) {
        frame.reset();
    }
    for (auto& frame : m_switchFlagFrames) {
        frame.reset();
    }
    for (auto& frame : m_containsCombeFrames) {
        frame.reset();
    }
    for (auto& frame : m_combeMaskFrames) {
        frame.reset();
    }
    for (auto& frame : m_patchCombeFrames) {
        frame.reset();
    }
    for (auto& frame : m_ucfNoiseFieldFrames) {
        frame.reset();
    }
    for (auto& frame : m_ucfNoiseGaussTmpFrames) {
        frame.reset();
    }
    for (auto& frame : m_ucfNoiseGaussFrames) {
        frame.reset();
    }
    for (auto& programs : m_ucfNoiseGaussVert) {
        for (auto& program : programs) {
            program = KfmUcfGaussProgram();
        }
    }
    for (auto& programs : m_ucfNoiseGaussHori) {
        for (auto& program : programs) {
            program = KfmUcfGaussProgram();
        }
    }
    for (auto& work : m_switchFlagWork) {
        work.reset();
    }
    m_switchFlagWorkEvent = RGYCudaEvent();
    m_containsCombeCount.reset();
    m_containsCombeReadbackPool.clear();
    if (m_fpResult) {
        fclose(m_fpResult);
        m_fpResult = nullptr;
    }
    if (m_fpFMCount) {
        fclose(m_fpFMCount);
        m_fpFMCount = nullptr;
    }
    if (m_fpTimecode) {
        fclose(m_fpTimecode);
        m_fpTimecode = nullptr;
    }
    if (m_fpFrameInfo) {
        fclose(m_fpFrameInfo);
        m_fpFrameInfo = nullptr;
    }
    if (m_fpContainsCombe) {
        fclose(m_fpContainsCombe);
        m_fpContainsCombe = nullptr;
    }
    if (m_fpUcfNoise) {
        fclose(m_fpUcfNoise);
        m_fpUcfNoise = nullptr;
    }
    if (m_fpSwitchDuration) {
        fclose(m_fpSwitchDuration);
        m_fpSwitchDuration = nullptr;
    }
    m_switchDurationNext60 = 0;
    m_switchDurationPath.clear();
    m_switchTimecodePath.clear();
    m_stageDumpDir.clear();
    m_analyzerOutputResults.clear();
    m_analyzerMark60pCommitted = 0;
    m_analyzerMark60pState = true;
    m_switchSingleFrameN60.clear();
    m_stageDumpFrameCounts.clear();
    m_stageDumpFrameIndices.clear();
    m_stageDumpTargetFrames.clear();
    m_pendingUcfNoiseDump = KfmUcfNoiseDumpRecord();
    m_hasLastAnalyzeResult = false;
    m_analyzerFinalized = false;
    m_switchTimingDumped = false;
    m_analyzeSourceFrames = 0;
    m_nextAnalyzeCycle = 0;
    m_nextFMCountSubmitCycle = 0;
    m_nextFMCountDumpFrame = 0;
    m_cachedSourceFrames = 0;
    m_deint60Lane.reset();
    m_before60Lane.reset();
    m_after60Lane.reset();
    m_nextSwitchN60 = 0;
    m_nextSwitchPts = 0;
    m_p24InputOriginPts = -1;
    m_p24InputEndPts = -1;
    m_p60LastProcessedSourceIndex = -1;
    m_p60LastRffSourceIndex = -1;
    m_p60LastRtgmcSourceIndex = -1;
    m_p60RtgmcFieldInSource = 0;
    m_hasLastSwitchTiming = false;
    m_lastSwitchStart60 = 0;
    m_lastSwitchDuration60 = 0;
    m_lastSwitchStart120 = 0;
    m_lastSwitchIsFrame24 = false;
    m_nextTelecine24Frame = 0;
    m_nextTelecine24Pts = 0;
    m_telecine24OutputDurations.clear();
    m_telecineSuperBufferIndex = 0;
    m_maskBranchBufferIndex = 0;
    m_patchCombeBufferIndex = 0;
    m_stageDumpMaxFrames = 0;
    m_timecodeFrameIndex = 0;
    m_sharedOutputs.clear();
    m_outputBufferIndex = 0;
    m_workBufferIndex = 0;
    m_workFrameBuf.clear();
    m_frameBuf.clear();
}
