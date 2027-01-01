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
#include <cstdio>
#include <deque>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "NVEncFilter.h"
#include "NVEncFilterDegrainMV.h"
#include "NVEncFilterRtgmc.h"
#include "rgy_filter_kfm_analyze.h"

class NVEncFilterDegrain;


struct KfmUcfFields {
    struct Plane {
        uint8_t *dst[2];
        int pitch[2];
        const uint8_t *src;
        int srcPitch, width, height, x, y;
        const int *offsetV, *offsetH;
        const float *coeffV, *coeffH;
    } plane[3];
};
RGY_ERR run_kfm_ucf_fields(const KfmUcfFields& fields, int nmin, int range, cudaStream_t stream);
RGY_ERR run_kfm_ucf_preprocess(RGYFrameInfo *dst, const RGYFrameInfo *src, int srcXOffset, int srcYOffset, int srcYStep, int channels,
    const int *offsetV, const float *coeffV, const int *offsetH, const float *coeffH, int nmin, int range, cudaStream_t stream, const RGYFrameInfo *dstPair = nullptr, const RGYFrameInfo *srcPair = nullptr);
RGY_ERR run_kfm_ucf_analyze_fused(RGYKFM::NoiseResult *dst, int offset, const RGYFrameInfo *n0, const RGYFrameInfo *n1, const RGYFrameInfo *n2,
    const RGYFrameInfo *d0, const RGYFrameInfo *d1, int nw4, int dw4, int dh, int vpad, cudaStream_t stream);

class NVEncFilterParamKfm : public NVEncFilterParam {
public:
    VppKfm kfm;
    rgy_rational<int> timebase;

    NVEncFilterParamKfm() : kfm(), timebase() {};
    virtual ~NVEncFilterParamKfm() {};
    virtual tstring print() const override;
};

RGY_ERR run_kfm_copy_frame(RGYFrameInfo *dst, const RGYFrameInfo *src, cudaStream_t stream, RGYFrameInfo *padded = nullptr);
RGY_ERR run_kfm_pad_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, int vpad, cudaStream_t stream);
RGY_ERR run_kfm_padv_inplace_plane(RGYFrameInfo *pFrame, int srcHeight, int vpad, cudaStream_t stream);
RGY_ERR run_kfm_init_fmcount(RGYKFM::FMCount *dst, cudaStream_t stream);
RGY_ERR run_kfm_analyze_420(RGYKFM::FMCount *dst, const RGYFrameInfo *prev, const RGYFrameInfo *cur, const RGYFrameInfo *next,
    int prevParity, int curParity, int countParity, int moveY, int moveC, int shimaY, int shimaC, int cleanY, int cleanC,
    uchar4 *clean, cudaStream_t stream);
RGY_ERR run_kfm_analyze_count_cmflags_clean(
    RGYKFM::FMCount *dst,
    int dstOffset,
    const RGYFrameInfo *prevSrc0,
    const RGYFrameInfo *prevSrc1,
    const RGYFrameInfo *curSrc0,
    const RGYFrameInfo *curSrc1,
    int width,
    int height,
    int prevParity,
    int curParity,
    int countParity,
    int pixelStep,
    int pixelOffset,
    int threshM,
    int threshS,
    int threshLS,
    int cleanThresh,
    uchar4 *clean, cudaStream_t stream);
RGY_ERR run_kfm_clean_super_cached(RGYFrameInfo *dst, const uchar4 *first, const uchar4 *second, int parity, cudaStream_t stream);
RGY_ERR run_kfm_zero_plane(RGYFrameInfo *pOutputFrame, cudaStream_t stream);
RGY_ERR run_kfm_static_420(RGYFrameInfo *flag, const RGYFrameInfo *const *frames, bool skipV, cudaStream_t stream);
RGY_ERR run_kfm_static_calc_combe_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, int srcYOffset, cudaStream_t stream);
RGY_ERR run_kfm_temporal_min_diff5_3_plane(
    RGYFrameInfo *pOutputFrame,
    const RGYFrameInfo *src0,
    const RGYFrameInfo *src1,
    const RGYFrameInfo *src2,
    const RGYFrameInfo *src3,
    const RGYFrameInfo *src4,
    const RGYFrameInfo *src5,
    const RGYFrameInfo *src6,
    cudaStream_t stream);
RGY_ERR run_kfm_merge_uv_coefs_plane(RGYFrameInfo *flagY, const RGYFrameInfo *flagU, const RGYFrameInfo *flagV, int logUVx, int logUVy, cudaStream_t stream);
RGY_ERR run_kfm_extend_coefs_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream);
RGY_ERR run_kfm_and_coefs_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDiffFrame, float invcombe, float invdiff, cudaStream_t stream);
RGY_ERR run_kfm_apply_uv_coefs_420_plane(RGYFrameInfo *flagU, RGYFrameInfo *flagV, const RGYFrameInfo *flagY, cudaStream_t stream);
RGY_ERR run_kfm_merge_static_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeint60Frame, const RGYFrameInfo *pSourceFrame, const RGYFrameInfo *pFlagFrame, cudaStream_t stream);
RGY_ERR run_kfm_weave_remove_420(RGYFrameInfo *out, const RGYFrameInfo *super, const RGYFrameInfo *const *src,
    int start, int count, int parity, int edgeParity, int thY, int thC, cudaStream_t stream);
RGY_ERR run_kfm_telecine_weave_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *src0, const RGYFrameInfo *src1, const RGYFrameInfo *src2,
    int srcYOffset, int fieldStart, int fieldCount, int parity, cudaStream_t stream);
RGY_ERR run_kfm_analyze_plane(uint8_t *dst, int dstPitch,
    const RGYFrameInfo *src0, const RGYFrameInfo *src1,
    int width, int height, int parity, int pixelStep, int pixelOffset, cudaStream_t stream);
RGY_ERR run_kfm_clean_super_direct_max_plane(RGYFrameInfo *dst,
    const RGYFrameInfo *prevSrc0, const RGYFrameInfo *prevSrc1, int prevParity,
    const RGYFrameInfo *curSrc0, const RGYFrameInfo *curSrc1, int curParity,
    int widthPairs, int height, int field, int cleanThresh, int maxMode,
    int dstStep, int dstOffset, int pixelStep, int pixelOffset, cudaStream_t stream);
RGY_ERR run_kfm_clean_separated_super_max_plane(RGYFrameInfo *dst,
    const uint8_t *prevSuper, const uint8_t *curSuper, int superPitch,
    int widthPairs, int height, int field, int cleanThresh, int maxMode,
    int dstStep, int dstOffset, cudaStream_t stream);
RGY_ERR run_kfm_remove_combe_binomial_plane(RGYFrameInfo *pOutputFrame,
    const RGYFrameInfo *pSrcFrame, const RGYFrameInfo *pCombeFrame,
    const RGYFrameInfo *teleSrc0, const RGYFrameInfo *teleSrc1, const RGYFrameInfo *teleSrc2,
    int threshold, int srcStep, int srcOffset, int combeStep, int combeOffset,
    int teleSrcYOffset, int teleFieldStart, int teleFieldCount, int teleParity, cudaStream_t stream);
RGY_ERR run_kfm_patch_combe_plane(RGYFrameInfo *pOutputFrame,
    const RGYFrameInfo *pBaseFrame, const RGYFrameInfo *pPatchFrame, const RGYFrameInfo *pMaskFrame,
    int threshold, cudaStream_t stream);
RGY_ERR run_kfm_switch_flag_from_super(uint8_t *dstY, int dstYPitch, uint8_t *dstC, int dstCPitch,
    const RGYFrameInfo *superPrevY, const RGYFrameInfo *superY, const RGYFrameInfo *superNextY,
    const RGYFrameInfo *superPrevUV, const RGYFrameInfo *superUV, const RGYFrameInfo *superNextUV,
    const RGYFrameInfo *superPrevV, const RGYFrameInfo *superV, const RGYFrameInfo *superNextV,
    int combeWidth, int combeHeight, int combeCWidth, int combeCHeight,
    int hasUV, int interleavedUV, RGYFrameInfo *dst, int thY, int thC, cudaStream_t stream);
RGY_ERR run_kfm_switch_flag_combe_min(uint8_t *dstY, int dstYPitch, uint8_t *dstC, int dstCPitch,
    const RGYFrameInfo *superPrevY, const RGYFrameInfo *superY, const RGYFrameInfo *superNextY,
    const RGYFrameInfo *superPrevUV, const RGYFrameInfo *superUV, const RGYFrameInfo *superNextUV,
    const RGYFrameInfo *superPrevV, const RGYFrameInfo *superV, const RGYFrameInfo *superNextV,
    int combeWidth, int combeHeight, int combeCWidth, int combeCHeight,
    int hasUV, int interleavedUV, cudaStream_t stream);
RGY_ERR run_kfm_switch_flag_from_combe_min(uint8_t *dstY, int dstYPitch, uint8_t *dstC, int dstCPitch,
    const uint8_t *combeY, int combeYPitch, const uint8_t *combeC, int combeCPitch,
    int flagWidth, int flagHeight, int innerWidth, int innerHeight,
    int combeWidth, int combeHeight, int combeCWidth, int combeCHeight, cudaStream_t stream);
RGY_ERR run_kfm_switch_flag_box3x3_min(uint8_t *dstY, uint8_t *dstC, const uint8_t *srcY, const uint8_t *srcC, int pitch,
    int width, int height, int innerWidth, int innerHeight, cudaStream_t stream);
RGY_ERR run_kfm_switch_flag_binary_extend_hv_min(RGYFrameInfo *dst,
    const uint8_t *srcY, int srcYPitch, const uint8_t *srcC, int srcCPitch,
    int innerWidth, int innerHeight, int thY, int thC, cudaStream_t stream);
RGY_ERR run_kfm_switch_flag_binary_min(RGYFrameInfo *dst,
    const uint8_t *srcY, int srcYPitch, const uint8_t *srcC, int srcCPitch,
    int innerWidth, int innerHeight, int thY, int thC, cudaStream_t stream);
RGY_ERR run_kfm_switch_flag_extend_h_min(uint8_t *dst, int dstPitch, const RGYFrameInfo *src,
    int width, int height, int offsetX, int offsetY, cudaStream_t stream);
RGY_ERR run_kfm_switch_flag_extend_v_min(RGYFrameInfo *dst, const uint8_t *src, int srcPitch,
    int width, int height, int offsetX, int offsetY, cudaStream_t stream);
RGY_ERR run_kfm_contains_combe(const RGYFrameInfo *mask, RGYFrameInfo *dst, uint32_t *count, cudaStream_t stream);
RGY_ERR run_kfm_combe_mask_resize_bilinear_min_plane(RGYFrameInfo *dst, const RGYFrameInfo *flag,
    int srcStep, int srcOffset, int scaleX, int shiftX, int scaleY, int shiftY,
    int innerWidth, int innerHeight, cudaStream_t stream);
RGY_ERR run_kfm_copy_u8_buffer_to_plane(RGYFrameInfo *dst, const uint8_t *src, int srcPitch,
    int width, int height, cudaStream_t stream);
RGY_ERR run_kfm_ucf_copy_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream);
RGY_ERR run_kfm_ucf_field_crop_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
    int srcXOffset, int srcYOffset, int srcYStep, cudaStream_t stream);
RGY_ERR run_kfm_ucf_gaussresize_v_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
    const int *offset, const float *coeff, int filterSize, cudaStream_t stream);
RGY_ERR run_kfm_ucf_field_crop_gaussresize_v_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
    int srcXOffset, int srcYOffset, int srcYStep, const int *offset, const float *coeff, int filterSize, cudaStream_t stream);
RGY_ERR run_kfm_ucf_gaussresize_h_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
    const int *offset, const float *coeff, int filterSize, cudaStream_t stream);
RGY_ERR run_kfm_ucf_gaussresize_h_uv_interleaved_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
    int chromaWidth, const int *offset, const float *coeff, int filterSize, cudaStream_t stream);
RGY_ERR run_kfm_ucf_analyze_noise_partial(RGYKFM::NoiseResult *dst, int dstOffset,
    const RGYFrameInfo *src0, const RGYFrameInfo *src1, const RGYFrameInfo *src2,
    int width4, int height, cudaStream_t stream);
RGY_ERR run_kfm_ucf_analyze_diff_partial(RGYKFM::NoiseResult *dst, int dstOffset,
    const RGYFrameInfo *src0, const RGYFrameInfo *src1,
    int width4, int height, int srcYOffset, cudaStream_t stream);
RGY_ERR run_kfm_ucf_noise_limit_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pSrcFrame, const RGYFrameInfo *pNoiseFrame,
    int nmin, int range, cudaStream_t stream);
RGY_ERR run_kfm_ucf_source_crop_noise_limit_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pSrcFrame, const RGYFrameInfo *pNoiseFrame,
    int srcXOffset, int srcYOffset, int srcYStep, int nmin, int range, cudaStream_t stream);

class RGYFrameDataKfmSwitch : public RGYFrameData {
public:
    RGYFrameDataKfmSwitch(int n60, int n24, int baseType, int sourceStart, int numSourceFrames, int duration60, int duration120, int pattern, float cost) :
        m_n60(n60),
        m_n24(n24),
        m_baseType(baseType),
        m_sourceStart(sourceStart),
        m_numSourceFrames(numSourceFrames),
        m_duration60(duration60),
        m_duration120(duration120),
        m_pattern(pattern),
        m_cost(cost) {
        m_dataType = RGY_FRAME_DATA_KFM_SWITCH;
    }
    virtual ~RGYFrameDataKfmSwitch() {};

    int n60() const { return m_n60; }
    int n24() const { return m_n24; }
    int baseType() const { return m_baseType; }
    int sourceStart() const { return m_sourceStart; }
    int numSourceFrames() const { return m_numSourceFrames; }
    int duration60() const { return m_duration60; }
    int duration120() const { return m_duration120; }
    int pattern() const { return m_pattern; }
    float cost() const { return m_cost; }

protected:
    int m_n60;
    int m_n24;
    int m_baseType;
    int m_sourceStart;
    int m_numSourceFrames;
    int m_duration60;
    int m_duration120;
    int m_pattern;
    float m_cost;
};

class NVEncFilterKfm : public NVEncFilter {
public:
    NVEncFilterKfm();
    virtual ~NVEncFilterKfm();
    virtual RGY_ERR init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) override;
    virtual int requiredOutputFrames() const;

protected:
    struct KfmCachedSource;
    struct KfmCachedDeint60;
    struct KfmCachedUcfNoise;
    struct KfmUcfNoiseDumpRecord;
    struct KfmPendingUcfNoiseResult;
    struct KfmUcfGaussProgram;
    struct KfmPendingFMCount;
    struct KfmPendingVfrOutput;
    enum KfmFrameType {
        KFM_FRAME_60 = 1,
        KFM_FRAME_30 = 2,
        KFM_FRAME_24 = 3,
        KFM_FRAME_UCF = 4,
        KFM_FRAME_RFF_24 = 5,
    };
    enum KfmCleanSuperMode {
        KFM_CLEAN_SUPER_24 = 24,
        KFM_CLEAN_SUPER_30 = 30,
    };
    enum KfmUcf60Flag {
        KFM_UCF60_NONE = 0,
        KFM_UCF60_NR = 1,
        KFM_UCF60_PREV = 2,
        KFM_UCF60_NEXT = 3,
    };
    enum KfmUcf24SelectType {
        KFM_UCF24_SELECT_DEINT24 = 0,
        KFM_UCF24_SELECT_FRAME = 1,
        KFM_UCF24_SELECT_DWEAVE = 2,
    };
    enum KfmUcfLaneType {
        KFM_UCF_LANE_NONE = 0,
        KFM_UCF_LANE_BEFORE = 1,
        KFM_UCF_LANE_AFTER = 2,
    };
    struct KfmUcf60Selection {
        KfmUcfLaneType lane;
        int n60;

        KfmUcf60Selection() : lane(KFM_UCF_LANE_NONE), n60(-1) {};
    };
    struct KfmUcf24Selection {
        KfmUcf24SelectType type;
        KfmUcfLaneType lane;
        int n60;
        const RGYFrameInfo *frame;

        KfmUcf24Selection() : type(KFM_UCF24_SELECT_DEINT24), lane(KFM_UCF_LANE_NONE), n60(-1), frame(nullptr) {};
    };
    struct KfmMainIntermediateGroup {
        int sourceIndex;
        uint64_t generation;
        std::vector<NVEncFilterRtgmc::RtgmcCapturedIntermediate> intermediates;

        KfmMainIntermediateGroup() : sourceIndex(-1), generation(0), intermediates() {};
    };
    struct KfmSwitchTiming {
        int start60;
        int start120;
        int sourceIndex;
        int frame24Index;
        int baseType;
        int sourceStart;
        int numSourceFrames;
        int duration60;
        int duration120;
        bool isFrame24;
        bool isFrame60;

        KfmSwitchTiming() : start60(0), start120(0), sourceIndex(0), frame24Index(-1), baseType(KFM_FRAME_60), sourceStart(0), numSourceFrames(1), duration60(1), duration120(2), isFrame24(false), isFrame60(false) {};
    };
    struct KfmRffDirectOutput {
        KfmSwitchTiming timing;
        int sourceIndex;
        int64_t inputPts;
        int64_t inputDuration;
        int64_t outputPts;
        int64_t outputDuration;
        int64_t anchorOutputPts;
        int64_t runIndex;
        RGY_FRAME_FLAGS inputFlags;

        KfmRffDirectOutput() : timing(), sourceIndex(-1), inputPts(-1), inputDuration(0), outputPts(0), outputDuration(0), anchorOutputPts(0), runIndex(0), inputFlags(RGY_FRAME_FLAG_NONE) {};
    };
    struct KfmContainsCombeReadback {
        uint32_t count;
        std::shared_ptr<uint32_t> countHost;
        RGYCudaEvent event;
        bool submitted;

        KfmContainsCombeReadback() : count(0), countHost(), event(), submitted(false) {};
    };
    struct KfmCachedDeint60 {
        int n60;
        int inputFrameId;
        int64_t timestamp;
        int64_t duration;
        std::shared_ptr<CUFrameBuf> frame;
        RGYCudaEvent event;

        KfmCachedDeint60() : n60(-1), inputFrameId(-1), timestamp(0), duration(0), frame(), event() {};
    };
    class SharedFramePool {
    public:
        std::shared_ptr<CUFrameBuf> acquire(const RGYFrameInfo& info, const char *allocStatsTag);
        void clear();
    private:
        std::deque<std::shared_ptr<CUFrameBuf>> m_pool;
    };
    class KfmRtgmcLane {
    public:
        KfmRtgmcLane();
        void init(NVEncFilterKfm *owner, NVEncFilterRtgmc *rtgmc, const char *stage, const TCHAR *cacheLabel, bool dumpStaticFlag);
        void clear();
        void reset();
        RGY_ERR feed(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, int *cachedFrames = nullptr);
        RGY_ERR drain(cudaStream_t stream, int maxDrainIterations, int *cachedFrames = nullptr);
        RGY_ERR drainTo(int n60end, cudaStream_t stream);
        RGY_ERR ensureRange(int n60begin, int n60end, cudaStream_t stream);
        RGY_ERR feedHot(cudaStream_t stream);
        RGY_ERR feedIntermediatesOnly(int sourceBegin, int sourceEnd, cudaStream_t stream);
        RGY_ERR cacheFrame(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
        const KfmCachedDeint60 *find(int n60, std::vector<RGYCudaEvent> *wait_events) const;
        void trim(int n60floor, size_t cacheLimit);
        int requiredPrimingSourceFrames() const;
        void rewindIfIntermediateChanged(int sourceIndex, uint64_t generation);
        std::deque<KfmCachedDeint60>& cache() { return m_cache; }
        const std::deque<KfmCachedDeint60>& cache() const { return m_cache; }
        RGYCudaEvent& cacheCopyEvent() { return m_cacheCopyEvent; }
        int submittedFrames() const { return m_submittedFrames; }
        int64_t feedCount() const { return m_feedCount; }
        const std::array<int64_t, 5>& resetCounts() const { return m_resetCounts; }
    private:
        static constexpr int HOT_KEEP_SOURCE_FRAMES = 5;
        NVEncFilterKfm *m_owner;
        NVEncFilterRtgmc *m_rtgmc;
        const char *m_stage;
        const TCHAR *m_cacheLabel;
        bool m_dumpStaticFlag;
        std::deque<KfmCachedDeint60> m_cache;
        std::deque<std::pair<int, uint64_t>> m_intermediateGenerations;
        int m_submittedFrames;
        int m_nextFeedSourceIndex;
        int m_nextOutputN60;
        int m_hotUntilSourceIndex;
        int m_cacheFloorN60;
        int64_t m_feedCount;
        std::array<int64_t, 5> m_resetCounts; // 0:cold 1:rewind 2:feedPastRequest 3:farJump 4:nextFeedTrimmed
        RGYCudaEvent m_cacheCopyEvent;
        bool sharedDeint60AnalysisLane() const;
        void markIntermediateGeneration(int sourceIndex, uint64_t generation);
    };

    virtual RGY_ERR run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) override;
    virtual void close() override;

    RGY_ERR initRtgmc(const std::shared_ptr<NVEncFilterParamKfm>& prm, std::unique_ptr<NVEncFilterRtgmc>& rtgmc, bool updateOutputParam, int useFlag = 0, bool sharedAnalysisMode = false);
    RGY_ERR initAnalyzer(const NVEncFilterParamKfm& prm);
    RGY_ERR initNrFilter(const std::shared_ptr<NVEncFilterParamKfm>& prm);
    void initStageDumpConfig(const NVEncFilterParamKfm& prm);
    bool stageDumpRequested(int frame24Index) const;
    RGY_ERR dumpStageFrame(const char *stage, const RGYFrameInfo *frame, int frame24Index,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events);
    RGY_ERR cacheSourceFrame(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events);
    RGY_ERR runDeint60Branch(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, int *cachedFrames = nullptr);
    RGY_ERR drainDeint60Branch(cudaStream_t stream, int *cachedFrames = nullptr);
    RGY_ERR runUcfRtgmcBranches(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events);
    RGY_ERR runUcfNoiseAnalysisFromSource(const RGYFrameInfo *frame, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events);
    RGY_ERR runUcfRtgmcBranch(KfmRtgmcLane& lane, const RGYFrameInfo *frame,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events);
    RGY_ERR drainUcfRtgmcBranch(KfmRtgmcLane& lane, cudaStream_t stream);
    RGY_ERR ensureUcfRtgmcRange(KfmUcfLaneType laneType, int n60begin, int n60end, cudaStream_t stream);
    void captureDeint60Intermediates();
    bool hasDeint60Intermediate(int sourceIndex, uint64_t *generation = nullptr) const;
    bool hasDeint60Intermediates(int sourceBegin, int sourceEnd) const;
    RGY_ERR ensureDeint60IntermediateForSource(int sourceIndex, cudaStream_t stream);
    bool pushDeint60Intermediates(NVEncFilterRtgmc *rtgmc, int sourceIndex, uint64_t *generation = nullptr);
    void purgeDeint60Intermediates(int sourceBegin, int sourceEnd);
    void trimDeint60Intermediates(int outputFloor = 0);
    std::shared_ptr<CUFrameBuf> acquireKfmFrame(const RGYFrameInfo& info, const TCHAR *label);
    RGY_ERR allocWorkFrameBuf(const RGYFrameInfo& frame, int frames);
    RGYFrameInfo *nextOutputFrame();
    RGYFrameInfo *nextWorkFrame();
    size_t sourceCacheLimit() const;
    size_t deint60CacheLimit() const;
    int sourceCacheTrimFloor() const;
    int deint60CacheTrimFloor() const;
    bool lazyDeint60Enabled(const NVEncFilterParamKfm& prm) const;
    const RGYFrameInfo *findDeint60Frame(int n60, std::vector<RGYCudaEvent> *wait_events) const;
    const KfmCachedSource *findSourceByFrame(const RGYFrameInfo *frame) const;
    const RGYFrameInfo *findSourceFrame(const RGYFrameInfo *frame, std::vector<RGYCudaEvent> *wait_events);
    const KfmCachedSource *findSourceByIndex(int sourceIndex) const;
    const KfmCachedSource *findSourceByIndexExact(int sourceIndex) const;
    bool isRffProgressiveCandidate(const KfmCachedSource *source) const;
    bool isRffProgressiveSource(int sourceIndex, bool drain) const;
    bool isRffTimestampContinuous(const KfmCachedSource *prev, const KfmCachedSource *current) const;
    int64_t rffInputDuration(RGY_FRAME_FLAGS flags) const;
    int64_t rffFieldOffset(int64_t fieldIndex) const;
    int64_t rffFilmOffset(int64_t frameIndex) const;
    int64_t p24SlotAtInputPts(int64_t inputPts) const;
    void resetRffTiming();
    RGY_ERR planRffDirect24(KfmRffDirectOutput& direct, int sourceIndex, int start60, int64_t nextOutputPts, bool useInputTimestamp) const;
    RGY_ERR applyRffDirect24Properties(RGYFrameInfo *output, const KfmRffDirectOutput& direct) const;
    RGY_ERR prepareRffDirect24(KfmRffDirectOutput& direct, RGYFrameInfo *output, int sourceIndex, int start60, int64_t nextOutputPts, bool useInputTimestamp,
        cudaStream_t stream, const std::vector<RGYCudaEvent>& waitEvents, RGYCudaEvent *event);
    void commitRffDirect24(const KfmRffDirectOutput& direct, int64_t nextOutputPts);
    const KfmCachedDeint60 *findCachedDeint60Frame(const KfmRtgmcLane& lane, int n60, std::vector<RGYCudaEvent> *wait_events) const;
    const KfmUcfNoiseDumpRecord *findUcfNoiseResult(int sourceIndex) const;
    RGY_ERR copyUcfFrame(const NVEncFilterParamKfm& prm, RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR createUcfGaussProgram(KfmUcfGaussProgram& program, int sourceSize, double cropSize, int targetSize, double p);
    RGY_ERR prepareUcfNoiseFieldCropFrame(RGYFrameInfo **ppFieldFrame, int sourceIndex, int parity, const RGYFrameInfo *pInputFrame,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR runUcfNoisePreprocessFromSource(int sourceIndex, int parity, const RGYFrameInfo *pInputFrame,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, bool bothFields);
    RGY_ERR prepareUcfNoiseGaussFrame(RGYFrameInfo **ppGaussFrame, int parity, const RGYFrameInfo *pInputFrame,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR runUcfNoiseLimitStage(const NVEncFilterParamKfm& prm, const RGYFrameInfo *pSrcFrame, const RGYFrameInfo *pNoiseFrame,
        int fieldIndex, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events);
    RGY_ERR analyzeUcfNoiseDebug(cudaStream_t stream);
    RGY_ERR submitUcfNoiseResult(const KfmCachedUcfNoise& noise0, const KfmCachedUcfNoise& noise1, const KfmCachedUcfNoise& noise2,
        const KfmCachedSource& source0, const KfmCachedSource& source1, cudaStream_t stream);
    RGY_ERR resolveUcfNoiseResult(KfmPendingUcfNoiseResult& pending, cudaStream_t stream);
    RGY_ERR resolveUcfNoiseResults(int sourceIndex, cudaStream_t stream);
    RGY_ERR resolveAllUcfNoiseResults(cudaStream_t stream);
    std::unique_ptr<CUMemBufPair> acquireUcfNoiseResultBuf(size_t requiredBytes);
    void releaseUcfNoiseResultBuf(std::unique_ptr<CUMemBufPair>&& buf);
    void pushUcfNoiseResultDump(int sourceIndex, const RGYKFM::NoiseResult (&results)[2], const RGYKFM::UCFNoiseMeta& meta);
    void writeUcfNoiseResultDump(const KfmUcfNoiseDumpRecord& record, const KfmUcfNoiseDumpRecord *nextRecord);
    const RGYFrameInfo *selectUcfDecomb30Frame(int sourceIndex, const RGYFrameInfo *deint30, std::vector<RGYCudaEvent> *wait_events) const;
    KfmUcf24Selection planUcfDecomb30Frame(int sourceIndex) const;
    bool getUcf60FieldDiff(int nstart, double (&diff)[4]) const;
    KfmUcf60Flag calcUcf60Flag(int n60) const;
    KfmUcf60Selection planUcfDecomb60Frame(int n60) const;
    const RGYFrameInfo *selectUcfDecomb60Frame(int n60, const RGYFrameInfo *deint60, std::vector<RGYCudaEvent> *wait_events) const;
    KfmUcf24Selection planUcfDecomb24Frame(const RGYKFM::Frame24Info& frameInfo) const;
    KfmUcf24Selection selectUcfDecomb24Frame(const RGYKFM::Frame24Info& frameInfo, const RGYFrameInfo *deint24, std::vector<RGYCudaEvent> *wait_events) const;
    void finalizeAnalyzerResults(VppKfmTiming timing);
    std::vector<RGYKFM::KFMResult> analyzerResultsSnapshot(bool mark60p) const;
    void appendAnalyzerResults(size_t resultCount, bool dump, bool mark60p);
    void logKfmProfileStats();
    bool deriveSwitchTimingAt(KfmSwitchTiming& timing, int n60, int total60) const;
    bool deriveSwitchTimingAtWithSingleFrames(KfmSwitchTiming& timing, int n60, int total60, const std::set<int>& singleFrames) const;
    bool deriveTelecine24TimingAt(KfmSwitchTiming& timing, int n60, int total60, bool afterRff) const;
    int64_t sourceFrameDuration(const KfmCachedSource *source) const;
    struct KfmSourceSlot;
    std::shared_ptr<CUFrameBuf> allocKfmSourceFrame(RGYFrameInfo info, uchar4 **clean);
    std::shared_ptr<KfmSourceSlot> acquireKfmSourceSlot(const RGYFrameInfo& sourceInfo);
    RGY_ERR retireKfmSourceSlot(std::shared_ptr<KfmSourceSlot>&& slot, cudaStream_t stream);
    void collectRetiredKfmSourceSlots();
    void trimFreeKfmSourceSlots();
    void clearKfmSourceSlotPool(bool wait);
    RGY_ERR trimSourceCache(cudaStream_t stream);
    void trimDeint60Cache(std::deque<KfmCachedDeint60>& cache);
    void markSwitchSingleFrameN60Range(int start60, int duration60);
    void applyCombedSingleFrameDuration(KfmSwitchTiming& timing);
    int telecine24PatchN60(int frame24Index) const;
    bool switchSingleFrameDurationEnabled() const;
    void trimSwitchSingleFrames();
    void appendSwitchTimingDump(int end60);
    void writeSwitchTimingDump();
    void writeTelecine24DurationDump();
    void writeFMCountDump(const std::array<RGYKFM::FMCount, 18>& counts, int cycle);
    void writeAnalyzerResult(const RGYKFM::KFMResult& result, bool dump);
    void writeAnalyzerResultsFinal(size_t resultCount, bool mark60p);
    void writeFrameTimecode(const RGYFrameInfo *frame);
    void writeFrameInfoDump(const char *stage, const RGYFrameInfo *frame, const RGYKFM::KFMResult *result = nullptr);
    void writeContainsCombeDump(const char *stage, const KfmSwitchTiming& timing, uint32_t containsCombeCount, bool durationApplied, const RGYKFM::KFMResult *result);
    void attachSwitchFrameData(RGYFrameInfo *frame, const KfmSwitchTiming& timing, const RGYKFM::KFMResult *result) const;
    int telecine24FrameCount(bool drain) const;
    RGY_ERR runNrFilter(RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrame,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR processMainRtgmcOutputs(const NVEncFilterParamKfm& prm, RGYFrameInfo **rtgmcOutFrames, int rtgmcOutNum, bool drain,
        RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR drainMainRtgmcBranch(const NVEncFilterParamKfm& prm, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        cudaStream_t stream, RGYCudaEvent *event);
    RGY_ERR emitOutputFrame(RGYFrameInfo *pFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        cudaStream_t stream, const RGYCudaEvent &frameEvent, RGYCudaEvent *event, RGYFrameInfo *reservedOutputFrame = nullptr);
    RGY_ERR queueVfrOutputFrame(const RGYFrameInfo *pFrame, cudaStream_t stream, const RGYCudaEvent &frameEvent);
    RGY_ERR emitPendingVfrOutput(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        cudaStream_t stream, RGYCudaEvent *event);
    RGY_ERR emitPendingVfrOutputs(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        cudaStream_t stream, RGYCudaEvent *event, int keepFrames);
    RGY_ERR drainNrFilter(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        cudaStream_t stream, RGYCudaEvent *event);
    RGY_ERR renderTelecine24(RGYFrameInfo *pOutputFrame, int frame24Index, bool drain,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event, const RGYFrameInfo *super = nullptr);
    RGY_ERR renderDoubleWeaveFrame(RGYFrameInfo *pOutputFrame, int firstField, int fieldCount, bool drain,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR renderCleanSuperFields(RGYFrameInfo *pOutputFrame, int firstSuperField, int lastSuperField, int propSourceIndex, int outputFrameId, bool drain,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR renderTelecineSuper24(RGYFrameInfo *pOutputFrame, int frame24Index, bool drain,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR renderSuper30(RGYFrameInfo *pOutputFrame, int frame30Index, bool drain,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR getCachedCleanSuper(KfmCleanSuperMode mode, int frameIndex, RGYFrameInfo *pFallbackFrame, RGYFrameInfo **ppOutputFrame,
        bool drain, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR removeCombeFields(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeintFrame, const RGYFrameInfo *pTelecineSuperFrame,
        int firstField, int fieldCount, int stageFrameIndex, const char *stageName,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR removeCombe24(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeint24Frame, const RGYFrameInfo *pTelecineSuperFrame, int frame24Index,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR ensureMaskBranchFrames(RGYFrameInfo **ppSwitchFlagFrame, RGYFrameInfo **ppContainsCombeFrame, RGYFrameInfo **ppCombeMaskFrame,
        const RGYFrameInfo *pTelecineSuperFrame, const TCHAR *stageLabel);
    RGY_ERR renderMaskBranch(RGYFrameInfo *pSwitchFlagFrame, RGYFrameInfo *pContainsCombeFrame, RGYFrameInfo *pCombeMaskFrame,
        const RGYFrameInfo *pTelecineSuperPrevFrame, const RGYFrameInfo *pTelecineSuperFrame, const RGYFrameInfo *pTelecineSuperNextFrame,
        const char *switchFlagStage, const char *containsCombeStage, const char *combeMaskStage, bool generateCombeMask,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event, KfmContainsCombeReadback *containsCombeReadback = nullptr);
    RGY_ERR renderCombeMask(RGYFrameInfo *pCombeMaskFrame, const RGYFrameInfo *pSwitchFlagFrame, const RGYFrameInfo *pTelecineSuperFrame,
        const char *combeMaskStage, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR resolveContainsCombeCount(KfmContainsCombeReadback& readback, uint32_t *containsCombeCount);
    RGY_ERR patchCombe(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pBaseFrame, const RGYFrameInfo *pPatchFrame, const RGYFrameInfo *pMaskFrame,
        int frameIndex, const char *stageName, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR submitFMCounts(int cycle, bool drain, cudaStream_t stream);
    RGY_ERR readbackFMCounts(std::array<RGYKFM::FMCount, 18>& counts, int cycle, bool drain, cudaStream_t stream);
    RGY_ERR clearPendingFMCounts();
    RGY_ERR analyzeAvailableSource(bool drain, cudaStream_t stream);
    void invalidateStaticFlagCache();
    RGY_ERR clearStaticFlag(cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event = nullptr);
    RGY_ERR analyzeStaticFlag(int sourceIndex, cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    RGY_ERR mergeStatic(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeint60Frame, const RGYFrameInfo *pSourceFrame,
        cudaStream_t stream, const std::vector<RGYCudaEvent> &wait_events, RGYCudaEvent *event);
    void flushUcfNoiseResultDump();

    struct KfmCachedSource {
        int sourceIndex;
        int inputFrameId;
        int64_t timestamp;
        std::shared_ptr<KfmSourceSlot> slot;
        std::shared_ptr<CUFrameBuf> frame;
        std::shared_ptr<CUFrameBuf> paddedFrame;
        RGYCudaEvent event;
        RGYCudaEvent paddedEvent;

        KfmCachedSource() : sourceIndex(-1), inputFrameId(-1), timestamp(0), slot(), frame(), paddedFrame(), event(), paddedEvent() {};
    };

    struct KfmSourceSlot {
        std::shared_ptr<CUFrameBuf> paddedFrame;
        std::shared_ptr<CUFrameBuf> sourceFrame;
        RGYCudaEvent readyEvent;
        uchar4 *clean = nullptr; // paddedFrameと同じ領域に確保した判定値
        RGYCudaEvent cleanReady;

        KfmSourceSlot() : paddedFrame(), sourceFrame(), readyEvent() {};
    };

    struct KfmCachedUcfNoise {
        int fieldIndex;
        int inputFrameId;
        int64_t timestamp;
        std::shared_ptr<CUFrameBuf> frame;
        RGYCudaEvent event;
        bool constantNoise; // frameを確保せず、noiseが中間値Nで一定であることを表す。

        KfmCachedUcfNoise() : fieldIndex(-1), inputFrameId(-1), timestamp(0), frame(), event(), constantNoise(false) {};
    };

    struct KfmUcfNoiseDumpRecord {
        int sourceIndex;
        RGYKFM::NoiseResult results[2];
        RGYKFM::UCFNoiseMeta meta;
        bool valid;

        KfmUcfNoiseDumpRecord() : sourceIndex(-1), results(), meta(), valid(false) {};
    };

    struct KfmPendingUcfNoiseResult {
        struct Segment {
            int offset;
            int count;
            int plane;
        };
        int sourceIndex;
        std::unique_ptr<CUMemBufPair> resultBuf;
        struct Batch {
            RGY_ERR readback(cudaStream_t stream);
            static constexpr int capacity = 16;
            std::unique_ptr<CUMemBufPair> buf;
            int count = 0;
            bool resolved = false;
            RGYCudaEvent ready;
        };
        std::shared_ptr<Batch> batch;
        std::vector<Segment> segments;
        RGYCudaEvent event;
        RGYKFM::UCFNoiseMeta meta;

        KfmPendingUcfNoiseResult() : sourceIndex(-1), resultBuf(), segments(), event(), meta() {};
    };

    struct KfmUcfGaussProgram {
        int sourceSize;
        int targetSize;
        int filterSize;
        std::unique_ptr<CUMemBuf> offset;
        std::unique_ptr<CUMemBuf> coeff;

        KfmUcfGaussProgram() : sourceSize(0), targetSize(0), filterSize(0), offset(), coeff() {};
    };

    struct KfmPendingFMCount {
        int cycle;
        int countParity;
        bool completeWindow;
        bool reusePrevious;
        std::array<int, 6> tailSourceIndices;
        std::unique_ptr<CUMemBufPair> countBuf;
        RGYCudaEvent event;

        KfmPendingFMCount() : cycle(-1), countParity(0), completeWindow(false), reusePrevious(false), tailSourceIndices(), countBuf(), event() {};
    };

    struct KfmPendingVfrOutput {
        std::shared_ptr<CUFrameBuf> frame;
        RGYCudaEvent event;
        int outputFrameIndex;

        KfmPendingVfrOutput() : frame(), event(), outputFrameIndex(-1) {};
    };

    struct KfmCleanSuperCacheKey {
        KfmCleanSuperMode mode;
        int frameIndex;
        int firstField;
        int lastField;
        int propSourceIndex;
        int width;
        int height;
        RGY_CSP csp;

        KfmCleanSuperCacheKey() : mode(KFM_CLEAN_SUPER_24), frameIndex(-1), firstField(-1), lastField(-1), propSourceIndex(-1), width(0), height(0), csp(RGY_CSP_NA) {};
        bool operator==(const KfmCleanSuperCacheKey& other) const {
            return mode == other.mode && frameIndex == other.frameIndex
                && firstField == other.firstField && lastField == other.lastField
                && propSourceIndex == other.propSourceIndex
                && width == other.width && height == other.height && csp == other.csp;
        }
    };

    struct KfmCleanSuperCacheEntry {
        KfmCleanSuperCacheKey key;
        std::shared_ptr<CUFrameBuf> frame;
        RGYCudaEvent readyEvent;
        uint64_t lastUsed;

        KfmCleanSuperCacheEntry() : key(), frame(), readyEvent(), lastUsed(0) {};
    };

    struct KfmVfrRunStats {
        int64_t inputCalls, drainCalls, inputZeroOut, inputSingleOut, inputMultiOut, drainZeroOut, drainSingleOut, drainMultiOut;
        int maxInputOut, maxDrainOut, maxPendingOutputs, maxOutputLag60, maxSourceFrames, maxSourceCacheSize, maxAnalyzerResults, maxTimingCount;
        int64_t noTimingBreaks, tailHoldBreaks, moreData24RenderBreaks, moreData24SuperBreaks, moreData24NextSuperBreaks, frontier24Breaks;
        int64_t moreData24PatchDeintBreaks, moreData60EnsureBreaks, missingDeint60Breaks, sourceMissing30Breaks, moreData30PatchDeintBreaks, missing30PatchDeintBreaks, sourceMissingFallbackBreaks, zeroOutNoPendingCalls;
        KfmVfrRunStats() : inputCalls(0), drainCalls(0), inputZeroOut(0), inputSingleOut(0), inputMultiOut(0), drainZeroOut(0), drainSingleOut(0), drainMultiOut(0), maxInputOut(0), maxDrainOut(0), maxPendingOutputs(0), maxOutputLag60(0), maxSourceFrames(0), maxSourceCacheSize(0), maxAnalyzerResults(0), maxTimingCount(0), noTimingBreaks(0), tailHoldBreaks(0), moreData24RenderBreaks(0), moreData24SuperBreaks(0), moreData24NextSuperBreaks(0), frontier24Breaks(0), moreData24PatchDeintBreaks(0), moreData60EnsureBreaks(0), missingDeint60Breaks(0), sourceMissing30Breaks(0), moreData30PatchDeintBreaks(0), missing30PatchDeintBreaks(0), sourceMissingFallbackBreaks(0), zeroOutNoPendingCalls(0) {};
    };
    struct KfmProfileCounter {
        int64_t calls, totalNs, maxNs;
        int maxItems;
        KfmProfileCounter() : calls(0), totalNs(0), maxNs(0), maxItems(0) {};
        void add(int64_t elapsedNs, int items = 0) { calls++; totalNs += elapsedNs; if (elapsedNs > maxNs) { maxNs = elapsedNs; maxItems = items; } }
    };
    struct KfmProfileStats {
        bool enabled;
        KfmProfileCounter submitFMCounts, readbackFMCounts, analyzeCpu, analyzerTrailing, appendAnalyzer, snapshotCopy, snapshotMark60p, appendWrite, writeFinal, deriveTimings, emitPending, vfrScheduler;
        KfmProfileCounter containsCombeWait, nrMaskWait;
        int64_t cleanSuperCacheHits;
        int64_t cleanSuperCacheMisses;
        int64_t cleanSuperCacheAvoidedFields;
        int64_t fullCombeMaskGenerated;
        int64_t fullCombeMaskAvoided;
        KfmProfileStats() : enabled(false), cleanSuperCacheHits(0), cleanSuperCacheMisses(0), cleanSuperCacheAvoidedFields(0), fullCombeMaskGenerated(0), fullCombeMaskAvoided(0) {};
    };

    std::unique_ptr<NVEncFilterRtgmc> m_rtgmc;
    std::unique_ptr<NVEncFilterRtgmc> m_deint60Rtgmc;
    std::unique_ptr<NVEncFilterRtgmc> m_before60Rtgmc;
    std::unique_ptr<NVEncFilterRtgmc> m_after60Rtgmc;
    std::unique_ptr<NVEncFilterDegrain> m_nrFilter;
    struct KfmNrCacheEntry {
        int index = -1;
        std::shared_ptr<CUFrameBuf> frame;
        RGYCudaEvent event;
    };
    struct KfmNrResult {
        int index = -1;
        // 枝Degrainが所有する最終出力。次の同枝filter/reset前にkeyを無効化する。
        RGYFrameInfo *frame = nullptr;
        RGYCudaEvent event;
    };
    struct KfmBranchNrStats {
        int64_t baseDraws = 0, neighborDraws = 0, baseHits = 0, resultHits = 0, nrFrames = 0;
        int64_t baseAllocations = 0, baseReuses = 0;
        int64_t rffBaseDraws = 0;
        int64_t continuousFeeds = 0, nrResets = 0;
        size_t maxSource = 0;
        size_t maxSingleLive = 0, maxSinglePlan = 0;
    };
    std::array<std::unique_ptr<NVEncFilterDegrain>, 2> m_nrBranches;
    std::array<int, 2> m_nrRunLastIndex = { -1, -1 };
    std::array<std::deque<KfmNrCacheEntry>, 2> m_nrBaseCache;
    std::array<std::vector<std::shared_ptr<CUFrameBuf>>, 2> m_nrBasePool;
    std::array<KfmNrResult, 2> m_nrResults;
    std::array<std::unique_ptr<CUFrameBuf>, 1> m_nrBaseWork;
    std::array<std::unique_ptr<CUFrameBuf>, 3> m_nrSuperWork;
    KfmBranchNrStats m_branchNrStats;
    struct KfmNrMaskCount {
        int index;
        uint32_t count;
    };
    std::array<std::deque<KfmNrMaskCount>, 2> m_nrMaskCounts;
    struct KfmNrFilmImage {
        int baseType;
        int index;
        int lastSource;
    };
    struct KfmNrFilmCursor {
        int n60 = 0;
        int64_t slot = 0;
        int lastRffSource = -1;
        int lastBaseType = KFM_FRAME_60;
        bool complete = false;
        std::set<int> singleFrames;
    };
    std::deque<KfmNrFilmImage> m_nrFilmImages;
    std::unordered_map<int, int> m_nrFilmNormalKeys;
    std::unordered_map<int, int> m_nrFilmRffKeys;
    int m_nrFilmOffset = 0;
    int m_nrFilmRetiredNormal = -1;
    int m_nrFilmRetiredRff = -1;
    int m_nrFilmLastNormal = -1;
    int64_t m_nrFilmNormalCount = 0;
    int64_t m_nrFilmRffCount = 0;
    size_t m_nrFilmPeak = 0;
    KfmNrFilmCursor m_nrFilmCursor;
    void resetNrFilmPlan();
    int nrFilmImageKey(int baseType, int index) const;
    void trimNrFilmPlan(int keepK = -1);
    RGY_ERR appendNrFilmImage(int baseType, int index, int keepK = -1);
    RGY_ERR appendNrFilmCoverage(const KfmSwitchTiming& timing, bool drain, int keepK = -1);
    RGY_ERR advanceNrFilmPlan(bool drain, cudaStream_t stream, int keepK = -1);
    RGY_ERR ensureNrFilmPlanThrough(int n60, bool drain, cudaStream_t stream);
    RGY_ERR resolveNrFilmWindow(const KfmSwitchTiming& timing, bool drain, cudaStream_t stream,
        int& index, int& length);
    RGY_ERR prepareNrMask(int branch, int index, bool drain, bool needMask, cudaStream_t stream,
        uint32_t& count, RGYFrameInfo **mask, RGYCudaEvent *event);
    bool branchNrEnabled(const NVEncFilterParamKfm& prm) const;
    int branchNrSourceFloor() const;
    RGY_ERR getNrBase(int branch, int index, bool drain, cudaStream_t stream,
        std::shared_ptr<CUFrameBuf>& frame, RGYCudaEvent& event);
    RGY_ERR renderBranchNr(RGYFrameInfo **output, KfmSwitchTiming& timing, bool drain, bool fixed24,
        cudaStream_t stream, RGYCudaEvent *event);

    std::unique_ptr<RGYKFM::KFMAnalyze> m_analyzer;
    std::shared_ptr<SharedFramePool> m_kfmFramePool;
    std::shared_ptr<CUMemBuf> m_kfmSourceSlab;
    size_t m_kfmSourceSlabUsed;
    std::deque<std::shared_ptr<KfmSourceSlot>> m_kfmSourceSlotFree;
    std::deque<std::shared_ptr<KfmSourceSlot>> m_kfmSourceSlotRetired;
    std::deque<KfmCachedSource> m_sourceCache;
    KfmRtgmcLane m_deint60Lane;
    KfmRtgmcLane m_before60Lane;
    KfmRtgmcLane m_after60Lane;
    std::deque<KfmMainIntermediateGroup> m_deint60IntermediateQueue;
    std::deque<KfmCachedUcfNoise> m_ucfNoiseCache;
    std::deque<KfmPendingUcfNoiseResult> m_pendingUcfNoiseResults;
    RGYCudaEvent m_ucfAnalysisReady;
    std::deque<std::unique_ptr<CUMemBufPair>> m_fmCountBufPool;
    std::deque<std::unique_ptr<CUMemBufPair>> m_ucfNoiseResultBufPool;
    std::deque<KfmUcfNoiseDumpRecord> m_ucfNoiseResultCache;
    KfmUcfNoiseDumpRecord m_pendingUcfNoiseDump;
    std::unique_ptr<CUFrameBuf> m_staticFlag;
    // 同じ元フレームの2フィールドで共有し、端の参照先が変われば再計算する。
    std::array<int, 3> m_staticFlagCacheKey;
    RGYCudaEvent m_staticFlagCacheEvent;
    bool m_staticFlagCacheValid;
    std::array<std::unique_ptr<CUFrameBuf>, 5> m_staticWorkFrames;
    std::array<std::unique_ptr<CUMemBuf>, 2> m_analyzeFlags;
    std::deque<KfmPendingFMCount> m_pendingFMCounts;
    std::array<RGYKFM::FMCount, 18> m_previousFMCounts;
    int m_previousFMCountCycle;
    std::deque<KfmPendingVfrOutput> m_pendingVfrOutputs;
    KfmVfrRunStats m_vfrRunStats;
    mutable KfmProfileStats m_kfmProfile;
    std::array<std::unique_ptr<CUMemBuf>, 2> m_telecineSuperRaw;
    std::array<std::unique_ptr<CUFrameBuf>, 2> m_telecineSuperFrames;
    std::array<std::unique_ptr<CUFrameBuf>, 2> m_telecineSuperNeighborFrames;
    std::deque<KfmCleanSuperCacheEntry> m_cleanSuperCache;
    uint64_t m_cleanSuperCacheGeneration;
    std::array<std::unique_ptr<CUFrameBuf>, 4> m_switchFlagFrames;
    std::array<std::unique_ptr<CUFrameBuf>, 4> m_containsCombeFrames;
    std::array<std::unique_ptr<CUFrameBuf>, 4> m_combeMaskFrames;
    std::array<std::unique_ptr<CUFrameBuf>, 4> m_patchCombeFrames;
    std::array<std::unique_ptr<CUFrameBuf>, 2> m_ucfNoiseFieldFrames;
    std::array<std::unique_ptr<CUFrameBuf>, 2> m_ucfNoiseGaussTmpFrames;
    std::array<std::unique_ptr<CUFrameBuf>, 2> m_ucfNoiseGaussFrames;
    std::array<std::array<KfmUcfGaussProgram, 2>, 2> m_ucfNoiseGaussVert;
    std::array<std::array<KfmUcfGaussProgram, 2>, 2> m_ucfNoiseGaussHori;
    std::array<std::unique_ptr<CUMemBuf>, 4> m_switchFlagWork;
    RGYCudaEvent m_switchFlagWorkEvent;
    std::unique_ptr<CUMemBuf> m_containsCombeCount;
    struct KfmMaskPrefetch {
        KfmCleanSuperMode mode = KFM_CLEAN_SUPER_24;
        int index = -1;
        int start60 = -1;
        std::shared_ptr<CUFrameBuf> flag, contains;
        RGYCudaEvent ready;
        KfmContainsCombeReadback readback;
    };
    std::deque<KfmMaskPrefetch> m_maskPrefetch;
    void clearMaskPrefetch();
    std::vector<std::shared_ptr<uint32_t>> m_containsCombeReadbackPool;
    FILE *m_fpResult;
    FILE *m_fpFMCount;
    FILE *m_fpTimecode;
    FILE *m_fpSwitchDuration;
    int m_switchDurationNext60;
    FILE *m_fpFrameInfo;
    FILE *m_fpContainsCombe;
    FILE *m_fpUcfNoise;
    tstring m_switchDurationPath;
    tstring m_switchTimecodePath;
    std::string m_stageDumpDir;
    RGYKFM::KFMResult m_lastAnalyzeResult;
    std::vector<RGYKFM::KFMResult> m_analyzerOutputResults;
    size_t m_analyzerMark60pCommitted;
    bool m_analyzerMark60pState;
    bool m_hasLastAnalyzeResult;
    bool m_analyzerFinalized;
    bool m_switchTimingDumped;
    int m_analyzeSourceFrames;
    int m_nextAnalyzeCycle;
    int m_nextFMCountSubmitCycle;
    int m_nextFMCountDumpFrame;
    int m_cachedSourceFrames;
    int m_nextSwitchN60;
    int64_t m_nextSwitchPts;
    int64_t m_switchPtsOffset;
    int m_rffPrevSourceIndex;
    int64_t m_rffPrevInputPts;
    RGY_FRAME_FLAGS m_rffPrevFlags;
    int64_t m_rffAnchorOutputPts;
    int64_t m_rffRunIndex;
    int64_t m_rffLastOutputPts;
    int64_t m_p24InputOriginPts;
    int64_t m_p24InputEndPts;
    int m_p60LastProcessedSourceIndex;
    int m_p60LastRffSourceIndex;
    int m_p60LastRtgmcSourceIndex;
    int m_p60RtgmcFieldInSource;
    bool m_hasLastSwitchTiming;
    int m_lastSwitchStart60;
    int m_lastSwitchDuration60;
    int64_t m_lastSwitchStart120;
    bool m_lastSwitchIsFrame24;
    std::set<int> m_switchSingleFrameN60;
    std::unordered_map<std::string, int> m_stageDumpFrameCounts;
    std::unordered_map<std::string, std::unordered_set<int>> m_stageDumpFrameIndices;
    std::unordered_set<int> m_stageDumpTargetFrames;
    int m_nextTelecine24Frame;
    int64_t m_nextTelecine24Pts;
    std::vector<int> m_telecine24OutputDurations;
    int m_telecineSuperBufferIndex;
    int m_maskBranchBufferIndex;
    int m_patchCombeBufferIndex;
    int m_stageDumpMaxFrames;
    int m_timecodeFrameIndex;
    // 出力リングと同じ期間だけ画像を保持し、時刻などの属性はキャッシュと分離する。
    struct SharedOutput {
        std::shared_ptr<CUFrameBuf> owner;
        RGYFrameInfo info;
    };
    std::vector<SharedOutput> m_sharedOutputs;
    int m_outputBufferIndex;
    std::vector<std::unique_ptr<CUFrameBuf>> m_workFrameBuf;
    int m_workBufferIndex;
};
