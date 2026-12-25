// -----------------------------------------------------------------------------------------
// NVEnc by rigaya
// -----------------------------------------------------------------------------------------

#include "NVEncFilterRtgmcSearchPrefilter.cuh"

RGY_ERR launchRtgmcSearchPrefilterScenechangeU8(
    const RGYFrameInfo &prev2, const RGYFrameInfo &prev, const RGYFrameInfo &cur, const RGYFrameInfo &next, const RGYFrameInfo &next2,
    uint32_t *partial, const int groupCount, const int smoothRadius, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterScenechangeTyped<uint8_t>(prev2, prev, cur, next, next2, partial, groupCount, smoothRadius, stream);
}

RGY_ERR launchRtgmcSearchPrefilterScenechangeU16(
    const RGYFrameInfo &prev2, const RGYFrameInfo &prev, const RGYFrameInfo &cur, const RGYFrameInfo &next, const RGYFrameInfo &next2,
    uint32_t *partial, const int groupCount, const int smoothRadius, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterScenechangeTyped<uint16_t>(prev2, prev, cur, next, next2, partial, groupCount, smoothRadius, stream);
}

// 120×16画素の出力を4画素ずつ処理し、平滑化と縦ガウスの隣接行を再利用する。
template<int blockY>
__global__ void kernel_rtgmc_search_prefilter_refine2_tile_u8x4(
    const uint8_t *src, int pitch, uint8_t *dst, int width, int height, int fullRangeMode) {
    constexpr int rows = 24 / blockY, outputs = 16 / blockY;
    __shared__ uchar4 smooth[24][32];
    __shared__ float4 horizontal[24][30];
    const int lx = threadIdx.x, ly = threadIdx.y;
    const int x0 = blockIdx.x * 120, y0 = blockIdx.y * 16;
    const int sx = x0 + 4 * lx - 4, start = ly * rows;
    if (x0 >= 5 && x0 + 125 <= width && y0 >= 5 && y0 + 21 <= height) {
        const auto h121 = [&](int t) {
            const auto p = src + (y0 + t - 4) * pitch + sx;
            const auto v = *(const uchar4 *)p;
            return make_int4(p[-1] + 2*v.x + v.y, v.x + 2*v.y + v.z, v.y + 2*v.z + v.w, v.z + 2*v.w + p[4]);
        };
        int4 a = h121(start - 1), b = h121(start);
        #pragma unroll
        for (int k = 0; k < rows; k++) {
            const int4 c = h121(start + k + 1);
            const auto avg = [](int u, int v, int w) { return (u + 2*v + w + 8) >> 4; };
            smooth[start + k][lx] = make_uchar4(avg(a.x,b.x,c.x), avg(a.y,b.y,c.y), avg(a.z,b.z,c.z), avg(a.w,b.w,c.w));
            a = b;
            b = c;
        }
    } else {
        for (int k = 0; k < rows; k++) {
            const int sy = rtgmc_search_prefilter_clamp_int(y0 + start + k - 4, 0, height - 1);
            const auto pixel = [&](int i) {
                return rtgmc_search_prefilter_search_smoothed3x3_value<uint8_t>(src, pitch, width, height,
                    rtgmc_search_prefilter_clamp_int(sx + i, 0, width - 1), sy);
            };
            smooth[start + k][lx] = make_uchar4(pixel(0), pixel(1), pixel(2), pixel(3));
        }
    }
    __syncthreads();
    const auto gauss = [](float a, float b, float c, float d, float e, float f, float g, float h, float i) {
        return a * RTGMC_SEARCH_REFINE2_GAUSS_W4 + b * RTGMC_SEARCH_REFINE2_GAUSS_W3
            + c * RTGMC_SEARCH_REFINE2_GAUSS_W2 + d * RTGMC_SEARCH_REFINE2_GAUSS_W1
            + e * RTGMC_SEARCH_REFINE2_GAUSS_W0 + f * RTGMC_SEARCH_REFINE2_GAUSS_W1
            + g * RTGMC_SEARCH_REFINE2_GAUSS_W2 + h * RTGMC_SEARCH_REFINE2_GAUSS_W3 + i * RTGMC_SEARCH_REFINE2_GAUSS_W4;
    };
    if (lx < 30) {
        for (int k = 0; k < rows; k++) {
            const int t = start + k;
            const auto a = smooth[t][lx], b = smooth[t][lx + 1], c = smooth[t][lx + 2];
            horizontal[t][lx] = make_float4(
                gauss(a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w,c.x),
                gauss(a.y,a.z,a.w,b.x,b.y,b.z,b.w,c.x,c.y),
                gauss(a.z,a.w,b.x,b.y,b.z,b.w,c.x,c.y,c.z),
                gauss(a.w,b.x,b.y,b.z,b.w,c.x,c.y,c.z,c.w));
        }
    }
    __syncthreads();
    const int x = x0 + 4 * lx;
    if (lx >= 30 || x >= width) return;
    float4 v[9];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = horizontal[ly * outputs + j][lx];
    #pragma unroll
    for (int k = 0; k < outputs; k++) {
        const int t = ly * outputs + k, y = y0 + t;
        if (y >= height) break;
        v[8] = horizontal[t + 8][lx];
        const auto m = *(const uchar4 *)(src + y * pitch + x);
        const auto blend = [&](float blur, int guide) {
            const int sg = (int)(rtgmc_search_prefilter_clamp_float(blur, 0.0f, 255.0f) + 0.5f);
            const int val = rtgmc_search_prefilter_motion_guide_blend_value<uint8_t>(sg, guide);
            return rtgmc_search_prefilter_to_full_range<uint8_t>(val, fullRangeMode);
        };
        *(uchar4 *)(dst + y * pitch + x) = make_uchar4(
            blend(gauss(v[0].x,v[1].x,v[2].x,v[3].x,v[4].x,v[5].x,v[6].x,v[7].x,v[8].x), m.x),
            blend(gauss(v[0].y,v[1].y,v[2].y,v[3].y,v[4].y,v[5].y,v[6].y,v[7].y,v[8].y), m.y),
            blend(gauss(v[0].z,v[1].z,v[2].z,v[3].z,v[4].z,v[5].z,v[6].z,v[7].z,v[8].z), m.z),
            blend(gauss(v[0].w,v[1].w,v[2].w,v[3].w,v[4].w,v[5].w,v[6].w,v[7].w,v[8].w), m.w));
        #pragma unroll
        for (int j = 0; j < 8; j++) v[j] = v[j + 1];
    }
}

RGY_ERR launchRtgmcSearchPrefilterRefine2TileU8(
    const RGYFrameInfo &motionGuide, const RGYFrameInfo &dst, const int fullRangeMode, cudaStream_t stream) {
    if ((((uintptr_t)motionGuide.ptr[0] | (uintptr_t)dst.ptr[0] | motionGuide.pitch[0] | dst.width) & 3) == 0
        && motionGuide.pitch[0] == dst.pitch[0]) {
        constexpr int blockY = 4;
        const dim3 block(32, blockY), grid(divCeil(dst.width, 120), divCeil(dst.height, 16));
        kernel_rtgmc_search_prefilter_refine2_tile_u8x4<blockY><<<grid, block, 0, stream>>>(
            motionGuide.ptr[0], motionGuide.pitch[0], dst.ptr[0], dst.width, dst.height, fullRangeMode);
        return err_to_rgy(cudaGetLastError());
    }
    return launchRtgmcSearchPrefilterRefine2TileTyped<uint8_t>(motionGuide, dst, fullRangeMode, stream);
}

RGY_ERR launchRtgmcSearchPrefilterRefine2TileU16(
    const RGYFrameInfo &motionGuide, const RGYFrameInfo &dst, const int fullRangeMode, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterRefine2TileTyped<uint16_t>(motionGuide, dst, fullRangeMode, stream);
}

RGY_ERR launchRtgmcSearchPrefilterEdgeSoftenedSearchU8(
    const RGYFrameInfo &searchSmoothed3x3, const RGYFrameInfo &dst, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterEdgeSoftenedSearchTyped<uint8_t>(searchSmoothed3x3, dst, stream);
}

RGY_ERR launchRtgmcSearchPrefilterEdgeSoftenedSearchU16(
    const RGYFrameInfo &searchSmoothed3x3, const RGYFrameInfo &dst, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterEdgeSoftenedSearchTyped<uint16_t>(searchSmoothed3x3, dst, stream);
}

RGY_ERR launchRtgmcSearchPrefilterSearchSmoothed3x3U8(
    const RGYFrameInfo &src, const RGYFrameInfo &dst, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterSearchSmoothed3x3Typed<uint8_t>(src, dst, stream);
}

RGY_ERR launchRtgmcSearchPrefilterSearchSmoothed3x3U16(
    const RGYFrameInfo &src, const RGYFrameInfo &dst, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterSearchSmoothed3x3Typed<uint16_t>(src, dst, stream);
}

RGY_ERR launchRtgmcSearchPrefilterSoftenedSearchBlendU8(
    const RGYFrameInfo &spatialGuide, const RGYFrameInfo &motionGuide, const RGYFrameInfo &dst,
    const int fullRangeMode, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterSoftenedSearchBlendTyped<uint8_t>(spatialGuide, motionGuide, dst, fullRangeMode, stream);
}

RGY_ERR launchRtgmcSearchPrefilterSoftenedSearchBlendU16(
    const RGYFrameInfo &spatialGuide, const RGYFrameInfo &motionGuide, const RGYFrameInfo &dst,
    const int fullRangeMode, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterSoftenedSearchBlendTyped<uint16_t>(spatialGuide, motionGuide, dst, fullRangeMode, stream);
}

RGY_ERR launchRtgmcSearchPrefilterSoftenedSearchBlendStabilizedU8(
    const RGYFrameInfo &spatialGuide, const RGYFrameInfo &motionGuide, const RGYFrameInfo &fieldGuide, const RGYFrameInfo &dst,
    const int fullRangeMode, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterSoftenedSearchBlendStabilizedTyped<uint8_t>(spatialGuide, motionGuide, fieldGuide, dst, fullRangeMode, stream);
}

RGY_ERR launchRtgmcSearchPrefilterSoftenedSearchBlendStabilizedU16(
    const RGYFrameInfo &spatialGuide, const RGYFrameInfo &motionGuide, const RGYFrameInfo &fieldGuide, const RGYFrameInfo &dst,
    const int fullRangeMode, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterSoftenedSearchBlendStabilizedTyped<uint16_t>(spatialGuide, motionGuide, fieldGuide, dst, fullRangeMode, stream);
}

RGY_ERR launchRtgmcSearchPrefilterStabilizedSearchU8(
    const RGYFrameInfo &motionGuide, const RGYFrameInfo &fieldGuide, const RGYFrameInfo &spatialGuide, const RGYFrameInfo &dst,
    const int fullRangeMode, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterStabilizedSearchTyped<uint8_t>(motionGuide, fieldGuide, spatialGuide, dst, fullRangeMode, stream);
}

RGY_ERR launchRtgmcSearchPrefilterStabilizedSearchU16(
    const RGYFrameInfo &motionGuide, const RGYFrameInfo &fieldGuide, const RGYFrameInfo &spatialGuide, const RGYFrameInfo &dst,
    const int fullRangeMode, cudaStream_t stream) {
    return launchRtgmcSearchPrefilterStabilizedSearchTyped<uint16_t>(motionGuide, fieldGuide, spatialGuide, dst, fullRangeMode, stream);
}





RGY_ERR launchRtgmcSearchPrefilterScenechangeForward(
    const RGYFrameInfo &prev2, const RGYFrameInfo &prev, const RGYFrameInfo &cur, const RGYFrameInfo &next, const RGYFrameInfo &next2,
    uint32_t *partial, int groupCount, int smoothRadius, cudaStream_t stream) {
    const auto launch = RGY_CSP_BIT_DEPTH[cur.csp] > 8 ? launchRtgmcSearchPrefilterScenechangeTyped<uint16_t, true>
        : launchRtgmcSearchPrefilterScenechangeTyped<uint8_t, true>;
    return launch(prev2, prev, cur, next, next2, partial, groupCount, smoothRadius, stream);
}

// 4方向を各256スレッドで集約し、部分和をCPUへ読み戻さずに判定する。
__global__ void kernel_rtgmc_search_prefilter_scenechange_reduce_cuda(
    uint32_t *state, const int groupCount, const uint64_t sceneThreshold, const int smoothRadius, uint32_t *history, int slot, bool forward) {
    const int lid = threadIdx.x;
    // 前方だけを集約する場合、各ブロックの先頭で対応する過去の判定を転記する。
    const int direction = forward ? 2 * blockIdx.x + 1 : blockIdx.x;
    __shared__ uint64_t sums[256];
    uint64_t sum = 0;
    if (smoothRadius >= 1 && (direction < 2 || smoothRadius >= 2)) {
        for (int i = lid; i < groupCount; i += 256) {
            sum += (uint64_t)state[4 + direction * groupCount + i];
        }
    }
    sums[lid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) sums[lid] += sums[lid + stride];
        __syncthreads();
    }
    if (lid == 0) {
        state[direction] = (smoothRadius >= 1 && (direction < 2 || smoothRadius >= 2) && sums[0] >= sceneThreshold) ? 1u : 0u;
        if (history) history[4 * slot + direction] = state[direction];
        if (forward) {
            const int distance = direction == 1 ? 1 : 2;
            state[direction - 1] = smoothRadius >= distance ? history[4 * ((slot + 4 - distance) & 3) + direction] : 0u;
        }
    }
}

RGY_ERR launchRtgmcSearchPrefilterScenechangeReduce(uint32_t *state, const int groupCount,
    const uint64_t sceneThreshold, const int smoothRadius, uint32_t *history, int slot, bool forward, cudaStream_t stream) {
    kernel_rtgmc_search_prefilter_scenechange_reduce_cuda<<<forward ? 2 : 4, 256, 0, stream>>>(state, groupCount, sceneThreshold, smoothRadius, history, slot, forward);
    return err_to_rgy(cudaGetLastError());
}













RGY_ERR launchRtgmcSearchPrefilterRepairTemporal(const RGYFrameInfo &prev2, const RGYFrameInfo &prev, const RGYFrameInfo &cur, const RGYFrameInfo &next, const RGYFrameInfo &next2, const RGYFrameInfo &tc, const RGYFrameInfo &delta, int tr0, const uint32_t *sceneFlags, cudaStream_t stream) {
    return (RGY_CSP_BIT_DEPTH[cur.csp] > 8)
        ? launchRtgmcSearchPrefilterRepairTemporalTyped<uint16_t>(prev2, prev, cur, next, next2, tc, delta, tr0, sceneFlags, stream)
        : launchRtgmcSearchPrefilterRepairTemporalTyped<uint8_t>(prev2, prev, cur, next, next2, tc, delta, tr0, sceneFlags, stream);
}

RGY_ERR launchRtgmcSearchPrefilterRepairStage(const RGYFrameInfo &srcPos, const RGYFrameInfo &srcNeg, int srcHx, int srcHy, const RGYFrameInfo &dstPos, const RGYFrameInfo &dstNeg, int dstHx, int dstHy, int width, int height, uint32_t repairProfile, int stage, const RGYFrameInfo &corePos, const RGYFrameInfo &coreNeg, int coreHx, int coreHy, cudaStream_t stream) {
    return (RGY_CSP_BIT_DEPTH[srcPos.csp] > 8)
        ? launchRtgmcSearchPrefilterRepairStageTyped<uint16_t>(srcPos, srcNeg, srcHx, srcHy, dstPos, dstNeg, dstHx, dstHy, width, height, repairProfile, stage, corePos, coreNeg, coreHx, coreHy, stream)
        : launchRtgmcSearchPrefilterRepairStageTyped<uint8_t>(srcPos, srcNeg, srcHx, srcHy, dstPos, dstNeg, dstHx, dstHy, width, height, repairProfile, stage, corePos, coreNeg, coreHx, coreHy, stream);
}

RGY_ERR launchRtgmcSearchPrefilterRepairApply(const RGYFrameInfo &tc, const RGYFrameInfo &delta, const RGYFrameInfo &gatePos, const RGYFrameInfo &gateNeg, int gateHx, int gateHy, const RGYFrameInfo &dst, int dstHx, int dstHy, int width, int height, uint32_t repairProfile, cudaStream_t stream) {
    return (RGY_CSP_BIT_DEPTH[tc.csp] > 8)
        ? launchRtgmcSearchPrefilterRepairApplyTyped<uint16_t>(tc, delta, gatePos, gateNeg, gateHx, gateHy, dst, dstHx, dstHy, width, height, repairProfile, stream)
        : launchRtgmcSearchPrefilterRepairApplyTyped<uint8_t>(tc, delta, gatePos, gateNeg, gateHx, gateHy, dst, dstHx, dstHy, width, height, repairProfile, stream);
}

RGY_ERR launchRtgmcSearchPrefilterRepairCopy(const RGYFrameInfo &src, int srcHx, int srcHy, const RGYFrameInfo &dst, int fullRangeMode, int constantValue, cudaStream_t stream) {
    return (RGY_CSP_BIT_DEPTH[dst.csp] > 8)
        ? launchRtgmcSearchPrefilterRepairCopyTyped<uint16_t>(src, srcHx, srcHy, dst, fullRangeMode, constantValue, stream)
        : launchRtgmcSearchPrefilterRepairCopyTyped<uint8_t>(src, srcHx, srcHy, dst, fullRangeMode, constantValue, stream);
}

RGY_ERR launchRtgmcSearchPrefilterRepairHalfSearch(bool smoothed, const RGYFrameInfo &fc, int fcHx, int fcHy, const RGYFrameInfo &dst, cudaStream_t stream) {
    return (RGY_CSP_BIT_DEPTH[fc.csp] > 8)
        ? launchRtgmcSearchPrefilterRepairHalfSearchTyped<uint16_t>(smoothed, fc, fcHx, fcHy, dst, stream)
        : launchRtgmcSearchPrefilterRepairHalfSearchTyped<uint8_t>(smoothed, fc, fcHx, fcHy, dst, stream);
}

RGY_ERR launchRtgmcSearchPrefilterRepairLuma(const RGYFrameInfo &fc, int fcHx, int fcHy, const RGYFrameInfo &cur, const RGYFrameInfo &dst, int searchRefine, int fullRangeMode, cudaStream_t stream) {
    return (RGY_CSP_BIT_DEPTH[cur.csp] > 8)
        ? launchRtgmcSearchPrefilterRepairLumaTyped<uint16_t>(fc, fcHx, fcHy, cur, dst, searchRefine, fullRangeMode, stream)
        : launchRtgmcSearchPrefilterRepairLumaTyped<uint8_t>(fc, fcHx, fcHy, cur, dst, searchRefine, fullRangeMode, stream);
}
