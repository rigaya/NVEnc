// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc/VCEEnc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2026 rigaya
// Copyright (c) 2026 Julek (vapoursynth-zipcu)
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

#include "NVEncFilterNnedi.cuh"
#include <cuda_fp16.h>
#include <cstring>

// 重みは近傍16要素×4ニューロンのMMAタイルごとに32レーンのレジスタ順に並べる。
// 末尾にバイアスと中心化補正用の重み和をFP32のまま格納する。
RGY_ERR nnediUploadTensorWeights(CUMemBuf *dst, const RGYFilterNnediTransformedWeights& weights) {
    const int samples = weights.layout.asize;
    const int neurons = weights.layout.neurons;
    const auto& src = weights.predictorFp32;
    const int bodySize = samples * neurons * 2;
    const int pairs = bodySize / 4;
    const int passes = (int)weights.param.quality;
    const int stride = pairs + 2 * neurons;
    if (src.size() != (size_t)passes * (bodySize + 2 * neurons) || dst->nSize < passes * stride * sizeof(uint2)) {
        return RGY_ERR_INVALID_PARAM;
    }
    std::vector<uint2> packed(passes * stride, make_uint2(0, 0));
    // FP32版のバイアスは全ネットワークの重みの後ろにある。転送時に各組の末尾へ移す。
    for (int q = 0; q < passes; q++) {
        const auto body = src.data() + q * bodySize;
        const auto bias = src.data() + passes * bodySize + q * 2 * neurons;
        auto plane = packed.data() + q * stride;
        for (int n = 0; n < neurons; n++) {
            float2 sum = {};
            for (int k = 0; k < samples; k++) {
                // FP32版は16ニューロンごとにSoftmaxとElliottの重みを交互に格納する。
                const float *v = &body[((n / 16 * samples + k) * 16 + n % 16) * 2];
                sum.x += v[0];
                sum.y += v[1];
                for (int j = 0; j < 2; j++) {
                    const int lane = ((n % 4) * 2 + j) * 4 + (k % 8) / 2;
                    const __half_raw h = __float2half_rn(v[j]);
                    auto& regs = plane[((k / 16) * (neurons / 4) + n / 4) * 32 + lane];
                    auto& reg = (k % 16 < 8) ? regs.x : regs.y;
                    reg |= (unsigned int)h.x << (16 * (k % 2));
                }
            }
            memcpy(&plane[pairs + n], &bias[2*n], sizeof(float2));
            memcpy(&plane[pairs + neurons + n], &sum, sizeof(float2));
        }
    }
    return err_to_rgy(cudaMemcpy(dst->ptr, packed.data(), packed.size() * sizeof(uint2), cudaMemcpyHostToDevice));
}

template<int X, int Y, int COLS>
static __global__ void kernel_nnedi_tensor(
    uint8_t *dst, int dstPitch, const uint8_t *ref, int refPitch,
    const uint8_t *masks, const int *counts, const uint2 *packed, int neurons, int passes, int lo, int hi) {
// m16n8k8にはCUDA 10.2で導入されたPTX ISA 6.5が必要。
#if __CUDA_ARCH__ >= 750 && CUDART_VERSION >= 10020
    constexpr int K = X * Y;
    static_assert(K % 16 == 0, "MMAの近傍サイズは16の倍数が必要");
    const int stride = K * neurons / 2 + 2 * neurons;
    constexpr unsigned all = 0xffffffffu;
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    if (counts[tile] == 0) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    // 1warpが4行を担当。各レーンの16画素分のマスクを数えて候補を詰める。
    __shared__ unsigned short queue[4][512];
    __shared__ unsigned int windows[4][16][K / 2 + 4];
    __shared__ float2 stats[4][16];
    __shared__ float correction[4][16];
    const int group = threadIdx.x * 4;
    const unsigned mask = reinterpret_cast<const unsigned *>(masks + tile * NNEDI_TILE_MASK_COUNT)[threadIdx.x];
    int prefix = __popc(mask);
    for (int i = 1; i < 32; i *= 2) {
        const int v = __shfl_up_sync(all, prefix, i);
        if (lane >= i) prefix += v;
    }
    const int count = __shfl_sync(all, prefix, 31);
    int offset = prefix - __popc(mask);
    for (unsigned bits = mask; bits; bits &= bits - 1) {
        const int b = __ffs(bits) - 1;
        queue[warp][offset++] = (group + b / 8) * 4 + b % 8;
    }
    __syncwarp();
    const int row = lane / 4, pair = lane % 4;
    for (int base = 0; base < count; base += 16) {
        const int p = lane / 2;
        const int xy = queue[warp][min(base + p, count - 1)];
        const int x = blockIdx.x * 128 + xy % 128;
        const int y = blockIdx.y * 16 + xy / 128;
        const uint8_t *patch = ref + y * refPitch + x;
        int sum = 0, sq = 0;
        // 2レーンで1画素分の近傍を読み、FP32版と同じ整数和から分散を求める。
        uint8_t pixels[K / 2];
        #pragma unroll
        for (int i = 0; i < K / 2; i++) {
            const int k = (i / 2) * 4 + (lane % 2) * 2 + i % 2;
            const int v = patch[(k / X) * refPitch + k % X];
            pixels[i] = v;
            sum += v;
            sq += v * v;
        }
        sum += __shfl_xor_sync(all, sum, 1);
        sq += __shfl_xor_sync(all, sq, 1);
        constexpr float norm = 1.0f / K;
        const float mean = sum * norm;
        const float sd = sqrtf(fmaxf(0.0f, sq * norm - mean * mean));
        const float scale = sd > 0 ? 1.0f / sd : 0.0f;
        if ((lane & 1) == 0) {
            stats[warp][p] = make_float2(mean, sd);
            correction[warp][p] = mean * scale;
        }
        #pragma unroll
        for (int i = 0; i < K / 4; i++) {
            const __half2_raw h = __floats2half2_rn((pixels[2*i] - mean) * scale, (pixels[2*i+1] - mean) * scale);
            windows[warp][p][2*i + lane % 2] = h.x | ((unsigned int)h.y << 16);
        }
        __syncwarp();
        // slowでは正規化済みの近傍を共有し、2組の予測値を独立に求めて丸める前に平均する。
        float result[2] = {};
        for (int q = 0; q < passes; q++) {
            const auto weights = packed + q * stride;
            const float2 *biases = reinterpret_cast<const float2 *>(weights + K * neurons / 2);
            const float2 *sums = biases + neurons;
            // 最大32ニューロンずつ処理し、全グループの票を合算してから正規化する。
            float voteSum[2] = {}, weightSum[2] = {};
            for (int col = 0; col < neurons / 4; col += COLS) {
                float c[COLS][4] = {};
                #pragma unroll
                for (int k = 0; k < K / 16; k++) {
                    const int t = k * 8 + pair;
                    const auto a = windows[warp];
                    #pragma unroll
                    for (int n = 0; n < COLS; n++) {
                        const auto b = weights[(k * (neurons / 4) + col + n) * 32 + lane];
#if __CUDA_ARCH__ >= 800
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(c[n][0]), "+f"(c[n][1]), "+f"(c[n][2]), "+f"(c[n][3])
                            : "r"(a[row][t]), "r"(a[row+8][t]), "r"(a[row][t+4]), "r"(a[row+8][t+4]),
                              "r"(b.x), "r"(b.y));
#else
                        // TuringではK方向を8要素ずつに分け、前半の累積値を後半に引き継ぐ。
                        // Aの上下8行は同じ列を参照し、後半だけhalf2で4列進める。
                        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                            : "+f"(c[n][0]), "+f"(c[n][1]), "+f"(c[n][2]), "+f"(c[n][3])
                            : "r"(a[row][t]), "r"(a[row+8][t]), "r"(b.x));
                        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                            : "+f"(c[n][0]), "+f"(c[n][1]), "+f"(c[n][2]), "+f"(c[n][3])
                            : "r"(a[row][t+4]), "r"(a[row+8][t+4]), "r"(b.y));
#endif
                    }
                }
                #pragma unroll
                for (int r = 0; r < 2; r++) {
                    const int idx = row + r * 8;
                    #pragma unroll
                    for (int n = 0; n < COLS; n++) {
                        const int neuron = (col + n) * 4 + pair;
                        const float2 bias = biases[neuron], s = sums[neuron];
                        // 中心化で引いた平均値の寄与を量子化前の重み和で戻す。
                        const float corr = correction[warp][idx];
                        const float w = nnedi_vote_weight_device(c[n][2*r] + fmaf(s.x, corr, bias.x));
                        const float e = c[n][2*r+1] + fmaf(s.y, corr, bias.y);
                        voteSum[r] += w * (e / (1.0f + fabsf(e)));
                        weightSum[r] += w;
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                const int idx = row + r * 8;
                float votes = voteSum[r], total = weightSum[r];
                for (int d = 1; d <= 2; d *= 2) {
                    votes += __shfl_xor_sync(all, votes, d);
                    total += __shfl_xor_sync(all, total, d);
                }
                const float2 st = stats[warp][idx];
                if (total > NNEDI_VOTE_THRESHOLD) {
                    result[r] += (5.0f * votes / total) * st.y;
                }
                result[r] += st.x;
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const int idx = row + r * 8;
            if (pair == 0 && base + idx < count) {
                const int pos = queue[warp][base + idx];
                nnedi_predictor_write_result_device<uint8_t, 1>(dst, dstPitch, 0,
                    blockIdx.x * 128 + pos % 128, blockIdx.y * 16 + pos / 128, passes == 2 ? result[r] * 0.5f : result[r], lo, hi);
            }
        }
        __syncwarp();
    }
#endif
}

template<int COLS>
static auto nnediTensorKernel(int nsize) -> decltype(&kernel_nnedi_tensor<32, 4, COLS>) {
    switch (nsize) {
    case VPP_NNEDI_NSIZE_8x6:  return kernel_nnedi_tensor< 8, 6, COLS>;
    case VPP_NNEDI_NSIZE_16x6: return kernel_nnedi_tensor<16, 6, COLS>;
    case VPP_NNEDI_NSIZE_32x6: return kernel_nnedi_tensor<32, 6, COLS>;
    case VPP_NNEDI_NSIZE_48x6: return kernel_nnedi_tensor<48, 6, COLS>;
    case VPP_NNEDI_NSIZE_8x4:  return kernel_nnedi_tensor< 8, 4, COLS>;
    case VPP_NNEDI_NSIZE_16x4: return kernel_nnedi_tensor<16, 4, COLS>;
    case VPP_NNEDI_NSIZE_32x4: return kernel_nnedi_tensor<32, 4, COLS>;
    default: return nullptr;
    }
}

bool nnediTensorAvailable() {
#if CUDART_VERSION >= 10020
    cudaFuncAttributes attr = {};
    return cudaFuncGetAttributes(&attr, kernel_nnedi_tensor<32, 4, 8>) == cudaSuccess && attr.binaryVersion >= 75 && attr.ptxVersion >= 75;
#else
    return false;
#endif
}

RGY_ERR launchNVEncNnediPredictorTensor(VppNnediQuality quality, RGYFrameInfo& dstPlane, RGYFrameInfo& refPlane,
    const CUMemBuf *predictorWeightBuf, CUMemBuf *workNNBuf, CUMemBuf *numBlocksBuf,
    int dstOffset, int refEvalOffset, int width4, int height, int valMin, int valMax,
    int nsize, int nns, cudaStream_t stream) {
    const dim3 grid((width4 + NNEDI_TILE_GROUPS_X - 1) / NNEDI_TILE_GROUPS_X,
        (height + NNEDI_TILE_ROWS - 1) / NNEDI_TILE_ROWS);
    // MMA命令1回で4ニューロンを処理する。
    auto kernel = nns == 16 ? nnediTensorKernel<4>(nsize) : nnediTensorKernel<8>(nsize);
    if (!kernel) return RGY_ERR_INVALID_PARAM;
    kernel<<<grid, 128, 0, stream>>>(
        (uint8_t *)dstPlane.ptr[0] + dstOffset, dstPlane.pitch[0] * 2,
        (const uint8_t *)refPlane.ptr[0] + refEvalOffset, refPlane.pitch[0],
        (const uint8_t *)workNNBuf->ptr, (const int *)numBlocksBuf->ptr,
        (const uint2 *)predictorWeightBuf->ptr, nns, (int)quality, valMin, valMax);
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR launchNVEncNnediPredictorU8Fast(RGYFrameInfo& dstPlane, RGYFrameInfo& refPlane,
    const CUMemBuf *predictorWeightBuf, CUMemBuf *workNNBuf, CUMemBuf *numBlocksBuf,
    int dstOffset, int refEvalOffset, int width4, int height, int valMin, int valMax,
    int nsize, int nns, cudaStream_t stream) {
    return launchPredictorNsize<uint8_t, 8, VPP_NNEDI_QUALITY_FAST>(
        dstPlane, refPlane, predictorWeightBuf, workNNBuf, numBlocksBuf,
        dstOffset, refEvalOffset, width4, height, valMin, valMax, nsize, nns, stream);
}
