// -----------------------------------------------------------------------------------------
// NVEnc by rigaya
// -----------------------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include "convert_csp.h"
#include "NVEncFilterStab.h"
#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "math_constants.h"
#include "device_launch_parameters.h"
#pragma warning (pop)
#include "rgy_cuda_util_kernel.h"

static const int STAB_FFT_N = 256;
static const int STAB_FFT_LOG2_N = 8;
static const __device__  float STAB_PI_F = 3.14159265358979323846f;

__device__ __forceinline__ int stab_bitrev8(int x) {
    x = ((x & 0xF0) >> 4) | ((x & 0x0F) << 4);
    x = ((x & 0xCC) >> 2) | ((x & 0x33) << 2);
    x = ((x & 0xAA) >> 1) | ((x & 0x55) << 1);
    return x;
}

template<typename Type, int bit_depth>
__global__ void kernel_stab_luma_downsample(const uint8_t *src, const int srcPitch, const int width, const int height, float2 *dst) {
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= STAB_FFT_N || oy >= STAB_FFT_N) return;

    const float sx0f = (float)ox * (float)width / (float)STAB_FFT_N;
    const float sx1f = (float)(ox + 1) * (float)width / (float)STAB_FFT_N;
    const float sy0f = (float)oy * (float)height / (float)STAB_FFT_N;
    const float sy1f = (float)(oy + 1) * (float)height / (float)STAB_FFT_N;
    const int sx0 = (int)sx0f;
    const int sy0 = (int)sy0f;
    int sx1 = (int)sx1f; if (sx1 <= sx0) sx1 = sx0 + 1;
    int sy1 = (int)sy1f; if (sy1 <= sy0) sy1 = sy0 + 1;

    float sum = 0.0f;
    int count = 0;
    for (int sy = sy0; sy < sy1 && sy < height; sy++) {
        for (int sx = sx0; sx < sx1 && sx < width; sx++) {
            const auto ptr = (const Type *)(src + sy * srcPitch + sx * sizeof(Type));
            sum += (float)ptr[0];
            count++;
        }
    }
    static const int max_val = (1 << bit_depth) - 1;
    const float v = (count > 0) ? (sum / (float)count / (float)max_val) : 0.0f;
    dst[oy * STAB_FFT_N + ox] = make_float2(v, 0.0f);
}

__global__ void kernel_stab_fft_1d(const float2 *input, float2 *output, const int stride, const float direction) {
    __shared__ float2 sdata[STAB_FFT_N];
    const int tid = threadIdx.x;
    const int wg = blockIdx.x;
    const int base = (stride == 1) ? (wg * STAB_FFT_N) : wg;

    const int i0 = tid;
    const int i1 = tid + STAB_FFT_N / 2;
    sdata[stab_bitrev8(i0)] = input[base + i0 * stride];
    sdata[stab_bitrev8(i1)] = input[base + i1 * stride];
    __syncthreads();

    for (int s = 0; s < STAB_FFT_LOG2_N; s++) {
        const int bflyHalf = 1 << s;
        const int m = bflyHalf << 1;
        const int k = tid & (bflyHalf - 1);
        const int group = tid >> s;
        const int idx0 = (group << (s + 1)) + k;
        const int idx1 = idx0 + bflyHalf;
        const float2 c0 = sdata[idx0];
        const float2 c1 = sdata[idx1];
        const float angle = direction * (-2.0f * STAB_PI_F) * (float)k / (float)m;
        float ws, wc;
        sincosf(angle, &ws, &wc);
        const float2 t = make_float2(wc * c1.x - ws * c1.y, wc * c1.y + ws * c1.x);
        __syncthreads();
        sdata[idx0] = make_float2(c0.x + t.x, c0.y + t.y);
        sdata[idx1] = make_float2(c0.x - t.x, c0.y - t.y);
        __syncthreads();
    }

    const float norm = (direction < 0.0f) ? (1.0f / (float)STAB_FFT_N) : 1.0f;
    output[base + i0 * stride] = make_float2(sdata[i0].x * norm, sdata[i0].y * norm);
    output[base + i1 * stride] = make_float2(sdata[i1].x * norm, sdata[i1].y * norm);
}

__global__ void kernel_stab_cross_spectrum(const float2 *cur, const float2 *prev, float2 *out, const int total) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    const float2 a = cur[gid];
    const float2 b = prev[gid];
    const float2 g = make_float2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
    const float mag = sqrtf(g.x * g.x + g.y * g.y);
    out[gid] = (mag > 1e-12f) ? make_float2(g.x / mag, g.y / mag) : make_float2(0.0f, 0.0f);
}

template<typename Type>
__device__ __forceinline__ float stab_sample(const uint8_t *src, const int srcPitch, const int width, const int height,
    int x, int y, const int borderMode, const int fillValue) {
    if (x < 0 || x >= width || y < 0 || y >= height) {
        if (borderMode == VPP_STAB_BORDER_BLACK) {
            return (float)fillValue;
        } else if (borderMode == VPP_STAB_BORDER_CLAMP) {
            x = clamp(x, 0, width - 1);
            y = clamp(y, 0, height - 1);
        } else {
            if (x < 0) x = -x - 1;
            if (x >= width) x = 2 * width - x - 1;
            if (y < 0) y = -y - 1;
            if (y >= height) y = 2 * height - y - 1;
            x = clamp(x, 0, width - 1);
            y = clamp(y, 0, height - 1);
        }
    }
    const auto ptr = (const Type *)(src + y * srcPitch + x * sizeof(Type));
    return (float)ptr[0];
}

#define STAB_PAN_FRAMES 9
typedef struct {
    float2 correction;
    float2 previousStats;
    float2 gainBias;
    float2 history[STAB_PAN_FRAMES];
    int count;
    int next;
    float4 candidate[3];
} StabState;
typedef char StabStateSizeCheck[sizeof(StabState) <= 256 ? 1 : -1];

// 輝度の上下5%を除外して平均と標準偏差を求める。
// 相関面のピーク探索と同じ256スレッドで処理する。
__global__ void stab_prepare(const float2 *luma, const float2 *corr,
                           StabState *state, int first) {
    const int i = threadIdx.x;
    __shared__ unsigned int hist[256];
    __shared__ int peak[256];
    hist[i] = 0;
    __syncthreads();
    int best = i;
    float value = -CUDART_INF_F;
    for (int j = i; j < STAB_FFT_N * STAB_FFT_N; j += 256) {
        if (j % 7 == 0) {
            atomicAdd(&hist[__float2uint_rn(clamp(luma[j].x, 0.0f, 1.0f) * 255.0f)], 1u);
        }
        if (!first && corr[j].x > value) {
            best = j;
            value = corr[j].x;
        }
    }
    peak[i] = best;
    __syncthreads();
    if (i != 0) return;

    const int samples = (STAB_FFT_N * STAB_FFT_N + 6) / 7;
    const int trim = samples / 20;
    int seen = 0;
    float sum = 0.0f, sum2 = 0.0f;
    int pos = 0;
    for (int j = 0; j < 256; j++) {
        const int end = seen + (int)hist[j];
        const int n = max(0, min(end, samples - trim) - max(seen, trim));
        const float v = j / 255.0f;
        sum += n * v;
        sum2 += n * v * v;
        seen = end;
        if (!first) {
            const int p = peak[j];
            if (corr[p].x > corr[pos].x || (corr[p].x == corr[pos].x && p < pos)) pos = p;
        }
    }
    const float mean = sum / (samples - 2 * trim);
    const float dev = sqrtf(fmaxf(0.0f, sum2 / (samples - 2 * trim) - mean * mean));
    if (first) {
        state->count = state->next = 0;
        state->correction = make_float2(0.0f, 0.0f);
    } else {
        const float2 prev = state->previousStats;
        const float gain = prev.y > 0.01f ? dev / prev.y : 1.0f;
        state->gainBias = make_float2(gain, mean - gain * prev.x);
        int x = pos % STAB_FFT_N, y = pos / STAB_FFT_N;
        if (x > STAB_FFT_N / 2) x -= STAB_FFT_N;
        if (y > STAB_FFT_N / 2) y -= STAB_FFT_N;
        state->candidate[0] = state->candidate[1] = make_float4(0, 0, 0, 0);
        state->candidate[2] = make_float4(x, y, 0, (x == 0 && y == 0) ? 1.0f : 0.0f);
    }
    state->previousStats = make_float2(mean, dev);
}

#define STAB_BLOCKS 900
// 各ブロックの勾配行列と残差、信頼度の分子・分母を並列に集計する。
struct StabSum {
    float s0, s1, s2, s3, s4, s5, s6;

    __device__ void operator+=(const StabSum& v) {
        s0 += v.s0;
        s1 += v.s1;
        s2 += v.s2;
        s3 += v.s3;
        s4 += v.s4;
        s5 += v.s5;
        s6 += v.s6;
    }
};

__device__ inline StabSum stab_sum(StabSum *tmp, StabSum val, int i) {
    tmp[i] = val;
    for (int step = blockDim.x / 2; step; step >>= 1) {
        __syncthreads();
        if (i < step) tmp[i] += tmp[i + step];
    }
    return i == 0 ? tmp[0] : StabSum{};
}

// 8×8の外周1ブロックを除く30×30ブロック。候補は微動、原点、相関ピークの順。
__global__ void stab_measure(const float2 *cur, const float2 *prev,
                           const StabState *state, StabSum *sums, int round) {
    const int group = blockIdx.x;
    const int k = group / STAB_BLOCKS, b = group % STAB_BLOCKS;
    const float4 c = state->candidate[k];
    if ((k == 0 && round < 2) || c.w != 0.0f) return;
    const int i = threadIdx.x;
    const int2 origin = make_int2((b % 30 + 1) * 8, (b / 30 + 1) * 8);
    const int2 shift = make_int2(__float2int_rd(-c.x), __float2int_rd(-c.y));
    const int2 start = make_int2(origin.x + shift.x, origin.y + shift.y);
    const bool valid = start.x >= 0 && start.y >= 0 && start.x + 8 < STAB_FFT_N && start.y + 8 < STAB_FFT_N;
    const int p = (origin.y + i / 8) * STAB_FFT_N + origin.x + i % 8;
    const float gx = (cur[p+1].x - cur[p-1].x) * 0.5f;
    const float gy = (cur[p+STAB_FFT_N].x - cur[p-STAB_FFT_N].x) * 0.5f;
    float diff = 0.0f;
    if (valid) {
        const int q = p + shift.y * STAB_FFT_N + shift.x;
        const float2 f = make_float2(-c.x - shift.x, -c.y - shift.y);
        const float a = prev[q].x + (prev[q+1].x - prev[q].x) * f.x;
        const float btm = prev[q+STAB_FFT_N].x + (prev[q+STAB_FFT_N+1].x - prev[q+STAB_FFT_N].x) * f.x;
        const float v = a + (btm - a) * f.y;
        diff = cur[p].x - (v * state->gainBias.x + state->gainBias.y);
    }
    __shared__ StabSum tmp[64];
    StabSum s = stab_sum(tmp, StabSum{gx*gx, gx*gy, gy*gy, gx*diff, gy*diff, 0, 0}, i);
    if (i == 0) {
        const float limit = round == 0 ? 0.5f : round == 1 ? 0.25f : round == 2 ? 0.12f : 0.08f;
        const float detail = s.s0 + s.s2;
        const float weight = 1.0f / (detail + 0.012f);
        const float dist = (s.s3*s.s3 + s.s4*s.s4) / (detail * detail + 1e-12f);
        const float agree = valid ? weight * expf(-0.5f * dist / (limit * limit)) : 0.0f;
        s.s0 *= agree;
        s.s1 *= agree;
        s.s2 *= agree;
        s.s3 *= agree;
        s.s4 *= agree;
        s.s5 = agree * detail;
        s.s6 = weight * detail;
        sums[group] = s;
    }
}

__global__ void stab_refine(StabState *state, const StabSum *sums, int round) {
    const int k = blockIdx.x, i = threadIdx.x;
    float4 c = state->candidate[k];
    if ((k == 0 && round < 2) || c.w != 0.0f) return;
    StabSum s = {};
    for (int j = i; j < STAB_BLOCKS; j += 128) s += sums[k * STAB_BLOCKS + j];
    __shared__ StabSum tmp[128];
    s = stab_sum(tmp, s, i);
    if (i == 0) {
        const float det = s.s0 * s.s2 - s.s1 * s.s1;
        if (det < 1e-6f) {
            c.z = 0.0f;
            c.w = 1.0f;
        } else {
            c.x -= clamp((s.s2*s.s3 - s.s1*s.s4) / det, -1.0f, 1.0f);
            c.y -= clamp((s.s0*s.s4 - s.s1*s.s3) / det, -1.0f, 1.0f);
            c.z = s.s5 / s.s6;
        }
        state->candidate[k] = c;
    }
}

// 画面全体の移動からパン速度を除き、平滑化した位置と現在位置の差を保持する。
__global__ void stab_update(StabState *state, int width, int height,
                          float trust, float damping, float maxShift) {
    float4 best = state->candidate[0];
    for (int i = 1; i < 3; i++) {
        if (state->candidate[i].z > best.z + 0.1f) best = state->candidate[i];
    }
    float2 move = make_float2(0, 0);
    if (best.z < trust) {
        state->count = state->next = 0;
        if (best.z < trust * 0.5f) state->correction = make_float2(0.0f, 0.0f);
    } else {
        const float2 raw = make_float2(best.x * width / STAB_FFT_N, best.y * height / STAB_FFT_N);
        state->history[state->next] = raw;
        state->next = (state->next + 1) % STAB_PAN_FRAMES;
        const int n = min(state->count + 1, STAB_PAN_FRAMES);
        state->count = n;
        if (n >= 3) {
            // 単発の揺れがパン速度に残らないよう各軸の最大・最小を除く。
            float2 sum = make_float2(0, 0), lo = raw, hi = raw;
            for (int i = 0; i < n; i++) {
                const float2 v = state->history[i];
                sum += v;
                lo = make_float2(fminf(lo.x, v.x), fminf(lo.y, v.y));
                hi = make_float2(fmaxf(hi.x, v.x), fmaxf(hi.y, v.y));
            }
            move = raw - (sum - lo - hi) * (1.0f / (n - 2));
            if (fabsf(move.x) > maxShift || fabsf(move.y) > maxShift) {
                move = make_float2(0, 0);
                state->count = state->next = 0;
            }
        }
    }
    const float2 correction = (state->correction - move) * damping;
    state->correction.x = fabsf(correction.x) < 0.1f ? 0.0f : clamp(correction.x, -maxShift, maxShift);
    state->correction.y = fabsf(correction.y) < 0.1f ? 0.0f : clamp(correction.y, -maxShift, maxShift);
}

template<typename Type, int bit_depth>
__global__ void kernel_stab_warp(const uint8_t *src, const int srcPitch, uint8_t *dst, const int dstPitch,
    const int width, const int height, const StabState *state, const float scaleX, const float scaleY, const int borderMode, const int fillValue) {
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= width || oy >= height) return;

    const float shiftX = state->correction.x * scaleX;
    const float shiftY = state->correction.y * scaleY;
    if (shiftX == 0.0f && shiftY == 0.0f) {
        ((Type *)(dst + oy * dstPitch))[ox] = ((const Type *)(src + oy * srcPitch))[ox];
        return;
    }
    const float sxF = (float)ox + 0.5f - shiftX;
    const float syF = (float)oy + 0.5f - shiftY;
    const float sxc = sxF - 0.5f;
    const float syc = syF - 0.5f;
    const int sx0 = (int)floorf(sxc);
    const int sy0 = (int)floorf(syc);
    const float fx = sxc - (float)sx0;
    const float fy = syc - (float)sy0;

    const float v00 = stab_sample<Type>(src, srcPitch, width, height, sx0,     sy0,     borderMode, fillValue);
    const float v10 = stab_sample<Type>(src, srcPitch, width, height, sx0 + 1, sy0,     borderMode, fillValue);
    const float v01 = stab_sample<Type>(src, srcPitch, width, height, sx0,     sy0 + 1, borderMode, fillValue);
    const float v11 = stab_sample<Type>(src, srcPitch, width, height, sx0 + 1, sy0 + 1, borderMode, fillValue);
    const float v = v00 * (1.0f - fx) * (1.0f - fy)
        + v10 * fx * (1.0f - fy)
        + v01 * (1.0f - fx) * fy
        + v11 * fx * fy;
    static const int max_val = (1 << bit_depth) - 1;
    auto dstPix = (Type *)(dst + oy * dstPitch + ox * sizeof(Type));
    dstPix[0] = (Type)clamp((int)(v + 0.5f), 0, max_val);
}

template<typename Type, int bit_depth>
static RGY_ERR stab_downsample_y(const RGYFrameInfo *pInputFrame, CUMemBuf *srcReal, cudaStream_t stream) {
    const auto planeY = getPlane(pInputFrame, RGY_PLANE_Y);
    dim3 block(32, 8);
    dim3 grid(divCeil(STAB_FFT_N, block.x), divCeil(STAB_FFT_N, block.y));
    kernel_stab_luma_downsample<Type, bit_depth><<<grid, block, 0, stream>>>(planeY.ptr[0], planeY.pitch[0],
        planeY.width, planeY.height, (float2 *)srcReal->ptr);
    auto cudaerr = cudaGetLastError();
    return (cudaerr == cudaSuccess) ? RGY_ERR_NONE : err_to_rgy(cudaerr);
}

static RGY_ERR stab_downsample(const RGYFrameInfo *pInputFrame, CUMemBuf *srcReal, cudaStream_t stream) {
    if (RGY_CSP_BIT_DEPTH[pInputFrame->csp] > 8) {
        return stab_downsample_y<uint16_t, 16>(pInputFrame, srcReal, stream);
    }
    return stab_downsample_y<uint8_t, 8>(pInputFrame, srcReal, stream);
}

static RGY_ERR stab_fft_1d(CUMemBuf *input, CUMemBuf *output, const int stride, const float direction, cudaStream_t stream) {
    kernel_stab_fft_1d<<<STAB_FFT_N, STAB_FFT_N / 2, 0, stream>>>((const float2 *)input->ptr, (float2 *)output->ptr, stride, direction);
    auto cudaerr = cudaGetLastError();
    return (cudaerr == cudaSuccess) ? RGY_ERR_NONE : err_to_rgy(cudaerr);
}

static RGY_ERR stab_cross(CUMemBuf *cur, CUMemBuf *prev, CUMemBuf *out, cudaStream_t stream) {
    const int total = STAB_FFT_N * STAB_FFT_N;
    const int block = 256;
    const int grid = divCeil(total, block);
    kernel_stab_cross_spectrum<<<grid, block, 0, stream>>>((const float2 *)cur->ptr, (const float2 *)prev->ptr, (float2 *)out->ptr, total);
    auto cudaerr = cudaGetLastError();
    return (cudaerr == cudaSuccess) ? RGY_ERR_NONE : err_to_rgy(cudaerr);
}

template<typename Type, int bit_depth>
static RGY_ERR stab_warp_plane(RGYFrameInfo *pOut, const RGYFrameInfo *pInputFrame, RGY_PLANE plane,
    const StabState *state, float scaleX, float scaleY, int border, int fillValue, cudaStream_t stream) {
    const auto src = getPlane(pInputFrame, plane);
    auto dst = getPlane(pOut, plane);
    dim3 block(32, 8);
    dim3 grid(divCeil(src.width, block.x), divCeil(src.height, block.y));
    kernel_stab_warp<Type, bit_depth><<<grid, block, 0, stream>>>(src.ptr[0], src.pitch[0],
        dst.ptr[0], dst.pitch[0], src.width, src.height, state, scaleX, scaleY, border, fillValue);
    auto cudaerr = cudaGetLastError();
    return (cudaerr == cudaSuccess) ? RGY_ERR_NONE : err_to_rgy(cudaerr);
}

static RGY_ERR stab_warp_frame(RGYFrameInfo *pOut, const RGYFrameInfo *pInputFrame, const VppStab& prm,
    const StabState *state, cudaStream_t stream) {
    const int planes = std::min<int>(RGY_CSP_PLANES[pInputFrame->csp], RGY_CSP_PLANES[rgy_csp_no_alpha(pInputFrame->csp)]);
    const int bitDepth = RGY_CSP_BIT_DEPTH[pInputFrame->csp];
    const auto pY = getPlane(pInputFrame, RGY_PLANE_Y);
    int subX = 1, subY = 1;
    if (planes >= 2) {
        const auto pU = getPlane(pInputFrame, RGY_PLANE_U);
        if (pU.width > 0) subX = std::max(1, pY.width / pU.width);
        if (pU.height > 0) subY = std::max(1, pY.height / pU.height);
    }
    const int chromaFill = 1 << (bitDepth - 1);
    for (int i = 0; i < planes; i++) {
        const float scaleX = prm.strength / (i == 0 ? 1 : subX);
        const float scaleY = prm.strength / (i == 0 ? 1 : subY);
        const int fillValue = (i == 0) ? 0 : chromaFill;
        RGY_ERR sts = RGY_ERR_NONE;
        if (bitDepth > 8) {
            sts = stab_warp_plane<uint16_t, 16>(pOut, pInputFrame, (RGY_PLANE)i, state, scaleX, scaleY, prm.border, fillValue, stream);
        } else {
            sts = stab_warp_plane<uint8_t, 8>(pOut, pInputFrame, (RGY_PLANE)i, state, scaleX, scaleY, prm.border, fillValue, stream);
        }
        if (sts != RGY_ERR_NONE) return sts;
    }
    return copyPlaneAlphaAsync(pOut, pInputFrame, stream);
}

NVEncFilterStab::NVEncFilterStab() :
    m_srcReal(),
    m_curFreq(),
    m_prevFreq(),
    m_corrFreq(),
    m_corrReal(),
    m_prevReal(),
    m_sums(),
    m_state(),
    m_havePrev(false) {
    m_name = _T("stab");
}

NVEncFilterStab::~NVEncFilterStab() {
    close();
}

RGY_ERR NVEncFilterStab::checkParam(const std::shared_ptr<NVEncFilterParamStab> prm) {
    if (prm->frameOut.height <= 0 || prm->frameOut.width <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    prm->stab.strength = clamp(prm->stab.strength, 0.0f, 1.0f);
    prm->stab.damping = clamp(prm->stab.damping, 0.0f, 1.0f);
    prm->stab.trust_threshold = clamp(prm->stab.trust_threshold, 0.0f, 1.0f);
    prm->stab.max_shift = clamp(prm->stab.max_shift, 1.0f, 256.0f);
    if (prm->stab.border < VPP_STAB_BORDER_BLACK || prm->stab.border > VPP_STAB_BORDER_MIRROR) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid border mode: %d.\n"), prm->stab.border);
        return RGY_ERR_INVALID_PARAM;
    }
    const auto csp = prm->frameIn.csp;
    const auto dataType = RGY_CSP_DATA_TYPE[csp];
    if (dataType != RGY_DATA_TYPE_U8 && dataType != RGY_DATA_TYPE_U16) {
        AddMessage(RGY_LOG_ERROR, _T("stab requires 8-16bit integer input.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterStab::allocWorkBuf(std::unique_ptr<CUMemBuf>& buf, size_t bytes, const TCHAR *label) {
    if (!buf || buf->nSize != bytes) {
        buf = std::make_unique<CUMemBuf>(bytes);
        const auto sts = buf->alloc();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("stab: failed to allocate %s buffer (%zu bytes): %s.\n"), label, bytes, get_err_mes(sts));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterStab::init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamStab>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    auto sts = checkParam(prm);
    if (sts != RGY_ERR_NONE) return sts;

    prm->frameOut.picstruct = prm->frameIn.picstruct;
    sts = AllocFrameBuf(prm->frameOut, 1);
    if (sts != RGY_ERR_NONE) return RGY_ERR_MEMORY_ALLOC;
    for (int i = 0; i < RGY_CSP_PLANES[prm->frameOut.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }

    const size_t fftBytes = (size_t)STAB_FFT_N * (size_t)STAB_FFT_N * sizeof(float2);
    if ((sts = allocWorkBuf(m_srcReal,  fftBytes, _T("srcReal")))  != RGY_ERR_NONE) return sts;
    if ((sts = allocWorkBuf(m_curFreq,  fftBytes, _T("curFreq")))  != RGY_ERR_NONE) return sts;
    if ((sts = allocWorkBuf(m_prevFreq, fftBytes, _T("prevFreq"))) != RGY_ERR_NONE) return sts;
    if ((sts = allocWorkBuf(m_corrFreq, fftBytes, _T("corrFreq"))) != RGY_ERR_NONE) return sts;
    if ((sts = allocWorkBuf(m_corrReal, fftBytes, _T("corrReal"))) != RGY_ERR_NONE) return sts;
    if ((sts = allocWorkBuf(m_prevReal, fftBytes, _T("prevReal"))) != RGY_ERR_NONE) return sts;
    if ((sts = allocWorkBuf(m_sums, 3 * STAB_BLOCKS * sizeof(StabSum), _T("sums"))) != RGY_ERR_NONE) return sts;
    if ((sts = allocWorkBuf(m_state, sizeof(StabState), _T("state"))) != RGY_ERR_NONE) return sts;
    m_havePrev = false;

    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

tstring NVEncFilterParamStab::print() const {
    return stab.print();
}

RGY_ERR NVEncFilterStab::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) {
    RGY_ERR sts = RGY_ERR_NONE;
    if (pInputFrame->ptr[0] == nullptr) return sts;

    *pOutputFrameNum = 1;
    if (ppOutputFrames[0] == nullptr) {
        auto pOutFrame = m_frameBuf[m_nFrameIdx].get();
        ppOutputFrames[0] = &pOutFrame->frame;
        m_nFrameIdx = (m_nFrameIdx + 1) % m_frameBuf.size();
    }
    ppOutputFrames[0]->picstruct = pInputFrame->picstruct;
    if (getCudaMemcpyKind(pInputFrame->mem_type, ppOutputFrames[0]->mem_type) != cudaMemcpyDeviceToDevice) return RGY_ERR_INVALID_PARAM;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamStab>(m_param);
    if (!prm) return RGY_ERR_INVALID_PARAM;

    if ((sts = stab_downsample(pInputFrame, m_srcReal.get(), stream)) != RGY_ERR_NONE) return sts;
    if ((sts = stab_fft_1d(m_srcReal.get(), m_curFreq.get(), 1, +1.0f, stream)) != RGY_ERR_NONE) return sts;
    if ((sts = stab_fft_1d(m_curFreq.get(), m_curFreq.get(), STAB_FFT_N, +1.0f, stream)) != RGY_ERR_NONE) return sts;

    if (m_havePrev) {
        if ((sts = stab_cross(m_curFreq.get(), m_prevFreq.get(), m_corrFreq.get(), stream)) != RGY_ERR_NONE) return sts;
        if ((sts = stab_fft_1d(m_corrFreq.get(), m_corrReal.get(), 1, -1.0f, stream)) != RGY_ERR_NONE) return sts;
        if ((sts = stab_fft_1d(m_corrReal.get(), m_corrReal.get(), STAB_FFT_N, -1.0f, stream)) != RGY_ERR_NONE) return sts;
    }
    auto state = (StabState *)m_state->ptr;
    auto sums = (StabSum *)m_sums->ptr;
    stab_prepare<<<1, 256, 0, stream>>>((const float2 *)m_srcReal->ptr, (const float2 *)m_corrReal->ptr, state, !m_havePrev);
    if ((sts = err_to_rgy(cudaGetLastError())) != RGY_ERR_NONE) return sts;
    if (m_havePrev) {
        for (int round = 0; round < 5; round++) {
            stab_measure<<<3 * STAB_BLOCKS, 64, 0, stream>>>((const float2 *)m_srcReal->ptr, (const float2 *)m_prevReal->ptr, state, sums, round);
            if ((sts = err_to_rgy(cudaGetLastError())) != RGY_ERR_NONE) return sts;
            stab_refine<<<3, 128, 0, stream>>>(state, sums, round);
            if ((sts = err_to_rgy(cudaGetLastError())) != RGY_ERR_NONE) return sts;
        }
        stab_update<<<1, 1, 0, stream>>>(state, prm->frameOut.width, prm->frameOut.height,
            prm->stab.trust_threshold, prm->stab.damping, prm->stab.max_shift);
        if ((sts = err_to_rgy(cudaGetLastError())) != RGY_ERR_NONE) return sts;
        sts = stab_warp_frame(ppOutputFrames[0], pInputFrame, prm->stab, state, stream);
    } else {
        sts = copyFrameAsync(ppOutputFrames[0], pInputFrame, stream);
    }
    if (sts != RGY_ERR_NONE) return sts;

    std::swap(m_curFreq, m_prevFreq);
    std::swap(m_srcReal, m_prevReal);
    m_havePrev = true;

    ppOutputFrames[0]->timestamp = pInputFrame->timestamp;
    ppOutputFrames[0]->duration = pInputFrame->duration;
    ppOutputFrames[0]->inputFrameId = pInputFrame->inputFrameId;
    ppOutputFrames[0]->picstruct = pInputFrame->picstruct;
    ppOutputFrames[0]->flags = pInputFrame->flags;
    return RGY_ERR_NONE;
}

void NVEncFilterStab::close() {
    m_srcReal.reset();
    m_curFreq.reset();
    m_prevFreq.reset();
    m_corrFreq.reset();
    m_corrReal.reset();
    m_prevReal.reset();
    m_sums.reset();
    m_state.reset();
    m_havePrev = false;
    m_frameBuf.clear();
}
