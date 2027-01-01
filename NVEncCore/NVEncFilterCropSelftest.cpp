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

// --check-cropcsp のCUDA版。CPU(convert_csp)とGPU(NVEncFilterCspCrop)のcrop・色変換結果を比較する。
// 入力生成・CPU変換・比較・ケース列挙はrgy_filter_crop_selftest_common側。

#include <array>
#include <memory>
#include <vector>
#include "rgy_filter_crop_selftest.h"
#include "rgy_filter_crop_selftest_common.h"
#include "NVEncFilter.h"
#include "rgy_log.h"

namespace {

using namespace rgy_cropcsp_selftest;

struct CUMemDeleter {
    void operator()(uint8_t *ptr) const { cudaFree(ptr); }
};

// 自己診断用のGPUフレーム。CUFrameBufは行幅を画素数×成分バイト数で求め、packed形式やNV24の行幅に
// 足りない場合があるので、共通部のLayoutの行幅を使って面ごとに自前で確保する。
struct DevFrame {
    RGYFrameInfo info;
    Layout layout;
    std::array<std::unique_ptr<uint8_t, CUMemDeleter>, RGY_MAX_PLANES> planes;

    // 全体(pitch内の余白と面の後ろのGUARD_ROWS行を含む)をGUARD_VALUEで埋めて確保する。
    // unevenPitchの場合は面のpitchを取り違えるカーネルを検出するため、面ごとにpitchを変える。
    RGY_ERR alloc(const RGY_CSP csp, const int width, const int height, const Layout& frameLayout, const bool unevenPitch, cudaStream_t stream) {
        info = RGYFrameInfo(width, height, csp, RGY_CSP_BIT_DEPTH[csp], RGY_PICSTRUCT_FRAME, RGY_MEM_TYPE_GPU);
        layout = frameLayout;
        for (int i = 0; i < layout.planes; i++) {
            // cudaMallocPitchと同程度のアライメントにする。
            const int pitch = ALIGN(layout.rowBytes[i], 512) + (unevenPitch ? 256 * i : 0);
            const size_t size = (size_t)pitch * (layout.height[i] + GUARD_ROWS);
            uint8_t *ptr = nullptr;
            auto err = err_to_rgy(cudaMalloc(&ptr, size));
            if (err != RGY_ERR_NONE) return err;
            planes[i].reset(ptr);
            info.ptr[i] = ptr;
            info.pitch[i] = pitch;
            err = err_to_rgy(cudaMemsetAsync(ptr, GUARD_VALUE, size, stream));
            if (err != RGY_ERR_NONE) return err;
        }
        // 後続の転送とフィルタも同じストリームに投入するため、ここでは待たない。
        return RGY_ERR_NONE;
    }
};

// 読み戻し先のpitchが一致する場合は余白を含めて面ごとに一括転送する。
static RGY_ERR transferFrame(const DevFrame& dev, const HostFrame& host, const bool upload, cudaStream_t stream) {
    for (int i = 0; i < host.layout.planes; i++) {
        cudaError_t err;
        if (!upload && dev.info.pitch[i] == host.info.pitch[i]) {
            err = cudaMemcpyAsync(host.info.ptr[i], dev.info.ptr[i], (size_t)dev.info.pitch[i] * host.layout.height[i],
                cudaMemcpyDeviceToHost, stream);
        } else if (upload) {
            err = cudaMemcpy2DAsync(dev.info.ptr[i], dev.info.pitch[i], host.info.ptr[i], host.info.pitch[i],
                host.layout.rowBytes[i], host.layout.height[i], cudaMemcpyHostToDevice, stream);
        } else {
            err = cudaMemcpy2DAsync(host.info.ptr[i], host.info.pitch[i], dev.info.ptr[i], dev.info.pitch[i],
                host.layout.rowBytes[i], host.layout.height[i], cudaMemcpyDeviceToHost, stream);
        }
        if (err != cudaSuccess) {
            cudaStreamSynchronize(stream); // 投入済みの転送が終わる前にhost側を解放しないようにする
            return err_to_rgy(err);
        }
    }
    return err_to_rgy(cudaStreamSynchronize(stream));
}

class CropCspBackendCUDA : public CropCspBackend {
public:
    virtual ~CropCspBackendCUDA() {
        m_filter.reset();
        m_dev.reset();
        m_dst.reset();
        if (m_stream) {
            cudaStreamDestroy(m_stream);
            m_stream = nullptr;
        }
    }

    virtual const TCHAR *apiName() const override { return _T("CUDA"); }

    // CUDA版のカーネル選択はST240Mを持たず、指定してもBT.601で変換するので比較しない。
    virtual bool matrixSupported(const CspMatrix matrix) const override { return matrix != RGY_MATRIX_ST240_M; }
    // integerの入力と出力でfull rangeを反映するのは、RGB32と420の間の変換だけ。
    virtual bool fullRangeSupported(const RGY_CSP from, const RGY_CSP to) const override {
        return (from == RGY_CSP_RGB32 && RGY_CSP_CHROMA_FORMAT[to] == RGY_CHROMAFMT_YUV420)
            || (RGY_CSP_CHROMA_FORMAT[from] == RGY_CHROMAFMT_YUV420 && to == RGY_CSP_RGB32);
    }

    // 先頭のCUDAデバイスを使う。
    virtual bool init(const bool verbose) override {
        // 未対応の組み合わせはフィルタがエラーを出力するので、分類結果と重複しないようverbose時だけ表示する。
        m_filterLog = std::make_shared<RGYLog>(nullptr, verbose ? RGY_LOG_WARN : RGY_LOG_QUIET);
        auto err = cudaSetDevice(0);
        cudaDeviceProp prop = {};
        if (err == cudaSuccess) err = cudaGetDeviceProperties(&prop, 0);
        if (err == cudaSuccess) err = cudaStreamCreateWithFlags(&m_stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            _ftprintf(stderr, _T("CUDAエラー: %s\n"), get_err_mes(err_to_rgy(err)));
            return false;
        }
        _ftprintf(stderr, _T("CUDAデバイス: %s\n"), char_to_tstring(prop.name).c_str());
        return true;
    }

    virtual RGY_ERR roundTrip(const HostFrame& input, HostFrame& output, [[maybe_unused]] const bool image) override {
        DevFrame dev;
        auto err = dev.alloc(input.info.csp, input.info.width, input.info.height, input.layout, false, m_stream);
        if (err == RGY_ERR_NONE) err = transferFrame(dev, input, true, m_stream);
        if (err == RGY_ERR_NONE) err = transferFrame(dev, output, false, m_stream);
        return err;
    }

    virtual RGY_ERR setInput(const HostFrame& input, const bool unevenPitch, tstring& mes) override {
        m_dev.reset();
        auto dev = std::make_unique<DevFrame>();
        auto err = dev->alloc(input.info.csp, input.info.width, input.info.height, input.layout, unevenPitch, m_stream);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" GPUバッファの確保に失敗: %s"), get_err_mes(err));
            return err;
        }
        err = transferFrame(*dev, input, true, m_stream);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" H2D: %s"), get_err_mes(err));
            return err;
        }
        m_dev = std::move(dev);
        return RGY_ERR_NONE;
    }

    virtual RGY_ERR allocOutput(const RGY_CSP csp, const int width, const int height, const Layout& layout, const bool unevenPitch, tstring& mes) override {
        m_filter.reset();
        m_dst = std::make_unique<DevFrame>();
        const auto err = m_dst->alloc(csp, width, height, layout, unevenPitch, m_stream);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" GPUバッファの確保に失敗: %s"), get_err_mes(err));
        }
        return err;
    }

    virtual RGY_ERR runFilter(const RGY_CSP csp, const sInputCrop& crop, const int interlace, [[maybe_unused]] const MemMode mem, const ColorSpec& color, FilterStage& stage, tstring& mes) override {
        stage = FilterStage::Other;
        if (m_broken) {
            mes = _T(" 以前のケースの不正アクセスでCUDAが使えないため未実行");
            return RGY_ERR_UNKNOWN;
        }
        RGYFrameInfo srcFrame = m_dev->info;
        srcFrame.picstruct = interlace ? RGY_PICSTRUCT_FRAME_TFF : RGY_PICSTRUCT_FRAME;

        cudaGetLastError(); // 前のケースの起動エラーを持ち越さない
        m_filter = std::make_unique<NVEncFilterCspCrop>();
        auto param = std::make_shared<NVEncFilterParamCrop>();
        param->frameIn = srcFrame;
        param->frameOut = srcFrame;
        param->frameOut.csp = csp;
        param->frameOut.bitdepth = RGY_CSP_BIT_DEPTH[csp];
        param->crop = crop;
        param->matrix = color.matrix;
        param->colorrange = color.range;
        param->bOutOverwrite = false;
        stage = FilterStage::Init;
        auto err = m_filter->init(param, m_filterLog);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        // 範囲外への書き込みを調べるため、フィルタ内部のバッファではなく番兵付きのバッファへ出力させる。
        RGYFrameInfo dstFrame = m_dst->info;
        RGYFrameInfo *outputs[1] = { &dstFrame };
        int outputNum = 0;
        stage = FilterStage::Run;
        err = m_filter->filter(&srcFrame, outputs, &outputNum, m_stream);
        // 失敗した場合も、投入済みのカーネルの完了を待ってからバッファを解放する。
        const auto errSync = err_to_rgy(cudaStreamSynchronize(m_stream));
        if (err == RGY_ERR_NONE) err = errSync;
        if (err != RGY_ERR_NONE) {
            checkBroken(csp);
            return err;
        }
        stage = FilterStage::Other;
        const int outWidth = srcFrame.width - crop.e.left - crop.e.right;
        const int outHeight = srcFrame.height - crop.e.up - crop.e.bottom;
        if (outputNum != 1 || outputs[0] != &dstFrame || dstFrame.width != outWidth || dstFrame.height != outHeight || dstFrame.csp != csp) {
            mes = _T(" フィルタの出力仕様が想定と異なる");
            return RGY_ERR_UNKNOWN;
        }
        return RGY_ERR_NONE;
    }

    virtual const int *downloadPitch() const override {
        return m_dst->info.pitch;
    }

    virtual RGY_ERR download(HostFrame& host) override {
        return transferFrame(*m_dst, host, false, m_stream);
    }

    // 有効な高さより後ろの番兵が残っているかを調べる。pitch内の余白はGPUが書いてよいので対象にしない。
    virtual RGY_ERR checkOutputGuard(bool& ok, tstring& mes) override {
        ok = true;
        for (int i = 0; i < m_dst->layout.planes; i++) {
            const int pitch = m_dst->info.pitch[i];
            const int height = m_dst->layout.height[i];
            std::vector<uint8_t> tail((size_t)pitch * GUARD_ROWS);
            auto err = cudaMemcpyAsync(tail.data(), m_dst->info.ptr[i] + (size_t)pitch * height, tail.size(), cudaMemcpyDeviceToHost, m_stream);
            if (err == cudaSuccess) err = cudaStreamSynchronize(m_stream);
            if (err != cudaSuccess) return err_to_rgy(err);
            if (!checkGuardTail(tail, i, pitch, height, mes)) ok = false;
        }
        return RGY_ERR_NONE;
    }

private:
    // カーネルの不正アクセス等はコンテキストに残り続け、以降のケースがすべてERRになる。
    // 集計を読み違えないよう、最初に発生した条件を表示する。
    void checkBroken(const RGY_CSP csp) {
        cudaGetLastError();
        const auto err = cudaDeviceSynchronize();
        if (err == cudaSuccess) return;
        m_broken = true;
        _ftprintf(stderr, _T("CUDAが継続不能: %s -> %s %dx%d の実行後 (%s)。以降の結果は無効です。\n"), RGY_CSP_NAMES[m_dev->info.csp], RGY_CSP_NAMES[csp],
            m_dev->info.width, m_dev->info.height, get_err_mes(err_to_rgy(err)));
    }

    std::shared_ptr<RGYLog> m_filterLog;
    bool m_broken = false;
    cudaStream_t m_stream = nullptr;
    std::unique_ptr<DevFrame> m_dev; // setInputで転送済みの入力
    std::unique_ptr<DevFrame> m_dst; // 番兵付きの出力
    std::unique_ptr<NVEncFilterCspCrop> m_filter;
};

} // namespace

int rgy_cropcsp_selftest_run(const tstring& options) {
    CropCspBackendCUDA backend;
    return rgy_cropcsp_selftest::run(options, backend);
}
