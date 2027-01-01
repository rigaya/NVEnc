// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc/VCEEnc/rkmppenc by rigaya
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

// --check-cropcsp のうち、GPU API(OpenCL/CUDA)に依存しない共通部。
// GPU側の処理はCropCspBackendを実装して渡す。APIのヘッダや型はここに持ち込まないこと。

#include <array>
#include <cstdint>
#include <memory>
#include <vector>
#include "rgy_version.h"
#include "rgy_def.h"
#include "rgy_tchar.h"
#include "rgy_util.h"
#include "rgy_err.h"
#include "rgy_osdep.h"
#include "convert_csp.h"
#include "rgy_frame_info.h"

namespace rgy_cropcsp_selftest {

// 成分1つ分の格納位置。入力生成と比較で同じ定義を使う。
struct Component {
    int plane;             // 物理的な面番号(RGYFrameInfo::ptrの添字)
    const TCHAR *name;
    int offset, step;      // 行内のバイト位置と画素間隔
    int bytes;             // 読み書きの単位(1,2,4)
    int shift, bits;       // 有効ビット。差はこの単位で求める
    int padShift, padBits; // この成分が占めるビット。有効ビット以外の差は別に報告する
    int width, height;
    bool unused;           // 成分全体が未使用(packed YUVのA)
    bool packedAlpha;      // packed RGBの4番目。入力にアルファがなければ未使用
};

struct Layout {
    int planes = 0;
    std::array<int, RGY_MAX_PLANES> rowBytes = {};
    std::array<int, RGY_MAX_PLANES> height = {};
    std::vector<Component> comps;
};

// 形式の分類。imageで扱える形式の判定にも使う。
bool isPacked(const RGY_CSP csp);
bool isSemiPlanar(const RGY_CSP csp);

static constexpr uint8_t GUARD_VALUE = 0xcd;
static constexpr int GUARD_ROWS = 4;         // 面の後ろに置く番兵の行数

struct AlignedDeleter {
    void operator()(uint8_t *ptr) const { _aligned_free(ptr); }
};

// CPUメモリ上のフレーム。pitchは行幅より大きくし、SIMD版の行末アクセス用の余白を持たせる。
// gapRowsが0の場合は面を隙間なく並べる。convert_cspの一部(UYVY→NV12等)はdst[1]を使わず、
// Y面の直後(pitch×高さの位置)に色差面があるものとして書き込むため。
struct HostFrame {
    RGYFrameInfo info;
    Layout layout;
    std::unique_ptr<uint8_t, AlignedDeleter> buf;
    size_t bufSize = 0;
    size_t capacity = 0;

    bool alloc(const RGY_CSP csp, const int width, const int height, const uint8_t fill, const int gapRows = 0, const int *pitch = nullptr);
    // 番兵で埋めて確保した出力について、有効な行幅の外が書き換えられていないかを調べる。
    bool checkGuard(tstring& mes) const;
    uint32_t read(const Component& c, const int x, const int y) const;
    void write(const Component& c, const int x, const int y, const uint32_t value);
};

struct Size {
    int width, height;
};

// GPU側の入力と出力のメモリ種別。imageはQSVのinteropと同じ正規化image。
enum class MemMode { BUF_BUF, IMG_BUF, BUF_IMG, IMG_IMG, COUNT };
inline bool imageInput(const MemMode mem) { return mem == MemMode::IMG_BUF || mem == MemMode::IMG_IMG; }
inline bool imageOutput(const MemMode mem) { return mem == MemMode::BUF_IMG || mem == MemMode::IMG_IMG; }

// 420⇔RGBの行列変換に使う係数とrange。他の組の変換には影響しない。
struct ColorSpec {
    CspMatrix matrix = RGY_MATRIX_ST170_M;
    CspColorRange range = RGY_COLORRANGE_LIMITED;
};

// runFilterが失敗した段階。フィルタが断った(未対応)のか、実行に失敗したのかの分類に使う。
enum class FilterStage {
    Other, // 準備・出力仕様の確認など。失敗は常にERR。mesは実装側で入れる
    Init,  // フィルタのinit
    Run,   // フィルタの実行(投入済みの処理の完了待ちは実装側で行う)
};

// GPU側の実装。1ケースは setInput(入力が変わるときだけ) → allocOutput → runFilter → download → checkOutputGuard の順に呼ぶ。
class CropCspBackend {
public:
    virtual ~CropCspBackend() {}

    // ---- 対応範囲の問い合わせ (initより前に呼ばれる) ----
    virtual const TCHAR *apiName() const = 0; // 初期化失敗の表示用
    // GPUの入力になりうる形式。往復検査の対象。
    virtual std::vector<RGY_CSP> inputCsps() const;
    // 入出力にimage(テクスチャ)を使うmemの組を比較するか。falseならbuffer→bufferのみ回す。
    virtual bool hasImage() const { return false; }
    // cspをimageで比較できるか(hasImageがtrueの場合のみ呼ばれる)。
    virtual bool imageSupported([[maybe_unused]] const RGY_CSP csp) const { return false; }
    // 420⇔RGBでmatrixの係数を使えるか。falseの行列は比較しない。
    virtual bool matrixSupported([[maybe_unused]] const CspMatrix matrix) const { return true; }
    // 420⇔RGBのfrom→toがfull rangeの指定を反映するか。falseの組はlimitedだけを比較する。
    virtual bool fullRangeSupported([[maybe_unused]] const RGY_CSP from, [[maybe_unused]] const RGY_CSP to) const { return false; }

    // ---- 実行 ----
    // デバイスを初期化し、使用するデバイス名を表示する。
    virtual bool init(const bool verbose) = 0;
    // 往復検査。inputを転送し、(imageならimageを経由して)outputへ読み戻す。
    virtual RGY_ERR roundTrip(const HostFrame& input, HostFrame& output, const bool image) = 0;
    // inputを転送して保持する。以降のrunFilterはこれを入力にする。unevenPitchなら面ごとにpitchを変える。
    // 行幅を確保できない形式はRGY_ERR_UNSUPPORTED。
    virtual RGY_ERR setInput(const HostFrame& input, const bool unevenPitch, tstring& mes) = 0;
    // 出力を確保し、全体(余白と面の後ろのGUARD_ROWS行を含む)をGUARD_VALUEで埋める。
    // 埋めておくことで、範囲外書き込みと未書き込みの両方を検出できる。layoutは出力の有効な行幅。
    // 行幅を確保できない形式はRGY_ERR_UNSUPPORTED。
    virtual RGY_ERR allocOutput(const RGY_CSP csp, const int width, const int height, const Layout& layout, const bool unevenPitch, tstring& mes) = 0;
    // 保持している入力からallocOutputした出力へフィルタを実行する。stageは失敗した段階を返す。
    virtual RGY_ERR runFilter(const RGY_CSP csp, const sInputCrop& crop, const int interlace, const MemMode mem, const ColorSpec& color, FilterStage& stage, tstring& mes) = 0;
    // 面を一括転送できる場合は読み戻し先のpitchを指定する。
    virtual const int *downloadPitch() const { return nullptr; }
    // 出力を同期してhost(allocOutputと同じ形式・サイズ)へ読み戻す。
    virtual RGY_ERR download(HostFrame& host) = 0;
    // 出力の面の後ろの番兵が残っているかを調べる。pitch内の余白はGPUが書いてよいので対象にしない。
    virtual RGY_ERR checkOutputGuard(bool& ok, tstring& mes) = 0;
};

// 面の後ろの番兵(height行目以降)を読み出したtailを調べ、書き換えがあればmesに位置を追記してfalseを返す。
bool checkGuardTail(const std::vector<uint8_t>& tail, const int plane, const int pitch, const int height, tstring& mes);

// オプションを解析し、全ケースを実行して結果を表示する。戻り値は成功=1、不一致あり・実行不能=-1。
int run(const tstring& options, CropCspBackend& backend);

} // namespace rgy_cropcsp_selftest
