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

#pragma once

#include <cstdint>
#include "rgy_def.h"
#include "rgy_err.h"
#include "rgy_frame_info.h"

struct RGYParamCommon;
class RGYLog;

constexpr int RGY_HDR10PLUS_GEN_HIST_BINS = 8192;
constexpr int RGY_HDR10PLUS_GEN_EOTF_LUT_SIZE = 8192;

double rgy_hdr10plus_gen_pq_to_linear(double pq);
RGY_ERR rgy_hdr10plus_gen_check(const RGYParamCommon &prm, RGY_CODEC codec, RGYLog &log);
RGY_ERR rgy_hdr10plus_gen_attach(RGYFrameInfo &frame, const float maxPQ[3], double sumLinear,
    const uint32_t hist[RGY_HDR10PLUS_GEN_HIST_BINS]);
