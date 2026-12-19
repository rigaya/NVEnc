// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc by rigaya
// -----------------------------------------------------------------------------------------
// The MIT License
//
// Copyright (c) 2011-2016 rigaya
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

#include <set>
#include <iostream>
#include <iomanip>
#include "rgy_util.h"
#include "rgy_filesystem.h"
#include "rgy_version.h"
#if !CLFILTERS_AUF
#include "rgy_avutil.h"
#endif
#include "rgy_prm.h"
#include "rgy_err.h"
#include "rgy_perf_monitor.h"
#include "rgy_ini.h"
#if ENABLE_VPP_FILTER_AFS
#include "afs_stg.h"
#endif

const CX_DESC list_vpp_deint_csp[] = {
    { _T("input"),  (int)VppDeintCsp::Input  },
    { _T("output"), (int)VppDeintCsp::Output },
    { NULL, 0 }
};

static const auto VPPTYPE_TO_STR = make_array<std::pair<VppType, tstring>>(
    std::make_pair(VppType::VPP_NONE,                _T("none")),
#if ENCODER_QSV
    std::make_pair(VppType::MFX_COLORSPACE,          _T("mfx_colorspace")),
    std::make_pair(VppType::MFX_CROP,                _T("mfx_crop")),
    std::make_pair(VppType::MFX_ROTATE,              _T("mfx_rotate")),
    std::make_pair(VppType::MFX_MIRROR,              _T("mfx_mirror")),
    std::make_pair(VppType::MFX_DEINTERLACE,         _T("mfx_deinterlace")),
    std::make_pair(VppType::MFX_IMAGE_STABILIZATION, _T("mfx_image_stab")),
    std::make_pair(VppType::MFX_MCTF,                _T("mfx_mctf")),
    std::make_pair(VppType::MFX_DENOISE,             _T("mfx_denoise")),
    std::make_pair(VppType::MFX_RESIZE,              _T("mfx_resize")),
    std::make_pair(VppType::MFX_DETAIL_ENHANCE,      _T("mfx_detail_enhance")),
    std::make_pair(VppType::MFX_FPS_CONV,            _T("mfx_fps_conv")),
    std::make_pair(VppType::MFX_PERC_ENC_PREFILTER,  _T("mfx_perc_enc_prefilter")),
    std::make_pair(VppType::MFX_COPY,                _T("mfx_copy")),
#endif //#if ENCODER_QSV
#if ENCODER_NVENC || CLFILTERS_AUF
    std::make_pair(VppType::NVVFX_DENOISE,            _T("nvvfx_denoise")),
    std::make_pair(VppType::NVVFX_FRAME_GENERATION,   _T("nvvfx_framegen")),
#endif
#if ENCODER_NVENC || CLFILTERS_AUF
    std::make_pair(VppType::NGX_TRUEHDR,              _T("ngx_truehdr")),
#endif
#if ENCODER_VCEENC
    std::make_pair(VppType::AMF_CONVERTER,           _T("amf_perc_enc_prefilter")),
    std::make_pair(VppType::AMF_PREPROCESS,          _T("amf_preprocess")),
    std::make_pair(VppType::AMF_RESIZE,              _T("amf_resize")),
    std::make_pair(VppType::AMF_VQENHANCE,           _T("amf_vqenhance")),
#endif //#if ENCODER_VCEENC
#if ENCODER_MPP
    std::make_pair(VppType::IEP_DEINTERLACE,         _T("iep_deinterlace")),
    std::make_pair(VppType::RGA_CROP,                _T("rga_crop")),
    std::make_pair(VppType::RGA_CSPCONV,             _T("rga_cspconv")),
    std::make_pair(VppType::RGA_RESIZE,              _T("rga_resize")),
#endif //#if ENCODER_VCEENC
    std::make_pair(VppType::CL_COLORSPACE,           _T("colorspace")),
    std::make_pair(VppType::CL_LIBPLACEBO_TONEMAP,   _T("libplacebo-tonemapping")),
    std::make_pair(VppType::CL_AFS,                  _T("afs")),
    std::make_pair(VppType::CL_NNEDI,                _T("nnedi")),
    std::make_pair(VppType::CL_NNEDI_UPSCALE,        _T("nnedi-upscale")),
    std::make_pair(VppType::CL_BWDIF,                _T("bwdif")),
    std::make_pair(VppType::CL_MAA,                  _T("maa")),
    std::make_pair(VppType::CL_RTGMC,                _T("rtgmc")),
    std::make_pair(VppType::CL_RTGMC_BOB,            _T("rtgmc-bob")),
    std::make_pair(VppType::CL_RTGMC_SEARCH_PREFILTER, _T("rtgmc-search-prefilter")),
    std::make_pair(VppType::CL_RTGMC_EDI,            _T("rtgmc-edi")),
    std::make_pair(VppType::CL_KFM,                  _T("kfm")),
    std::make_pair(VppType::CL_YADIF,                _T("yadif")),
    std::make_pair(VppType::CL_DECOMB,               _T("decomb")),
    std::make_pair(VppType::CL_ONNX_DEINT,              _T("onnx-deint")),
    std::make_pair(VppType::CL_IVTC,                 _T("ivtc")),
    std::make_pair(VppType::CL_DECIMATE,             _T("decimate")),
    std::make_pair(VppType::CL_MPDECIMATE,           _T("mpdecimate")),
    std::make_pair(VppType::CL_RFF,                  _T("rff")),
    std::make_pair(VppType::CL_DELOGO,               _T("delogo")),
    std::make_pair(VppType::CL_TRANSFORM,            _T("transform")),
    std::make_pair(VppType::CL_LENSCORRECTION,       _T("lenscorrection")),
    std::make_pair(VppType::CL_V360,                 _T("v360")),
    std::make_pair(VppType::CL_CONVOLUTION3D,        _T("convolution3d")),
    std::make_pair(VppType::CL_DENOISE_KNN,          _T("knn")),
    std::make_pair(VppType::CL_DENOISE_NLMEANS,      _T("nlmeans")),
    std::make_pair(VppType::CL_DENOISE_PMD,          _T("pmd")),
    std::make_pair(VppType::CL_DENOISE_HQDN3D,       _T("hqdn3d")),
    std::make_pair(VppType::CL_DESCALE,              _T("descale")),
    std::make_pair(VppType::CL_ANIME4K,              _T("anime4k")),
    std::make_pair(VppType::CL_ONNX,                 _T("onnx")),
    std::make_pair(VppType::CL_RIFE_OV,              _T("rife-ov")),
    std::make_pair(VppType::CL_DENOISE_DCT,          _T("denoise-dct")),
    std::make_pair(VppType::CL_DENOISE_BM3D,         _T("bm3d")),
    std::make_pair(VppType::CL_DENOISE_SMOOTH,       _T("smooth")),
    std::make_pair(VppType::CL_DENOISE_FFT3D,        _T("fft3d")),
    std::make_pair(VppType::CL_DEGRAIN,            _T("degrain")),
    std::make_pair(VppType::CL_DEGRAIN_ANALYZE,    _T("degrain-analyze")),
    std::make_pair(VppType::CL_DEGRAIN_APPLY_TR1,  _T("degrain-apply-tr1")),
    std::make_pair(VppType::CL_DEGRAIN_APPLY_TR2,  _T("degrain-apply-tr2")),
    std::make_pair(VppType::CL_RTGMC_RETOUCH,        _T("rtgmc-retouch")),
    std::make_pair(VppType::CL_RTGMC_SHIMMER_REPAIR, _T("rtgmc-shimmer-repair")),
    std::make_pair(VppType::CL_RTGMC_SHIMMER_REPAIR_REP1, _T("rtgmc-shimmer-repair-rep1")),
    std::make_pair(VppType::CL_RTGMC_SHIMMER_REPAIR_REP2, _T("rtgmc-shimmer-repair-rep2")),
    std::make_pair(VppType::CL_RTGMC_PRIMITIVE,      _T("rtgmc-primitive")),
    std::make_pair(VppType::CL_VINVERSE,             _T("vinverse")),
    std::make_pair(VppType::CL_MSMOOTH,              _T("msmooth")),
    std::make_pair(VppType::CL_SUBBURN,              _T("subburn")),
    std::make_pair(VppType::CL_LIBPLACEBO_SHADER,    _T("libplacebo-shader")),
    std::make_pair(VppType::CL_RESIZE,               _T("resize")),
    std::make_pair(VppType::CL_UNSHARP,              _T("unsharp")),
    std::make_pair(VppType::CL_CHROMASHIFT,          _T("chromashift")),
    std::make_pair(VppType::CL_DEBLOCK,              _T("deblock")),
    std::make_pair(VppType::CL_DEFLICKER,            _T("deflicker")),
    std::make_pair(VppType::CL_AUTOLEVELS,           _T("autolevels")),
    std::make_pair(VppType::CL_STAB,                  _T("stab")),
    std::make_pair(VppType::CL_COLORFIX,             _T("colorfix")),
    std::make_pair(VppType::CL_DEHALO,               _T("dehalo")),
    std::make_pair(VppType::CL_FINEDEHALO,           _T("finedehalo")),
    std::make_pair(VppType::CL_HQDERING,             _T("hqdering")),
    std::make_pair(VppType::CL_MOSQUITONR,           _T("mosquitonr")),
    std::make_pair(VppType::CL_GUIDEDFILTER,         _T("guidedfilter")),
    std::make_pair(VppType::CL_CLAHE,                _T("clahe")),
    std::make_pair(VppType::CL_DEHAZE,               _T("dehaze")),
    std::make_pair(VppType::CL_EDGELEVEL,            _T("edgelevel")),
    std::make_pair(VppType::CL_MSHARPEN,             _T("msharpen")),
    std::make_pair(VppType::CL_WARPSHARP,            _T("warpsharp")),
    std::make_pair(VppType::CL_DETAILSHARPEN,         _T("detailsharpen")),
    std::make_pair(VppType::CL_CAS,                  _T("cas")),
    std::make_pair(VppType::CL_CURVES,               _T("curves")),
    std::make_pair(VppType::CL_SOFTLIGHT,            _T("softlight")),
    std::make_pair(VppType::CL_TWEAK,                _T("tweak")),
    std::make_pair(VppType::CL_OVERLAY,              _T("overlay")),
    std::make_pair(VppType::CL_DEBAND,               _T("deband")),
    std::make_pair(VppType::CL_LIBPLACEBO_DEBAND,    _T("libplacebo-deband")),
    std::make_pair(VppType::CL_FRUC,                 _T("fruc")),
    std::make_pair(VppType::CL_PAD,                  _T("pad")),
    std::make_pair(VppType::CL_HDR10PLUS_GEN,        _T("hdr10plus-gen"))
);
MAP_PAIR_0_1(vppfilter, type, VppType, str, tstring, VPPTYPE_TO_STR, VppType::VPP_NONE, _T("none"));

std::vector<CX_DESC> get_list_vpp_filter() {
    std::vector<CX_DESC> list_vpp_filter;
    list_vpp_filter.reserve(VPPTYPE_TO_STR.size()+1);
    for (const auto& vpp : VPPTYPE_TO_STR) {
        list_vpp_filter.push_back({ vpp.second.c_str(), (int)vpp.first});
    }
    list_vpp_filter.push_back({ nullptr, 0 });
    return list_vpp_filter;
}

RGYQPSet::RGYQPSet() :
    enable(true),
    qpI(0), qpP(0), qpB(0) {

};

RGYQPSet::RGYQPSet(int i, int p, int b) :
    enable(true),
    qpI(i), qpP(p), qpB(b) {

};

RGYQPSet::RGYQPSet(int i, int p, int b, bool enable_) :
    enable(enable_),
    qpI(i), qpP(p), qpB(b) {

};

int RGYQPSet::qp(int i) const {
    switch (i) {
    case 0: return qpI;
    case 1: return qpP;
    case 2: return qpB;
    default: return 0;
    }
}

int& RGYQPSet::qp(int i) {
    switch (i) {
    case 0: return qpI;
    case 1: return qpP;
    case 2: return qpB;
    default: return qpI;
    }
}

bool RGYQPSet::operator==(const RGYQPSet &x) const {
    return enable == x.enable
        && qpI == x.qpI
        && qpP == x.qpP
        && qpB == x.qpB;
}
bool RGYQPSet::operator!=(const RGYQPSet &x) const {
    return !(*this == x);
}

int RGYQPSet::parse(const TCHAR *str) {
    int a[4] = { 0 };
    if (   4 == _stscanf_s(str, _T("%d;%d:%d:%d"), &a[3], &a[0], &a[1], &a[2])
        || 4 == _stscanf_s(str, _T("%d;%d/%d/%d"), &a[3], &a[0], &a[1], &a[2])
        || 4 == _stscanf_s(str, _T("%d;%d.%d.%d"), &a[3], &a[0], &a[1], &a[2])
        || 4 == _stscanf_s(str, _T("%d;%d,%d,%d"), &a[3], &a[0], &a[1], &a[2])) {
        a[3] = a[3] ? 1 : 0;
    } else if (
           3 == _stscanf_s(str, _T("%d:%d:%d"), &a[0], &a[1], &a[2])
        || 3 == _stscanf_s(str, _T("%d/%d/%d"), &a[0], &a[1], &a[2])
        || 3 == _stscanf_s(str, _T("%d.%d.%d"), &a[0], &a[1], &a[2])
        || 3 == _stscanf_s(str, _T("%d,%d,%d"), &a[0], &a[1], &a[2])) {
        a[3] = 1;
    } else if (
           3 == _stscanf_s(str, _T("%d;%d:%d"), &a[3], &a[0], &a[1])
        || 3 == _stscanf_s(str, _T("%d;%d/%d"), &a[3], &a[0], &a[1])
        || 3 == _stscanf_s(str, _T("%d;%d.%d"), &a[3], &a[0], &a[1])
        || 3 == _stscanf_s(str, _T("%d;%d,%d"), &a[3], &a[0], &a[1])) {
        a[3] = a[3] ? 1 : 0;
        a[2] = a[1];
    } else if (
           2 == _stscanf_s(str, _T("%d:%d"), &a[0], &a[1])
        || 2 == _stscanf_s(str, _T("%d/%d"), &a[0], &a[1])
        || 2 == _stscanf_s(str, _T("%d.%d"), &a[0], &a[1])
        || 2 == _stscanf_s(str, _T("%d,%d"), &a[0], &a[1])) {
        a[3] = 1;
        a[2] = a[1];
    } else if (2 == _stscanf_s(str, _T("%d;%d"), &a[3], &a[0])) {
        a[3] = a[3] ? 1 : 0;
        a[1] = a[0];
        a[2] = a[0];
    } else if (1 == _stscanf_s(str, _T("%d"), &a[0])) {
        a[3] = 1;
        a[1] = a[0];
        a[2] = a[0];
    } else {
        return 1;
    }
    enable = a[3] != 0;
    qpI = a[0];
    qpP = a[1];
    qpB = a[2];
    return 0;
}

void RGYQPSet::applyQPMinMax(const int min, const int max) {
    qpI = clamp(qpI, min, max);
    qpP = clamp(qpP, min, max);
    qpB = clamp(qpB, min, max);
}

RGY_VPP_RESIZE_TYPE getVppResizeType(RGY_VPP_RESIZE_ALGO resize) {
    if (resize == RGY_VPP_RESIZE_AUTO) {
        return RGY_VPP_RESIZE_TYPE_AUTO;
    } else if (resize < RGY_VPP_RESIZE_OPENCL_CUDA_MAX) {
        return RGY_VPP_RESIZE_TYPE_OPENCL;
#if ENCODER_QSV
    } else if (resize < RGY_VPP_RESIZE_MFX_MAX) {
        return RGY_VPP_RESIZE_TYPE_MFX;
#endif
#if ENCODER_NVENC && (!defined(_M_IX86) || FOR_AUO)
    } else if (resize < RGY_VPP_RESIZE_NPPI_MAX) {
        return RGY_VPP_RESIZE_TYPE_NPPI;
#endif
#if ENCODER_NVENC && (!defined(_M_IX86) || FOR_AUO) || CUFILTERS || CLFILTERS_AUF
    } else if (resize < RGY_VPP_RESIZE_NGX_MAX) {
        return RGY_VPP_RESIZE_TYPE_NGX;
#endif
#if ((ENCODER_NVENC || ENCODER_QSV || ENCODER_VCEENC) && (ENABLE_VPP_FILTER_LIBPLACEBO || FOR_AUO)) || CUFILTERS || CLFILTERS_AUF
    } else if (resize < RGY_VPP_RESIZE_LIBPLACEBO_MAX) {
        return RGY_VPP_RESIZE_TYPE_LIBPLACEBO;
#endif
#if ENCODER_VCEENC
    } else if (resize < RGY_VPP_RESIZE_AMF_MAX) {
        return RGY_VPP_RESIZE_TYPE_AMF;
#endif
#if ENCODER_MPP
    } else if (resize < RGY_VPP_RESIZE_RGA_MAX) {
        return RGY_VPP_RESIZE_TYPE_RGA;
#endif
    } else {
        return RGY_VPP_RESIZE_TYPE_UNKNOWN;
    }
}

VppLibplaceboResample::VppLibplaceboResample() :
    enable(false),
    radius(FILTER_DEFAULT_LIBPLACEBO_RESAMPLE_RADIUS),
    clamp_(FILTER_DEFAULT_LIBPLACEBO_RESAMPLE_CLAMP),
    taper(FILTER_DEFAULT_LIBPLACEBO_RESAMPLE_TAPER),
    blur(FILTER_DEFAULT_LIBPLACEBO_RESAMPLE_BLUR),
    antiring(FILTER_DEFAULT_LIBPLACEBO_RESAMPLE_ANTIRING),
    cplace(FILTER_DEFAULT_LIBPLACEBO_RESAMPLE_CPLACE) {
}

bool VppLibplaceboResample::operator==(const VppLibplaceboResample &x) const {
    return enable == x.enable
        && radius == x.radius
        && clamp_ == x.clamp_
        && taper == x.taper
        && blur == x.blur
        && antiring == x.antiring
        && cplace == x.cplace;
}
bool VppLibplaceboResample::operator!=(const VppLibplaceboResample &x) const {
    return !(*this == x);
}

tstring VppLibplaceboResample::print() const {
    tstring str;
    if (radius >= 0.0f) {
        str += strsprintf(_T("radius=%.2f, "), radius);
    }
    str += strsprintf(_T("clamp=%.2f"), clamp_);
    str += strsprintf(_T(", taper=%.2f"), taper);
    str += strsprintf(_T(", blur=%.2f"), blur);
    str += strsprintf(_T(", antiring=%.2f"), antiring);
    //str += strsprintf(_T(", cplace=%d"), cplace);
    return str;
}

VppResizeDpid::VppResizeDpid() :
    lambda(FILTER_DEFAULT_RESIZE_DPID_LAMBDA) {
}

bool VppResizeDpid::operator==(const VppResizeDpid &x) const {
    return lambda == x.lambda;
}

bool VppResizeDpid::operator!=(const VppResizeDpid &x) const {
    return !(*this == x);
}

tstring VppResizeDpid::print() const {
    return strsprintf(_T("lambda=%.2f"), lambda);
}

VppResizeFsr1::VppResizeFsr1() :
    sharpness(FILTER_DEFAULT_RESIZE_FSR1_SHARPNESS) {
}

bool VppResizeFsr1::operator==(const VppResizeFsr1 &x) const {
    return sharpness == x.sharpness;
}

bool VppResizeFsr1::operator!=(const VppResizeFsr1 &x) const {
    return !(*this == x);
}

tstring VppResizeFsr1::print() const {
    return strsprintf(_T("sharpness=%.2f"), sharpness);
}

VppResizeBicubic::VppResizeBicubic() :
    b(FILTER_DEFAULT_RESIZE_BICUBIC_B),
    c(FILTER_DEFAULT_RESIZE_BICUBIC_C) {
}
bool VppResizeBicubic::operator==(const VppResizeBicubic &x) const {
    return b == x.b && c == x.c;
}
bool VppResizeBicubic::operator!=(const VppResizeBicubic &x) const {
    return !(*this == x);
}
tstring VppResizeBicubic::print() const {
    return strsprintf(_T("b=%.3f,c=%.3f"), b, c);
}

VppResizeNis::VppResizeNis() :
    cascade(FILTER_DEFAULT_RESIZE_NIS_CASCADE),
    sharpness(FILTER_DEFAULT_RESIZE_NIS_SHARPNESS),
    hdrMode(FILTER_DEFAULT_RESIZE_NIS_HDR),
    opt(FILTER_DEFAULT_RESIZE_NIS_OPT) {
}

bool VppResizeNis::operator==(const VppResizeNis &x) const {
    return cascade == x.cascade && sharpness == x.sharpness && hdrMode == x.hdrMode && opt == x.opt;
}
bool VppResizeNis::operator!=(const VppResizeNis &x) const {
    return !(*this == x);
}

tstring VppResizeNis::print() const {
    return strsprintf(_T("cascade=%s,sharpness=%.2f,hdr=%s,opt=%s"),
        get_chr_from_value(list_vpp_resize_nis_cascade, cascade),
        sharpness,
        get_chr_from_value(list_vpp_resize_nis_hdr, hdrMode),
        get_chr_from_value(list_vpp_resize_nis_opt, opt));
}

VppLibplaceboDeband::VppLibplaceboDeband() :
    enable(false),
    iterations(FILTER_DEFAULT_LIBPLACEBO_DEBAND_ITERATIONS),
    threshold(FILTER_DEFAULT_LIBPLACEBO_DEBAND_THRESHOLD),
    radius(FILTER_DEFAULT_LIBPLACEBO_DEBAND_RADIUS),
    grainY(FILTER_DEFAULT_LIBPLACEBO_DEBAND_GRAINY),
    grainC(FILTER_DEFAULT_LIBPLACEBO_DEBAND_GRAINC),
    dither((VppLibplaceboDebandDitherMode)FILTER_DEFAULT_LIBPLACEBO_DEBAND_DITHER),
    lut_size(FILTER_DEFAULT_LIBPLACEBO_DEBAND_LUT_SIZE) {

}

bool VppLibplaceboDeband::operator==(const VppLibplaceboDeband &x) const {
    return enable == x.enable
        && iterations == x.iterations
        && threshold == x.threshold
        && radius == x.radius
        && grainY == x.grainY
        && grainC == x.grainC
        && dither == x.dither
        && lut_size == x.lut_size;
}
bool VppLibplaceboDeband::operator!=(const VppLibplaceboDeband &x) const {
    return !(*this == x);
}
tstring VppLibplaceboDeband::print() const {
    tstring str;
    str += strsprintf(_T("iterations=%d, "), iterations);
    str += strsprintf(_T("threshold=%.2f, "), threshold);
    str += strsprintf(_T("radius=%.2f, "), radius);
    str += strsprintf(_T("grainY=%.2f, "), grainY);
    if (grainC >= 0.0f) {
        str += strsprintf(_T("grainC=%.2f, "), grainC);
    }
    str += strsprintf(_T("dither=%d, "), dither);
    if (dither != VppLibplaceboDebandDitherMode::None) {
        str += strsprintf(_T("lut_size=%d"), lut_size);
    }
    return str;
}

VppLibplaceboToneMappingConstantsST2094::VppLibplaceboToneMappingConstantsST2094() :
    knee_adaptation(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_KNEES_ADAPTATION),
    knee_min(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_KNEES_MIN),
    knee_max(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_KNEES_MAX),
    knee_default(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_KNEES_DEFAULT) {

}

bool VppLibplaceboToneMappingConstantsST2094::operator==(const VppLibplaceboToneMappingConstantsST2094 &x) const {
    return knee_adaptation == x.knee_adaptation
        && knee_min == x.knee_min
        && knee_max == x.knee_max
        && knee_default == x.knee_default;
}
bool VppLibplaceboToneMappingConstantsST2094::operator!=(const VppLibplaceboToneMappingConstantsST2094 &x) const {
    return !(*this == x);
}
tstring VppLibplaceboToneMappingConstantsST2094::print() const {
    tstring str;
    str += strsprintf(_T("knee_adaptation=%.2f, "), knee_adaptation);
    str += strsprintf(_T("knee_min=%.2f, "), knee_min);
    str += strsprintf(_T("knee_max=%.2f, "), knee_max);
    str += strsprintf(_T("knee_default=%.2f"), knee_default);
    return str;
}

VppLibplaceboToneMappingConstantsBT2390::VppLibplaceboToneMappingConstantsBT2390() :
    knee_offset(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_KNEES_OFFSET) {

}

bool VppLibplaceboToneMappingConstantsBT2390::operator==(const VppLibplaceboToneMappingConstantsBT2390 &x) const {
    return knee_offset == x.knee_offset;
}
bool VppLibplaceboToneMappingConstantsBT2390::operator!=(const VppLibplaceboToneMappingConstantsBT2390 &x) const {
    return !(*this == x);
}
tstring VppLibplaceboToneMappingConstantsBT2390::print() const {
    tstring str;
    str += strsprintf(_T("knee_offset=%.2f"), knee_offset);
    return str;
}

VppLibplaceboToneMappingConstantsSpline::VppLibplaceboToneMappingConstantsSpline() :
    slope_tuning(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_SLOPE_TUNING),
    slope_offset(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_SLOPE_OFFSET),
    spline_contrast(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_SPLINE_CONTRAST) {

}

bool VppLibplaceboToneMappingConstantsSpline::operator==(const VppLibplaceboToneMappingConstantsSpline &x) const {
    return slope_tuning == x.slope_tuning
        && slope_offset == x.slope_offset
        && spline_contrast == x.spline_contrast;
}
bool VppLibplaceboToneMappingConstantsSpline::operator!=(const VppLibplaceboToneMappingConstantsSpline &x) const {
    return !(*this == x);
}
tstring VppLibplaceboToneMappingConstantsSpline::print() const {
    tstring str;
    str += strsprintf(_T("slope_tuning=%.2f, "), slope_tuning);
    str += strsprintf(_T("slope_offset=%.2f, "), slope_offset);
    str += strsprintf(_T("spline_contrast=%.2f"), spline_contrast);
    return str;
}

VppLibplaceboToneMappingConstantsReinhard::VppLibplaceboToneMappingConstantsReinhard() :
    contrast(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_REINHARD_CONTRAST) {
}

bool VppLibplaceboToneMappingConstantsReinhard::operator==(const VppLibplaceboToneMappingConstantsReinhard &x) const {
    return contrast == x.contrast;
}
bool VppLibplaceboToneMappingConstantsReinhard::operator!=(const VppLibplaceboToneMappingConstantsReinhard &x) const {
    return !(*this == x);
}
tstring VppLibplaceboToneMappingConstantsReinhard::print() const {
    tstring str;
    str += strsprintf(_T("contrast=%.2f"), contrast);
    return str;
}

VppLibplaceboToneMappingConstantsMobius::VppLibplaceboToneMappingConstantsMobius() :
    linear_knee(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_LINEAR_KNEE) {

}

bool VppLibplaceboToneMappingConstantsMobius::operator==(const VppLibplaceboToneMappingConstantsMobius &x) const {
    return linear_knee == x.linear_knee;
}
bool VppLibplaceboToneMappingConstantsMobius::operator!=(const VppLibplaceboToneMappingConstantsMobius &x) const {
    return !(*this == x);
}
tstring VppLibplaceboToneMappingConstantsMobius::print() const {
    tstring str;
    str += strsprintf(_T("linear_knee=%.2f"), linear_knee);
    return str;
}

VppLibplaceboToneMappingConstantsLinear::VppLibplaceboToneMappingConstantsLinear() :
    exposure(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_EXPOSURE) {

}

bool VppLibplaceboToneMappingConstantsLinear::operator==(const VppLibplaceboToneMappingConstantsLinear &x) const {
    return exposure == x.exposure;
}
bool VppLibplaceboToneMappingConstantsLinear::operator!=(const VppLibplaceboToneMappingConstantsLinear &x) const {
    return !(*this == x);
}
tstring VppLibplaceboToneMappingConstantsLinear::print() const {
    tstring str;
    str += strsprintf(_T("exposure=%.2f"), exposure);
    return str;
}

VppLibplaceboToneMappingConstants::VppLibplaceboToneMappingConstants() :
    st2094(),
    bt2390(),
    spline(),
    reinhard(),
    mobius(),
    linear() {

}

bool VppLibplaceboToneMappingConstants::operator==(const VppLibplaceboToneMappingConstants &x) const {
    return st2094 == x.st2094
        && bt2390 == x.bt2390
        && spline == x.spline
        && reinhard == x.reinhard
        && mobius == x.mobius
        && linear == x.linear;
}
bool VppLibplaceboToneMappingConstants::operator!=(const VppLibplaceboToneMappingConstants &x) const {
    return !(*this == x);
}
tstring VppLibplaceboToneMappingConstants::print(const VppLibplaceboToneMappingFunction tonemapping_function) const {
    tstring str;
    if (   tonemapping_function == VppLibplaceboToneMappingFunction::st2094_10
        || tonemapping_function == VppLibplaceboToneMappingFunction::st2094_40
        || tonemapping_function == VppLibplaceboToneMappingFunction::spline) {
        str += st2094.print() + _T(", ");
    }
    if (tonemapping_function == VppLibplaceboToneMappingFunction::bt2390) {
        str += bt2390.print() + _T(", ");
    }
    if (tonemapping_function == VppLibplaceboToneMappingFunction::spline) {
        str += spline.print() + _T(", ");
    }
    if (tonemapping_function == VppLibplaceboToneMappingFunction::reinhard) {
        str += reinhard.print() + _T(", ");
    }
    if (   tonemapping_function == VppLibplaceboToneMappingFunction::mobius
        || tonemapping_function == VppLibplaceboToneMappingFunction::gamma) {
        str += mobius.print() + _T(", ");
    }
    if (   tonemapping_function == VppLibplaceboToneMappingFunction::linear
        || tonemapping_function == VppLibplaceboToneMappingFunction::linearlight) {
        str += linear.print() + _T(", ");
    }
    return str;
}

VppLibplaceboToneMapping::VppLibplaceboToneMapping() :
    enable(false),
    src_csp(VppLibplaceboToneMappingCSP::Auto),
    dst_csp(VppLibplaceboToneMappingCSP::SDR),
    src_max(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_SRC_MAX),
    src_min(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_SRC_MIN),
    dst_max(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_DST_MAX),
    dst_min(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_DST_MIN),
    dynamic_peak_detection(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_DYNAMIC_PEAK_DETECTION),
    smooth_period(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_SMOOTH_PERIOD),
    scene_threshold_low(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_SCENE_THRESHOLD_LOW),
    scene_threshold_high(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_SCENE_THRESHOLD_HIGH),
    percentile(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_PERCENTILE),
    black_cutoff(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_BLACK_CUTOFF),
    gamut_mapping((VppLibplaceboToneMappingGamutMapping)FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_GAMUT_MAPPING),
    tonemapping_function((VppLibplaceboToneMappingFunction)FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_TONEMAPPING_FUNCTION),
    tone_constants(),
    metadata((VppLibplaceboToneMappingMetadata)FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_METADATA),
    contrast_recovery(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_CONTRAST_RECOVERY),
    contrast_smoothness(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_CONTRAST_SMOOTHNESS),
    inverse_tone_mapping(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_INVERSE_TONE_MAPPING),
    visualize_lut(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_VISUALIZE_LUT),
    show_clipping(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_SHOW_CLIPPING),
    use_dovi(FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_USE_DOVI),
    lut_path(),
    lut_type((VppLibplaceboToneMappingLUTType)FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_LUT_TYPE),
    dst_pl_transfer((VppLibplaceboToneMappingTransfer)FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_DST_PL_TRANSFER),
    dst_pl_colorprim((VppLibplaceboToneMappingColorprim)FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_DST_PL_COLORPRIM) {

}

bool VppLibplaceboToneMapping::operator==(const VppLibplaceboToneMapping &x) const {
    return enable == x.enable
        && src_csp == x.src_csp
        && dst_csp == x.dst_csp
        && src_max == x.src_max
        && src_min == x.src_min
        && dst_max == x.dst_max
        && dst_min == x.dst_min
        && dynamic_peak_detection == x.dynamic_peak_detection
        && smooth_period == x.smooth_period
        && scene_threshold_low == x.scene_threshold_low
        && scene_threshold_high == x.scene_threshold_high
        && percentile == x.percentile
        && black_cutoff == x.black_cutoff
        && gamut_mapping == x.gamut_mapping
        && tonemapping_function == x.tonemapping_function
        && tone_constants == x.tone_constants
        && metadata == x.metadata
        && contrast_recovery == x.contrast_recovery
        && contrast_smoothness == x.contrast_smoothness
        && inverse_tone_mapping == x.inverse_tone_mapping
        && visualize_lut == x.visualize_lut
        && show_clipping == x.show_clipping
        && use_dovi == x.use_dovi
        && lut_path == x.lut_path
        && lut_type == x.lut_type
        && dst_pl_transfer == x.dst_pl_transfer
        && dst_pl_colorprim == x.dst_pl_colorprim;
}

bool VppLibplaceboToneMapping::operator!=(const VppLibplaceboToneMapping &x) const {
    return !(*this == x);
}

tstring VppLibplaceboToneMapping::print() const {
    tstring str;
    str += strsprintf(_T("src_csp=%s, "), get_cx_desc(list_vpp_libplacebo_tone_mapping_csp, (int)src_csp));
    str += strsprintf(_T("dst_csp=%s, "), get_cx_desc(list_vpp_libplacebo_tone_mapping_csp, (int)dst_csp));
    str += strsprintf(_T("src_max=%.2f, "), src_max);
    str += strsprintf(_T("src_min=%.2f, "), src_min);
    str += strsprintf(_T("dst_max=%.2f, "), dst_max);
    str += strsprintf(_T("dst_min=%.2f, "), dst_min);
    str += strsprintf(_T("dynamic_peak_detection=%d, "), dynamic_peak_detection);
    str += strsprintf(_T("smooth_period=%.2f, "), smooth_period);
    str += strsprintf(_T("scene_threshold_low=%.2f, "), scene_threshold_low);
    str += strsprintf(_T("scene_threshold_high=%.2f, "), scene_threshold_high);
    str += strsprintf(_T("percentile=%.2f, "), percentile);
    str += strsprintf(_T("black_cutoff=%.2f, "), black_cutoff);
    str += strsprintf(_T("gamut_mapping=%s, "), get_cx_desc(list_vpp_libplacebo_tone_mapping_gamut_mapping, (int)gamut_mapping));
    str += strsprintf(_T("tonemapping_function=%s, "), get_cx_desc(list_vpp_libplacebo_tone_mapping_function, (int)tonemapping_function));
    str += tone_constants.print(tonemapping_function);
    str += strsprintf(_T("metadata=%s, "), get_cx_desc(list_vpp_libplacebo_tone_mapping_metadata, (int)metadata));
    str += strsprintf(_T("contrast_recovery=%.2f, "), contrast_recovery);
    str += strsprintf(_T("contrast_smoothness=%.2f, "), contrast_smoothness);
    str += strsprintf(_T("inverse_tone_mapping=%s, "), inverse_tone_mapping ? _T("on") : _T("off"));
    str += strsprintf(_T("visualize_lut=%d, "), visualize_lut);
    str += strsprintf(_T("show_clipping=%d, "), show_clipping);
    str += strsprintf(_T("use_dovi=%s, "), use_dovi < 0 ? _T("auto") : ((use_dovi > 0) ?  _T("on") : _T("off")));
    if (lut_path.length() > 0) {
        str += strsprintf(_T("lut_path=%s, "), lut_path.c_str());
        str += strsprintf(_T("lut_type=%s, "), get_cx_desc(list_vpp_libplacebo_tone_mapping_lut_type, (int)lut_type));
    }
    if (dst_pl_transfer != (VppLibplaceboToneMappingTransfer)FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_DST_PL_TRANSFER
        && dst_pl_colorprim != (VppLibplaceboToneMappingColorprim)FILTER_DEFAULT_LIBPLACEBO_TONEMAPPING_DST_PL_COLORPRIM) {
        str += strsprintf(_T("dst_pl_transfer=%s, "), get_cx_desc(list_vpp_libplacebo_tone_mapping_transfer, (int)dst_pl_transfer));
        str += strsprintf(_T("dst_pl_colorprim=%s"), get_cx_desc(list_vpp_libplacebo_tone_mapping_colorprim, (int)dst_pl_colorprim));
    }
    return str;
}

VppLibplaceboShader::VppLibplaceboShader() :
    enable(false),
    shader(),
    width(0),
    height(0),
    params(),
    custom_params(),
    csp((VppLibplaceboInputCSP)FILTER_DEFAULT_LIBPLACEBO_SHADER_CSP),
    resize_algo((RGY_VPP_RESIZE_ALGO)get_cx_value(list_vpp_resize, FILTER_DEFAULT_LIBPLACEBO_SHADER_RESAMPLER_NAME)),
    colorsystem((VppLibplaceboColorsystem)FILTER_DEFAULT_LIBPLACEBO_SHADER_COLORSYSTEM),
    transfer((VppLibplaceboToneMappingTransfer)FILTER_DEFAULT_LIBPLACEBO_SHADER_TRANSFER),
    chromaloc((CspChromaloc)FILTER_DEFAULT_LIBPLACEBO_SHADER_CHROMALOC),
    radius(FILTER_DEFAULT_LIBPLACEBO_SHADER_RADIUS),
    clamp_(FILTER_DEFAULT_LIBPLACEBO_SHADER_CLAMP),
    taper(FILTER_DEFAULT_LIBPLACEBO_SHADER_TAPER),
    blur(FILTER_DEFAULT_LIBPLACEBO_SHADER_BLUR),
    antiring(FILTER_DEFAULT_LIBPLACEBO_SHADER_ANTIRING),
    linear(FILTER_DEFAULT_LIBPLACEBO_SHADER_LINEAR),
    sigmoid(FILTER_DEFAULT_LIBPLACEBO_SHADER_SIGMOID),
    sigmoid_center(),
    sigmoid_slope() {
}

bool VppLibplaceboShader::operator==(const VppLibplaceboShader &x) const {
    return enable == x.enable
        && shader == x.shader
        && width == x.width
        && height == x.height
        && params == x.params
        && custom_params == x.custom_params
        && csp == x.csp
        && resize_algo == x.resize_algo
        && colorsystem == x.colorsystem
        && transfer == x.transfer
        && chromaloc == x.chromaloc
        && radius == x.radius
        && clamp_ == x.clamp_
        && taper == x.taper
        && blur == x.blur
        && antiring == x.antiring
        && linear == x.linear
        && sigmoid == x.sigmoid
        && sigmoid_center == x.sigmoid_center
        && sigmoid_slope == x.sigmoid_slope;
}

bool VppLibplaceboShader::operator!=(const VppLibplaceboShader &x) const {
    return !(*this == x);
}

tstring VppLibplaceboShader::print() const {
    tstring str;
    str += strsprintf(_T("%s, "), shader.c_str());
    if (width > 0 && height > 0) {
        str += strsprintf(_T("res=%dx%d, "), width, height);
    }
    str += strsprintf(_T("csp=%s, "), get_cx_desc(list_vpp_libplacebo_shader_csp, (int)csp));
    str += strsprintf(_T("resampler=%s, "), get_cx_desc(list_vpp_resize, (int)resize_algo));
    str += strsprintf(_T("colorsystem=%s, "), get_cx_desc(list_vpp_libplacebo_colorsystem, (int)colorsystem));
    str += strsprintf(_T("transfer=%s, "), get_cx_desc(list_vpp_libplacebo_tone_mapping_transfer, (int)transfer));
    //str += strsprintf(_T("chromaloc=%s, "), get_cx_desc(list_chromaloc_str, (int)chromaloc));
    str += strsprintf(_T("radius=%.2f, "), radius);
    str += strsprintf(_T("clamp=%.2f, "), clamp_);
    str += strsprintf(_T("taper=%.2f, "), taper);
    str += strsprintf(_T("blur=%.2f, "), blur);
    str += strsprintf(_T("antiring=%.2f, "), antiring);
    str += strsprintf(_T("linear=%s, "), linear ? _T("on") : _T("off"));
    str += strsprintf(_T("sigmoid=%s"), sigmoid ? _T("on") : _T("off"));
    if (sigmoid_center) {
        str += strsprintf(_T(", sigmoid_center=%.3f"), *sigmoid_center);
    }
    if (sigmoid_slope) {
        str += strsprintf(_T(", sigmoid_slope=%.3f"), *sigmoid_slope);
    }
    for (const auto& param : params) {
        str += strsprintf(_T("%s=%s, "), param.first.c_str(), param.second.c_str());
    }
    for (const auto& param : custom_params) {
        str += strsprintf(_T("custom=%s=%s, "), param.first.c_str(), param.second.c_str());
    }

    return str;
}

ColorspaceConv::ColorspaceConv() :
    from(),
    to(),
    sdr_source_peak(FILTER_DEFAULT_COLORSPACE_NOMINAL_SOURCE_PEAK),
    approx_gamma(false),
    scene_ref(false) {

}
bool ColorspaceConv::operator==(const ColorspaceConv &x) const {
    return from == x.from
        && to == x.to
        && sdr_source_peak == x.sdr_source_peak
        && approx_gamma == x.approx_gamma
        && scene_ref == x.scene_ref;
}
bool ColorspaceConv::operator!=(const ColorspaceConv &x) const {
    return !(*this == x);
}

TonemapHable::TonemapHable() :
    a(FILTER_DEFAULT_HDR2SDR_HABLE_A),
    b(FILTER_DEFAULT_HDR2SDR_HABLE_B),
    c(FILTER_DEFAULT_HDR2SDR_HABLE_C),
    d(FILTER_DEFAULT_HDR2SDR_HABLE_D),
    e(FILTER_DEFAULT_HDR2SDR_HABLE_E),
    f(FILTER_DEFAULT_HDR2SDR_HABLE_F) {}

bool TonemapHable::operator==(const TonemapHable &x) const {
    return a == x.a
        && b == x.b
        && c == x.c
        && d == x.d
        && e == x.e
        && f == x.f;
}
bool TonemapHable::operator!=(const TonemapHable &x) const {
    return !(*this == x);
}
TonemapMobius::TonemapMobius() :
    transition(FILTER_DEFAULT_HDR2SDR_MOBIUS_TRANSITION),
    peak(FILTER_DEFAULT_HDR2SDR_MOBIUS_PEAK) {
}
bool TonemapMobius::operator==(const TonemapMobius &x) const {
    return transition == x.transition
        && peak == x.peak;
}
bool TonemapMobius::operator!=(const TonemapMobius &x) const {
    return !(*this == x);
}
TonemapReinhard::TonemapReinhard() :
    contrast(FILTER_DEFAULT_HDR2SDR_REINHARD_CONTRAST),
    peak(FILTER_DEFAULT_HDR2SDR_REINHARD_PEAK) {
}
bool TonemapReinhard::operator==(const TonemapReinhard &x) const {
    return contrast == x.contrast
        &&peak == x.peak;
}
bool TonemapReinhard::operator!=(const TonemapReinhard &x) const {
    return !(*this == x);
}

HDR2SDRParams::HDR2SDRParams() :
    tonemap(HDR2SDR_DISABLED),
    hable(),
    mobius(),
    reinhard(),
    ldr_nits(FILTER_DEFAULT_COLORSPACE_LDRNITS),
    hdr_source_peak(FILTER_DEFAULT_COLORSPACE_HDR_SOURCE_PEAK),
    desat_base(FILTER_DEFAULT_HDR2SDR_DESAT_BASE),
    desat_strength(FILTER_DEFAULT_HDR2SDR_DESAT_STRENGTH),
    desat_exp(FILTER_DEFAULT_HDR2SDR_DESAT_EXP) {

}
bool HDR2SDRParams::operator==(const HDR2SDRParams &x) const {
    return tonemap == x.tonemap
        && hable == x.hable
        && mobius == x.mobius
        && reinhard == x.reinhard
        && ldr_nits == x.ldr_nits
        && hdr_source_peak == x.hdr_source_peak
        && desat_base == x.desat_base
        && desat_strength == x.desat_strength
        && desat_exp == x.desat_exp;
}
bool HDR2SDRParams::operator!=(const HDR2SDRParams &x) const {
    return !(*this == x);
}

LUT3DParams::LUT3DParams() :
    interp(FILTER_DEFAULT_LUT3D_INTERP),
    table_file() {

}
bool LUT3DParams::operator==(const LUT3DParams &x) const {
    return interp == x.interp
        && table_file == x.table_file;
}
bool LUT3DParams::operator!=(const LUT3DParams &x) const {
    return !(*this == x);
}

VppColorspace::VppColorspace() :
    enable(false),
    hdr2sdr(),
    lut3d(),
    convs() {

}

bool VppColorspace::operator==(const VppColorspace &x) const {
    if (enable != x.enable
        || x.hdr2sdr != this->hdr2sdr
        || x.lut3d != this->lut3d
        || x.convs.size() != this->convs.size()) {
        return false;
    }
    for (size_t i = 0; i < x.convs.size(); i++) {
        if (x.convs[i].from != this->convs[i].from
            || x.convs[i].to != this->convs[i].to) {
            return false;
        }
    }
    return true;
}
bool VppColorspace::operator!=(const VppColorspace &x) const {
    return !(*this == x);
}

VppRff::VppRff() :
    enable(false),
    log(false) {

}

bool VppRff::operator==(const VppRff &x) const {
    if (  enable != x.enable
        || log != x.log) {
        return false;
    }
    return true;
}
bool VppRff::operator!=(const VppRff &x) const {
    return !(*this == x);
}

tstring VppRff::print() const {
    return strsprintf(_T("rff: log %s"), (log) ? _T("on") : _T("off"));
}

VppDelogo::VppDelogo() :
    enable(false),
    logoFilePath(),
    logoSelect(),
    posX(0), posY(0),
    depth(FILTER_DEFAULT_DELOGO_DEPTH),
    Y(0), Cb(0), Cr(0),
    mode(DELOGO_MODE_REMOVE),
    autoFade(false),
    autoNR(false),
    NRArea(0),
    NRValue(0),
    multiaddDepthMin(0.0f),
    multiaddDepthMax(128.0f),
    log(false) {
}

bool VppDelogo::operator==(const VppDelogo& x) const {
    return enable == x.enable
        && logoFilePath == x.logoFilePath
        && logoSelect == x.logoSelect
        && posX == x.posX
        && posY == x.posY
        && depth == x.depth
        && Y == x.Y
        && Cb == x.Cb
        && Cr == x.Cr
        && mode == x.mode
        && autoFade == x.autoFade
        && autoNR == x.autoNR
        && NRArea == x.NRArea
        && NRValue == x.NRValue
        && multiaddDepthMin == x.multiaddDepthMin
        && multiaddDepthMax == x.multiaddDepthMax
        && log == x.log;
}
bool VppDelogo::operator!=(const VppDelogo& x) const {
    return !(*this == x);
}

tstring VppDelogo::print() const {
    tstring str = _T("");
    switch (mode) {
    case DELOGO_MODE_ADD:
        str += _T(", add");
        break;
    case DELOGO_MODE_ADD_MULTI:
        str += _T(", multi_add");
        break;
    case DELOGO_MODE_REMOVE:
    default:
        break;
    }
    if (posX || posY) {
        str += strsprintf(_T(", pos=%d:%d"), posX, posY);
    }
    if (depth != FILTER_DEFAULT_DELOGO_DEPTH) {
        str += strsprintf(_T(", dpth=%d"), depth);
    }
    if (Y || Cb || Cr) {
        str += strsprintf(_T(", YCbCr=%d:%d:%d"), Y, Cb, Cr);
    }
    if (autoFade) {
        str += _T(", auto_fade");
    }
    if (autoNR) {
        str += _T(", auto_nr");
    }
    if ((autoFade || autoNR) && log) {
        str += _T(", log");
    }
    if (NRValue) {
        str += strsprintf(_T(", nr_value=%d"), NRValue);
    }
    if (NRArea) {
        str += strsprintf(_T(", nr_area=%d"), NRArea);
    }
    if (mode == DELOGO_MODE_ADD_MULTI) {
        str += strsprintf(_T(", multi_add_depth=%.1f-%.1f"), multiaddDepthMin, multiaddDepthMax);
    }
    return str;
}

VppAfs::VppAfs() :
    enable(false),
    tb_order(FILTER_DEFAULT_AFS_TB_ORDER),
    clip(scan_clip(FILTER_DEFAULT_AFS_CLIP_TB, FILTER_DEFAULT_AFS_CLIP_TB, FILTER_DEFAULT_AFS_CLIP_LR, FILTER_DEFAULT_AFS_CLIP_LR)),
    method_switch(FILTER_DEFAULT_AFS_METHOD_SWITCH),
    coeff_shift(FILTER_DEFAULT_AFS_COEFF_SHIFT),
    thre_shift(FILTER_DEFAULT_AFS_THRE_SHIFT),
    thre_deint(FILTER_DEFAULT_AFS_THRE_DEINT),
    thre_Ymotion(FILTER_DEFAULT_AFS_THRE_YMOTION),
    thre_Cmotion(FILTER_DEFAULT_AFS_THRE_CMOTION),
    analyze(FILTER_DEFAULT_AFS_ANALYZE),
    shift(FILTER_DEFAULT_AFS_SHIFT),
    drop(FILTER_DEFAULT_AFS_DROP),
    smooth(FILTER_DEFAULT_AFS_SMOOTH),
    force24(FILTER_DEFAULT_AFS_FORCE24),
    tune((AFS_TUNE_MODE)FILTER_DEFAULT_AFS_TUNE),
    rff(FILTER_DEFAULT_AFS_RFF),
    timecode(FILTER_DEFAULT_AFS_TIMECODE),
    log(FILTER_DEFAULT_AFS_LOG) {
    check();
}

bool VppAfs::operator==(const VppAfs &x) const {
    return enable == x.enable
        && tb_order == x.tb_order
        && clip.bottom == x.clip.bottom
        && clip.left == x.clip.left
        && clip.top == x.clip.top
        && clip.right == x.clip.right
        && method_switch == x.method_switch
        && coeff_shift == x.coeff_shift
        && thre_shift == x.thre_shift
        && thre_deint == x.thre_deint
        && thre_Ymotion == x.thre_Ymotion
        && thre_Cmotion == x.thre_Cmotion
        && analyze == x.analyze
        && shift == x.shift
        && drop == x.drop
        && smooth == x.smooth
        && force24 == x.force24
        && tune == x.tune
        && rff == x.rff
        && timecode == x.timecode
        && log == x.log;
}
bool VppAfs::operator!=(const VppAfs &x) const {
    return !(*this == x);
}

void VppAfs::check() {
    if (!shift) {
        method_switch = 0;
        coeff_shift = 0;
    }
    drop &= shift;
    smooth &= drop;
}

void VppAfs::set_preset(int preset) {
    switch (preset) {
    case AFS_PRESET_DEFAULT: //デフォルト
        method_switch = FILTER_DEFAULT_AFS_METHOD_SWITCH;
        coeff_shift   = FILTER_DEFAULT_AFS_COEFF_SHIFT;
        thre_shift    = FILTER_DEFAULT_AFS_THRE_SHIFT;
        thre_deint    = FILTER_DEFAULT_AFS_THRE_DEINT;
        thre_Ymotion  = FILTER_DEFAULT_AFS_THRE_YMOTION;
        thre_Cmotion  = FILTER_DEFAULT_AFS_THRE_CMOTION;
        analyze       = FILTER_DEFAULT_AFS_ANALYZE;
        shift         = FILTER_DEFAULT_AFS_SHIFT;
        drop          = FILTER_DEFAULT_AFS_DROP;
        smooth        = FILTER_DEFAULT_AFS_SMOOTH;
        force24       = FILTER_DEFAULT_AFS_FORCE24;
        tune          = (AFS_TUNE_MODE)FILTER_DEFAULT_AFS_TUNE;
        break;
    case AFS_PRESET_TRIPLE: //動き重視
        method_switch = 0;
        coeff_shift   = 192;
        thre_shift    = 128;
        thre_deint    = 48;
        thre_Ymotion  = 112;
        thre_Cmotion  = 224;
        analyze       = 1;
        shift         = false;
        drop          = false;
        smooth        = false;
        force24       = false;
        tune          = AFS_TUNE_MODE_NONE;
        break;
    case AFS_PRESET_DOUBLE://二重化
        method_switch = 0;
        coeff_shift   = 192;
        thre_shift    = 128;
        thre_deint    = 48;
        thre_Ymotion  = 112;
        thre_Cmotion  = 224;
        analyze       = 2;
        shift         = true;
        drop          = true;
        smooth        = true;
        force24       = false;
        tune          = AFS_TUNE_MODE_NONE;
        break;
    case AFS_PRESET_ANIME: //映画/アニメ
        method_switch = 64;
        coeff_shift   = 128;
        thre_shift    = 128;
        thre_deint    = 48;
        thre_Ymotion  = 112;
        thre_Cmotion  = 224;
        analyze       = 3;
        shift         = true;
        drop          = true;
        smooth        = true;
        force24       = false;
        tune          = AFS_TUNE_MODE_NONE;
        break;
    case AFS_PRESET_MIN_AFTERIMG:      //残像最小化
        method_switch = 0;
        coeff_shift   = 192;
        thre_shift    = 128;
        thre_deint    = 48;
        thre_Ymotion  = 112;
        thre_Cmotion  = 224;
        analyze       = 4;
        shift         = true;
        drop          = true;
        smooth        = true;
        force24       = false;
        tune          = AFS_TUNE_MODE_NONE;
        break;
    case AFS_PRESET_FORCE24_SD:        //24fps固定
        method_switch = 64;
        coeff_shift   = 128;
        thre_shift    = 128;
        thre_deint    = 48;
        thre_Ymotion  = 112;
        thre_Cmotion  = 224;
        analyze       = 3;
        shift         = true;
        drop          = true;
        smooth        = false;
        force24       = true;
        tune          = AFS_TUNE_MODE_NONE;
        break;
    case AFS_PRESET_FORCE24_HD:        //24fps固定 (HD)
        method_switch = 92;
        coeff_shift   = 192;
        thre_shift    = 448;
        thre_deint    = 48;
        thre_Ymotion  = 112;
        thre_Cmotion  = 224;
        analyze       = 3;
        shift         = true;
        drop          = true;
        smooth        = true;
        force24       = true;
        tune          = AFS_TUNE_MODE_NONE;
        break;
    case AFS_PRESET_FORCE30:           //30fps固定
        method_switch = 92;
        coeff_shift   = 192;
        thre_shift    = 448;
        thre_deint    = 48;
        thre_Ymotion  = 112;
        thre_Cmotion  = 224;
        analyze       = 3;
        shift         = false;
        drop          = false;
        smooth        = false;
        force24       = false;
        tune          = AFS_TUNE_MODE_NONE;
        break;
    default:
        break;
    }
}

int VppAfs::read_afs_inifile(const TCHAR *inifile) {
    if (!rgy_file_exists(inifile)) {
        return 1;
    }
#if ENABLE_VPP_FILTER_AFS
    const auto filename = tchar_to_string(inifile);
    const auto section = AFS_STG_SECTION;

    clip.top      = GetPrivateProfileIntA(section, AFS_STG_UP, clip.top, filename.c_str());
    clip.bottom   = GetPrivateProfileIntA(section, AFS_STG_BOTTOM, clip.bottom, filename.c_str());
    clip.left     = GetPrivateProfileIntA(section, AFS_STG_LEFT, clip.left, filename.c_str());
    clip.right    = GetPrivateProfileIntA(section, AFS_STG_RIGHT, clip.right, filename.c_str());
    method_switch = GetPrivateProfileIntA(section, AFS_STG_METHOD_WATERSHED, method_switch, filename.c_str());
    coeff_shift   = GetPrivateProfileIntA(section, AFS_STG_COEFF_SHIFT, coeff_shift, filename.c_str());
    thre_shift    = GetPrivateProfileIntA(section, AFS_STG_THRE_SHIFT, thre_shift, filename.c_str());
    thre_deint    = GetPrivateProfileIntA(section, AFS_STG_THRE_DEINT, thre_deint, filename.c_str());
    thre_Ymotion  = GetPrivateProfileIntA(section, AFS_STG_THRE_Y_MOTION, thre_Ymotion, filename.c_str());
    thre_Cmotion  = GetPrivateProfileIntA(section, AFS_STG_THRE_C_MOTION, thre_Cmotion, filename.c_str());
    analyze       = GetPrivateProfileIntA(section, AFS_STG_MODE, analyze, filename.c_str());

    shift    = 0 != GetPrivateProfileIntA(section, AFS_STG_FIELD_SHIFT, shift, filename.c_str());
    drop     = 0 != GetPrivateProfileIntA(section, AFS_STG_DROP, drop, filename.c_str());
    smooth   = 0 != GetPrivateProfileIntA(section, AFS_STG_SMOOTH, smooth, filename.c_str());
    force24  = 0 != GetPrivateProfileIntA(section, AFS_STG_FORCE24, force24, filename.c_str());
    rff      = 0 != GetPrivateProfileIntA(section, AFS_STG_RFF, rff, filename.c_str());
    log      = 0 != GetPrivateProfileIntA(section, AFS_STG_LOG, log, filename.c_str());
    // GetPrivateProfileIntA(section, AFS_STG_DETECT_SC, fp->check[4], filename.c_str());
    tune     = (AFS_TUNE_MODE)GetPrivateProfileIntA(section, AFS_STG_TUNE_MODE, tune, filename.c_str());
    // GetPrivateProfileIntA(section, AFS_STG_LOG_SAVE, fp->check[6], filename.c_str());
    // GetPrivateProfileIntA(section, AFS_STG_TRACE_MODE, fp->check[7], filename.c_str());
    // GetPrivateProfileIntA(section, AFS_STG_REPLAY_MODE, fp->check[8], filename.c_str());
    // GetPrivateProfileIntA(section, AFS_STG_YUY2UPSAMPLE, fp->check[9], filename.c_str());
    // GetPrivateProfileIntA(section, AFS_STG_THROUGH_MODE, fp->check[10], filename.c_str());

    // GetPrivateProfileIntA(section, AFS_STG_PROC_MODE, g_afs.ex_data.proc_mode, filename.c_str());
    return 0;
#else
    return 1;
#endif
}

tstring VppAfs::print() const {
#define ON_OFF(b) ((b) ? _T("on") : _T("off"))
    return strsprintf(
        _T("afs: clip(T %d, B %d, L %d, R %d), switch %d, coeff_shift %d\n")
        _T("                    thre(shift %d, deint %d, Ymotion %d, Cmotion %d)\n")
        _T("                    level %d, shift %s, drop %s, smooth %s, force24 %s\n")
        _T("                    tune %s, tb_order %d(%s), rff %s, timecode %s, log %s"),
        clip.top, clip.bottom, clip.left, clip.right,
        method_switch, coeff_shift,
        thre_shift, thre_deint, thre_Ymotion, thre_Cmotion,
        analyze, ON_OFF(shift), ON_OFF(drop), ON_OFF(smooth), ON_OFF(force24),
        get_cx_desc(list_afs_tune_mode, tune), tb_order, tb_order ? _T("tff") : _T("bff"), ON_OFF(rff), ON_OFF(timecode), ON_OFF(log));
#undef ON_OFF
}

VppNnedi::VppNnedi() :
    enable(false),
    planes({ true, true, true }),
    field(VPP_NNEDI_FIELD_AUTO),
    nsize(VPP_NNEDI_NSIZE_32x4),
    nns(32),
    quality(VPP_NNEDI_QUALITY_FAST),
    precision(VPP_FP_PRECISION_AUTO),
    prescreen(2),
    errortype(VPP_NNEDI_ETYPE_ABS),
    doubleHeight(false),
    weightfile(_T("")) {
    clamp = 1;
}

bool VppNnedi::operator==(const VppNnedi& x) const {
    return enable == x.enable
        && planes == x.planes
        && field == x.field
        && nsize == x.nsize
        && nns == x.nns
        && quality == x.quality
        && precision == x.precision
        && prescreen == x.prescreen
        && errortype == x.errortype
        && clamp == x.clamp
        && doubleHeight == x.doubleHeight
        && weightfile == x.weightfile;
}
bool VppNnedi::operator!=(const VppNnedi& x) const {
    return !(*this == x);
}

tstring VppNnedi::print() const {
    return strsprintf(
        _T("nnedi: field %s, nsize %s, nns %d, quality %s, prec %s, prescreen %d, errortype %s, clamp %d, double_height %s, weight \"%s\""),
        get_cx_desc(list_vpp_nnedi_field, field),
        get_cx_desc(list_vpp_nnedi_nsize, nsize),
        nns,
        get_cx_desc(list_vpp_nnedi_quality, quality),
        get_cx_desc(list_vpp_fp_prec, precision),
        prescreen,
        get_cx_desc(list_vpp_nnedi_error_type, errortype),
        clamp,
        doubleHeight ? _T("on") : _T("off"),
        ((weightfile.length()) ? weightfile.c_str() : _T("internal")));
}

VppNnediUpscale::VppNnediUpscale() :
    enable(false),
    nnedi(),
    shiftCubic(false) {
    // upscaleではフィールド関連の設定を固定して既存の縦2倍処理を利用する。
    nnedi.enable = true;
    nnedi.planes = { true, true, true };
    nnedi.field = VPP_NNEDI_FIELD_TOP;
    nnedi.doubleHeight = true;
}

bool VppNnediUpscale::operator==(const VppNnediUpscale& x) const {
    return enable == x.enable
        && nnedi == x.nnedi
        && shiftCubic == x.shiftCubic;
}
bool VppNnediUpscale::operator!=(const VppNnediUpscale& x) const {
    return !(*this == x);
}

tstring VppNnediUpscale::print() const {
    return strsprintf(
        _T("nnedi-upscale: nsize %s, nns %d, quality %s, prescreen %d, errortype %s, clamp %d, shift %s, weight \"%s\""),
        get_cx_desc(list_vpp_nnedi_nsize, nnedi.nsize),
        nnedi.nns,
        get_cx_desc(list_vpp_nnedi_quality, nnedi.quality),
        nnedi.prescreen,
        get_cx_desc(list_vpp_nnedi_error_type, nnedi.errortype),
        nnedi.clamp,
        shiftCubic ? _T("cubic") : _T("linear"),
        nnedi.weightfile.length() ? nnedi.weightfile.c_str() : _T("internal"));
}

VppBwdif::VppBwdif() :
    enable(false),
    mode((VppBwdifMode)FILTER_DEFAULT_BWDIF_MODE),
    order((VppBwdifOrder)FILTER_DEFAULT_BWDIF_ORDER),
    thr(FILTER_DEFAULT_BWDIF_THR),
    deint((VppBwdifDeint)FILTER_DEFAULT_BWDIF_DEINT),
    log(FILTER_DEFAULT_BWDIF_LOG),
    logPath() {

}

bool VppBwdif::operator==(const VppBwdif &x) const {
    return enable == x.enable
        && mode == x.mode
        && order == x.order
        && thr == x.thr
        && deint == x.deint
        && log == x.log
        && logPath == x.logPath;
}
bool VppBwdif::operator!=(const VppBwdif &x) const {
    return !(*this == x);
}

tstring VppBwdif::print() const {
    const TCHAR *deintStr = (deint == VppBwdifDeint::Interlaced) ? _T("interlaced") : _T("all");
    return strsprintf(_T("bwdif: mode=%s, order=%s, deint=%s, thr %.2f, log %s"),
        get_cx_desc(list_vpp_bwdif_mode, (int)mode),
        get_cx_desc(list_vpp_bwdif_order, (int)order),
        deintStr, thr,
        log ? _T("on") : _T("off"));
}


VppRtgmcBob::VppRtgmcBob() :
    enable(false),
    order(VppRtgmcBobOrder::Auto) {
}

bool VppRtgmcBob::operator==(const VppRtgmcBob& x) const {
    return enable == x.enable
        && order == x.order;
}
bool VppRtgmcBob::operator!=(const VppRtgmcBob& x) const {
    return !(*this == x);
}

tstring VppRtgmcBob::print() const {
    return strsprintf(
        _T("rtgmc-bob: order %s"),
        get_cx_desc(list_vpp_rtgmc_bob_order, (int)order));
}

VppRtgmcSearchPrefilter::VppRtgmcSearchPrefilter() :
    enable(false),
    tr0(FILTER_DEFAULT_DEGRAIN_TR0),
    rep0Thin(FILTER_DEFAULT_DEGRAIN_REP0),
    rep0Pad(0),
    searchRefine(FILTER_DEFAULT_DEGRAIN_SEARCH_REFINE),
    tvRange(true),
    chromaMotion(false),
    dumpY4m(),
    dumpStage(),
    dumpMaxFrames(0) {
}

bool VppRtgmcSearchPrefilter::operator==(const VppRtgmcSearchPrefilter& x) const {
    return enable == x.enable
        && tr0 == x.tr0
        && rep0Thin == x.rep0Thin
        && rep0Pad == x.rep0Pad
        && searchRefine == x.searchRefine
        && tvRange == x.tvRange
        && chromaMotion == x.chromaMotion
        && dumpY4m == x.dumpY4m
        && dumpStage == x.dumpStage
        && dumpMaxFrames == x.dumpMaxFrames;
}
bool VppRtgmcSearchPrefilter::operator!=(const VppRtgmcSearchPrefilter& x) const {
    return !(*this == x);
}

tstring VppRtgmcSearchPrefilter::print() const {
    return strsprintf(_T("rtgmc-search-prefilter: tr0 %d, rep0-thin %d, rep0-pad %d, search_refine %d, tv_range %s, chroma_motion %s%s%s"),
        tr0, rep0Thin, rep0Pad, searchRefine, tvRange ? _T("on") : _T("off"), chromaMotion ? _T("on") : _T("off"),
        dumpY4m.empty() ? _T("") : _T(", dump_y4m on"),
        dumpStage.empty() ? _T("") : strsprintf(_T(", dump_stage %s"), dumpStage.c_str()).c_str());
}

VppRtgmcNoise::VppRtgmcNoise() :
    noiseProcess(0),
    ezDenoise(0.0f),
    ezKeepGrain(0.0f),
    denoiser(VppRtgmcNoiseDenoiser::NLMeans),
    noiseDeint(VppRtgmcNoiseDeint::None),
    sigma(2.0f),
    chromaNoise(true),
    denoiseMC(false),
    noiseTR(0),
    grainRestore(0.0f),
    noiseRestore(0.0f) {
}

bool VppRtgmcNoise::operator==(const VppRtgmcNoise& x) const {
    return noiseProcess == x.noiseProcess
        && ezDenoise == x.ezDenoise
        && ezKeepGrain == x.ezKeepGrain
        && denoiser == x.denoiser
        && noiseDeint == x.noiseDeint
        && sigma == x.sigma
        && chromaNoise == x.chromaNoise
        && denoiseMC == x.denoiseMC
        && noiseTR == x.noiseTR
        && grainRestore == x.grainRestore
        && noiseRestore == x.noiseRestore;
}
bool VppRtgmcNoise::operator!=(const VppRtgmcNoise& x) const {
    return !(*this == x);
}

tstring VppRtgmcNoise::print() const {
    return strsprintf(_T("rtgmc-noise: process %d, ezdenoise %.3f, ezkeepgrain %.3f, denoiser %s, noise_deint %s, sigma %.3f, chroma_noise %s, denoise_mc %s, noise_tr %d, grain_restore %.3f, noise_restore %.3f"),
        noiseProcess, ezDenoise, ezKeepGrain, get_cx_desc(list_vpp_rtgmc_noise_denoiser, (int)denoiser),
        get_cx_desc(list_vpp_rtgmc_noise_deint, (int)noiseDeint),
        sigma, chromaNoise ? _T("true") : _T("false"), denoiseMC ? _T("true") : _T("false"),
        noiseTR, grainRestore, noiseRestore);
}

VppRtgmcEdi::VppRtgmcEdi() :
    enable(false),
    mode(VppRtgmcEdiMode::BobChromaMerge),
    chromaEdi(VppRtgmcChromaEdiMode::None),
    nnsize(1),
    nneurons(1),
    ediqual(1) {
}

bool VppRtgmcEdi::operator==(const VppRtgmcEdi& x) const {
    return enable == x.enable
        && mode == x.mode
        && chromaEdi == x.chromaEdi
        && nnsize == x.nnsize
        && nneurons == x.nneurons
        && ediqual == x.ediqual;
}
bool VppRtgmcEdi::operator!=(const VppRtgmcEdi& x) const {
    return !(*this == x);
}

tstring VppRtgmcEdi::print() const {
    return strsprintf(_T("rtgmc-edi: mode %s, nnsize %d, nneurons %d, ediqual %d, chroma_edi %s"),
        get_cx_desc(list_vpp_rtgmc_edi_mode, (int)mode), nnsize, nneurons, ediqual,
        get_cx_desc(list_vpp_rtgmc_chroma_edi_mode, (int)chromaEdi));
}

VppRtgmcRetouch::VppRtgmcRetouch() :
    enable(false),
    sharpness(FILTER_DEFAULT_RTGMC_RETOUCH_SHARPNESS),
    limit(FILTER_DEFAULT_RTGMC_RETOUCH_LIMIT),
    smode(FILTER_DEFAULT_RTGMC_RETOUCH_SMODE),
    slmode(FILTER_DEFAULT_RTGMC_RETOUCH_SLMODE),
    slrad(FILTER_DEFAULT_RTGMC_RETOUCH_SLRAD),
    sovs(FILTER_DEFAULT_RTGMC_RETOUCH_SOVS),
    svthin(FILTER_DEFAULT_RTGMC_RETOUCH_SVTHIN),
    sbb(FILTER_DEFAULT_RTGMC_RETOUCH_SBB),
    precise(false),
    tr1(FILTER_DEFAULT_DEGRAIN_DELTA),
    tr2(FILTER_DEFAULT_DEGRAIN_DELTA) {
}

bool VppRtgmcRetouch::operator==(const VppRtgmcRetouch& x) const {
    return enable == x.enable
        && sharpness == x.sharpness
        && limit == x.limit
        && smode == x.smode
        && slmode == x.slmode
        && slrad == x.slrad
        && sovs == x.sovs
        && svthin == x.svthin
        && sbb == x.sbb
        && precise == x.precise
        && tr1 == x.tr1
        && tr2 == x.tr2;
}
bool VppRtgmcRetouch::operator!=(const VppRtgmcRetouch& x) const {
    return !(*this == x);
}

tstring VppRtgmcRetouch::print() const {
    const float temporalLimitGain = (slmode == 2 || slmode == 4) ? 2.0f
        : (slmode == 1 || slmode == 3) ? 1.5f
        : 1.0f;
    const float temporalRadiusGain = 0.2f + tr1 * 0.15f + tr2 * 0.25f;
    const float interpolationModeGain = (smode == 1) ? 0.1f : 0.0f;
    const float effectiveDetailGain = sharpness * (temporalLimitGain * temporalRadiusGain + interpolationModeGain);
    return strsprintf(_T("rtgmc-retouch: smode %d, slmode %d, slrad %d, sovs %d, svthin %.3f, sbb %d, precise %s, sharpness %.3f, effective_detail_gain %.3f"),
        smode, slmode, slrad, sovs, svthin, sbb, precise ? _T("true") : _T("false"), sharpness,
        effectiveDetailGain);
}

VppRtgmcShimmerRepair::VppRtgmcShimmerRepair() :
    enable(false),
    stage(VppRtgmcShimmerRepairStage::Rep1),
    repThin(0),
    repPad(0),
    repChroma(true) {
}

bool VppRtgmcShimmerRepair::operator==(const VppRtgmcShimmerRepair& x) const {
    return enable == x.enable
        && stage == x.stage
        && repThin == x.repThin
        && repPad == x.repPad
        && repChroma == x.repChroma;
}
bool VppRtgmcShimmerRepair::operator!=(const VppRtgmcShimmerRepair& x) const {
    return !(*this == x);
}

tstring VppRtgmcShimmerRepair::print() const {
    return strsprintf(_T("rtgmc-shimmer-repair: stage %s, rep-thin %d, rep-pad %d, rep_chroma %s"),
        get_cx_desc(list_vpp_rtgmc_shimmer_repair_stage, (int)stage), repThin, repPad, repChroma ? _T("on") : _T("off"));
}

VppRtgmcPrimitive::VppRtgmcPrimitive() :
    enable(false),
    op(VppRtgmcPrimitiveOp::Copy),
    ref(VppRtgmcPrimitiveRef::Disabled),
    mode(FILTER_DEFAULT_RTGMC_PRIMITIVE_MODE),
    weight(FILTER_DEFAULT_RTGMC_PRIMITIVE_WEIGHT),
    chroma(FILTER_DEFAULT_RTGMC_PRIMITIVE_CHROMA) {
}

bool VppRtgmcPrimitive::operator==(const VppRtgmcPrimitive& x) const {
    return enable == x.enable
        && op == x.op
        && ref == x.ref
        && mode == x.mode
        && weight == x.weight
        && chroma == x.chroma;
}
bool VppRtgmcPrimitive::operator!=(const VppRtgmcPrimitive& x) const {
    return !(*this == x);
}

tstring VppRtgmcPrimitive::print() const {
    return strsprintf(_T("rtgmc-primitive: op %s, ref %s, mode %d, weight %.3f, chroma %s"),
        get_cx_desc(list_vpp_rtgmc_primitive_op, (int)op), get_cx_desc(list_vpp_rtgmc_primitive_ref, (int)ref),
        mode, weight, chroma ? _T("on") : _T("off"));
}

VppYadif::VppYadif() :
    enable(false),
    log(false),
    mode(VPP_YADIF_MODE_AUTO) {

}

bool VppYadif::operator==(const VppYadif& x) const {
    return enable == x.enable
        && log == x.log
        && mode == x.mode;
}
bool VppYadif::operator!=(const VppYadif& x) const {
    return !(*this == x);
}

tstring VppYadif::print() const {
    return strsprintf(
        _T("yadif: mode %s"),
        get_cx_desc(list_vpp_yadif_mode, mode));
}

VppDecomb::VppDecomb() :
    enable(false),
    full(FILTER_DEFAULT_DECOMB_FULL),
    threshold(FILTER_DEFAULT_DECOMB_THRESHOLD),
    dthreshold(FILTER_DEFAULT_DECOMB_DTHRESHOLD),
    blend(FILTER_DEFAULT_DECOMB_BLEND) {

}

bool VppDecomb::operator==(const VppDecomb& x) const {
    return enable == x.enable
        && full == x.full
        && threshold == x.threshold
        && dthreshold == x.dthreshold
        && blend == x.blend;
}
bool VppDecomb::operator!=(const VppDecomb& x) const {
    return !(*this == x);
}

tstring VppDecomb::print() const {
    return strsprintf(
        _T("decomb: full %s, threshold %d, dthreshold %d, blend %s"),
        full ? _T("on") : _T("off"),
        threshold, dthreshold,
        blend ? _T("on") : _T("off"));
}

VppSelectEvery::VppSelectEvery() :
    enable(false),
    step(1),
    offset(0) {
}

bool VppSelectEvery::operator==(const VppSelectEvery& x) const {
    return enable == x.enable
        && step == x.step
        && offset == x.offset;
}
bool VppSelectEvery::operator!=(const VppSelectEvery& x) const {
    return !(*this == x);
}

tstring VppSelectEvery::print() const {
    return strsprintf(_T("selectevery %d (offset %d)"), step, offset);
}

VppDecimate::VppDecimate() :
    enable(false),
    cycle(FILTER_DEFAULT_DECIMATE_CYCLE),
    drop(FILTER_DEFAULT_DECIMATE_DROP),
    threDuplicate(FILTER_DEFAULT_DECIMATE_THRE_DUP),
    threSceneChange(FILTER_DEFAULT_DECIMATE_THRE_SC),
    blockX(FILTER_DEFAULT_DECIMATE_BLOCK_X),
    blockY(FILTER_DEFAULT_DECIMATE_BLOCK_Y),
    preProcessed(FILTER_DEFAULT_DECIMATE_PREPROCESSED),
    chroma(FILTER_DEFAULT_DECIMATE_CHROMA),
    log(FILTER_DEFAULT_DECIMATE_LOG) {

}

bool VppDecimate::operator==(const VppDecimate& x) const {
    return enable == x.enable
        && cycle == x.cycle
        && threDuplicate == x.threDuplicate
        && threSceneChange == x.threSceneChange
        && blockX == x.blockX
        && blockY == x.blockY
        && preProcessed == x.preProcessed
        && chroma == x.chroma
        && log == x.log;
}
bool VppDecimate::operator!=(const VppDecimate& x) const {
    return !(*this == x);
}

tstring VppDecimate::print() const {
    return strsprintf(_T("decimate: cycle %d, drop %d, threDup %.2f, threSC %.2f\n")
        _T("                         block %dx%d, chroma %s, log %s"),
        cycle, drop,
        threDuplicate, threSceneChange,
        blockX, blockY,
        /*preProcessed ? _T("on") : _T("off"),*/
        chroma ? _T("on") : _T("off"),
        log ? _T("on") : _T("off"));
}


VppMaa::VppMaa() :
    enable(false),
    ss(FILTER_DEFAULT_MAA_SS),
    aa(FILTER_DEFAULT_MAA_AA),
    aac(FILTER_DEFAULT_MAA_AAC),
    mask(FILTER_DEFAULT_MAA_MASK),
    mthresh(FILTER_DEFAULT_MAA_MTHRESH),
    chroma(FILTER_DEFAULT_MAA_CHROMA),
    show(FILTER_DEFAULT_MAA_SHOW),
    edge(FILTER_DEFAULT_MAA_EDGE) {

}

bool VppMaa::operator==(const VppMaa &x) const {
    return enable == x.enable
        && ss == x.ss
        && aa == x.aa
        && aac == x.aac
        && mask == x.mask
        && mthresh == x.mthresh
        && chroma == x.chroma
        && show == x.show
        && edge == x.edge;
}
bool VppMaa::operator!=(const VppMaa &x) const {
    return !(*this == x);
}

tstring VppMaa::print() const {
    return strsprintf(_T("maa: ss=%.2f, aa=%d, aac=%d, mask=%s, mthresh=%d, chroma=%s, show=%d, edge=%s"),
        ss, aa, aac,
        mask ? _T("on") : _T("off"),
        mthresh,
        chroma ? _T("on") : _T("off"),
        show, edge.c_str());
}


VppIvtc::VppIvtc() :
    enable(false),
    tff(FILTER_DEFAULT_IVTC_TFF),
    guide(FILTER_DEFAULT_IVTC_GUIDE),
    post(FILTER_DEFAULT_IVTC_POST),
    cycle(FILTER_DEFAULT_IVTC_CYCLE), // -1 = auto: enable 3:2 decimation only if input fps >= 26
    drop(FILTER_DEFAULT_IVTC_DROP),
    combThresh(FILTER_DEFAULT_IVTC_COMB_THRESH),
    cleanFrac(FILTER_DEFAULT_IVTC_CLEAN_FRAC), // 20% of block pixels must be combed before the frame is considered combed.
                         //   Old 1% default flagged texture false positives aggressively and pushed
                         //   many non-combed RFF frames into the post path. 20% aligns with the
                         //   standard 50-pixels-per-256 threshold used in classical IVTC filters
                         //   for film vs video discrimination.
    dthresh(FILTER_DEFAULT_IVTC_DTHRESH), // 8-bit default; scaled to bit-depth in the filter. 0 disables the gate.
                         //   Per-pixel deinterlace threshold: only missing-field pixels whose
                         //   spatial residual exceeds dthresh are replaced by the BWDIF/SP result.
    chroma(FILTER_DEFAULT_IVTC_CHROMA), // default: luma-only scoring. Enable with chroma=true for content where
                         //   colour structure dominates (animation, chroma-rich fades).
    back(FILTER_DEFAULT_IVTC_BACK), // always test P. back=1 can change match distribution on mixed
                         //   content and trigger post=2 blend on frames that would have
                         //   picked P under back=0, producing visible shimmer on SG-1 style
                         //   sources. Opt-in via back=1 for cleaner deterministic film sources.
    y0(FILTER_DEFAULT_IVTC_Y0),
    y1(FILTER_DEFAULT_IVTC_Y1), // 0,0 = no exclusion band
    nt(FILTER_DEFAULT_IVTC_NT),
    cthresh(FILTER_DEFAULT_IVTC_CTHRESH),
    combPel(FILTER_DEFAULT_IVTC_COMBPEL),
    scThresh(FILTER_DEFAULT_IVTC_SCTHRESH),
    cadenceLock(FILTER_DEFAULT_IVTC_CADENCE_LOCK), // -1 = auto (enable when guide>=1 in init), 0 = off, 1 = on.
                         //   Auto-on is safe because guide>=1 implies the user expects
                         //   pulldown content; the tracker is inert on pure progressive
                         //   or hard-interlaced-with-no-pattern input (history collects
                         //   but no phase ever reaches 4/5 fit). Explicit cadlock=off
                         //   available for edge cases with unusual sources.
    gthresh(FILTER_DEFAULT_IVTC_GTHRESH), // pattern-override tolerance, percent. 10 = adopt the
                         //   cadence-predicted match when its argmin-score differs from
                         //   the raw argmin winner by less than 10%. 0 disables override.
    expand(FILTER_DEFAULT_IVTC_EXPAND), // -1 = auto (enable when guide>=1 && input is soft-telecine).
                         //   DGDecode-style internal RFF expansion: 4 coded frames →
                         //   5 ring entries per 3:2 pulldown cycle. Forces cycle=5,
                         //   drop=1 internally; external baseFps unchanged.
    mixed(FILTER_DEFAULT_IVTC_MIXED),
    vthresh(FILTER_DEFAULT_IVTC_VTHRESH), // post-assembly cComb veto threshold (TFM vmetric analogue).
                         //   Layered on top of the picstruct-class applyBlend gate: when
                         //   the gate fires, blend is vetoed if chosenCombScore < vthresh.
                         //   Default 50 sits below combThreshProg (65) so it only filters
                         //   strongMatch-branch false positives on very clean frames, never
                         //   frames the cComb-gated branches caught. 0 disables the veto.
    hysteresis(FILTER_DEFAULT_IVTC_HYSTERESIS),
    log(FILTER_DEFAULT_IVTC_LOG),
    logPath() {

}

bool VppIvtc::operator==(const VppIvtc &x) const {
    return enable == x.enable
        && tff == x.tff
        && guide == x.guide
        && post == x.post
        && cycle == x.cycle
        && drop == x.drop
        && combThresh == x.combThresh
        && cleanFrac == x.cleanFrac
        && dthresh == x.dthresh
        && chroma == x.chroma
        && back == x.back
        && y0 == x.y0
        && y1 == x.y1
        && nt == x.nt
        && cthresh == x.cthresh
        && combPel == x.combPel
        && scThresh == x.scThresh
        && cadenceLock == x.cadenceLock
        && gthresh == x.gthresh
        && vthresh == x.vthresh
        && expand == x.expand
        && mixed == x.mixed
        && hysteresis == x.hysteresis
        && log == x.log
        && logPath == x.logPath;
}
bool VppIvtc::operator!=(const VppIvtc &x) const {
    return !(*this == x);
}

tstring VppIvtc::print() const {
    tstring cycleStr;
    if (cycle < 0) {
        cycleStr = _T("auto");
    } else if (cycle == 0) {
        cycleStr = _T("off");
    } else {
        cycleStr = strsprintf(_T("%d/%d"), cycle, drop);
    }
    tstring bandStr;
    if (y0 == 0 && y1 == 0) {
        bandStr = _T("off");
    } else {
        bandStr = strsprintf(_T("%d..%d"), y0, y1);
    }
    tstring str = strsprintf(_T("ivtc: guide=%d, post=%d, cycle=%s, combthresh %.3f, cleanfrac %.3f, dthresh=%d, chroma=%s, back=%d, band=%s,\n")
        _T("                         cadlock=%s, gthresh=%d, vthresh=%d, expand=%s, mixed=%s, hys %.2f, tff=%s, log %s"),
        guide, post,
        cycleStr.c_str(),
        combThresh, cleanFrac, dthresh, chroma ? _T("on") : _T("off"),
        back, bandStr.c_str(),
        (cadenceLock < 0) ? _T("auto") : (cadenceLock ? _T("on") : _T("off")),
        gthresh, vthresh,
        (expand < 0) ? _T("auto") : (expand ? _T("on") : _T("off")),
        mixed ? _T("on") : _T("off"),
        hysteresis,
        (tff < 0) ? _T("auto") : (tff ? _T("on") : _T("off")),
        log ? _T("on") : _T("off"));
    if (nt != FILTER_DEFAULT_IVTC_NT || cthresh != FILTER_DEFAULT_IVTC_CTHRESH || combPel != FILTER_DEFAULT_IVTC_COMBPEL) {
        str += strsprintf(_T(", nt %d, cthresh %d, combpel %d"), nt, cthresh, combPel);
    }
    if (scThresh > 0.0f) {
        str += strsprintf(_T(", scthresh %.3f"), scThresh);
    }
    return str;
}


VppMpdecimate::VppMpdecimate() :
    enable(false),
    lo(FILTER_DEFAULT_MPDECIMATE_LO),
    hi(FILTER_DEFAULT_MPDECIMATE_HI),
    max(FILTER_DEFAULT_MPDECIMATE_MAX),
    keep(FILTER_DEFAULT_MPDECIMATE_KEEP),
    frac(FILTER_DEFAULT_MPDECIMATE_FRAC),
    log(FILTER_DEFAULT_MPDECIMATE_LOG) {

}

bool VppMpdecimate::operator==(const VppMpdecimate& x) const {
    return enable == x.enable
        && lo == x.lo
        && hi == x.hi
        && max == x.max
        && keep == x.keep
        && frac == x.frac
        && log == x.log;
}
bool VppMpdecimate::operator!=(const VppMpdecimate& x) const {
    return !(*this == x);
}

tstring VppMpdecimate::print() const {
    return strsprintf(_T("mpdecimate: hi %d, lo %d, frac %.2f, max %d, keep %d, log %s"),
        hi, lo, frac, max, keep,
        log ? _T("on") : _T("off"));
}

VppPad::VppPad() :
    enable(false),
    left(0),
    top(0),
    right(0),
    bottom(0) {

}

bool VppPad::operator==(const VppPad& x) const {
    return enable == x.enable
        && left == x.left
        && top == x.top
        && right == x.right
        && bottom == x.bottom;
}
bool VppPad::operator!=(const VppPad& x) const {
    return !(*this == x);
}

tstring VppPad::print() const {
    return strsprintf(_T("(right=%d, left=%d, top=%d, bottom=%d)"),
        right, left, top, bottom);
}

VppKnn::VppKnn() :
    enable(false),
    radius(FILTER_DEFAULT_KNN_RADIUS),
    d(FILTER_DEFAULT_KNN_D),
    strength(FILTER_DEFAULT_KNN_STRENGTH),
    lerpC(FILTER_DEFAULT_KNN_LERPC),
    weight_threshold(FILTER_DEFAULT_KNN_WEIGHT_THRESHOLD),
    lerp_threshold(FILTER_DEFAULT_KNN_LERPC_THRESHOLD) {
}

bool VppKnn::operator==(const VppKnn &x) const {
    return enable == x.enable
        && radius == x.radius
        && d == x.d
        && strength == x.strength
        && lerpC == x.lerpC
        && weight_threshold == x.weight_threshold
        && lerp_threshold == x.lerp_threshold;
}
bool VppKnn::operator!=(const VppKnn &x) const {
    return !(*this == x);
}

tstring VppKnn::print() const {
    return strsprintf(
        _T("denoise(knn): radius %d, d %d, strength %.2f, lerp %.2f\n")
        _T("                              th_weight %.2f, th_lerp %.2f"),
        radius, d, strength, lerpC,
        weight_threshold, lerp_threshold);
}

VppNLMeans::VppNLMeans() :
    enable(false),
    sigma(FILTER_DEFAULT_NLMEANS_FILTER_SIGMA),
    patchSize(FILTER_DEFAULT_NLMEANS_PATCH_SIZE),
    searchSize(FILTER_DEFAULT_NLMEANS_SEARCH_SIZE),
    h(FILTER_DEFAULT_NLMEANS_H),
    d(FILTER_DEFAULT_NLMEANS_D),
    searchSizeT(FILTER_DEFAULT_NLMEANS_SEARCH_SIZE),
    fp16(VppNLMeansFP16Opt::BlockDiff),
    sharedMem(true),
    processChroma(true) {
}

bool VppNLMeans::operator==(const VppNLMeans &x) const {
    return enable == x.enable
        && sigma == x.sigma
        && patchSize == x.patchSize
        && searchSize == x.searchSize
        && h == x.h
        && d == x.d
        && searchSizeT == x.searchSizeT
        && fp16 == x.fp16
        && sharedMem == x.sharedMem
        && processChroma == x.processChroma;
}
bool VppNLMeans::operator!=(const VppNLMeans &x) const {
    return !(*this == x);
}

tstring VppNLMeans::print() const {
    return strsprintf(
        _T("denoise(nlmeans): sigma %.3f, h %.3f, patch %d, search %d, d %d, search_t %d, fp16 %s, chroma %s"),
        sigma, h, patchSize, searchSize, d, searchSizeT, get_cx_desc(list_vpp_nlmeans_fp16, fp16), processChroma ? _T("on") : _T("off"));
}

VppPmd::VppPmd() :
    enable(false),
    strength(FILTER_DEFAULT_PMD_STRENGTH),
    threshold(FILTER_DEFAULT_PMD_THRESHOLD),
    applyCount(FILTER_DEFAULT_PMD_APPLY_COUNT),
    useExp(FILTER_DEFAULT_PMD_USE_EXP) {

}

bool VppPmd::operator==(const VppPmd& x) const {
    return enable == x.enable
        && strength == x.strength
        && threshold == x.threshold
        && applyCount == x.applyCount
        && useExp == x.useExp;
}
bool VppPmd::operator!=(const VppPmd& x) const {
    return !(*this == x);
}

tstring VppPmd::print() const {
    return strsprintf(_T("denoise(pmd): strength %d, threshold %d, apply %d, exp %d"),
        (int)strength, (int)threshold, applyCount, useExp);
}

VppHqdn3d::VppHqdn3d() :
    enable(false),
    luma_spatial(FILTER_DEFAULT_HQDN3D_LUMA_SPATIAL),
    chroma_spatial(FILTER_DEFAULT_HQDN3D_CHROMA_SPATIAL),
    luma_temporal(FILTER_DEFAULT_HQDN3D_LUMA_TEMPORAL),
    chroma_temporal(FILTER_DEFAULT_HQDN3D_CHROMA_TEMPORAL) {

}

bool VppHqdn3d::operator==(const VppHqdn3d& x) const {
    return enable == x.enable
        && luma_spatial == x.luma_spatial
        && chroma_spatial == x.chroma_spatial
        && luma_temporal == x.luma_temporal
        && chroma_temporal == x.chroma_temporal;
}
bool VppHqdn3d::operator!=(const VppHqdn3d& x) const {
    return !(*this == x);
}

VppDenoiseBm3d::VppDenoiseBm3d() :
    enable(false),
    sigma(FILTER_DEFAULT_DENOISE_BM3D_SIGMA),
    block_step(FILTER_DEFAULT_DENOISE_BM3D_BLOCK_STEP),
    group_size(FILTER_DEFAULT_DENOISE_BM3D_GROUP_SIZE),
    bm_range(FILTER_DEFAULT_DENOISE_BM3D_BM_RANGE),
    radius(FILTER_DEFAULT_DENOISE_BM3D_RADIUS),
    chroma(FILTER_DEFAULT_DENOISE_BM3D_CHROMA) {
}

bool VppDenoiseBm3d::operator==(const VppDenoiseBm3d &x) const {
    return enable     == x.enable
        && sigma      == x.sigma
        && block_step == x.block_step
        && group_size == x.group_size
        && bm_range   == x.bm_range
        && radius     == x.radius
        && chroma     == x.chroma;
}
bool VppDenoiseBm3d::operator!=(const VppDenoiseBm3d &x) const {
    return !(*this == x);
}

tstring VppDenoiseBm3d::print() const {
    return strsprintf(_T("bm3d: sigma %.2f, block_step %d, group %d, bm_range %d, radius %d, chroma %s"),
        sigma, block_step, group_size, bm_range, radius,
        chroma ? _T("on") : _T("off"));
}

tstring VppHqdn3d::print() const {
    return strsprintf(_T("hqdn3d: luma_spatial %.2f, chroma_spatial %.2f, luma_temporal %.2f, chroma_temporal %.2f"),
        luma_spatial, chroma_spatial, luma_temporal, chroma_temporal);
}

VppDescale::VppDescale() :
    enable(false),
    kernel(VppDescaleKernel::Bicubic),
    width(0),
    height(0),
    b(FILTER_DEFAULT_DESCALE_BICUBIC_B),
    c(FILTER_DEFAULT_DESCALE_BICUBIC_C),
    src_left(FILTER_DEFAULT_DESCALE_SRC_LEFT),
    src_top(FILTER_DEFAULT_DESCALE_SRC_TOP),
    src_width(0.0f),
    src_height(0.0f),
    border(VppDescaleBorder::Mirror),
    autoDetect(false),
    search_min(0),
    search_max(0),
    search_step(FILTER_DEFAULT_DESCALE_SEARCH_STEP),
    detect_frames(FILTER_DEFAULT_DESCALE_DETECT_FRAMES),
    show_scores(false) {
}

bool VppDescale::operator==(const VppDescale &x) const {
    return enable == x.enable
        && kernel == x.kernel
        && width == x.width
        && height == x.height
        && b == x.b
        && c == x.c
        && src_left == x.src_left
        && src_top == x.src_top
        && src_width == x.src_width
        && src_height == x.src_height
        && border == x.border
        && autoDetect == x.autoDetect
        && search_min == x.search_min
        && search_max == x.search_max
        && search_step == x.search_step
        && detect_frames == x.detect_frames
        && show_scores == x.show_scores;
}

bool VppDescale::operator!=(const VppDescale &x) const {
    return !(*this == x);
}

tstring VppDescale::print() const {
    tstring extras;
    if (kernel == VppDescaleKernel::Bicubic) {
        extras = strsprintf(_T(", b %.3f, c %.3f"), b, c);
    }
    if (src_left != FILTER_DEFAULT_DESCALE_SRC_LEFT || src_top != FILTER_DEFAULT_DESCALE_SRC_TOP) {
        extras += strsprintf(_T(", src_left %.3f, src_top %.3f"), src_left, src_top);
    }
    if (border != VppDescaleBorder::Mirror) {
        extras += strsprintf(_T(", border %s"), get_cx_desc(list_vpp_descale_border, (int)border));
    }
    if (autoDetect) {
        extras += strsprintf(_T(", auto (search %d-%d step %d detect_frames %d)"),
            search_min, search_max, search_step, detect_frames);
        return strsprintf(_T("descale: kernel %s%s"),
            get_cx_desc(list_vpp_descale_kernel, (int)kernel), extras.c_str());
    }
    return strsprintf(_T("descale: kernel %s, target %dx%d%s"),
        get_cx_desc(list_vpp_descale_kernel, (int)kernel), width, height, extras.c_str());
}

VppOnnx::VppOnnx() :
    enable(false),
    modelFile(),
    device(_T("GPU.0")),
    interop(_T("auto")),
    provider(_T("auto")),
    precision(_T("auto")),
    cacheDir(),
    colormatrix(RGY_MATRIX_AUTO),
    colormatrixOut(RGY_MATRIX_AUTO),
    colorrange(RGY_COLORRANGE_AUTO),
    colorspace(_T("rgb")),
    noise(15),
    frames(1),
    maskFile(),
    postResizeW(0),
    postResizeH(0),
    postResizeAlgo(RGY_VPP_RESIZE_AUTO) {

}

bool VppOnnx::operator==(const VppOnnx &x) const {
    return enable == x.enable
        && modelFile == x.modelFile
        && device == x.device
        && interop == x.interop
        && provider == x.provider
        && precision == x.precision
        && cacheDir == x.cacheDir
        && colormatrix == x.colormatrix
        && colormatrixOut == x.colormatrixOut
        && colorrange == x.colorrange
        && colorspace == x.colorspace
        && noise == x.noise
        && frames == x.frames
        && maskFile == x.maskFile
        && postResizeW == x.postResizeW
        && postResizeH == x.postResizeH
        && postResizeAlgo == x.postResizeAlgo;
}
bool VppOnnx::operator!=(const VppOnnx &x) const {
    return !(*this == x);
}

tstring VppOnnx::print() const {
    tstring s = strsprintf(_T("model=%s"), modelFile.c_str());
#if ENCODER_NVENC
    s += strsprintf(_T(",provider=%s"), provider.c_str());
    s += strsprintf(_T(",prec=%s"), precision.c_str());
    if (!cacheDir.empty()) {
        s += strsprintf(_T(",cache_dir=%s"), cacheDir.c_str());
    }
#elif ENABLE_OPENVINO
    s += strsprintf(_T(",device=%s"), device.c_str());
    s += strsprintf(_T(",interop=%s"), interop.c_str());
    s += strsprintf(_T(",prec=%s"), precision.c_str());
    if (!cacheDir.empty()) {
        s += strsprintf(_T(",cache_dir=%s"), cacheDir.c_str());
    }
#endif
    s += strsprintf(_T(",colormatrix=%s"), get_cx_desc(list_colormatrix, colormatrix));
    if (colormatrixOut != RGY_MATRIX_AUTO) {
        s += strsprintf(_T(",colormatrix_out=%s"), get_cx_desc(list_colormatrix, colormatrixOut));
    }
    s += strsprintf(_T(",colorrange=%s"), get_cx_desc(list_colorrange, colorrange));
    s += strsprintf(_T(",colorspace=%s"), colorspace.c_str());
    s += strsprintf(_T(",noise=%d"), noise);
    if (frames > 1) {
        s += strsprintf(_T(",frames=%d"), frames);
    }
    if (!maskFile.empty()) {
        s += strsprintf(_T(",mask=%s"), maskFile.c_str());
    }
    if (postResizeW != 0 && postResizeH != 0) {
        s += strsprintf(_T(",out_res=%dx%d"), postResizeW, postResizeH);
        s += strsprintf(_T(",resize=%s"), get_cx_desc(list_vpp_resize, postResizeAlgo));
    }
    return s;
}

VppRifeOV::VppRifeOV() :
    enable(false),
    modelFile(),
    device(_T("GPU.0")),
    multi(2),
    fps(),
    colormatrix(_T("auto")),
    colorrange(_T("auto")) {
}

bool VppRifeOV::operator==(const VppRifeOV &x) const {
    return enable == x.enable
        && modelFile == x.modelFile
        && device == x.device
        && multi == x.multi
        && fps == x.fps
        && colormatrix == x.colormatrix
        && colorrange == x.colorrange;
}

bool VppRifeOV::operator!=(const VppRifeOV &x) const {
    return !(*this == x);
}

tstring VppRifeOV::print() const {
    return strsprintf(_T("model=%s,device=%s,multi=%d,colormatrix=%s,colorrange=%s"),
        modelFile.c_str(), device.c_str(), multi, colormatrix.c_str(), colorrange.c_str());
}

const CX_DESC list_vpp_onnx_deint_mode[] = {
    { _T("bob"),    (int)VppOnnxDeintMode::Bob },
    { _T("normal"), (int)VppOnnxDeintMode::Normal },
    { nullptr, 0 }
};

VppOnnxDeint::VppOnnxDeint() :
    enable(false),
    operation(VppOnnxDeintOperation::Unspecified),
    modelFile(),
    device(_T("GPU.0")),
    precision(_T("fp32")),
    mode(VppOnnxDeintMode::Bob),
    colormatrix(RGY_MATRIX_AUTO),
    colorrange(RGY_COLORRANGE_AUTO) {
}

bool VppOnnxDeint::operator==(const VppOnnxDeint& x) const {
    return enable == x.enable
        && (operation == VppOnnxDeintOperation::VhsRestore) == (x.operation == VppOnnxDeintOperation::VhsRestore)
        && modelFile == x.modelFile
        && device == x.device
        && precision == x.precision
        && mode == x.mode
        && colormatrix == x.colormatrix
        && colorrange == x.colorrange;
}

bool VppOnnxDeint::operator!=(const VppOnnxDeint& x) const {
    return !(*this == x);
}

tstring VppOnnxDeint::print() const {
    return strsprintf(_T("model=%s,device=%s,precision=%s,mode=%s,colormatrix=%s,colorrange=%s"),
        modelFile.c_str(), device.c_str(), precision.c_str(), get_cx_desc(list_vpp_onnx_deint_mode, (int)mode),
        get_cx_desc(list_colormatrix, colormatrix), get_cx_desc(list_colorrange, colorrange));
}

VppAnime4k::VppAnime4k() :
    enable(false),
    mode(VppAnime4kMode::Original),
    scale(FILTER_DEFAULT_ANIME4K_SCALE),
    strength(FILTER_DEFAULT_ANIME4K_STRENGTH),
    chromaResize(VppAnime4kChromaResize::Spline36),
    chroma(true),
    darken(VppAnime4kDarken::Off),
    thin(VppAnime4kThin::Off),
    denoise(VppAnime4kDenoise::Off),
    denoiseIntensity(0.1f),
    denoiseSpatial(1.0f),
    denoiseCurve(1.0f),
    denoiseHistReg(-1.0f),
    prefilterDenoise(VppAnime4kDenoise::Off),
    clampHighlights(false),
    antiring(0.0f),
    postResizeW(0),
    postResizeH(0),
    postResizeAlgo(RGY_VPP_RESIZE_AUTO) {
}

bool VppAnime4k::operator==(const VppAnime4k &x) const {
    return enable           == x.enable
        && mode             == x.mode
        && scale            == x.scale
        && strength         == x.strength
        && chromaResize     == x.chromaResize
        && chroma           == x.chroma
        && darken           == x.darken
        && thin             == x.thin
        && denoise          == x.denoise
        && denoiseIntensity == x.denoiseIntensity
        && denoiseSpatial   == x.denoiseSpatial
        && denoiseCurve     == x.denoiseCurve
        && denoiseHistReg   == x.denoiseHistReg
        && prefilterDenoise == x.prefilterDenoise
        && clampHighlights  == x.clampHighlights
        && antiring         == x.antiring
        && postResizeW      == x.postResizeW
        && postResizeH      == x.postResizeH
        && postResizeAlgo   == x.postResizeAlgo;
}
bool VppAnime4k::operator!=(const VppAnime4k &x) const {
    return !(*this == x);
}

tstring VppAnime4k::print() const {
    tstring prefilterExtra;
    if (prefilterDenoise != VppAnime4kDenoise::Off) {
        prefilterExtra = strsprintf(_T(", prefilter_denoise %s"),
            get_cx_desc(list_vpp_anime4k_denoise, (int)prefilterDenoise));
    }
    tstring clampExtra;
    if (clampHighlights) {
        clampExtra = _T(", clamp_highlights on");
    }
    prefilterExtra += clampExtra;
    if (antiring > 0.0f) {
        prefilterExtra += strsprintf(_T(", antiring %.2f"), antiring);
    }
    if (postResizeW > 0 && postResizeH > 0) {
        prefilterExtra += strsprintf(_T(", out_res %dx%d (%s)"),
            postResizeW, postResizeH, get_cx_desc(list_vpp_resize, (int)postResizeAlgo));
    }
    tstring extras;
    const bool darkenEncodedInMode = (mode == VppAnime4kMode::DarkenHQ && darken == VppAnime4kDarken::HQ);
    const bool thinEncodedInMode   = (mode == VppAnime4kMode::ThinHQ   && thin   == VppAnime4kThin::HQ);
    if (darken != VppAnime4kDarken::Off && !darkenEncodedInMode) {
        extras += strsprintf(_T(", darken %s"),
            get_cx_desc(list_vpp_anime4k_darken, (int)darken));
    }
    if (thin != VppAnime4kThin::Off && !thinEncodedInMode) {
        extras += strsprintf(_T(", thin %s"),
            get_cx_desc(list_vpp_anime4k_thin, (int)thin));
    }
    if (denoise != VppAnime4kDenoise::Off) {
        if (denoiseHistReg >= 0.0f) {
            extras += strsprintf(_T(", denoise %s (intensity %.2f, spatial %.2f, curve %.2f, hist_reg %.2f)"),
                get_cx_desc(list_vpp_anime4k_denoise, (int)denoise),
                denoiseIntensity, denoiseSpatial, denoiseCurve, denoiseHistReg);
        } else {
            extras += strsprintf(_T(", denoise %s (intensity %.2f, spatial %.2f, curve %.2f)"),
                get_cx_desc(list_vpp_anime4k_denoise, (int)denoise),
                denoiseIntensity, denoiseSpatial, denoiseCurve);
        }
    }
    extras += prefilterExtra;
    return strsprintf(_T("anime4k: mode %s, scale %dx, strength %.2f, chroma_resize %s%s"),
        get_cx_desc(list_vpp_anime4k_mode, (int)mode),
        scale, strength,
        get_cx_desc(list_vpp_anime4k_chroma_resize, (int)chromaResize),
        extras.c_str());
}

VppSmooth::VppSmooth() :
    enable(false),
    quality(FILTER_DEFAULT_SMOOTH_QUALITY),
    qp(FILTER_DEFAULT_SMOOTH_QP),
    prec(VPP_FP_PRECISION_AUTO),
    useQPTable(false),
    strength(FILTER_DEFAULT_SMOOTH_STRENGTH),
    threshold(FILTER_DEFAULT_SMOOTH_THRESHOLD),
    bratio(FILTER_DEFAULT_SMOOTH_B_RATIO),
    maxQPTableErrCount(FILTER_DEFAULT_SMOOTH_MAX_QPTABLE_ERR) {

}

bool VppSmooth::operator==(const VppSmooth &x) const {
    return enable == x.enable
        && quality == x.quality
        && qp == x.qp
        && prec == x.prec
        && useQPTable == x.useQPTable
        && strength == x.strength
        && threshold == x.threshold
        && bratio == x.bratio
        && maxQPTableErrCount == x.maxQPTableErrCount;
}
bool VppSmooth::operator!=(const VppSmooth &x) const {
    return !(*this == x);
}

tstring VppSmooth::print() const {
    //return strsprintf(_T("smooth: quality %d, qp %d, threshold %.1f, strength %.1f, mode %d, use_bframe_qp %s"), quality, qp, threshold, strength, mode, use_bframe_qp ? _T("yes") : _T("no"));
    tstring str = strsprintf(_T("smooth: quality %d, qp %d, prec %s"), quality, qp, get_cx_desc(list_vpp_fp_prec, prec));
    if (useQPTable) {
        str += strsprintf(_T(", use QP table on"));
    }
    return str;
}

VppDenoiseDct::VppDenoiseDct() :
    enable(false),
    sigma(FILTER_DEFAULT_DENOISE_DCT_SIGMA),
    sigma2(FILTER_DEFAULT_DENOISE_DCT_SIGMA2),
    sigma3(FILTER_DEFAULT_DENOISE_DCT_SIGMA3),
    sigma4(FILTER_DEFAULT_DENOISE_DCT_SIGMA4),
    step(FILTER_DEFAULT_DENOISE_DCT_STEP),
    block_size(FILTER_DEFAULT_DENOISE_DCT_BLOCK_SIZE) {

}

bool VppDenoiseDct::operator==(const VppDenoiseDct &x) const {
    return enable == x.enable
        && sigma == x.sigma
        && sigma2 == x.sigma2
        && sigma3 == x.sigma3
        && sigma4 == x.sigma4
        && step == x.step
        && block_size == x.block_size;
}
bool VppDenoiseDct::operator!=(const VppDenoiseDct &x) const {
    return !(*this == x);
}

tstring VppDenoiseDct::print() const {
    tstring str = strsprintf(_T("denoise-dct: sigma %.2f"), sigma);
    if (sigma2 > 0.0f || sigma3 > 0.0f || sigma4 > 0.0f) {
        str += strsprintf(_T(" (sigma2 %.2f, sigma3 %.2f, sigma4 %.2f)"),
            (sigma2 > 0.0f) ? sigma2 : sigma,
            (sigma3 > 0.0f) ? sigma3 : sigma,
            (sigma4 > 0.0f) ? sigma4 : sigma);
    }
    str += strsprintf(_T(", step %d, block_size %d"), step, block_size);
    return str;
}

VppDenoiseFFT3D::VppDenoiseFFT3D() :
    enable(false),
    sigma(FILTER_DEFAULT_DENOISE_FFT3D_SIGMA),
    sigma2(FILTER_DEFAULT_DENOISE_FFT3D_SIGMA2),
    sigma3(FILTER_DEFAULT_DENOISE_FFT3D_SIGMA3),
    sigma4(FILTER_DEFAULT_DENOISE_FFT3D_SIGMA4),
    amount(FILTER_DEFAULT_DENOISE_FFT3D_AMOUNT),
    block_size(FILTER_DEFAULT_DENOISE_FFT3D_BLOCK_SIZE),
    overlap(FILTER_DEFAULT_DENOISE_FFT3D_OVERLAP),
    overlap2(FILTER_DEFAULT_DENOISE_FFT3D_OVERLAP2),
    method(FILTER_DEFAULT_DENOISE_FFT3D_METHOD),
    temporal(FILTER_DEFAULT_DENOISE_FFT3D_TEMPORAL),
    bt(FILTER_DEFAULT_DENOISE_FFT3D_BT),
    sharpen(FILTER_DEFAULT_DENOISE_FFT3D_SHARPEN),
    scutoff(FILTER_DEFAULT_DENOISE_FFT3D_SCUTOFF),
    svr(FILTER_DEFAULT_DENOISE_FFT3D_SVR),
    smin(FILTER_DEFAULT_DENOISE_FFT3D_SMIN),
    smax(FILTER_DEFAULT_DENOISE_FFT3D_SMAX),
    degrid(FILTER_DEFAULT_DENOISE_FFT3D_DEGRID),
    signorm(false),
    precision(VppFpPrecision::VPP_FP_PRECISION_AUTO) {

}

bool VppDenoiseFFT3D::operator==(const VppDenoiseFFT3D &x) const {
    return enable == x.enable
        && sigma == x.sigma
        && sigma2 == x.sigma2
        && sigma3 == x.sigma3
        && sigma4 == x.sigma4
        && amount == x.amount
        && block_size == x.block_size
        && overlap == x.overlap
        && overlap2 == x.overlap2
        && method == x.method
        && temporal == x.temporal
        && bt == x.bt
        && sharpen == x.sharpen
        && scutoff == x.scutoff
        && svr == x.svr
        && smin == x.smin
        && smax == x.smax
        && degrid == x.degrid
        && signorm == x.signorm
        && precision == x.precision;
}
bool VppDenoiseFFT3D::operator!=(const VppDenoiseFFT3D &x) const {
    return !(*this == x);
}

tstring VppDenoiseFFT3D::print() const {
    tstring str = strsprintf(_T("denoise-fft3d: sigma %.2f"), sigma);
    if (sigma2 > 0.0f || sigma3 > 0.0f || sigma4 > 0.0f) {
        str += strsprintf(_T(" (sigma2 %.2f, sigma3 %.2f, sigma4 %.2f)"),
            (sigma2 > 0.0f) ? sigma2 : sigma,
            (sigma3 > 0.0f) ? sigma3 : sigma,
            (sigma4 > 0.0f) ? sigma4 : sigma);
    }
    const int bt_eff = (bt != 0) ? bt : (temporal ? 3 : 1);
    str += strsprintf(_T(", strength %.2f, block_size %d\n"
        "                         overlap %.2f, method %d, bt %d, precision %s"),
        amount, block_size, overlap, method, bt_eff, get_cx_desc(list_vpp_fp_prec, precision));
    if (sharpen != 0.0f) {
        str += strsprintf(_T("\n                         sharpen %.2f (scutoff %.2f, svr %.2f, smin %.2f, smax %.2f)"),
            sharpen, scutoff, svr, smin, smax);
    }
    if (degrid > 0.0f) {
        str += strsprintf(_T(", degrid %.2f"), degrid);
    }
    if (signorm) {
        str += _T(", signorm");
    }
    return str;
}

VppDegrain::VppDegrain() :
    enable(false),
    preset(VppDegrainPreset::Custom),
    mode(FILTER_DEFAULT_DEGRAIN_MODE),
    stage(VppDegrainStage::Auto),
    blksize(FILTER_DEFAULT_DEGRAIN_BLKSIZE),
    search(FILTER_DEFAULT_DEGRAIN_SEARCH),
    thsad(FILTER_DEFAULT_DEGRAIN_THSAD),
    thscd1(FILTER_DEFAULT_DEGRAIN_THSCD1),
    thscd2(FILTER_DEFAULT_DEGRAIN_THSCD2),
    pel(FILTER_DEFAULT_DEGRAIN_PEL),
    levels(FILTER_DEFAULT_DEGRAIN_LEVELS),
    overlap(FILTER_DEFAULT_DEGRAIN_OVERLAP),
    delta(FILTER_DEFAULT_DEGRAIN_DELTA),
    tr0(FILTER_DEFAULT_DEGRAIN_TR0),
    rep0(FILTER_DEFAULT_DEGRAIN_REP0),
    searchRefine(FILTER_DEFAULT_DEGRAIN_SEARCH_REFINE),
    subpelInterp(FILTER_DEFAULT_DEGRAIN_SUBPEL_INTERP),
    searchParam(FILTER_DEFAULT_DEGRAIN_SEARCHPARAM),
    pelSearch(FILTER_DEFAULT_DEGRAIN_PELSEARCH),
    searchEarlySad(FILTER_DEFAULT_DEGRAIN_SEARCH_EARLY_SAD),
    spatialEarlySad(FILTER_DEFAULT_DEGRAIN_SPATIAL_EARLY_SAD),
    trueMotion(FILTER_DEFAULT_DEGRAIN_TRUEMOTION),
    lambda(FILTER_DEFAULT_DEGRAIN_LAMBDA),
    lsad(FILTER_DEFAULT_DEGRAIN_LSAD),
    pnew(FILTER_DEFAULT_DEGRAIN_PNEW),
    plevel(FILTER_DEFAULT_DEGRAIN_PLEVEL),
    globalMotion(FILTER_DEFAULT_DEGRAIN_GLOBALMOTION),
    dct(FILTER_DEFAULT_DEGRAIN_DCT),
    useFlag(FILTER_DEFAULT_DEGRAIN_USEFLAG),
    thsadc(FILTER_DEFAULT_DEGRAIN_THSADC),
    chroma(FILTER_DEFAULT_DEGRAIN_CHROMA),
    binomial(FILTER_DEFAULT_DEGRAIN_BINOMIAL),
    tvRange(FILTER_DEFAULT_DEGRAIN_TV_RANGE),
    mvSpatialRefine(FILTER_DEFAULT_DEGRAIN_MV_SPATIAL_REFINE) {
}

bool VppDegrain::operator==(const VppDegrain &x) const {
    return enable == x.enable
        && preset == x.preset
        && mode == x.mode
        && stage == x.stage
        && blksize == x.blksize
        && search == x.search
        && thsad == x.thsad
        && thscd1 == x.thscd1
        && thscd2 == x.thscd2
        && pel == x.pel
        && levels == x.levels
        && overlap == x.overlap
        && delta == x.delta
        && tr0 == x.tr0
        && rep0 == x.rep0
        && searchRefine == x.searchRefine
        && subpelInterp == x.subpelInterp
        && searchParam == x.searchParam
        && pelSearch == x.pelSearch
        && searchEarlySad == x.searchEarlySad
        && spatialEarlySad == x.spatialEarlySad
        && trueMotion == x.trueMotion
        && lambda == x.lambda
        && lsad == x.lsad
        && pnew == x.pnew
        && plevel == x.plevel
        && globalMotion == x.globalMotion
        && dct == x.dct
        && useFlag == x.useFlag
        && thsadc == x.thsadc
        && chroma == x.chroma
        && binomial == x.binomial
        && tvRange == x.tvRange
        && mvSpatialRefine == x.mvSpatialRefine;
}
bool VppDegrain::operator!=(const VppDegrain &x) const {
    return !(*this == x);
}

tstring VppDegrain::print() const {
    return strsprintf(_T("degrain: preset %s, mode %s, stage %s, blksize %d, search %d, thsad %d, thsadc %d, thscd1 %d, thscd2 %d, pel %d, levels %d, overlap %d, delta %d, tr0 %d, rep0 %d, search_refine %d, subpelinterp %d, searchparam %d, pelsearch %d, search_early_sad %d, spatial_early_sad %d, truemotion %s, lambda %d, lsad %d, pnew %d, plevel %d, globalmotion %s, dct %d, useflag %d, chroma %s, binomial %s, tv_range %s, mv_spatial_refine %d"),
        get_cx_desc(list_vpp_degrain_preset, (int)preset), get_cx_desc(list_vpp_degrain_mode, (int)mode), get_cx_desc(list_vpp_degrain_stage, (int)stage), blksize, search, thsad, thsadc, thscd1, thscd2, pel, levels, overlap, delta, tr0, rep0, searchRefine,
        subpelInterp, searchParam, pelSearch, searchEarlySad, spatialEarlySad, trueMotion ? _T("true") : _T("false"), lambda, lsad, pnew, plevel, globalMotion ? _T("true") : _T("false"), dct, useFlag,
        chroma ? _T("true") : _T("false"), binomial < 0 ? _T("auto") : (binomial ? _T("true") : _T("false")), tvRange ? _T("true") : _T("false"),
        mvSpatialRefine);
}

VppRtgmc::VppRtgmc() :
    enable(false),
    preset(VppRtgmcPreset::Faster),
    tuning(VppRtgmcTuning::None),
    border(false),
    lossless(0),
    inputType(0),
    progSADMask(10.0f),
    progSADMaskGamma(1.0f),
    mvSpatialRefine(FILTER_DEFAULT_RTGMC_MV_SPATIAL_REFINE),
    sourceMatch(0),
    matchTR1(1),
    matchTR2(1),
    matchEnhance(0.5f),
    bob(),
    searchPrefilter(),
    analyze(),
    noise(),
    edi(),
    matchEdi(),
    tr1(),
    rep1(),
    retouch(),
    tr2(),
    rep2() {
    bob.enable = true;
    searchPrefilter.enable = true;
    analyze.enable = true;
    analyze.mode = VppDegrainMode::Analyze;
    analyze.stage = VppDegrainStage::TR1;
    edi.enable = true;
    matchEdi.enable = true;
    tr1.enable = true;
    tr1.mode = VppDegrainMode::Degrain;
    tr1.stage = VppDegrainStage::TR1;
    rep1.enable = true;
    rep1.stage = VppRtgmcShimmerRepairStage::Rep1;
    retouch.enable = true;
    tr2.enable = true;
    tr2.mode = VppDegrainMode::Degrain;
    tr2.stage = VppDegrainStage::TR2;
    rep2.enable = true;
    rep2.stage = VppRtgmcShimmerRepairStage::Rep2;

    for (auto *stagePrm : { &analyze, &tr1, &tr2 }) {
        stagePrm->blksize = 16;
        stagePrm->overlap = 8;
        stagePrm->search = 4;
        stagePrm->pel = 2;
        stagePrm->levels = 2;
        stagePrm->subpelInterp = 2;
        stagePrm->searchParam = 2;
        stagePrm->pelSearch = 2;
        stagePrm->trueMotion = false;
        stagePrm->lambda = 400;
        stagePrm->lsad = 400;
        stagePrm->pnew = 25;
        stagePrm->plevel = 0;
        stagePrm->globalMotion = true;
        stagePrm->dct = 0;
        stagePrm->mvSpatialRefine = mvSpatialRefine;
    }
    tr1.thsad = 10 * 8 * 8;
    tr2.thsad = 4 * 8 * 8;
    searchPrefilter.tr0 = 2;
    searchPrefilter.rep0Thin = 4;
    searchPrefilter.rep0Pad = 0;
    searchPrefilter.searchRefine = 3;
    searchPrefilter.chromaMotion = true;
    for (auto *stagePrm : { &analyze, &tr1, &tr2 }) {
        stagePrm->tr0 = searchPrefilter.tr0;
        stagePrm->rep0 = searchPrefilter.rep0Thin;
        stagePrm->searchRefine = searchPrefilter.searchRefine;
        stagePrm->chroma = searchPrefilter.chromaMotion;
    }
    edi.mode = VppRtgmcEdiMode::NNEDI3;
    matchEdi.mode = edi.mode;
    analyze.delta = 2;
    tr1.delta = 2;
    tr2.delta = 1;
    rep2.repThin = 4;
    rep2.repPad = 0;
    retouch.smode = 2;
    retouch.slmode = 2;
    retouch.slrad = 1;
    retouch.sbb = 1;
    noise.denoiser = VppRtgmcNoiseDenoiser::FFT3D;
    retouch.tr1 = tr1.delta;
    retouch.tr2 = tr2.delta;
    apply_vpp_rtgmc_preset(*this, preset, tuning);
}

int get_vpp_rtgmc_search_early_sad(VppRtgmcPreset preset) {
    static const int searchEarlySad[] = { 0, 0, 0, 0, 8, 8, 16, 16, 16, 16, 16 };
    const int p = clamp((int)preset, (int)VppRtgmcPreset::Placebo, (int)VppRtgmcPreset::Draft);
    return searchEarlySad[p];
}

void apply_vpp_rtgmc_preset(VppRtgmc& rtgmc, VppRtgmcPreset preset, VppRtgmcTuning tuning) {
    const int p = clamp((int)preset, (int)VppRtgmcPreset::Placebo, (int)VppRtgmcPreset::Draft);

    const auto upTo = [p](VppRtgmcPreset key) { return p <= (int)key; };
    const auto is   = [p](VppRtgmcPreset key) { return p == (int)key; };

    const int tr0          = upTo(VppRtgmcPreset::Fast)      ? 2
                           : upTo(VppRtgmcPreset::UltraFast) ? 1 : 0;
    const int tr1          = upTo(VppRtgmcPreset::Slower)    ? 2 : 1;
    const int tr2          = is(VppRtgmcPreset::Placebo)     ? 3
                           : is(VppRtgmcPreset::VerySlow)    ? 2
                           : upTo(VppRtgmcPreset::Medium)    ? 1 : 0;
    const int rep0Thin     = upTo(VppRtgmcPreset::Slow)      ? 4
                           : upTo(VppRtgmcPreset::Fast)      ? 3 : 0;
    const int rep1Thin     = 0;
    const int rep2Thin     = upTo(VppRtgmcPreset::VeryFast)  ? 4
                           : upTo(VppRtgmcPreset::UltraFast) ? 3 : 0;
    const VppRtgmcEdiMode ediMode = upTo(VppRtgmcPreset::SuperFast) ? VppRtgmcEdiMode::NNEDI3
                                  : is(VppRtgmcPreset::UltraFast)   ? VppRtgmcEdiMode::RepYadif
                                  : VppRtgmcEdiMode::Bob;
    const int nnsize       = upTo(VppRtgmcPreset::Slow)      ? 1
                           : upTo(VppRtgmcPreset::Fast)      ? 5 : 4;
    const int nneurons     = upTo(VppRtgmcPreset::VerySlow)  ? 2
                           : upTo(VppRtgmcPreset::Medium)    ? 1 : 0;
    const int ediqual      = 1;
    const int smode        = upTo(VppRtgmcPreset::UltraFast) ? 2 : 0;
    const int slmode       = upTo(VppRtgmcPreset::VeryFast)  ? 2 : 0;
    const int slrad        = is(VppRtgmcPreset::Placebo)     ? 3 : 1;
    const int sbb          = is(VppRtgmcPreset::Placebo)     ? 3
                           : upTo(VppRtgmcPreset::Slower)    ? 1 : 0;
    const int searchRefine = upTo(VppRtgmcPreset::Medium)    ? 3
                           : upTo(VppRtgmcPreset::VeryFast)  ? 2
                           : upTo(VppRtgmcPreset::UltraFast) ? 1 : 0;
    const int subpel       = upTo(VppRtgmcPreset::Slow)      ? 2 : 1;
    const int search       = is(VppRtgmcPreset::Placebo)     ? 5
                           : upTo(VppRtgmcPreset::VeryFast)  ? 4 : 0;
    const int searchparam  = upTo(VppRtgmcPreset::Faster)    ? 2 : 1;
    const int pelsearch    = upTo(VppRtgmcPreset::Slow)      ? 2 : 1;
    const bool chroma      = upTo(VppRtgmcPreset::Slower);
    const bool precise     = upTo(VppRtgmcPreset::VerySlow);
    const float progSADMask = upTo(VppRtgmcPreset::Medium)   ? 10.0f : 0.0f;

    const int bs = tuning == VppRtgmcTuning::DVHD ? 32 : 16;
    const int bs2 = 32;
    const int blocksize = upTo(VppRtgmcPreset::Fast)   ? bs : bs2;
    const int overlap   = upTo(VppRtgmcPreset::Faster) ? blocksize / 2 : blocksize / 4;
    const auto defaultLambda = [](const VppDegrain& prm) {
        return ((prm.trueMotion ? 1000 : 100) * prm.blksize * prm.blksize) / (8 * 8);
    };
    rtgmc.preset = (VppRtgmcPreset)p;
    rtgmc.tuning = tuning;
    rtgmc.progSADMask = progSADMask;
    rtgmc.searchPrefilter.tr0 = tr0;
    rtgmc.searchPrefilter.rep0Thin = rep0Thin;
    rtgmc.searchPrefilter.rep0Pad = 0;
    rtgmc.searchPrefilter.searchRefine = searchRefine;
    rtgmc.searchPrefilter.chromaMotion = chroma;
    rtgmc.edi.mode = ediMode;
    rtgmc.edi.nnsize = nnsize;
    rtgmc.edi.nneurons = nneurons;
    rtgmc.edi.ediqual = ediqual;
    rtgmc.matchEdi.mode = rtgmc.edi.mode;
    rtgmc.matchEdi.nnsize = rtgmc.edi.nnsize;
    rtgmc.matchEdi.nneurons = rtgmc.edi.nneurons;
    rtgmc.matchEdi.ediqual = rtgmc.edi.ediqual;
    rtgmc.analyze.delta = tr0;
    rtgmc.tr1.delta = tr1;
    rtgmc.tr2.delta = tr2;
    rtgmc.rep1.repThin = rep1Thin;
    rtgmc.rep1.repPad = 0;
    rtgmc.rep2.repThin = rep2Thin;
    rtgmc.rep2.repPad = 0;
    rtgmc.retouch.smode = smode;
    rtgmc.retouch.slmode = slmode;
    rtgmc.retouch.slrad = slrad;
    rtgmc.retouch.sbb = sbb;
    rtgmc.retouch.precise = precise;
    rtgmc.retouch.tr1 = rtgmc.tr1.delta;
    rtgmc.retouch.tr2 = rtgmc.tr2.delta;
    for (auto *stagePrm : { &rtgmc.analyze, &rtgmc.tr1, &rtgmc.tr2 }) {
        stagePrm->tr0 = rtgmc.searchPrefilter.tr0;
        stagePrm->rep0 = rtgmc.searchPrefilter.rep0Thin;
        stagePrm->searchRefine = rtgmc.searchPrefilter.searchRefine;
        stagePrm->mvSpatialRefine = rtgmc.mvSpatialRefine;
        stagePrm->chroma = rtgmc.searchPrefilter.chromaMotion;
        stagePrm->blksize = blocksize;
        stagePrm->overlap = overlap;
        stagePrm->search = search;
        stagePrm->pel = subpel;
        stagePrm->searchParam = searchparam;
        stagePrm->pelSearch = pelsearch;
        stagePrm->searchEarlySad = get_vpp_rtgmc_search_early_sad((VppRtgmcPreset)p);
        stagePrm->lambda = defaultLambda(*stagePrm);
    }
    rtgmc.noise.denoiser = VppRtgmcNoiseDenoiser::FFT3D;
    rtgmc.noise.denoiseMC = false;
    rtgmc.noise.noiseTR = 1;
    rtgmc.noise.noiseDeint = VppRtgmcNoiseDeint::None;
    rtgmc.noise.noiseProcess = (p == (int)VppRtgmcPreset::Placebo || p == (int)VppRtgmcPreset::VerySlow) ? 2 : 0;
    if (rtgmc.noise.noiseProcess == 0) {
        rtgmc.noise.noiseTR = 0;
    }
    rtgmc.noise.grainRestore = rtgmc.noise.noiseProcess == 2 ? 0.3f : 0.0f;
    rtgmc.noise.noiseRestore = rtgmc.noise.noiseProcess == 2 ? 0.1f : 0.0f;
}

bool VppRtgmc::operator==(const VppRtgmc& x) const {
    return enable == x.enable
        && preset == x.preset
        && tuning == x.tuning
        && border == x.border
        && lossless == x.lossless
        && inputType == x.inputType
        && progSADMask == x.progSADMask
        && progSADMaskGamma == x.progSADMaskGamma
        && mvSpatialRefine == x.mvSpatialRefine
        && sourceMatch == x.sourceMatch
        && matchTR1 == x.matchTR1
        && matchTR2 == x.matchTR2
        && matchEnhance == x.matchEnhance
        && bob == x.bob
        && searchPrefilter == x.searchPrefilter
        && analyze == x.analyze
        && noise == x.noise
        && edi == x.edi
        && matchEdi == x.matchEdi
        && tr1 == x.tr1
        && rep1 == x.rep1
        && retouch == x.retouch
        && tr2 == x.tr2
        && rep2 == x.rep2;
}
bool VppRtgmc::operator!=(const VppRtgmc& x) const {
    return !(*this == x);
}

tstring VppRtgmc::print() const {
    return strsprintf(_T("rtgmc: preset %s, tuning %s, border %s, lossless %d, input_type %d, prog_sad_mask %.3f, prog_sad_mask_gamma %.3f, mv_spatial_refine %d, source_match %d, match_tr1 %d, match_tr2 %d, match_edi %s, match_enhance %.3f, order %s, tr0 %d, rep0-thin %d, rep0-pad %d, search_refine %d, %s, edi %s, nnsize %d, nneurons %d, ediqual %d, chroma_edi %s, tr1 thsad %d, rep1-thin %d, rep1-pad %d, retouch smode %d/slmode %d/precise %s/sharpness %.3f, tr2 thsad %d, rep2-thin %d, rep2-pad %d"),
        get_cx_desc(list_vpp_rtgmc_preset, (int)preset),
        get_cx_desc(list_vpp_rtgmc_tuning, (int)tuning),
        border ? _T("true") : _T("false"),
        lossless, inputType, progSADMask, progSADMaskGamma, mvSpatialRefine,
        sourceMatch, matchTR1, matchTR2,
        get_cx_desc(list_vpp_rtgmc_edi_mode, (int)matchEdi.mode),
        matchEnhance,
        get_cx_desc(list_vpp_rtgmc_bob_order, (int)bob.order),
        searchPrefilter.tr0, searchPrefilter.rep0Thin, searchPrefilter.rep0Pad, searchPrefilter.searchRefine,
        noise.print().c_str(),
        get_cx_desc(list_vpp_rtgmc_edi_mode, (int)edi.mode),
        edi.nnsize, edi.nneurons, edi.ediqual,
        get_cx_desc(list_vpp_rtgmc_chroma_edi_mode, (int)edi.chromaEdi),
        tr1.thsad, rep1.repThin, rep1.repPad, retouch.smode, retouch.slmode, retouch.precise ? _T("true") : _T("false"), retouch.sharpness, tr2.thsad, rep2.repThin, rep2.repPad);
}

VppKfm::VppKfm() :
    enable(false),
    mode(VppKfmMode::VFR),
    preset(VppRtgmcPreset::Faster),
    timing(VppKfmTiming::RealtimePlus),
    pastCycles(30),
    thswitch(0.5f),
    ucf(false),
    nr(false),
    is120(true),
    rff(true),
    debug(false),
    debugStage(VppKfmDebugStage::None),
    timecode(),
    searchEarlySadOverride(FILTER_DEFAULT_KFM_SEARCH_EARLY_SAD_OVERRIDE),
    spatialEarlySadOverride(FILTER_DEFAULT_KFM_SPATIAL_EARLY_SAD_OVERRIDE) {
}

bool VppKfm::operator==(const VppKfm& x) const {
    return enable == x.enable
        && mode == x.mode
        && preset == x.preset
        && timing == x.timing
        && pastCycles == x.pastCycles
        && thswitch == x.thswitch
        && ucf == x.ucf
        && nr == x.nr
        && is120 == x.is120
        && rff == x.rff
        && debug == x.debug
        && debugStage == x.debugStage
        && timecode == x.timecode
        && searchEarlySadOverride == x.searchEarlySadOverride
        && spatialEarlySadOverride == x.spatialEarlySadOverride;
}
bool VppKfm::operator!=(const VppKfm& x) const {
    return !(*this == x);
}

tstring VppKfm::print() const {
    auto str = strsprintf(_T("kfm: mode %s, preset %s, timing %s, past_cycles %d, thswitch %.3f, ucf %s, nr %s, is120 %s, rff %s, search_early_sad %d, spatial_early_sad %d"),
        get_cx_desc(list_vpp_kfm_mode, (int)mode),
        get_cx_desc(list_vpp_rtgmc_preset, (int)preset),
        get_cx_desc(list_vpp_kfm_timing, (int)timing),
        pastCycles,
        thswitch,
        ucf ? _T("true") : _T("false"),
        nr ? _T("true") : _T("false"),
        is120 ? _T("true") : _T("false"),
        rff ? _T("true") : _T("false"),
        searchEarlySadOverride,
        spatialEarlySadOverride);
    if (debugStage != VppKfmDebugStage::None) {
        str += strsprintf(_T(", debug_stage %s"),
            get_cx_desc(list_vpp_kfm_debug_stage, (int)debugStage));
    }
    return str;
}

VppMsmooth::VppMsmooth() :
    enable(false),
    strength(FILTER_DEFAULT_MSMOOTH_STRENGTH),
    threshold(FILTER_DEFAULT_MSMOOTH_THRESHOLD),
    threshold_c(FILTER_DEFAULT_MSMOOTH_THRESHOLD_C),
    highq(FILTER_DEFAULT_MSMOOTH_HIGHQ),
    mask(FILTER_DEFAULT_MSMOOTH_MASK) {
}

bool VppMsmooth::operator==(const VppMsmooth &x) const {
    return enable == x.enable
        && strength == x.strength
        && threshold == x.threshold
        && threshold_c == x.threshold_c
        && highq == x.highq
        && mask == x.mask;
}
bool VppMsmooth::operator!=(const VppMsmooth &x) const {
    return !(*this == x);
}

tstring VppMsmooth::print() const {
    return strsprintf(_T("msmooth: strength %d, threshold %.1f, threshold_c %.1f, highq %s, mask %s"),
        strength, threshold, threshold_c, highq ? _T("true") : _T("false"), mask ? _T("true") : _T("false"));
}

VppConvolution3d::VppConvolution3d() :
    enable(false),
    fast(false),
    matrix(VppConvolution3dMatrix::Standard),
    threshYspatial(FILTER_DEFAULT_CONVOLUTION3D_THRESH_Y_SPATIAL),
    threshCspatial(FILTER_DEFAULT_CONVOLUTION3D_THRESH_C_SPATIAL),
    threshYtemporal(FILTER_DEFAULT_CONVOLUTION3D_THRESH_Y_TEMPORAL),
    threshCtemporal(FILTER_DEFAULT_CONVOLUTION3D_THRESH_C_TEMPORAL) {

}

bool VppConvolution3d::operator==(const VppConvolution3d &x) const {
    return enable == x.enable
        && fast == x.fast
        && matrix == x.matrix
        && threshYspatial == x.threshYspatial
        && threshCspatial == x.threshCspatial
        && threshYtemporal == x.threshYtemporal
        && threshCtemporal == x.threshCtemporal;
}
bool VppConvolution3d::operator!=(const VppConvolution3d &x) const {
    return !(*this == x);
}

tstring VppConvolution3d::print() const {
    tstring str = strsprintf(_T("convolution3d: matrix %s, mode %s\n")
        _T("                       threshold spatial luma %d, chroma %d, temporal luma %d, chroma %d"),
        get_cx_desc(list_vpp_convolution3d_matrix, (int)matrix),
        fast ? _T("fast") : _T("normal"),
        threshYspatial, threshCspatial, threshYtemporal, threshCtemporal);
    return str;
}

VppSubburn::VppSubburn() :
    enable(false),
    filename(),
    charcode(),
    fontsdir(),
    trackId(0),
    assShaping(1),
    scale(0.0),
    transparency_offset(0.0),
    brightness(FILTER_DEFAULT_TWEAK_BRIGHTNESS),
    contrast(FILTER_DEFAULT_TWEAK_CONTRAST),
    ts_offset(0.0),
    vid_ts_offset(true),
    forced_subs_only(false) {
}

bool VppSubburn::operator==(const VppSubburn &x) const {
    return enable == x.enable
        && filename == x.filename
        && charcode == x.charcode
        && fontsdir == x.fontsdir
        && trackId == x.trackId
        && assShaping == x.assShaping
        && scale == x.scale
        && transparency_offset == x.transparency_offset
        && brightness == x.brightness
        && contrast == x.contrast
        && ts_offset == x.ts_offset
        && vid_ts_offset == x.vid_ts_offset
        && forced_subs_only == x.forced_subs_only;
}
bool VppSubburn::operator!=(const VppSubburn &x) const {
    return !(*this == x);
}

tstring VppSubburn::print() const {
    tstring str = strsprintf(_T("subburn: %s, scale x%.2f"),
        (filename.length() > 0)
        ? filename.c_str()
        : strsprintf(_T("track #%d"), trackId).c_str(),
        scale);
    if (transparency_offset != 0.0) {
        str += strsprintf(_T(", transparency %.2f"), transparency_offset);
    }
    if (brightness != FILTER_DEFAULT_TWEAK_BRIGHTNESS) {
        str += strsprintf(_T(", brightness %.2f"), brightness);
    }
    if (contrast != FILTER_DEFAULT_TWEAK_CONTRAST) {
        str += strsprintf(_T(", contrast %.2f"), contrast);
    }
    if (ts_offset != 0.0) {
        str += strsprintf(_T(", ts_offset %.2f"), ts_offset);
    }
    if (!vid_ts_offset) {
        str += _T(", vid_ts_offset off");
    }
    if (forced_subs_only) {
        str += _T(", forced_subs_only");
    }
    return str;
}

VppUnsharp::VppUnsharp() :
    enable(false),
    radius(FILTER_DEFAULT_UNSHARP_RADIUS),
    weight(FILTER_DEFAULT_UNSHARP_WEIGHT),
    threshold(FILTER_DEFAULT_UNSHARP_THRESHOLD) {

}

bool VppUnsharp::operator==(const VppUnsharp &x) const {
    return enable == x.enable
        && radius == x.radius
        && weight == x.weight
        && threshold == x.threshold;
}
bool VppUnsharp::operator!=(const VppUnsharp &x) const {
    return !(*this == x);
}

tstring VppUnsharp::print() const {
    return strsprintf(_T("unsharp: radius %d, weight %.1f, threshold %.1f"),
        radius, weight, threshold);
}

VppVinverse::VppVinverse() :
    enable(false),
    mode(VppVinverseMode::Vinverse),
    sstr(FILTER_DEFAULT_VINVERSE_SSTR),
    amnt(FILTER_DEFAULT_VINVERSE_AMNT),
    scl(FILTER_DEFAULT_VINVERSE_SCL),
    thr(FILTER_DEFAULT_VINVERSE_THR),
    chroma(FILTER_DEFAULT_VINVERSE_CHROMA) {
}

bool VppVinverse::operator==(const VppVinverse &x) const {
    return enable == x.enable
        && mode == x.mode
        && sstr == x.sstr
        && amnt == x.amnt
        && scl == x.scl
        && thr == x.thr
        && chroma == x.chroma;
}
bool VppVinverse::operator!=(const VppVinverse &x) const {
    return !(*this == x);
}

tstring VppVinverse::print() const {
    return strsprintf(_T("vinverse: mode %s, sstr %.2f, amnt %.1f, scl %.2f, thr %.1f, chroma %s"),
        get_cx_desc(list_vpp_vinverse_mode, (int)mode), sstr, amnt, scl, thr, chroma ? _T("true") : _T("false"));
}

VppChromaShift::VppChromaShift() :
    enable(false),
    x(FILTER_DEFAULT_CHROMASHIFT_X),
    y(FILTER_DEFAULT_CHROMASHIFT_Y),
    show(FILTER_DEFAULT_CHROMASHIFT_SHOW),
    auto_detect(FILTER_DEFAULT_CHROMASHIFT_AUTO),
    auto_frames(FILTER_DEFAULT_CHROMASHIFT_AUTO_FRAMES),
    auto_min_pairs(FILTER_DEFAULT_CHROMASHIFT_AUTO_MIN_PAIRS) {
}

bool VppChromaShift::operator==(const VppChromaShift &v) const {
    return enable == v.enable
        && x == v.x
        && y == v.y
        && show == v.show
        && auto_detect == v.auto_detect
        && auto_frames == v.auto_frames
        && auto_min_pairs == v.auto_min_pairs;
}
bool VppChromaShift::operator!=(const VppChromaShift &v) const {
    return !(*this == v);
}

tstring VppChromaShift::print() const {
    return strsprintf(_T("chromashift: x %.2f, y %.2f, show %d, auto %s, auto_frames %d, auto_min_pairs %d"),
        x, y, show, auto_detect ? _T("true") : _T("false"), auto_frames, auto_min_pairs);
}

VppDeblock::VppDeblock() :
    enable(false),
    qp(FILTER_DEFAULT_DEBLOCK_QP),
    alpha(FILTER_DEFAULT_DEBLOCK_ALPHA),
    beta(FILTER_DEFAULT_DEBLOCK_BETA),
    chroma(FILTER_DEFAULT_DEBLOCK_CHROMA),
    grid(FILTER_DEFAULT_DEBLOCK_GRID) {
}

bool VppDeblock::operator==(const VppDeblock &x) const {
    return enable == x.enable
        && qp == x.qp
        && alpha == x.alpha
        && beta == x.beta
        && chroma == x.chroma
        && grid == x.grid;
}
bool VppDeblock::operator!=(const VppDeblock &x) const {
    return !(*this == x);
}

tstring VppDeblock::print() const {
    return strsprintf(_T("deblock: grid %d, qp %d, alpha %d, beta %d, chroma %s"),
        grid, qp, alpha, beta, chroma ? _T("true") : _T("false"));
}

VppDeflicker::VppDeflicker() :
    enable(false),
    strength(FILTER_DEFAULT_DEFLICKER_STRENGTH),
    damping(FILTER_DEFAULT_DEFLICKER_DAMPING),
    scene_threshold(FILTER_DEFAULT_DEFLICKER_SCENE_THRESHOLD),
    frames(FILTER_DEFAULT_DEFLICKER_FRAMES),
    predictor(FILTER_DEFAULT_DEFLICKER_PREDICTOR),
    chroma(FILTER_DEFAULT_DEFLICKER_CHROMA) {
}

bool VppDeflicker::operator==(const VppDeflicker &x) const {
    return enable == x.enable
        && strength == x.strength
        && damping == x.damping
        && scene_threshold == x.scene_threshold
        && frames == x.frames
        && predictor == x.predictor
        && chroma == x.chroma;
}
bool VppDeflicker::operator!=(const VppDeflicker &x) const {
    return !(*this == x);
}

tstring VppDeflicker::print() const {
    return strsprintf(_T("deflicker: strength %.2f, damping %.2f, scene_threshold %.2f, frames %d, predictor %s, chroma %s"),
        strength, damping, scene_threshold, frames,
        predictor ? _T("true") : _T("false"),
        chroma ? _T("true") : _T("false"));
}

VppAutoLevels::VppAutoLevels() :
    enable(false),
    autolevel(FILTER_DEFAULT_AUTOLEVELS_AUTOLEVEL),
    autogamma(FILTER_DEFAULT_AUTOLEVELS_AUTOGAMMA),
    gamma(FILTER_DEFAULT_AUTOLEVELS_GAMMA),
    midpoint(FILTER_DEFAULT_AUTOLEVELS_MIDPOINT),
    gammax(FILTER_DEFAULT_AUTOLEVELS_GAMMAX),
    gammin(FILTER_DEFAULT_AUTOLEVELS_GAMMIN),
    radius(FILTER_DEFAULT_AUTOLEVELS_RADIUS),
    scene_thresh(FILTER_DEFAULT_AUTOLEVELS_SCENE_THRESH),
    sc2_thresh(FILTER_DEFAULT_AUTOLEVELS_SC2_THRESH),
    sc2_perc(FILTER_DEFAULT_AUTOLEVELS_SC2_PERC),
    ignore_low(FILTER_DEFAULT_AUTOLEVELS_IGNORE),
    ignore_high(FILTER_DEFAULT_AUTOLEVELS_IGNORE),
    border(FILTER_DEFAULT_AUTOLEVELS_BORDER),
    border_l(FILTER_DEFAULT_AUTOLEVELS_BORDER),
    border_r(FILTER_DEFAULT_AUTOLEVELS_BORDER),
    border_t(FILTER_DEFAULT_AUTOLEVELS_BORDER),
    border_b(FILTER_DEFAULT_AUTOLEVELS_BORDER),
    min_range(FILTER_DEFAULT_AUTOLEVELS_MIN_RANGE),
    input_low(FILTER_DEFAULT_AUTOLEVELS_LEVEL_AUTO),
    input_high(FILTER_DEFAULT_AUTOLEVELS_LEVEL_AUTO),
    output_low(FILTER_DEFAULT_AUTOLEVELS_LEVEL_AUTO),
    output_high(FILTER_DEFAULT_AUTOLEVELS_LEVEL_AUTO) {
}

bool VppAutoLevels::operator==(const VppAutoLevels &x) const {
    return enable == x.enable
        && autolevel == x.autolevel
        && autogamma == x.autogamma
        && gamma == x.gamma
        && midpoint == x.midpoint
        && gammax == x.gammax
        && gammin == x.gammin
        && radius == x.radius
        && scene_thresh == x.scene_thresh
        && sc2_thresh == x.sc2_thresh
        && sc2_perc == x.sc2_perc
        && ignore_low == x.ignore_low
        && ignore_high == x.ignore_high
        && border == x.border
        && border_l == x.border_l
        && border_r == x.border_r
        && border_t == x.border_t
        && border_b == x.border_b
        && min_range == x.min_range
        && input_low == x.input_low
        && input_high == x.input_high
        && output_low == x.output_low
        && output_high == x.output_high;
}
bool VppAutoLevels::operator!=(const VppAutoLevels &x) const {
    return !(*this == x);
}

tstring VppAutoLevels::print() const {
    return strsprintf(_T("autolevels: autolevel %s, autogamma %s, gamma %.4g, midpoint %.4g, gammin %.4g, gammax %.4g, radius %d"
        ", scene_thresh %d, sc2_thresh %d, sc2_perc %.4g, ignore_low %.4g, ignore_high %.4g"
        ", border %d/%d/%d/%d, min_range %d, input %d/%d, output %d/%d"),
        autolevel ? _T("true") : _T("false"), autogamma ? _T("true") : _T("false"),
        gamma, midpoint, gammin < 0.0 ? 1.0 / gammax : gammin, gammax, radius,
        scene_thresh, sc2_thresh, sc2_perc, ignore_low, ignore_high,
        std::max(border, border_l), std::max(border, border_r), std::max(border, border_t), std::max(border, border_b),
        min_range, input_low, input_high, output_low, output_high);
}

VppStab::VppStab() :
    enable(false),
    strength(FILTER_DEFAULT_STAB_STRENGTH),
    damping(FILTER_DEFAULT_STAB_DAMPING),
    trust_threshold(FILTER_DEFAULT_STAB_TRUST_THRESHOLD),
    max_shift(FILTER_DEFAULT_STAB_MAX_SHIFT),
    border(FILTER_DEFAULT_STAB_BORDER) {
}

bool VppStab::operator==(const VppStab &x) const {
    return enable == x.enable
        && strength == x.strength
        && damping == x.damping
        && trust_threshold == x.trust_threshold
        && max_shift == x.max_shift
        && border == x.border;
}
bool VppStab::operator!=(const VppStab &x) const {
    return !(*this == x);
}

tstring VppStab::print() const {
    const TCHAR *borderStr = _T("black");
    switch (border) {
    case VPP_STAB_BORDER_CLAMP:  borderStr = _T("clamp");  break;
    case VPP_STAB_BORDER_MIRROR: borderStr = _T("mirror"); break;
    case VPP_STAB_BORDER_BLACK:
    default: break;
    }
    return strsprintf(_T("stab: strength %.2f, damping %.2f, trust %.2f, max_shift %.1f, border %s"),
        strength, damping, trust_threshold, max_shift, borderStr);
}

static const TCHAR *vpp_colorfix_mode_str(int mode) {
    switch (mode) {
    case VPP_COLORFIX_MODE_AUTO:   return _T("auto");
    case VPP_COLORFIX_MODE_GRAY:   return _T("gray");
    case VPP_COLORFIX_MODE_MANUAL:
    default:                       return _T("manual");
    }
}

static const TCHAR *vpp_colorfix_space_str(int space) {
    switch (space) {
    case VPP_COLORFIX_SPACE_RGB:   return _T("rgb");
    case VPP_COLORFIX_SPACE_YUV:   return _T("yuv");
    case VPP_COLORFIX_SPACE_AUTO:
    default:                       return _T("auto");
    }
}

static const TCHAR *vpp_colorfix_matrix_str(int matrix) {
    switch (matrix) {
    case VPP_COLORFIX_MATRIX_BT601:  return _T("bt601");
    case VPP_COLORFIX_MATRIX_BT709:  return _T("bt709");
    case VPP_COLORFIX_MATRIX_BT2020: return _T("bt2020");
    case VPP_COLORFIX_MATRIX_AUTO:
    default:                         return _T("auto");
    }
}

VppColorFix::VppColorFix() :
    enable(false),
    mode(FILTER_DEFAULT_COLORFIX_MODE),
    space(FILTER_DEFAULT_COLORFIX_SPACE),
    matrix(FILTER_DEFAULT_COLORFIX_MATRIX),
    whiteR(FILTER_DEFAULT_COLORFIX_WHITE),
    whiteG(FILTER_DEFAULT_COLORFIX_WHITE),
    whiteB(FILTER_DEFAULT_COLORFIX_WHITE),
    blackR(FILTER_DEFAULT_COLORFIX_BLACK),
    blackG(FILTER_DEFAULT_COLORFIX_BLACK),
    blackB(FILTER_DEFAULT_COLORFIX_BLACK),
    frames(FILTER_DEFAULT_COLORFIX_FRAMES),
    strength(FILTER_DEFAULT_COLORFIX_STRENGTH),
    varianceThreshold(FILTER_DEFAULT_COLORFIX_VARIANCE_THRESHOLD),
    temperature(FILTER_DEFAULT_COLORFIX_TEMPERATURE) {
}

bool VppColorFix::operator==(const VppColorFix &x) const {
    return enable == x.enable
        && mode == x.mode
        && space == x.space
        && matrix == x.matrix
        && whiteR == x.whiteR
        && whiteG == x.whiteG
        && whiteB == x.whiteB
        && blackR == x.blackR
        && blackG == x.blackG
        && blackB == x.blackB
        && frames == x.frames
        && strength == x.strength
        && varianceThreshold == x.varianceThreshold
        && temperature == x.temperature;
}

bool VppColorFix::operator!=(const VppColorFix &x) const {
    return !(*this == x);
}

tstring VppColorFix::print() const {
    auto str = strsprintf(_T("colorfix: mode %s, space %s, matrix %s, white #%02x%02x%02x, black #%02x%02x%02x, frames %d, strength %.2f, variance_threshold %.2f"),
        vpp_colorfix_mode_str(mode), vpp_colorfix_space_str(space), vpp_colorfix_matrix_str(matrix),
        whiteR, whiteG, whiteB, blackR, blackG, blackB, frames, strength, varianceThreshold);
    if (temperature != 0) {
        str += strsprintf(_T(", temperature %dK"), temperature);
    }
    return str;
}

VppEdgelevel::VppEdgelevel() :
    enable(false),
    strength(FILTER_DEFAULT_EDGELEVEL_STRENGTH),
    threshold(FILTER_DEFAULT_EDGELEVEL_THRESHOLD),
    black(FILTER_DEFAULT_EDGELEVEL_BLACK),
    white(FILTER_DEFAULT_EDGELEVEL_WHITE) {
}

bool VppEdgelevel::operator==(const VppEdgelevel &x) const {
    return enable == x.enable
        && strength == x.strength
        && threshold == x.threshold
        && black == x.black
        && white == x.white;
}
bool VppEdgelevel::operator!=(const VppEdgelevel &x) const {
    return !(*this == x);
}

tstring VppEdgelevel::print() const {
    return strsprintf(_T("edgelevel: strength %.1f, threshold %.1f, black %.1f, white %.1f"),
        strength, threshold, black, white);
}

VppDehalo::VppDehalo() :
    enable(false),
    mode(VPP_DEHALO_MODE_LEGACY),
    rx(FILTER_DEFAULT_DEHALO_RX),
    ry(FILTER_DEFAULT_DEHALO_RY),
    darkstr(FILTER_DEFAULT_DEHALO_DARKSTR),
    brightstr(FILTER_DEFAULT_DEHALO_BRIGHTSTR),
    lowsens(FILTER_DEFAULT_DEHALO_LOWSENS),
    highsens(FILTER_DEFAULT_DEHALO_HIGHSENS),
    ss(FILTER_DEFAULT_DEHALO_SS),
    searchRade(FILTER_DEFAULT_DEHALO_SEARCH_RADIUS_AUTO),
    searchRadi(FILTER_DEFAULT_DEHALO_SEARCH_RADIUS_AUTO) {
}

bool VppDehalo::operator==(const VppDehalo& x) const {
    return enable == x.enable
        && mode == x.mode
        && rx == x.rx
        && ry == x.ry
        && darkstr == x.darkstr
        && brightstr == x.brightstr
        && lowsens == x.lowsens
        && highsens == x.highsens
        && ss == x.ss
        && searchRade == x.searchRade
        && searchRadi == x.searchRadi;
}
bool VppDehalo::operator!=(const VppDehalo& x) const {
    return !(*this == x);
}

tstring VppDehalo::print() const {
    const auto searchRadeStr = (searchRade == FILTER_DEFAULT_DEHALO_SEARCH_RADIUS_AUTO) ? tstring(_T("auto")) : strsprintf(_T("%d"), searchRade);
    const auto searchRadiStr = (searchRadi == FILTER_DEFAULT_DEHALO_SEARCH_RADIUS_AUTO) ? tstring(_T("auto")) : strsprintf(_T("%d"), searchRadi);
    return strsprintf(_T("dehalo: mode %s, rx %.2f, ry %.2f, darkstr %.2f, brightstr %.2f, lowsens %d, highsens %d, ss %.2f, search_rade %s, search_radi %s"),
        get_chr_from_value(list_vpp_dehalo_mode, (int)mode), rx, ry, darkstr, brightstr, lowsens, highsens, ss, searchRadeStr.c_str(), searchRadiStr.c_str());
}

VppFineDehalo::VppFineDehalo() :
    enable(false),
    mode(VPP_DEHALO_MODE_ALPHA),
    rx(FILTER_DEFAULT_DEHALO_RX),
    ry(FILTER_DEFAULT_DEHALO_RY),
    darkstr(FILTER_DEFAULT_DEHALO_DARKSTR),
    brightstr(FILTER_DEFAULT_FINEDEHALO_BRIGHTSTR),
    lowsens(FILTER_DEFAULT_DEHALO_LOWSENS),
    highsens(FILTER_DEFAULT_DEHALO_HIGHSENS),
    ss(FILTER_DEFAULT_DEHALO_SS),
    searchRade(FILTER_DEFAULT_FINEDEHALO_SEARCH_RADIUS),
    searchRadi(FILTER_DEFAULT_FINEDEHALO_SEARCH_RADIUS),
    thmi(FILTER_DEFAULT_FINEDEHALO_THMI),
    thma(FILTER_DEFAULT_FINEDEHALO_THMA),
    thlimi(FILTER_DEFAULT_FINEDEHALO_THLIMI),
    thlima(FILTER_DEFAULT_FINEDEHALO_THLIMA),
    showmask(FILTER_DEFAULT_FINEDEHALO_SHOWMASK),
    excl(FILTER_DEFAULT_FINEDEHALO_EXCL),
    edgeproc(FILTER_DEFAULT_FINEDEHALO_EDGEPROC),
    edge(FILTER_DEFAULT_FINEDEHALO_EDGE) {
}

bool VppFineDehalo::operator==(const VppFineDehalo& x) const {
    return enable == x.enable
        && mode == x.mode
        && rx == x.rx
        && ry == x.ry
        && darkstr == x.darkstr
        && brightstr == x.brightstr
        && lowsens == x.lowsens
        && highsens == x.highsens
        && ss == x.ss
        && searchRade == x.searchRade
        && searchRadi == x.searchRadi
        && thmi == x.thmi
        && thma == x.thma
        && thlimi == x.thlimi
        && thlima == x.thlima
        && showmask == x.showmask
        && excl == x.excl
        && edgeproc == x.edgeproc
        && edge == x.edge;
}
bool VppFineDehalo::operator!=(const VppFineDehalo& x) const {
    return !(*this == x);
}

tstring VppFineDehalo::print() const {
    const auto searchRadeStr = (searchRade == FILTER_DEFAULT_DEHALO_SEARCH_RADIUS_AUTO) ? tstring(_T("auto")) : strsprintf(_T("%d"), searchRade);
    const auto searchRadiStr = (searchRadi == FILTER_DEFAULT_DEHALO_SEARCH_RADIUS_AUTO) ? tstring(_T("auto")) : strsprintf(_T("%d"), searchRadi);
    return strsprintf(_T("finedehalo: mode %s, rx %.2f, ry %.2f, darkstr %.2f, brightstr %.2f, lowsens %d, highsens %d, ss %.2f, search_rade %s, search_radi %s, thmi %d, thma %d, thlimi %d, thlima %d, showmask %d, excl %s, edgeproc %.2f, edge %s"),
        get_chr_from_value(list_vpp_dehalo_mode, (int)mode), rx, ry, darkstr, brightstr, lowsens, highsens, ss, searchRadeStr.c_str(), searchRadiStr.c_str(), thmi, thma, thlimi, thlima, showmask, excl ? _T("on") : _T("off"), edgeproc, edge.c_str());
}

VppDering::VppDering() :
    enable(false),
    mrad(FILTER_DEFAULT_HQDERING_MRAD),
    mthr(FILTER_DEFAULT_HQDERING_MTHR),
    sigma(FILTER_DEFAULT_HQDERING_SIGMA),
    showmask(FILTER_DEFAULT_HQDERING_SHOWMASK),
    protect(FILTER_DEFAULT_HQDERING_PROTECT),
    edge(FILTER_DEFAULT_HQDERING_EDGE),
    thr(0),
    elast(2.0f),
    darkthr(-1),
    minp(0),
    msmooth(0),
    drrep(0),
    sharp(0),
    planes({ true, false, false }) {
}

bool VppDering::operator==(const VppDering& x) const {
    return enable == x.enable
        && mrad == x.mrad
        && mthr == x.mthr
        && sigma == x.sigma
        && showmask == x.showmask
        && protect == x.protect
        && thr == x.thr
        && elast == x.elast
        && darkthr == x.darkthr
        && minp == x.minp
        && msmooth == x.msmooth
        && drrep == x.drrep
        && sharp == x.sharp
        && planes == x.planes
        && edge == x.edge;
}
bool VppDering::operator!=(const VppDering& x) const {
    return !(*this == x);
}

tstring VppDering::print() const {
    tstring str = strsprintf(_T("hqdering: mrad %d, mthr %d, sigma %.2f, showmask %s, protect %s, edge %s"),
        mrad, mthr, sigma,
        showmask ? _T("on") : _T("off"),
        protect ? _T("on") : _T("off"),
        edge.c_str());    if (thr > 0) {
        str += strsprintf(_T(", thr %d, elast %.2f"), thr, elast);
        if (darkthr >= 0) str += strsprintf(_T(", darkthr %d"), darkthr);
    }
    if (minp > 0)    str += strsprintf(_T(", minp %d"), minp);
    if (msmooth > 0) str += strsprintf(_T(", msmooth %d"), msmooth);
    if (drrep > 0)   str += strsprintf(_T(", drrep %d"), drrep);
    if (sharp > 0)   str += strsprintf(_T(", sharp %d"), sharp);
    if (planes != std::array<bool, 3>({ true, false, false })) {
        tstring p;
        if (planes[0]) p += _T(":y");
        if (planes[1]) p += _T(":u");
        if (planes[2]) p += _T(":v");
        str += _T(", planes ") + ((p.length() > 0) ? p.substr(1) : _T("none"));
    }
    return str;

}

VppGuidedfilter::VppGuidedfilter() :
    enable(false),
    radius(FILTER_DEFAULT_GUIDEDFILTER_RADIUS),
    eps(FILTER_DEFAULT_GUIDEDFILTER_EPS),
    chroma(false) {
}

bool VppGuidedfilter::operator==(const VppGuidedfilter& x) const {
    return enable == x.enable
        && radius == x.radius
        && eps == x.eps
        && chroma == x.chroma;
}

bool VppGuidedfilter::operator!=(const VppGuidedfilter& x) const {
    return !(*this == x);
}

tstring VppGuidedfilter::print() const {
    return strsprintf(_T("guidedfilter: radius %d, eps %.4f, chroma %s"),
        radius, eps, chroma ? _T("on") : _T("off"));
}

VppClahe::VppClahe() :
    enable(false),
    tiles_x(FILTER_DEFAULT_CLAHE_TILES_X),
    tiles_y(FILTER_DEFAULT_CLAHE_TILES_Y),
    slope(FILTER_DEFAULT_CLAHE_SLOPE) {
}

bool VppClahe::operator==(const VppClahe& x) const {
    return enable == x.enable
        && tiles_x == x.tiles_x
        && tiles_y == x.tiles_y
        && slope == x.slope;
}

bool VppClahe::operator!=(const VppClahe& x) const {
    return !(*this == x);
}

tstring VppClahe::print() const {
    return strsprintf(_T("clahe: tiles %dx%d, slope %.2f"), tiles_x, tiles_y, slope);
}

VppMosquitoNR::VppMosquitoNR() :
    enable(false),
    strength(FILTER_DEFAULT_MOSQUITONR_STRENGTH),
    restore(FILTER_DEFAULT_MOSQUITONR_RESTORE),
    radius(FILTER_DEFAULT_MOSQUITONR_RADIUS),
    chroma(false) {
}

bool VppMosquitoNR::operator==(const VppMosquitoNR& x) const {
    return enable == x.enable
        && strength == x.strength
        && restore == x.restore
        && radius == x.radius
        && chroma == x.chroma;
}

bool VppMosquitoNR::operator!=(const VppMosquitoNR& x) const {
    return !(*this == x);
}

bool VppMosquitoNR::valid() const {
    return 0 <= strength && strength <= FILTER_MOSQUITONR_STRENGTH_MAX
        && 0 <= restore && restore <= FILTER_MOSQUITONR_RESTORE_MAX
        && FILTER_MOSQUITONR_RADIUS_MIN <= radius && radius <= FILTER_MOSQUITONR_RADIUS_MAX;
}

tstring VppMosquitoNR::print() const {
    return strsprintf(_T("mosquitonr: strength %d, restore %d, radius %d, chroma %s"),
        strength, restore, radius, chroma ? _T("on") : _T("off"));
}

VppDehaze::VppDehaze() :
    enable(false),
    patch_radius(FILTER_DEFAULT_DEHAZE_PATCH_RADIUS),
    omega(FILTER_DEFAULT_DEHAZE_OMEGA),
    t_floor(FILTER_DEFAULT_DEHAZE_T_FLOOR),
    atm_light(FILTER_DEFAULT_DEHAZE_ATM_LIGHT) {
}

bool VppDehaze::operator==(const VppDehaze& x) const {
    return enable == x.enable
        && patch_radius == x.patch_radius
        && omega == x.omega
        && t_floor == x.t_floor
        && atm_light == x.atm_light;
}

bool VppDehaze::operator!=(const VppDehaze& x) const {
    return !(*this == x);
}

tstring VppDehaze::print() const {
    return strsprintf(_T("dehaze: patch %d, omega %.3f, t_floor %.3f, atm_light %.3f"),
        patch_radius, omega, t_floor, atm_light);
}

VppMsharpen::VppMsharpen() :
    enable(false),
    strength(FILTER_DEFAULT_MSHARPEN_STRENGTH),
    threshold(FILTER_DEFAULT_MSHARPEN_THRESHOLD),
    slope(FILTER_DEFAULT_MSHARPEN_SLOPE),
    luma_limit(FILTER_DEFAULT_MSHARPEN_LUMA_LIMIT),
    block_protect(FILTER_DEFAULT_MSHARPEN_BLOCK_PROTECT),
    highq(FILTER_DEFAULT_MSHARPEN_HIGHQ),
    mask(FILTER_DEFAULT_MSHARPEN_MASK) {
}

bool VppMsharpen::operator==(const VppMsharpen &x) const {
    return enable == x.enable
        && strength == x.strength
        && threshold == x.threshold
        && slope == x.slope
        && luma_limit == x.luma_limit
        && block_protect == x.block_protect
        && highq == x.highq
        && mask == x.mask;
}
bool VppMsharpen::operator!=(const VppMsharpen &x) const {
    return !(*this == x);
}

tstring VppMsharpen::print() const {
    return strsprintf(_T("msharpen: strength %.2f, threshold %.1f, slope %.3f, luma_limit %.1f, block_protect %.3f, highq %s, mask %s"),
        strength, threshold, slope, luma_limit, block_protect, highq ? _T("true") : _T("false"), mask ? _T("true") : _T("false"));
}

VppWarpsharp::VppWarpsharp() :
    enable(false),
    threshold(FILTER_DEFAULT_WARPSHARP_THRESHOLD),
    blur(FILTER_DEFAULT_WARPSHARP_BLUR),
    type(FILTER_DEFAULT_WARPSHARP_TYPE),
    depth(FILTER_DEFAULT_WARPSHARP_DEPTH),
    chroma(FILTER_DEFAULT_WARPSHARP_CHROMA),
    depth_min(FILTER_DEFAULT_WARPSHARP_DEPTH_MIN),
    depth_max(FILTER_DEFAULT_WARPSHARP_DEPTH_MAX),
    edge_thr(FILTER_DEFAULT_WARPSHARP_EDGE_THR),
    gamma(FILTER_DEFAULT_WARPSHARP_GAMMA) {
}

bool VppWarpsharp::operator==(const VppWarpsharp& x) const {
    return enable == x.enable
        && threshold == x.threshold
        && blur == x.blur
        && type == x.type
        && depth == x.depth
        && chroma == x.chroma
        && depth_min == x.depth_min
        && depth_max == x.depth_max
        && edge_thr == x.edge_thr
        && gamma == x.gamma;
}
bool VppWarpsharp::operator!=(const VppWarpsharp& x) const {
    return !(*this == x);
}

tstring VppWarpsharp::print() const {
    const auto depth_min_print = (depth_min == FILTER_DEFAULT_WARPSHARP_DEPTH_MIN) ? depth : depth_min;
    const auto depth_max_print = (depth_max == FILTER_DEFAULT_WARPSHARP_DEPTH_MAX) ? depth : depth_max;
    return strsprintf(_T("warpsharp: threshold %.1f, blur %d, type %d, depth %.1f, chroma %d, depth_min %.1f, depth_max %.1f, edge_thr %.1f, gamma %.2f"),
        threshold, blur, type, depth, chroma, depth_min_print, depth_max_print, edge_thr, gamma);
}

VppCas::VppCas() :
    enable(false),
    sharpness(FILTER_DEFAULT_CAS_SHARPNESS),
    chroma(false),
    hdr(FILTER_DEFAULT_CAS_HDR) {
}

bool VppCas::operator==(const VppCas& x) const {
    return enable == x.enable
        && sharpness == x.sharpness
        && chroma == x.chroma
        && hdr == x.hdr;
}
bool VppCas::operator!=(const VppCas& x) const {
    return !(*this == x);
}

tstring VppCas::print() const {
    return strsprintf(_T("cas: sharpness %.2f, hdr %s%s"),
        sharpness, hdr ? _T("true") : _T("false"), chroma ? _T(", chroma on") : _T(""));
}

VppDetailSharpen::VppDetailSharpen() :
    enable(false),
    z(FILTER_DEFAULT_DETAILSHARPEN_Z),
    sstr(FILTER_DEFAULT_DETAILSHARPEN_SSTR),
    power(FILTER_DEFAULT_DETAILSHARPEN_POWER),
    ldmp(FILTER_DEFAULT_DETAILSHARPEN_LDMP),
    mode(FILTER_DEFAULT_DETAILSHARPEN_MODE),
    med(FILTER_DEFAULT_DETAILSHARPEN_MED) {
}

bool VppDetailSharpen::operator==(const VppDetailSharpen& x) const {
    return enable == x.enable
        && z == x.z
        && sstr == x.sstr
        && power == x.power
        && ldmp == x.ldmp
        && mode == x.mode
        && med == x.med;
}
bool VppDetailSharpen::operator!=(const VppDetailSharpen& x) const {
    return !(*this == x);
}

tstring VppDetailSharpen::print() const {
    return strsprintf(_T("detailsharpen: z %.2f, sstr %.2f, power %.2f, ldmp %.2f, mode %d, med %s"),
        z, sstr, power, ldmp, mode, med ? _T("true") : _T("false"));
}

VppSoftLight::VppSoftLight() :
    enable(false),
    mode(VppSoftLightMode::NEUTRALIZE),
    formula(VppSoftLightFormula::PEGTOP),
    skipblack(false) {
}

bool VppSoftLight::operator==(const VppSoftLight& x) const {
    return enable == x.enable
        && mode == x.mode
        && formula == x.formula
        && skipblack == x.skipblack;
}
bool VppSoftLight::operator!=(const VppSoftLight& x) const {
    return !(*this == x);
}

tstring VppSoftLight::print() const {
    return strsprintf(_T("softlight: mode %s, formula %s, skipblack %s"),
        get_cx_desc(list_vpp_softlight_mode, (int)mode),
        get_cx_desc(list_vpp_softlight_formula, (int)formula),
        skipblack ? _T("on") : _T("off"));
}

VppTweakChannel::VppTweakChannel() :
    offset(FILTER_DEFAULT_TWEAK_BRIGHTNESS),
    gain(FILTER_DEFAULT_TWEAK_CONTRAST),
    gamma(FILTER_DEFAULT_TWEAK_GAMMA) {
}

bool VppTweakChannel::enabled() const {
    return *this != VppTweakChannel();
}

bool VppTweakChannel::operator==(const VppTweakChannel &x) const {
    return offset == x.offset
        && gain == x.gain
        && gamma == x.gamma;
}
bool VppTweakChannel::operator!=(const VppTweakChannel &x) const {
    return !(*this == x);
}

tstring VppTweakChannel::print(const bool print_gamma) const {
    auto str = strsprintf(_T("offset %.2f, gain %.2f"), offset, gain);
    if (print_gamma) {
        str += strsprintf(_T(", gamma %.2f"), gamma);
    }
    return str;
}

VppTweak::VppTweak() :
    enable(false),
    brightness(FILTER_DEFAULT_TWEAK_BRIGHTNESS),
    contrast(FILTER_DEFAULT_TWEAK_CONTRAST),
    gamma(FILTER_DEFAULT_TWEAK_GAMMA),
    saturation(FILTER_DEFAULT_TWEAK_SATURATION),
    vibrance(FILTER_DEFAULT_TWEAK_VIBRANCE),
    hue(FILTER_DEFAULT_TWEAK_HUE),
    swapuv(false),
    coring(false),
    startHue(0.0f),
    endHue(360.0f),
    y(),
    cb(),
    cr(),
    r(),
    g(),
    b() {
}

bool VppTweak::operator==(const VppTweak &x) const {
    return enable == x.enable
        && brightness == x.brightness
        && contrast == x.contrast
        && gamma == x.gamma
        && saturation == x.saturation
        && vibrance == x.vibrance
        && hue == x.hue
        && swapuv == x.swapuv
        && coring == x.coring
        && startHue == x.startHue
        && endHue == x.endHue
        && y == x.y
        && cb == x.cb
        && cr == x.cr
        && r == x.r
        && g == x.g
        && b == x.b;
}
bool VppTweak::operator!=(const VppTweak &x) const {
    return !(*this == x);
}

tstring VppTweak::print(const bool print_rgb, const bool print_header) const {
    auto str = strsprintf(_T("%sbrightness %.2f, contrast %.2f, saturation %.2f, vibrance %.2f, gamma %.2f, hue %.2f, swapuv %s"),
        (print_header) ? _T("tweak: ") : _T(""),
        brightness, contrast, saturation, vibrance, gamma, hue, swapuv ? _T("on") : _T("off"));
    tstring indent = _T("         ");
    if (y.enabled())  { str += _T("\n") + indent + _T("y: ")  + y.print(false); }
    if (cb.enabled()) { str += _T("\n") + indent + _T("cb: ") + cb.print(false); }
    if (cr.enabled()) { str += _T("\n") + indent + _T("cr: ") + cr.print(false); }
    if (print_rgb) {
        if (r.enabled()) { str += _T("\n") + indent + _T("r: ") + r.print(); }
        if (g.enabled()) { str += _T("\n") + indent + _T("g: ") + g.print(); }
        if (b.enabled()) { str += _T("\n") + indent + _T("b: ") + b.print(); }
    }
    if (coring) {
        str += _T(", coring");
    }
    if (startHue != 0.0f || endHue != 360.0f) {
        str += strsprintf(_T(", hue range %.1f-%.1f"), startHue, endHue);
    }
    return str;
}

bool VppTweak::yuv_filter_enabled() const {
    return contrast != 1.0f
        || brightness != 0.0f
        || gamma != 1.0f
        || saturation != 1.0f
        || vibrance != 0.0f
        || hue != 0.0f
        || swapuv
        || coring
        || y.enabled()
        || cb.enabled()
        || cr.enabled();
}

bool VppTweak::rgb_filter_enabled() const {
    return r.enabled()
        || g.enabled()
        || b.enabled();
}

VppCurveParams::VppCurveParams() : r(), g(), b(), m() {};
VppCurveParams::VppCurveParams(const tstring& r_, const tstring& g_, const tstring& b_, const tstring& m_) :
    r(r_), g(g_), b(b_), m(m_) {};

bool VppCurveParams::operator==(const VppCurveParams &x) const {
    return r == x.r
        && g == x.g
        && b == x.b
        && m == x.m;

}
bool VppCurveParams::operator!=(const VppCurveParams &x) const {
    return !(*this == x);
}

VppCurves::VppCurves() :
    enable(false),
    preset(VppCurvesPreset::NONE),
    prm(),
    all(),
    interp(VppCurvesInterp::SPLINE) {
}

bool VppCurves::operator==(const VppCurves &x) const {
    return enable == x.enable
        && preset == x.preset
        && prm == x.prm
        && all == x.all
        && interp == x.interp;
}
bool VppCurves::operator!=(const VppCurves &x) const {
    return !(*this == x);
}

tstring VppCurves::print() const {
    tstring str    = _T("curves: ");
    tstring indent = _T("                               ");
    if (preset != VppCurvesPreset::NONE) str += tstring(_T("preset ")) + get_cx_desc(list_vpp_curves_preset, (int)preset);
    if (prm.r.length() > 0) str += _T("\n") + indent + _T("r ") + prm.r;
    if (prm.g.length() > 0) str += _T("\n") + indent + _T("g ") + prm.g;
    if (prm.b.length() > 0) str += _T("\n") + indent + _T("b ") + prm.b;
    if (prm.m.length() > 0) str += _T("\n") + indent + _T("master ") + prm.m;
    if (all.length() > 0)   str += _T("\n") + indent + _T("all ") + all;
    if (interp != VppCurvesInterp::SPLINE) {
        str += strsprintf(_T(", interp %s"), get_cx_desc(list_vpp_curves_interp, (int)interp));
    }
    return str;
}

VppTransform::VppTransform() :
    enable(false),
    transpose(false),
    flipX(false),
    flipY(false) {
}

int VppTransform::rotate() const {
    if (transpose) {
        if (!flipY && flipX) {
            return 270;
        } else if (flipY && !flipX) {
            return 90;
        }
    } else if (flipY && flipX) {
        return 180;
    }
    return 0;
}

bool VppTransform::setRotate(int rotate) {
    switch (rotate) {
    case 90:
        transpose = true;
        flipY = true;
        break;
    case 180:
        flipX = true;
        flipY = true;
        break;
    case 270:
        transpose = true;
        flipX = true;
        break;
    default:
        return false;
    }
    return true;
}

bool VppTransform::operator==(const VppTransform &x) const {
    return enable == x.enable
        && transpose == x.transpose
        && flipX == x.flipX
        && flipY == x.flipY;
}
bool VppTransform::operator!=(const VppTransform &x) const {
    return !(*this == x);
}

tstring VppTransform::print() const {
#define ON_OFF(b) ((b) ? _T("on") : _T("off"))
    const auto rotation = rotate();
    if (rotation) {
        return strsprintf(_T("rotate: %d"), rotation);
    } else {
        return strsprintf(_T("transform: transpose %s, flipX %s, flipY %s"),
            ON_OFF(transpose), ON_OFF(flipX), ON_OFF(flipY));
    }
#undef ON_OFF
}

VppLensCorrection::VppLensCorrection() :
    enable(false),
    k1(0.0f),
    k2(0.0f),
    cx(0.5f),
    cy(0.5f),
    vignette(0.0f) {
}

bool VppLensCorrection::operator==(const VppLensCorrection &x) const {
    return enable == x.enable
        && k1 == x.k1
        && k2 == x.k2
        && cx == x.cx
        && cy == x.cy
        && vignette == x.vignette;
}
bool VppLensCorrection::operator!=(const VppLensCorrection &x) const {
    return !(*this == x);
}

tstring VppLensCorrection::print() const {
    auto str = strsprintf(_T("lenscorrection: k1 %.4f, k2 %.4f, cx %.3f, cy %.3f"), k1, k2, cx, cy);
    if (vignette != 0.0f) {
        str += strsprintf(_T(", vignette %+.3f"), vignette);
    }
    return str;
}

VppV360::VppV360() :
    enable(false),
    in_proj((int)VppV360Proj::EQUIRECT),
    out_proj((int)VppV360Proj::FLAT),
    yaw(0.0f),
    pitch(0.0f),
    roll(0.0f),
    in_hfov(90.0f),
    out_hfov(90.0f),
    w(0),
    h(0) {
}

bool VppV360::operator==(const VppV360 &x) const {
    return enable == x.enable
        && in_proj == x.in_proj
        && out_proj == x.out_proj
        && yaw == x.yaw
        && pitch == x.pitch
        && roll == x.roll
        && in_hfov == x.in_hfov
        && out_hfov == x.out_hfov
        && w == x.w
        && h == x.h;
}
bool VppV360::operator!=(const VppV360 &x) const {
    return !(*this == x);
}

tstring VppV360::print() const {
    return strsprintf(_T("v360: in %s, out %s, yaw %.1f, pitch %.1f, roll %.1f, h_fov %.1f, %dx%d"),
        get_cx_desc(list_vpp_v360_proj, in_proj), get_cx_desc(list_vpp_v360_proj, out_proj),
        yaw, pitch, roll, out_hfov, w, h);
}

VppOverlayAlphaKey::VppOverlayAlphaKey() :
    threshold(0.0f),
    tolerance(0.1f),
    shoftness(0.0f) {

}

bool VppOverlayAlphaKey::operator==(const VppOverlayAlphaKey &x) const {
    return threshold == x.threshold
        && tolerance == x.tolerance
        && shoftness == x.shoftness;
}
bool VppOverlayAlphaKey::operator!=(const VppOverlayAlphaKey &x) const {
    return !(*this == x);
}

tstring VppOverlayAlphaKey::print() const {
    return strsprintf(_T("threshold %.2f, tolerance %.2f, shoftness %.2f"),
        threshold, tolerance, shoftness);
}

VppOverlay::VppOverlay() :
    enable(false),
    inputFile(),
    posX(0),
    posY(0),
    width(0),
    height(0),
    alpha(0.0f),
    alphaMode(VppOverlayAlphaMode::Override),
    lumaKey(),
    loop(false) {

}

bool VppOverlay::operator==(const VppOverlay &x) const {
    return enable == x.enable
        && inputFile == x.inputFile
        && posX == x.posX
        && posY == x.posY
        && width == x.width
        && height == x.height
        && alpha == x.alpha
        && alphaMode == x.alphaMode
        && lumaKey == x.lumaKey
        && loop == x.loop;
}
bool VppOverlay::operator!=(const VppOverlay &x) const {
    return !(*this == x);
}

tstring VppOverlay::print() const {
    tstring alphaStr = _T("auto");
    if (alphaMode == VppOverlayAlphaMode::LumaKey) {
        alphaStr = (alpha > 0.0f) ? strsprintf(_T("%.2f "), alpha) : _T("");
        alphaStr += _T("lumakey ") + lumaKey.print();
    } else {
        if (alpha > 0.0f) {
            switch (alphaMode) {
            case VppOverlayAlphaMode::Override:
                alphaStr = strsprintf(_T("%.2f"), alpha);
                break;
            case VppOverlayAlphaMode::Mul:
                alphaStr = strsprintf(_T("*%.2f"), alpha);
                break;
            default:
                break;
            }
        }
    }
    return strsprintf(_T("overlay: %s\n")
        _T("                        pos (%d,%d), size %dx%d, loop %s\n")
        _T("                        alpha %s"),
        inputFile.c_str(),
        posX, posY,
        width, height,
        (loop) ? _T("on") : _T("off"),
        alphaStr.c_str());
}

VppDeband::VppDeband() :
    enable(false),
    range(FILTER_DEFAULT_DEBAND_RANGE),
    threY(FILTER_DEFAULT_DEBAND_THRE_Y),
    threCb(FILTER_DEFAULT_DEBAND_THRE_CB),
    threCr(FILTER_DEFAULT_DEBAND_THRE_CR),
    ditherY(FILTER_DEFAULT_DEBAND_DITHER_Y),
    ditherC(FILTER_DEFAULT_DEBAND_DITHER_C),
    sample(FILTER_DEFAULT_DEBAND_MODE),
    seed(FILTER_DEFAULT_DEBAND_SEED),
    blurFirst(FILTER_DEFAULT_DEBAND_BLUR_FIRST),
    randEachFrame(FILTER_DEFAULT_DEBAND_RAND_EACH_FRAME) {

}

bool VppDeband::operator==(const VppDeband &x) const {
    return enable == x.enable
        && range == x.range
        && threY == x.threY
        && threCb == x.threCb
        && threCr == x.threCr
        && ditherY == x.ditherY
        && ditherC == x.ditherC
        && sample == x.sample
        && seed == x.seed
        && blurFirst == x.blurFirst
        && randEachFrame == x.randEachFrame;
}
bool VppDeband::operator!=(const VppDeband &x) const {
    return !(*this == x);
}

tstring VppDeband::print() const {
    return strsprintf(_T("deband: mode %d, range %d, threY %d, threCb %d, threCr %d\n")
        _T("                       ditherY %d, ditherC %d, blurFirst %s, randEachFrame %s"),
        sample, range,
        threY, threCb, threCr,
        ditherY, ditherC,
        blurFirst ? _T("yes") : _T("no"),
        randEachFrame ? _T("yes") : _T("no"));
}

VppFruc::VppFruc() :
    enable(false),
    mode(VppFrucMode::Disabled),
    targetFps() {

}

bool VppFruc::operator==(const VppFruc &x) const {
    return enable == x.enable
        && mode == x.mode
        && targetFps == x.targetFps;
}
bool VppFruc::operator!=(const VppFruc &x) const {
    return !(*this == x);
}

tstring VppFruc::print() const {
    if (mode == VppFrucMode::NVOFFRUCx2) {
        return _T("nvof-fruc: double frames");
    } else if (mode == VppFrucMode::NVOFFRUCFps) {
        return strsprintf(_T("nvof-fruc: %.3f(%d/%d) fps"), targetFps.qdouble(), targetFps.n(), targetFps.d());
    } else {
        return _T("Unknown");
    }
}

RGYParamVpp::RGYParamVpp() :
    filterOrder(),
    resize_algo(RGY_VPP_RESIZE_AUTO),
    resize_mode(RGY_VPP_RESIZE_MODE_DEFAULT),
    deintCsp(VppDeintCsp::Input),
    resize_libplacebo(),
    resize_fsr1(),
    resize_dpid(),
    resize_nis(),
    resize_bicubic(),
    colorspace(),
    libplacebo_tonemapping(),
    delogo(),
    afs(),
    nnedi(),
    nnediUpscale(),
    bwdif(),
    rtgmc(),
    rtgmc_bob(),
    rtgmc_search_prefilter(),
    rtgmc_edi(),
    kfm(),
    yadif(),
    decomb(),
    onnxDeint(),
    ivtc(),
    rff(),
    selectevery(),
    decimate(),
    mpdecimate(),
    pad(),
    convolution3d(),
    knn(),
    nlmeans(),
    pmd(),
    hqdn3d(),
    descale(),
    anime4k(),
    onnx(),
    rife_ov(),
    onnxModelDir(),
    onnxListModels(false),
    dct(),
    smooth(),
    fft3d(),
    degrain(),
    degrainAnalyze(),
    degrainTR1(),
    degrainTR2(),
    rtgmc_retouch(),
    rtgmc_shimmer_repair(),
    rtgmc_shimmer_repairRep1(),
    rtgmc_shimmer_repairRep2(),
    rtgmc_primitive(),
    msmooth(),
    subburn(),
    libplacebo_shader(),
    unsharp(),
    vinverse(),
    chromashift(),
    deblock(),
    deflicker(),
    autolevels(),
    stab(),
    colorfix(),
    dehalo(),
    finedehalo(),
    dering(),
    mosquitonr(),
    edgelevel(),
    msharpen(),
    warpsharp(),
    detailsharpen(),
    cas(),
    maa(),
    curves(),
    softlight(),
    tweak(),
    transform(),
    deband(),
    libplacebo_deband(),
    overlay(),
    fruc(),
    checkPerformance(false) {

}

bool RGYParamVpp::operator==(const RGYParamVpp& x) const {
    return resize_algo == x.resize_algo
        && resize_mode == x.resize_mode
        && deintCsp == x.deintCsp
        && resize_libplacebo == x.resize_libplacebo
        && resize_fsr1 == x.resize_fsr1
        && resize_dpid == x.resize_dpid
        && resize_nis == x.resize_nis
        && resize_bicubic == x.resize_bicubic
        && resize_libplacebo == x.resize_libplacebo
        && colorspace == x.colorspace
        && libplacebo_tonemapping == x.libplacebo_tonemapping
        && delogo == x.delogo
        && afs == x.afs
        && nnedi == x.nnedi
        && nnediUpscale == x.nnediUpscale
        && bwdif == x.bwdif
        && rtgmc == x.rtgmc
        && rtgmc_bob == x.rtgmc_bob
        && rtgmc_search_prefilter == x.rtgmc_search_prefilter
        && rtgmc_edi == x.rtgmc_edi
        && kfm == x.kfm
        && yadif == x.yadif
        && decomb == x.decomb
        && onnxDeint == x.onnxDeint
        && ivtc == x.ivtc
        && rff == x.rff
        && selectevery == x.selectevery
        && decimate == x.decimate
        && mpdecimate == x.mpdecimate
        && pad == x.pad
        && convolution3d == x.convolution3d
        && knn == x.knn
        && nlmeans == x.nlmeans
        && pmd == x.pmd
        && hqdn3d == x.hqdn3d
        && bm3d == x.bm3d
        && descale == x.descale
        && anime4k == x.anime4k
        && onnx == x.onnx
        && rife_ov == x.rife_ov
        && onnxModelDir == x.onnxModelDir
        && onnxListModels == x.onnxListModels
        && dct == x.dct
        && smooth == x.smooth
        && fft3d == x.fft3d
        && degrain == x.degrain
        && degrainAnalyze == x.degrainAnalyze
        && degrainTR1 == x.degrainTR1
        && degrainTR2 == x.degrainTR2
        && rtgmc_retouch == x.rtgmc_retouch
        && rtgmc_shimmer_repair == x.rtgmc_shimmer_repair
        && rtgmc_shimmer_repairRep1 == x.rtgmc_shimmer_repairRep1
        && rtgmc_shimmer_repairRep2 == x.rtgmc_shimmer_repairRep2
        && rtgmc_primitive == x.rtgmc_primitive
        && msmooth == x.msmooth
        && subburn == x.subburn
        && unsharp == x.unsharp
        && vinverse == x.vinverse
        && chromashift == x.chromashift
        && deblock == x.deblock
        && deflicker == x.deflicker
        && autolevels == x.autolevels
        && stab == x.stab
        && colorfix == x.colorfix
        && libplacebo_shader == x.libplacebo_shader
        && dehalo == x.dehalo
        && finedehalo == x.finedehalo
        && dering == x.dering
        && mosquitonr == x.mosquitonr
        && guidedfilter == x.guidedfilter
        && clahe == x.clahe
        && dehaze == x.dehaze
        && edgelevel == x.edgelevel
        && msharpen == x.msharpen
        && warpsharp == x.warpsharp
        && detailsharpen == x.detailsharpen
        && cas == x.cas
        && maa == x.maa
        && curves == x.curves
        && softlight == x.softlight
        && tweak == x.tweak
        && transform == x.transform
        && deband == x.deband
        && libplacebo_deband == x.libplacebo_deband
        && overlay == x.overlay
        && checkPerformance == x.checkPerformance;
}
bool RGYParamVpp::operator!=(const RGYParamVpp& x) const {
    return !(*this == x);
}

AudioBitrate::AudioBitrate() :
    channel(),
    bitrate(0) {
}
AudioBitrate::AudioBitrate(int bitrate) :
    channel(),
    bitrate(bitrate) {
}
AudioBitrate::AudioBitrate(const std::string& channel, int bitrate) :
    channel(channel),
    bitrate(bitrate) {
}
bool AudioBitrate::operator==(const AudioBitrate &x) const {
    return channel == x.channel
        && bitrate == x.bitrate;
}
bool AudioBitrate::operator!=(const AudioBitrate &x) const {
    return !(*this == x);
}
tstring AudioBitrate::print() const {
    if (channel.empty()) {
        return strsprintf(_T("%d"), bitrate);
    }
    return strsprintf(_T("%s:%d"), channel.c_str(), bitrate);
}

tstring encbitrate_to_string(const std::vector<AudioBitrate>& bitrates) {
    tstring str;
    for (const auto& br : bitrates) {
        if (!str.empty()) {
            str += _T(",");
        }
        str += br.print();
    }
    return str;
}

AudioSelect::AudioSelect() :
    trackID(0),
    decCodecPrm(),
    encCodec(),
    encCodecPrm(),
    encCodecProfile(),
    encBitrate(),
    encQuality({ false, RGY_AUDIO_QUALITY_DEFAULT }),
    encSamplingRate(0),
    addDelayMs(0.0),
    extractFilename(),
    extractFormat(),
    filter(),
    streamChannelSelect(),
    streamChannelOut(),
    bsf(),
    disposition(),
    lang(),
    selectCodec(),
    excludeTrackIDs(),
    metadata(),
    resamplerPrm() {
}

AudioSource::AudioSource() :
    filename(),
    format(),
    inputOpt(),
    select() {

}

SubtitleSelect::SubtitleSelect() :
    trackID(0),
    encCodec(),
    encCodecPrm(),
    decCodecPrm(),
    asdata(false),
    bsf(),
    disposition(),
    lang(),
    selectCodec(),
    excludeTrackIDs(),
    metadata() {

}

SubSource::SubSource() :
    filename(),
    format(),
    inputOpt(),
    select() {

}

DataSelect::DataSelect() :
    trackID(0),
    encCodec(),
    disposition(),
    lang(),
    selectCodec(),
    excludeTrackIDs(),
    metadata() {

}

VMAFParam::VMAFParam() :
    enable(false),
    model(VMAF_DEFAULT_MODEL_VERSION),
    threads(0),
    subsample(1),
    phone_model(false),
    enable_transform(false) {
};

bool VMAFParam::operator==(const VMAFParam &x) const {
    return enable == x.enable
        && model == x.model
        && threads == x.threads
        && subsample == x.subsample
        && phone_model == x.phone_model
        && enable_transform == x.enable_transform;
}
bool VMAFParam::operator!=(const VMAFParam &x) const {
    return !(*this == x);
}
tstring VMAFParam::print() const {
    auto str = strsprintf(_T("vmaf %s, threads %d, subsample %d"),
        model.c_str(), threads, subsample);
    if (phone_model) {
        str += _T(", phone_model");
    }
    if (enable_transform) {
        str += _T(", transform");
    }
    return str;
}

VshipSSIMU2Param::VshipSSIMU2Param() :
    enable(false) {
}
bool VshipSSIMU2Param::operator==(const VshipSSIMU2Param &x) const {
    return enable == x.enable;
}
bool VshipSSIMU2Param::operator!=(const VshipSSIMU2Param &x) const {
    return !(*this == x);
}
tstring VshipSSIMU2Param::print() const {
    if (!enable) return _T("");
    return _T("vship-ssimulacra2");
}

VshipButteraugliParam::VshipButteraugliParam() :
    enable(false),
    Qnorm(2),
    intensity_multiplier(80.0f) {
}
bool VshipButteraugliParam::operator==(const VshipButteraugliParam &x) const {
    return enable == x.enable
        && Qnorm == x.Qnorm
        && intensity_multiplier == x.intensity_multiplier;
}
bool VshipButteraugliParam::operator!=(const VshipButteraugliParam &x) const {
    return !(*this == x);
}
tstring VshipButteraugliParam::print() const {
    if (!enable) return _T("");
    return strsprintf(_T("vship-butteraugli Qnorm=%d,intensity_multiplier=%.2f"), Qnorm, intensity_multiplier);
}

VshipCVVDPParam::VshipCVVDPParam() :
    enable(false),
    resize(false),
    model(_T("standard_4k")),
    model_config_json(_T("")) {
}
bool VshipCVVDPParam::operator==(const VshipCVVDPParam &x) const {
    return enable == x.enable
        && resize == x.resize
        && model == x.model
        && model_config_json == x.model_config_json;
}
bool VshipCVVDPParam::operator!=(const VshipCVVDPParam &x) const {
    return !(*this == x);
}
tstring VshipCVVDPParam::print() const {
    if (!enable) return _T("");
    return strsprintf(_T("vship-cvvdp model=%s"), model.c_str());
}

RGYVideoQualityMetric::RGYVideoQualityMetric() :
    ssim(false),
    psnr(false),
    vmaf(),
    vshipSsimu2(),
    vshipButteraugli(),
    vshipCvvdp() {

}
bool RGYVideoQualityMetric::enabled() const {
    return ssim || psnr || vmaf.enable
        || vshipSsimu2.enable || vshipButteraugli.enable || vshipCvvdp.enable;
}
tstring RGYVideoQualityMetric::enabled_metric() const {
    if (!enabled()) return _T("none");
    tstring str;
    if (ssim) str += _T(",ssim");
    if (psnr) str += _T(",psnr");
    if (vmaf.enable) str += _T(",vmaf");
    if (vshipSsimu2.enable) str += _T(",") + vshipSsimu2.print();
    if (vshipButteraugli.enable) str += _T(",") + vshipButteraugli.print();
    if (vshipCvvdp.enable) str += _T(",") + vshipCvvdp.print();
    return (str.length() > 0) ? str.substr(1) : _T("unknown");
}
bool RGYVideoQualityMetric::vshipEnabled() const {
    return vshipSsimu2.enable || vshipButteraugli.enable || vshipCvvdp.enable;
}

GPUAutoSelectMul::GPUAutoSelectMul() : cores(0.001f), gen(1.0f), gpu(1.0f), ve(1.0f) {}

bool GPUAutoSelectMul::operator==(const GPUAutoSelectMul &x) const {
    return cores == x.cores
        && gen == x.gen
        && gpu == x.gpu
        && ve == x.ve;
}
bool GPUAutoSelectMul::operator!=(const GPUAutoSelectMul &x) const {
    return !(*this == x);
}

RGYDebugLogFile::RGYDebugLogFile() : enable(false), filename() {}

bool RGYDebugLogFile::operator==(const RGYDebugLogFile &x) const {
    return enable == x.enable
        && filename == x.filename;
}
bool RGYDebugLogFile::operator!=(const RGYDebugLogFile &x) const {
    return !(*this == x);
}
tstring RGYDebugLogFile::getFilename(const tstring& outputFilename, const tstring& defaultAppendix) const {
    if (!enable) return tstring();
    if (filename.length() > 0) {
        return filename;
    }
    return outputFilename + defaultAppendix;
}

RGYParamInput::RGYParamInput() :
    resizeResMode(RGYResizeResMode::Normal),
    ignoreSAR(false),
    avswDecoder() {

}

RGYParamInput::~RGYParamInput() {};

RGYParamCommon::RGYParamCommon() :
    inputFilename(),
    outputFilename(),
    muxOutputFormat(),
    y4mTimestamp(false),
    out_vui(),
    inputOpt(),
    maxCll(),
    masterDisplay(),
    atcSei(RGY_TRANSFER_UNKNOWN),
    hdr10plusMetadataCopy(false),
    dynamicHdr10plusJson(),
    hdr10plusGen(false),
    doviRpuMetadataCopy(false),
    doviRpuFile(),
    doviRpuParams(),
    doviProfile(RGY_DOVI_PROFILE_UNSET),
    avVideoCodec(),
    videoCodecTag(),
    avcodec_videnc_prms(),
    videoMetadata(),
    videoDispRotation(),
    formatMetadata(),
    seekRatio(0.0f),
    seekSec(0.0),                //指定された秒数分先頭を飛ばす
    seekToSec(0.0f),
    nSubtitleSelectCount(0),
    ppSubtitleSelectList(nullptr),
    subSource(),
    audioSource(),
    nAudioSelectCount(0), //pAudioSelectの数
    ppAudioSelectList(nullptr),
    nDataSelectCount(0),
    ppDataSelectList(nullptr),
    nAttachmentSelectCount(0),
    ppAttachmentSelectList(nullptr),
    attachmentSource(),
    audioResampler(RGY_RESAMPLER_SWR),
    audioEncodeOtherCodecOnly(false),
    inputRetry(0),
    demuxAnalyzeSec(-1),
    demuxProbesize(-1),
    inputPixFmtStr(),
    AVMuxTarget(RGY_MUX_NONE),                       //RGY_MUX_xxx
    videoTrack(0),
    videoStreamId(0),
    nTrimCount(0),
    pTrimList(nullptr),
    copyChapter(false),
    keyOnChapter(false),
    chapterNoTrim(false),
    audioIgnoreDecodeError(DEFAULT_IGNORE_DECODE_ERROR),
    videoIgnoreTimestampError(DEFAULT_VIDEO_IGNORE_TIMESTAMP_ERROR),
    muxOpt(),
    offsetVideoDtsAdvance(false),
    allowOtherNegativePts(false),
    disableMp4Opt(false),
    debugDirectAV1Out(false),
    debugRawOut(false),
    outReplayFile(),
    outReplayCodec(RGY_CODEC_UNKNOWN),
    chapterFile(),
    AVInputFormat(nullptr),
    AVSyncMode(RGY_AVSYNC_AUTO),     //avsyncの方法 (RGY_AVSYNC_xxx)
    timestampPassThrough(false),
    muxerAddCmd(false),
    timecode(false),
    timecodeFile(),
    tcfileIn(),
    timebase({ 0, 0 }),
    hevcbsf(RGYHEVCBsf::INTERNAL),
    adaptResolution({ 0, 0 }),
    metric() {

}

RGYParamAvoidIdleClock::RGYParamAvoidIdleClock() :
    mode(RGYParamAvoidIdleClockMode::Auto),
    loadPercent(DEFAULT_DUMMY_LOAD_PERCENT) {
};

bool RGYParamAvoidIdleClock::operator==(const RGYParamAvoidIdleClock &x) const {
    return mode == x.mode
        && loadPercent == x.loadPercent;
}
bool RGYParamAvoidIdleClock::operator!=(const RGYParamAvoidIdleClock &x) const {
    return !(*this == x);
}

RGYParamParallelEnc::RGYParamParallelEnc() :
    parallelCount(0),
    parallelId(-1),
    chunks(0),
    targetBFrames(-1),
    chunkPipeHandles(),
    cacheMode(RGYParamParallelEncCache::Mem),
    delayChildSync(false),
    forceLargeMemoryFilters(false),
    sendData(nullptr) {

};
bool RGYParamParallelEnc::operator==(const RGYParamParallelEnc &x) const {
    return parallelCount == x.parallelCount
        && parallelId == x.parallelId
        && chunks == x.chunks
        && targetBFrames == x.targetBFrames
        && chunkPipeHandles.size() == x.chunkPipeHandles.size()
        && std::equal(chunkPipeHandles.begin(), chunkPipeHandles.end(), x.chunkPipeHandles.begin())
        && cacheMode == x.cacheMode
        && forceLargeMemoryFilters == x.forceLargeMemoryFilters;
}
bool RGYParamParallelEnc::operator!=(const RGYParamParallelEnc &x) const {
    return !(*this == x);
}

RGYParamLogOpt::RGYParamLogOpt() : addTime(false), addLogLevel(false), disableColor(false) {}

bool RGYParamLogOpt::operator==(const RGYParamLogOpt &x) const {
    return addTime == x.addTime
        && addLogLevel == x.addLogLevel
        && disableColor == x.disableColor;
}
bool RGYParamLogOpt::operator!=(const RGYParamLogOpt &x) const {
    return !(*this == x);
}

RGYParamCommon::~RGYParamCommon() {};

RGYParamControl::RGYParamControl() :
    threadCsp(0),
    simdCsp(RGY_SIMD::SIMD_ALL),
    logfile(),              //ログ出力先
    loglevel(RGY_LOG_INFO),                 //ログ出力レベル
    logOpt(),
    logFramePosList(),     //framePosList出力
    logPacketsList(),
    logMuxVidTs(),
    threadOutput(RGY_OUTPUT_THREAD_AUTO),
    threadAudio(RGY_AUDIO_THREAD_AUTO),
    threadInput(RGY_INPUT_THREAD_AUTO),
    threadParams(),
    procSpeedLimit(0),      //処理速度制限 (0で制限なし)
    taskPerfMonitor(false),   //タスクの処理時間を計測する
    perfMonitorSelect(0),
    perfMonitorSelectMatplot(0),
    perfMonitorInterval(RGY_DEFAULT_PERF_MONITOR_INTERVAL),
    pythonPath(),
    parentProcessID(0),
    lowLatency(false),
    fallbackBitdepth(false),
    gpuSelect(),
    skipHWEncodeCheck(false),
    skipHWDecodeCheck(false),
    avsdll(),
    vsdir(),
    vpyAssumeScriptDir(false),
    enableOpenCL(true),
    enableVulkan(RGYParamInitVulkan::TargetVendor),
    openclBuildThreads(0),
    openclTaskThreads(-1), // 自動選択
    clPerfDumpDir(),
    clPerfTimelineSec(0.0),
    clPerfDisasmTool(),
    clPerfOclocPath(),
    clPerfRgaPath(),
    avoidIdleClock(),
    processMonitorDevUsage(false),
    processMonitorDevUsageReset(false),
    outputBufSizeMB(RGY_OUTPUT_BUF_MB_DEFAULT),
    parallelEnc() {

}
RGYParamControl::~RGYParamControl() {};


bool trim_active(const sTrimParam *pTrim) {
    if (pTrim == nullptr) {
        return false;
    }
    if (pTrim->list.size() == 0) {
        return false;
    }
    if (pTrim->list[0].start == 0 && pTrim->list[0].fin == TRIM_MAX) {
        return false;
    }
    return true;
}

//block index (空白がtrimで削除された領域)
//       #0       #0         #1         #1       #2    #2
//   |        |----------|         |----------|     |------
std::pair<bool, int> frame_inside_range(int frame, const std::vector<sTrim> &trimList) {
    int index = 0;
    if (trimList.size() == 0) {
        return std::make_pair(true, index);
    }
    if (frame < 0) {
        return std::make_pair(false, index);
    }
    for (; index < (int)trimList.size(); index++) {
        if (frame < trimList[index].start) {
            return std::make_pair(false, index);
        }
        if (frame <= trimList[index].fin) {
            return std::make_pair(true, index);
        }
    }
    return std::make_pair(false, index);
}

bool rearrange_trim_list(int frame, int offset, std::vector<sTrim> &trimList) {
    if (trimList.size() == 0)
        return true;
    if (frame < 0)
        return false;
    for (uint32_t i = 0; i < trimList.size(); i++) {
        if (trimList[i].start >= frame) {
            trimList[i].start = clamp(trimList[i].start + offset, 0, TRIM_MAX);
        }
        if (trimList[i].fin && trimList[i].fin >= frame) {
            trimList[i].fin = (int)clamp((int64_t)trimList[i].fin + offset, 0, (int64_t)TRIM_MAX);
        }
    }
    return false;
}

tstring print_metadata(const std::vector<tstring> &metadata) {
    tstring str;
    for (const auto &m : metadata) {
        str += _T(" \"") + m + _T("\"");
    }
    return str;
}

bool metadata_copy(const std::vector<tstring> &metadata) {
    return std::find(metadata.begin(), metadata.end(), RGY_METADATA_COPY) != metadata.end();
}

bool metadata_clear(const std::vector<tstring> &metadata) {
    return std::find(metadata.begin(), metadata.end(), RGY_METADATA_CLEAR) != metadata.end();
}

#if !FOR_AUO
unique_ptr<RGYHDR10Plus> initDynamicHDR10Plus(const tstring &dynamicHdr10plusJson, shared_ptr<RGYLog> log) {
    unique_ptr<RGYHDR10Plus> hdr10plus;
    if (!rgy_file_exists(dynamicHdr10plusJson)) {
        log->write(RGY_LOG_ERROR, RGY_LOGT_HDR10PLUS, _T("Cannot find the file specified : %s.\n"), dynamicHdr10plusJson.c_str());
    } else {
        hdr10plus = std::make_unique<RGYHDR10Plus>();
        auto ret = hdr10plus->init(dynamicHdr10plusJson);
        if (ret == RGY_ERR_NOT_FOUND) {
            log->write(RGY_LOG_ERROR, RGY_LOGT_HDR10PLUS, _T("Cannot find the file specified : %s.\n"), dynamicHdr10plusJson.c_str());
            hdr10plus.reset();
        } else if (ret != RGY_ERR_NONE) {
            log->write(RGY_LOG_ERROR, RGY_LOGT_HDR10PLUS, _T("Failed to initialize hdr10plus reader: %s.\n"), get_err_mes((RGY_ERR)ret));
            hdr10plus.reset();
        }
        log->write(RGY_LOG_DEBUG, RGY_LOGT_HDR10PLUS, _T("initialized hdr10plus reader: %s\n"), dynamicHdr10plusJson.c_str());
    }
    return hdr10plus;
}
#endif

bool invalid_with_raw_out(const RGYParamCommon &prm, shared_ptr<RGYLog> log) {
    bool error = false;
#define INVALID_WITH_RAW_OUT(check, option_name) { \
    if (check) { error = true; log->write(RGY_LOG_ERROR, RGY_LOGT_APP, _T("%s cannot be used with -c raw!\n"), _T(option_name)); } \
}

    INVALID_WITH_RAW_OUT(prm.maxCll.length() > 0, "--max-cll");
    INVALID_WITH_RAW_OUT(prm.masterDisplay.length() > 0, "--master-display");
    INVALID_WITH_RAW_OUT(prm.hdr10plusMetadataCopy, "--dhdr10-info copy");
    INVALID_WITH_RAW_OUT(prm.dynamicHdr10plusJson.length() > 0, "--dhdr10-info");
    INVALID_WITH_RAW_OUT(prm.doviRpuFile.length() > 0, "--dolby-vision-rpu");
    INVALID_WITH_RAW_OUT(prm.chapterFile.length() > 0, "--chapter");
    INVALID_WITH_RAW_OUT(prm.copyChapter, "--chapter-copy");
    INVALID_WITH_RAW_OUT(prm.keyFile.length() > 0, "--keyfile");
    INVALID_WITH_RAW_OUT(prm.metric.ssim, "--ssim");
    INVALID_WITH_RAW_OUT(prm.metric.psnr, "--psnr");
    INVALID_WITH_RAW_OUT(prm.metric.vmaf.enable, "--vmaf");

    return error;
}
