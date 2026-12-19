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
// ------------------------------------------------------------------------------------------

#include "rgy_version.h"
#include "rgy_tchar.h"
#include "rgy_resource.h"

#if !(defined(_WIN32) || defined(_WIN64))
extern "C" {
extern char _binary_PerfMonitor_perf_monitor_pyw_start[];
extern char _binary_PerfMonitor_perf_monitor_pyw_end[];
extern char _binary_resource_nnedi3_weights_bin_start[];
extern char _binary_resource_nnedi3_weights_bin_end[];
#if ENCODER_QSV || ENCODER_VCEENC || ENCODER_MPP
extern char _binary_cl_perf_cl_perf_common_py_start[];
extern char _binary_cl_perf_cl_perf_common_py_end[];
extern char _binary_cl_perf_cl_perf_aggregate_py_start[];
extern char _binary_cl_perf_cl_perf_aggregate_py_end[];
extern char _binary_cl_perf_cl_perf_report_py_start[];
extern char _binary_cl_perf_cl_perf_report_py_end[];
extern char _binary_cl_perf_arch_table_json_start[];
extern char _binary_cl_perf_arch_table_json_end[];
#endif
#if ENCODER_QSV || ENCODER_VCEENC || ENCODER_MPP
extern char _binary_clRNG_src_include_clRNG_clRNG_clh_start[];
extern char _binary_clRNG_src_include_clRNG_clRNG_clh_end[];
extern char _binary_clRNG_src_include_clRNG_mrg31k3p_clh_start[];
extern char _binary_clRNG_src_include_clRNG_mrg31k3p_clh_end[];
extern char _binary_clRNG_src_include_clRNG_private_mrg31k3p_c_h_start[];
extern char _binary_clRNG_src_include_clRNG_private_mrg31k3p_c_h_end[];

#if ENCODER_QSV
#define _BINARY_VPP_FILTER_FILE(FILENAME) \
    extern char _binary_QSVPipeline_##FILENAME##_start[]; \
    extern char _binary_QSVPipeline_##FILENAME##_end[];
#elif ENCODER_VCEENC
#define _BINARY_VPP_FILTER_FILE(FILENAME) \
    extern char _binary_VCECore_##FILENAME##_start[]; \
    extern char _binary_VCECore_##FILENAME##_end[];
#elif ENCODER_MPP
#define _BINARY_VPP_FILTER_FILE(FILENAME) \
    extern char _binary_mppcore_##FILENAME##_start[]; \
    extern char _binary_mppcore_##FILENAME##_end[];
#endif
_BINARY_VPP_FILTER_FILE(rgy_filter_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_afs_analyze_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_afs_filter_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_afs_merge_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_afs_synthesize_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_colorspace_func_h);
_BINARY_VPP_FILTER_FILE(rgy_filter_convolution3d_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_curves_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_deband_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_deband_gen_rand_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_decimate_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_decomb_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_delogo_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_denoise_bm3d_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_denoise_dct_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_denoise_fft3d_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_denoise_hqdn3d_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_anime4k_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_descale_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_ivtc_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_msmooth_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_denoise_knn_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_denoise_nlmeans_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_denoise_pmd_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_common_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_types_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_sad_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_prepare_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_search_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_calc_sad_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_interpolate_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_analyze_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_render_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_degrain_debug_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_border_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_search_prefilter_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_edi_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_common_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_pad_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_static_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_analyze_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_render_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_mask_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_switch_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_ucf_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_retouch_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_shimmer_repair_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_lossless_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_primitive_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_mmask_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_cas_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_detailsharpen_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_softlight_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_edgelevel_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_bob_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_msharpen_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_mpdecimate_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_common_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_pad_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_static_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_analyze_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_render_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_mask_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_switch_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_kfm_ucf_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_nnedi_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_nnedi_upscale_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_overlay_cl);
#if ENCODER_QSV
_BINARY_VPP_FILTER_FILE(rgy_filter_onnx_cl);
#endif
#if ENCODER_QSV || ENCODER_VCEENC || ENCODER_MPP
_BINARY_VPP_FILTER_FILE(rgy_filter_hdr10plus_gen_cl);
#endif
_BINARY_VPP_FILTER_FILE(rgy_filter_pad_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_resize_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_ssim_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_smooth_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_subburn_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_transform_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_lenscorrection_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_v360_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_tweak_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_unsharp_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_chromashift_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_deblock_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_deflicker_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_stab_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_colorfix_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_dehalo_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_finedehalo_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_hqdering_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_guidedfilter_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_clahe_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_mosquitonr_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_dehaze_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_warpsharp_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_vinverse_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_bwdif_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_maa_cl);
_BINARY_VPP_FILTER_FILE(rgy_filter_yadif_cl);
#if ENABLE_AVOID_IDLE_CLOCK
_BINARY_VPP_FILTER_FILE(rgy_dummy_load_cl);
#endif //ENABLE_AVOID_IDLE_CLOCK

#undef _BINARY_VPP_FILTER_FILE

#endif //#if ENCODER_QSV || ENCODER_VCEENC
#if ENCODER_NVENC
extern char _binary_NVEncCore_NVEncFilterColorspaceFunc_h_start[];
extern char _binary_NVEncCore_NVEncFilterColorspaceFunc_h_end[];
#endif //#if ENCODER_NVENC
}

struct RGYResourceData {
    const TCHAR *type;
    const TCHAR *name;
    const char *start;
    const char *end;
};

static const RGYResourceData RGY_RESOURCE_DATA[] = {
    { _T("EXE_DATA"), _T("NNEDI_WEIGHTBIN"), _binary_resource_nnedi3_weights_bin_start, _binary_resource_nnedi3_weights_bin_end },

#if ENCODER_QSV || ENCODER_VCEENC || ENCODER_MPP
    { _T("CL_PERF_SRC"), _T("CL_PERF_COMMON_PY"), _binary_cl_perf_cl_perf_common_py_start, _binary_cl_perf_cl_perf_common_py_end },
    { _T("CL_PERF_SRC"), _T("CL_PERF_AGGREGATE_PY"), _binary_cl_perf_cl_perf_aggregate_py_start, _binary_cl_perf_cl_perf_aggregate_py_end },
    { _T("CL_PERF_SRC"), _T("CL_PERF_REPORT_PY"), _binary_cl_perf_cl_perf_report_py_start, _binary_cl_perf_cl_perf_report_py_end },
    { _T("CL_PERF_SRC"), _T("CL_PERF_ARCH_TABLE_JSON"), _binary_cl_perf_arch_table_json_start, _binary_cl_perf_arch_table_json_end },
#endif

#if ENCODER_QSV || ENCODER_VCEENC || ENCODER_MPP
    { _T("EXE_DATA"), _T("RGY_FILTER_CLRNG_CLH"), _binary_clRNG_src_include_clRNG_clRNG_clh_start, _binary_clRNG_src_include_clRNG_clRNG_clh_end },
    { _T("EXE_DATA"), _T("RGY_FILTER_CLRNG_MRG31K3P_CLH"), _binary_clRNG_src_include_clRNG_mrg31k3p_clh_start, _binary_clRNG_src_include_clRNG_mrg31k3p_clh_end },
    { _T("EXE_DATA"), _T("RGY_FILTER_CLRNG_MRG31K3P_PRIVATE_CH"), _binary_clRNG_src_include_clRNG_private_mrg31k3p_c_h_start, _binary_clRNG_src_include_clRNG_private_mrg31k3p_c_h_end },

#if ENCODER_QSV
#define _BINARY_VPP_FILTER_FILE(FILENAME) _binary_QSVPipeline_##FILENAME##_start, _binary_QSVPipeline_##FILENAME##_end
#elif ENCODER_VCEENC
#define _BINARY_VPP_FILTER_FILE(FILENAME) _binary_VCECore_##FILENAME##_start, _binary_VCECore_##FILENAME##_end
#elif ENCODER_MPP
#define _BINARY_VPP_FILTER_FILE(FILENAME) _binary_mppcore_##FILENAME##_start, _binary_mppcore_##FILENAME##_end
#endif

    { _T("EXE_DATA"), _T("RGY_FILTER_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_AFS_ANALYZE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_afs_analyze_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_AFS_FILTER_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_afs_filter_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_AFS_MERGE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_afs_merge_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_AFS_SYNTHESIZE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_afs_synthesize_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_COLORSPACE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_colorspace_func_h) },
    { _T("EXE_DATA"), _T("RGY_FILTER_CONVOLUTION3D_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_convolution3d_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_CURVES_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_curves_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEBAND_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_deband_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEBAND_GEN_RAND_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_deband_gen_rand_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DECIMATE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_decimate_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DECOMB_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_decomb_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DELOGO_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_delogo_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DENOISE_DCT_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_denoise_dct_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DENOISE_BM3D_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_denoise_bm3d_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DENOISE_FFT3D_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_denoise_fft3d_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DENOISE_HQDN3D_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_denoise_hqdn3d_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_ANIME4K_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_anime4k_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DESCALE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_descale_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_IVTC_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_ivtc_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_MSMOOTH_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_msmooth_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DENOISE_KNN_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_denoise_knn_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DENOISE_NLMEANS_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_denoise_nlmeans_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DENOISE_PMD_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_denoise_pmd_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_COMMON_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_common_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_MVKERNEL_TYPES_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_types_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_MVKERNEL_SAD_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_sad_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_MVKERNEL_PREPARE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_prepare_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_MVKERNEL_SEARCH_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_search_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_MVKERNEL_CALC_SAD_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_calc_sad_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_MVKERNEL_INTERPOLATE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_mvkernel_interpolate_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_ANALYZE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_analyze_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_RENDER_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_render_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEGRAIN_DEBUG_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_degrain_debug_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_RTGMC_BORDER_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_border_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_RTGMC_SEARCH_PREFILTER_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_search_prefilter_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_RTGMC_EDI_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_edi_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_KFM_COMMON_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_kfm_common_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_KFM_PAD_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_kfm_pad_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_KFM_STATIC_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_kfm_static_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_KFM_ANALYZE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_kfm_analyze_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_KFM_RENDER_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_kfm_render_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_KFM_MASK_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_kfm_mask_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_KFM_SWITCH_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_kfm_switch_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_KFM_UCF_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_kfm_ucf_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_RTGMC_RETOUCH_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_retouch_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_RTGMC_SHIMMER_REPAIR_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_shimmer_repair_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_RTGMC_LOSSLESS_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_lossless_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_RTGMC_PRIMITIVE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_primitive_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_RTGMC_MMASK_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_mmask_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_CAS_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_cas_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DETAILSHARPEN_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_detailsharpen_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_SOFTLIGHT_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_softlight_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_EDGELEVEL_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_edgelevel_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_RTGMC_BOB_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_rtgmc_bob_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_MSHARPEN_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_msharpen_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_MPDECIMATE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_mpdecimate_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_NNEDI_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_nnedi_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_NNEDI_UPSCALE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_nnedi_upscale_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_OVERLAY_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_overlay_cl) },
#if ENCODER_QSV
    { _T("EXE_DATA"), _T("RGY_FILTER_ONNX_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_onnx_cl) },
#endif
#if ENCODER_QSV || ENCODER_VCEENC || ENCODER_MPP
    { _T("EXE_DATA"), _T("RGY_FILTER_HDR10PLUS_GEN_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_hdr10plus_gen_cl) },
#endif
    { _T("EXE_DATA"), _T("RGY_FILTER_PAD_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_pad_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_RESIZE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_resize_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_SSIM_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_ssim_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_SMOOTH_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_smooth_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_SUBBURN_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_subburn_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_TRANSFORM_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_transform_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_LENSCORRECTION_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_lenscorrection_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_V360_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_v360_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_TWEAK_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_tweak_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_UNSHARP_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_unsharp_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_CHROMASHIFT_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_chromashift_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEBLOCK_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_deblock_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEFLICKER_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_deflicker_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_STAB_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_stab_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_COLORFIX_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_colorfix_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEHALO_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_dehalo_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_FINEDEHALO_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_finedehalo_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_HQDERING_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_hqdering_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_GUIDEDFILTER_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_guidedfilter_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_CLAHE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_clahe_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_MOSQUITONR_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_mosquitonr_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_DEHAZE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_dehaze_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_WARPSHARP_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_warpsharp_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_VINVERSE_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_vinverse_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_BWDIF_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_bwdif_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_MAA_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_maa_cl) },
    { _T("EXE_DATA"), _T("RGY_FILTER_YADIF_CL"), _BINARY_VPP_FILTER_FILE(rgy_filter_yadif_cl) },
#if ENABLE_AVOID_IDLE_CLOCK
    { _T("EXE_DATA"), _T("RGY_DUMMY_LOAD_CL"), _BINARY_VPP_FILTER_FILE(rgy_dummy_load_cl) },
#endif //ENABLE_AVOID_IDLE_CLOCK

#undef _BINARY_VPP_FILTER_FILE

#endif //#if ENCODER_QSV || ENCODER_VCEENC || ENCODER_MPP
#if ENCODER_NVENC
    { _T("EXE_DATA"), _T("NVENC_FILTER_COLRSPACE_FUNC_HEADER"), _binary_NVEncCore_NVEncFilterColorspaceFunc_h_start, _binary_NVEncCore_NVEncFilterColorspaceFunc_h_end },
#endif //#if ENCODER_NVENC
    { _T("PERF_MONITOR_SRC"), _T("PERF_MONITOR_PYW"), _binary_PerfMonitor_perf_monitor_pyw_start, _binary_PerfMonitor_perf_monitor_pyw_end }
};
#endif //#if !(defined(_WIN32) || defined(_WIN64))

int getEmbeddedResource(void **data, const TCHAR *name, const TCHAR *type, HMODULE hModule) {
    *data = nullptr;
#if defined(_WIN32) || defined(_WIN64)
    //埋め込みデータを使用する
    if (hModule == NULL) {
        hModule = GetModuleHandle(NULL);
    }
    if (hModule == NULL) {
        return 0;
    }
    HRSRC hResource = FindResource(hModule, name, type);
    if (hResource == NULL) {
        return 0;
    }
    HGLOBAL hResourceData = LoadResource(hModule, hResource);
    if (hResourceData == NULL) {
        return 0;
    }
    *data = LockResource(hResourceData);
    return (int)SizeofResource(hModule, hResource);
#else
    for (size_t i = 0; i < _countof(RGY_RESOURCE_DATA); i++) {
        if (_tcscmp(RGY_RESOURCE_DATA[i].type, type) == 0
            && _tcscmp(RGY_RESOURCE_DATA[i].name, name) == 0) {
            *data = (void *)RGY_RESOURCE_DATA[i].start;
            return (int)(size_t)(RGY_RESOURCE_DATA[i].end - RGY_RESOURCE_DATA[i].start);
        }
    }
    return 0;
#endif
}

std::string getEmbeddedResourceStr(const tstring& name, const tstring& type, HMODULE hModule) {
    std::string data_str;
    {
        char* data = nullptr;
        int size = getEmbeddedResource((void**)&data, name.c_str(), type.c_str(), hModule);
        if (size == 0) {
            return "";
        } else {

            auto datalen = size;
            {
                const uint8_t* ptr = (const uint8_t*)data;
                if (ptr[0] == 0xEF && ptr[1] == 0xBB && ptr[2] == 0xBF) { //skip UTF-8 BOM
                    data += 3;
                    datalen -= 3;
                }
            }
            data_str = std::string(data, datalen);
        }
    }
    return data_str;
}
