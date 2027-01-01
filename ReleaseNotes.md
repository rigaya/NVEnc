# NVEnc Release Notes

## 9.46

- Fix combing remaining in 60p output of [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) due to a still-frame decision mismatch.
- Load `libvsscript.so` on Linux when the traditional VapourSynth library name is not found.
- Share bob output of [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1) and the source cache of [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) with zero-copy to reduce unnecessary frame copies.
- Fix correction direction and scene-change detection of [--vpp-stab](./NVEncC_Options.en.md#--vpp-stab-param1value1param2value2), and process from motion estimation to correction on the GPU. ( QSVEnc#357 )
- Round CUDA output to the specified bit depth, and align luma and chroma rounding in P010 raw output. ( QSVEnc#358 )
- Synchronize the output header and error state between threads, and reflect mux failures during shutdown in the exit code. ( QSVEnc#360 )
- Fix audio or subtitles being dropped on short videos when the output thread is delayed. ( QSVEnc#360 ) by @teaching-droid
- Support multiple HEVC SEI messages, temporal layers, and AV1 HDR10+ version 0 in [--dhdr10-info copy](./NVEncC_Options.en.md#--dhdr10-info-copy-hevc-av1). ( QSVEnc#353 ) by @teaching-droid
- Fix HDR10+ metadata being lost or shifted during denoise, deinterlace, [--vpp-ivtc](./NVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2), and frame decimation with [--dhdr10-info copy](./NVEncC_Options.en.md#--dhdr10-info-copy-hevc-av1). ( QSVEnc#352 )
- Keep NV12 and P010 UV pitch for [--raw](./NVEncC_Options.en.md#--raw) and shared-memory input.
- Fix row-end handling and rounding in color conversion, and add scalar/AVX512BW conversion and `--check-csp`. ( QSVEnc#351 )
- Speed up CUDA Spline/Lanczos [--vpp-resize](./NVEncC_Options.en.md#--vpp-resize-string-or-param1value1param2value2) with a single-kernel separable convolution, and implement Gauss interpolation.
- Fix resize integer conversion truncating fractions, so Jinc could not output the maximum value. ( QSVEnc#356 )
- Fix [--vpp-bm3d](./NVEncC_Options.en.md#--vpp-bm3d-param1value1param2value2) rejecting 16-bit internal format. ( QSVEnc#355 )
- Add [--bframes-ignore-cap](./NVEncC_Options.en.md#--bframes-ignore-cap) to allow [--bframes](./NVEncC_Options.en.md#-b---bframes-int) above the maximum reported by the driver. ( #827 )
- Fix out-of-range access when releasing buffers with a large B-frame count, and the order of applying [--bluray](./NVEncC_Options.en.md#--bluray-h264) limits. ( #827 )

## 9.45

- Add [--vpp-mosquitonr](./NVEncC_Options.en.md#--vpp-mosquitonr-param1value1param2value2) to reduce mosquito noise around edges.
- Use Tensor Cores by default in [--vpp-nnedi](./NVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2) and add Turing (SM75) support for 8-bit input.
- Optimize [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) and reduce GPU buffer usage according to resolution and bit depth.
- Optimize [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Optimize [--vpp-degrain](./NVEncC_Options.en.md#--vpp-degrain-param1value1).
- Optimize [--vpp-bm3d](./NVEncC_Options.en.md#--vpp-bm3d-param1value1param2value2).
- Prefer the model-specific TensorRT runtime in [--vpp-nvvfx-denoise](./NVEncC_Options.en.md#--vpp-nvvfx-denoise-param1value1param2value2).
- Improve parallel operation of VPP and NVENC. Add [--nvenc-thread](./NVEncC_Options.en.md#--nvenc-thread-auto01) to control the dedicated NVENC thread.
- Fix a crash with [--data-copy](./NVEncC_Options.en.md#--data-copy-intstringintstring) when the input contains a tmcd track. ( #829 )
- Fix overflow of near-maximum values when converting 16-bit to lower bit depth.
- Fix a hang on encode thread shutdown when the input queue is full.

## 9.44

- Add [--video-disp-rotation](./NVEncC_Options.en.md#--video-disp-rotation-autoclearint) to set display rotation metadata without rotating pixels. ( #825 )
- Add [--dhdr10-gen](./NVEncC_Options.en.md#--dhdr10-gen) to measure each frame and insert HDR10+ metadata. ( #821 )
- Add [--vpp-autolevels](./NVEncC_Options.en.md#--vpp-autolevels-param1value1param2value2) to adjust levels and gamma from nearby-frame luminance statistics.
- Add BT.2020 NCL 10-bit HLG input support to [--vpp-nvvfx-framegen](./NVEncC_Options.en.md#--vpp-nvvfx-framegen-param1value1param2value2). ( #818 )
- Fix HDR10+ metadata being attached to the previous access unit when used with [--aud](./NVEncC_Options.en.md#--aud-h264hevc). ( #819 )
- Fix [--dynamic-rc](./NVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2) zones being dropped when passed to parallel chunks.
- Fix [--vpp-fft3d](./NVEncC_Options.en.md#--vpp-fft3d-param1value1param2value2) turning clipped highlights black. ( #823 ) by @Talla
- Fix [--vpp-fft3d](./NVEncC_Options.en.md#--vpp-fft3d-param1value1param2value2) allocating FFT buffers several times too tall. ( #822 ) by @Talla
- Fix [--audio-copy](./NVEncC_Options.en.md#--audio-copy-intstringintstring) of PCM with an unspecified channel layout to mp4/mov producing a file with no streams. ( #826 ) by @Talla
- Fix [--trim](./NVEncC_Options.en.md#--trim-intintintintintint) starting too early with [--avsw](./NVEncC_Options.en.md#--avsw-string) on streams with open-GOP leading frames. ( #824 ) by @Talla

## 9.43

- Fix NVVFX Frame Generation incorrectly identifies high-bit-depth SDR buffers as HDR. ( #817 )

## 9.42

- Allow ngx-vsr quality 4 (Q4) and Streaming Ultra (23) at the same resolution as the input in [--vpp-resize](./NVEncC_Options.en.md#--vpp-resize-string-or-param1value1param2value2). ( #816 )
- Add 10-bit HDR10 input support to [--vpp-nvvfx-framegen](./NVEncC_Options.en.md#--vpp-nvvfx-framegen-param1value1param2value2). ( #811 ) by @rampageX
- Add `hdr2sdr=bt2446a-preview` to [--vpp-colorspace](./NVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2).
- Speed up [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) and reduce GPU buffer usage.
- Speed up [--vpp-degrain](./NVEncC_Options.en.md#--vpp-degrain-param1value1).
- Speed up [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Speed up [--vpp-afs](./NVEncC_Options.en.md#--vpp-afs-param1value1param2value2).
- Support libplacebo API 387.
- Update FFmpeg libraries to 9.1.
- Fix minor issues in [--vpp-afs](./NVEncC_Options.en.md#--vpp-afs-param1value1param2value2).
- Fix [--vpp-descale](./NVEncC_Options.en.md#--vpp-descale-param1value1param2value2) skipping the following resize when [--output-res](./NVEncC_Options.en.md#--output-res-intxintstringstring) matches the input size. ( #810 )
- Fix buffer exhaustion on raw output and a double return on synchronous output in [--vpp-fruc](./NVEncC_Options.en.md#--vpp-fruc-param1value1param2value2). ( #813 )

## 9.41

- Add VPP filter preview. ( With [HWEncVppPreview](https://github.com/rigaya/HWEncVppPreview) )
- Add [--seek](./QSVEncC_Options.en.md#--seek-intintintint) support for avi/avs/vpy input.
- Speed up [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Speed up the search prefilter of [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Speed up [--vpp-degrain](./NVEncC_Options.en.md#--vpp-degrain-param1value1).
- Speed up y4m/raw output writes.
- Prefer TensorRT for [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) `provider=auto`, falling back to CUDA. ( #791 )
- Improve timestamp output of [--vpp-afs](./NVEncC_Options.en.md#--vpp-afs-param1value1param2value2) and [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) `mode=24`.
- Fix [--vpp-afs](./NVEncC_Options.en.md#--vpp-afs-param1value1param2value2) timestamps drifting with [--avsync](./NVEncC_Options.en.md#--avsync-string) `vfr` or a custom [--timebase](./NVEncC_Options.en.md#--timebase-intint).
- Fix [--vpp-colorspace](./NVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2) reporting no path when range and matrix (or similar) change in the same stage.
- Fix a hang and growing memory when aborting during pipeline flush.
- Fix a race that reported "Decode thread is not responding" when the decode thread exited normally while waiting.
- Fix forced termination of the GPU counter thread. ( #809 )

## 9.40

- Speed up [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Move single-frame, mask, and multi-frame pre/post-processing in [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) to CUDA.
- Fix [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) reading a stale frame before the inference result is updated under GPU load.
- Fix a race in raw output ([--codec](./NVEncC_Options.en.md#-c---codec-string) `raw`) where a GPU buffer could be reused during transfer.
- Add a PAL/SECAM VHS restoration filter [--vpp-vhs-restore](./NVEncC_Options.en.md#--vpp-vhs-restore-param1value1param2value2). ( rigaya/HWEnc-onnx-models#1 )
  Models are added to the HWEnc-onnx-models deinterlace archive.

## 9.39

- Speed up reconstruction in [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) / [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Speed up [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) `ucf=on`.
- Reduce memory usage of [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) / [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Fix [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) `mode=24,ucf=on` stalling.
- Fix [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) `ucf=on` aborting at the end of VFR/P24 output.
- Fix [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) stalling on 24p with UCF at high bit depth.
- Fix Windows builds rejecting dpid_lambda in [--vpp-resize](./NVEncC_Options.en.md#--vpp-resize-string-or-param1value1param2value2). ( #804 )

## 9.38

- Improve [--seek](./NVEncC_Options.en.md#--seek-intintintint) / [--seekto](./NVEncC_Options.en.md#--seekto-intintintint) accuracy on mpegts/mp4 input.
- Fix [--ssim](./NVEncC_Options.en.md#--ssim) exceeding 1.0 on frame sizes with a remainder.
- Fix frames being lost when an error occurs during pipeline flush.
- Fix error logging when IO statistics are unavailable on Linux. ( #807 )
- Document dpid parameters for [--vpp-resize](./NVEncC_Options.en.md#--vpp-resize-string-or-param1value1param2value2). ( #806 ) by @dajiaohuang

## 9.37

- Fix accumulated rounding error in TrueHD [--audio-copy](./NVEncC_Options.en.md#--audio-copy-intstringintstring) that caused audio desync. ( #805 )
- Fix a race when reinitializing [--audio-filter](./NVEncC_Options.en.md#--audio-filter-intstringstring).
- Fix non-deterministic results in [--vpp-deband](./NVEncC_Options.en.md#--vpp-deband-param1value1param2value2).
- Fix a crash when [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) `ucf=on` is used with [--trim](./NVEncC_Options.en.md#--trim-intintintintintint).
- Improve CPU usage acquisition on Linux.
- Fix a possible crash at the end of encode.
- Fix a possible crash when [--parallel](./NVEncC_Options.en.md#--parallel-int-or-string) initialization fails.

## 9.36

- Update to VFX SDK 1.3, and rearrange NVVFX / NGX related filters.
  - Extend `ngx-vsr` in [--vpp-resize](./NVEncC_Options.en.md#--vpp-resize-string-or-param1value1param2value2). ( #796 ) by @cyj98
    - Add VFX SDK 1.2 quality modes 8-19.
    - Add VFX SDK 1.3 streaming modes 21/23 and `vsr-strength`.
    - Map the former `nvvfx-superres` to `ngx-vsr`.
  - Add frame interpolation filter [--vpp-nvvfx-framegen](./NVEncC_Options.en.md#--vpp-nvvfx-framegen-param1value1param2value2). ( #801 ) by @cyj98
  - Remove `--vpp-nvvfx-artifact-reduction`, which is removed from VFX SDK.
  - Update [--vpp-nvvfx-denoise](./NVEncC_Options.en.md#--vpp-nvvfx-denoise-param1value1param2value2) to VFX SDK 1.3, new additional modules and models are required.
    - As the module and model size is quite large, they are in seperate archive [NVEncNVVFXDenoise_20260925_x64.7z](https://github.com/rigaya/NVEnc/releases/download/9.35/NVEncNVVFXDenoise_20260925_x64.7z).
  - Update the bundled NGX DLL to the VFX SDK 1.3 build.
- Fix [--frames](./NVEncC_Options.en.md#--frames-int) with [--trim](./NVEncC_Options.en.md#--trim-intintintintintint) reading an empty trim list just after initialization.
- Fix out-of-bounds write at the row end in [--vpp-tweak](./NVEncC_Options.en.md#--vpp-tweak-param1value1param2value2).
- Fix non-determinism in [--vpp-afs](./NVEncC_Options.en.md#--vpp-afs-param1value1param2value2).
- Embed Kepler SASS as well, avoiding JIT of newer PTX that R470 cannot handle.
- Fix pixel format conversion.
- Update zh-cn.md docs and fix incorrect ja/en.md docs. ( #803 ) by @cyj98

## 9.35

- Add RFF support to [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) `mode=24/60`.
- Prefer versioned NVML APIs and also load `libnvidia-ml.so.1`. ( #795 )
- Fix [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) `out_res=` accepting non-OpenCL resize algorithms.
- Fix shared-memory race in [--vpp-afs](./NVEncC_Options.en.md#--vpp-afs-param1value1param2value2) subgroup reduction.
- Speed up [--vpp-descale](./NVEncC_Options.en.md#--vpp-descale-param1value1param2value2).
- Speed up [--vpp-hqdn3d](./NVEncC_Options.en.md#--vpp-hqdn3d-param1value1param2value2).
- Speed up [--vpp-maa](./NVEncC_Options.en.md#--vpp-maa-param1value1param2value2).
- Speed up [--vpp-softlight](./NVEncC_Options.en.md#--vpp-softlight-param1value1param2value2).

## 9.34

- Fix issues with timestamp when using y4m reader.
- Speed up [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) `mode=24`.

## 9.33

- Add ARM64 build support.
- Enable [--avhw](./NVEncC_Options.en.md#--avhw) on ARM.
- Extend [--timecode](./NVEncC_Options.en.md#--timecode-string) to raw output.
- Add frame durations to [--y4m-timestamp](./NVEncC_Options.en.md#--y4m-timestamp) output and improve the default y4m input timebase.
- Add new features to [--dynamic-rc](./NVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2) with some fixes.
  - Fix ordering of mixed frame-number and timestamp [--dynamic-rc](./NVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2) zones.
  - Add timestamp range parameters `start-time` and `end-time` to [--dynamic-rc](./NVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2).
  - Fix frame-based [--dynamic-rc](./NVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2) to use input frame IDs before VPP.
- Add new filters.
  - Add BM3D denoise filter [--vpp-bm3d](./NVEncC_Options.en.md#--vpp-bm3d-param1value1param2value2).
  - Add [--vpp-dehaze](./NVEncC_Options.en.md#--vpp-dehaze-param1value1param2value2).
  - Add [--vpp-clahe](./NVEncC_Options.en.md#--vpp-clahe-param1value1param2value2).
  - Add [--vpp-guidedfilter](./NVEncC_Options.en.md#--vpp-guidedfilter-param1value1param2value2).
  - Add 2x NNEDI upscale [--vpp-nnedi-upscale](./NVEncC_Options.en.md#--vpp-nnedi-upscale-param1value1param2value2).
  - Add dpid (detail preserving downscaling) to [--vpp-resize](./NVEncC_Options.en.md#--vpp-resize-string-or-param1value1param2value2).
  - Add area interpolation to [--vpp-resize](./NVEncC_Options.en.md#--vpp-resize-string-or-param1value1param2value2).
  - Add light-source color temperature `temperature=` to [--vpp-colorfix](./NVEncC_Options.en.md#--vpp-colorfix-param1value1param2value2).
  - Add vibrance adjustment to [--vpp-tweak](./NVEncC_Options.en.md#--vpp-tweak-param1value1param2value2).
  - Add vignette correction to [--vpp-lenscorrection](./NVEncC_Options.en.md#--vpp-lenscorrection-param1value1param2value2).
  - Add arbitrary frame-rate conversion to [--vpp-rife-ov](./NVEncC_Options.en.md#--vpp-rife-ov-param1value1param2value2).
  - Support 10bit input in [--vpp-rife-ov](./NVEncC_Options.en.md#--vpp-rife-ov-param1value1param2value2).
  - Add block-boundary spacing `grid=` to [--vpp-deblock](./NVEncC_Options.en.md#--vpp-deblock-param1value1param2value2).
  - Support 9-16bit YUV input in [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2). ( #794 )
  - Unify ONNX luma-model pre/post-processing on CUDA.
- Fixes for some filters.
  - Fix missing last frames in [--vpp-rife-ov](./NVEncC_Options.en.md#--vpp-rife-ov-param1value1param2value2) conversion.
  - Fix missing last frames in [--vpp-ivtc](./NVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2).
- Support track exclusion with `!` for audio/subtitle/data selection ([--audio-copy](./NVEncC_Options.en.md#--audio-copy-intstringintstring), [--audio-codec](./NVEncC_Options.en.md#--audio-codec-intstringstringstringstringstringstring), [--sub-copy](./NVEncC_Options.en.md#--sub-copy-intstringintstring), [--sub-codec](./NVEncC_Options.en.md#--sub-codec-intstringstring), [--data-copy](./NVEncC_Options.en.md#--data-copy-intstringintstring))
- Change Linux `libass_static` default to false. ( #792 )

## 9.32

- Update ffmpeg libraries. -> [binaries and src](https://github.com/rigaya/ffmpeg_dlls_for_hwenc/releases/tag/20260812), [build_scripts](https://github.com/rigaya/build_scripts)
  - ffmpeg 8.0 -> 9.0.1
  - libvmaf 3.0.0 -> 3.2.0
  - libpng 1.6.50 -> 1.6.58
  - xz 5.8.2 -> 5.8.3
  - expat 2.7.1 -> 2.8.2
  - harfbuzz 11.4.4 -> 14.3.0
  - libunibreak 6.1 -> 7.0
  - libass 0.17.4 -> 0.17.5
  - lame 3.100 -> 4.0
  - libxml2 2.14.5 -> 2.15.3
  - libbluray 1.3.4 -> 1.5.0
  - libaribcaption 1.1.1 -> 1.1.2
  - libav1d 1.5.3 -> 1.5.4
  - libvpl 2.16.0 -> 2.17.0
  - nv-codec-headers 12.2.72.0 -> 13.1.15.0
  - glslang 15.4.0 -> 16.5.0
  - shaderc 2024.1 -> 2026.3
  - dovi_tool 2.3.1 -> 2.3.3
  - libjpeg-turbo 3.1.1 -> 3.2.0
  - lcms2 2.17 -> 2.19.1
  - vulkan-loader 1.3.295 -> 1.4.359
  - libplacebo 7.351.0 -> 7.360.1
  - vvenc 1.13.1 -> 1.14.0
  - svt-av1 3.1.0 -> 4.2.0
  - dovi_tool 2.3.1 -> 2.3.3
- Reinitialize host path after [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) zero-copy failure. ( #791 )
- Fix [--vpp-anime4k-shader](./NVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2) deblur strength depending on parameter order.
- Fix LUT3D input domain handling in [--vpp-colorspace](./NVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2).
- Fix double application of saturation in [--vpp-tweak](./NVEncC_Options.en.md#--vpp-tweak-param1value1param2value2).

## 9.31

- Update to NVENC SDK 13.1.
- Support AV1 hierarchical B-frame reference mode in [--bref-mode](./NVEncC_Options.en.md#--bref-mode-string).
- Support mid-stream resolution changes.
- Add [--adapt-resolution](./NVEncC_Options.en.md#--adapt-resolution-intxint) to set maximum mid-stream input resolution changes.
- Add support to track PMT change.
- Add ONNX deinterlace filter [--vpp-onnx-deint](./NVEncC_Options.en.md#--vpp-onnx-deint-param1value1param2value2).
- Support language exclusion for audio/subtitle/data track selection ([--audio-copy](./NVEncC_Options.en.md#--audio-copy-intstringintstring) / [--audio-codec](./NVEncC_Options.en.md#--audio-codec-intstringstringstringstringstringstring) / [--sub-copy](./NVEncC_Options.en.md#--sub-copy-intstringintstring) / [--sub-codec](./NVEncC_Options.en.md#--sub-codec-intstringstring) / [--data-copy](./NVEncC_Options.en.md#--data-copy-intstringintstring)).
- Support track exclusion with `!` for audio/subtitle/data selection.
- Improve [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) zero-copy path to reduce memory usage. ( #791 )
- Fix GPU memory growth in long [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) mode=24 runs.
- Improve memory retention for [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) and NVENC input.
- Output mp4 trailer even if error has occurred.

## 9.30

- Update for NVEnc.auo2 only.

## 9.29

- Rearrage GPU DeviceId to follow CUDA enumeration order [-d, --device](./NVEncC_Options.en.md#-d---device-int). ( #789 )

## 9.28

- Speed up [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) / [--vpp-degrain](./NVEncC_Options.en.md#--vpp-degrain-param1value1).
- Support frames setting from registered models in [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2).
- Speed up [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) with zero-copy conversion paths.
- Speed up [--vpp-rife-ov](./NVEncC_Options.en.md#--vpp-rife-ov-param1value1param2value2) CUDA path with zero-copy.
- Fix libvmaf CUDA implementation and access violation.　( #788 )
- Update Linux package CUDA to 11.8.

## 9.27

- Support saving/restoring per-project output settings in AviUtl2.
- Speed up [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) / [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1) / [--vpp-degrain](./NVEncC_Options.en.md#--vpp-degrain-param1value1) by adding SAD-threshold early termination for motion search.
- Speed up [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) by removing redundant processing.
- Handle mixed RFF sources properly in [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Fix [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) mode=24 stall and timestamps.
- Fix chroma degrain analysis in [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1). ( #786 )
- Fix high bit-depth variance calculation in [--vpp-nnedi](./NVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2). ( #779 )

## 9.26

- Add [--vpp-lenscorrection](./NVEncC_Options.en.md#--vpp-lenscorrection-param1value1param2value2) and [--vpp-v360](./NVEncC_Options.en.md#--vpp-v360-param1value1param2value2).
- Add mask input and multi-frame (temporal) support to [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2).
- Add custom parameter support to [--vpp-libplacebo-shader](./NVEncC_Options.en.md#--vpp-libplacebo-shader-param1value1param2value2).
- Fix [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) fp16 being treated as fp32 with TensorRT.
- Speed up [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) / [--vpp-degrain](./NVEncC_Options.en.md#--vpp-degrain-param1value1).
- Fix and speed up [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Fix 10-bit overflow in [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Add statistics to [--vship-ssimulacra2](./NVEncC_Options.en.md#--vship-ssimulacra2) log output.
- Separate TensorRT caches by runtime environment and input conditions.

## 9.25

- Add Windows named pipe support. ( #785 )
- Improve accuracy of [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Speed up [--vpp-degrain](./NVEncC_Options.en.md#--vpp-degrain-param1value1) / [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1) with zero-copy cache references and parallelized motion search.
- Update libvmaf and enable float. ( #783 )
- Add automatic CPU fallback for libvmaf. ( #783 )
- Fix [--vpp-libplacebo-tonemapping](./NVEncC_Options.en.md#--vpp-libplacebo-tonemapping-param1value1param2value2) rejecting bool strings for `use_dovi`.
- Fix potential issues.

## 9.24

- Improve [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) performance for long processing.
- Extend temporal options in [--vpp-fft3d](./NVEncC_Options.en.md#--vpp-fft3d-param1value1param2value2).
- Improve diagnostics when ONNX Runtime fails to load.
- Avoid nan in CUDA [--vmaf](./NVEncC_Options.en.md#--vmaf-param1value1param2value2). ( #781 )
- Fix Linux VMAF CUDA support. ( #781 )
- Enable libvship build on Linux.
- Add SDR to HDR model support to [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2).
- Clarify error for non-existent VMAF json model. ( #783 )
- Add OpenVINO RIFE frame interpolation filter [--vpp-rife-ov](./NVEncC_Options.en.md#--vpp-rife-ov-param1value1param2value2).
- Add coring and hue range to [--vpp-tweak](./NVEncC_Options.en.md#--vpp-tweak-param1value1param2value2).
- Add interpolation mode and fix all in [--vpp-curves](./NVEncC_Options.en.md#--vpp-curves-param1value1param2value2).
- Add detailed parameters to [--vpp-hqdering](./NVEncC_Options.en.md#--vpp-hqdering-param1value1param2value2).
- Add chroma to [--vpp-cas](./NVEncC_Options.en.md#--vpp-cas-param1value1param2value2).
- Add valid source size to [--vpp-descale](./NVEncC_Options.en.md#--vpp-descale-param1value1param2value2).
- Add keep and fix state management in [--vpp-mpdecimate](./NVEncC_Options.en.md#--vpp-mpdecimate-param1value1param2value2).
- Add detection parameters to [--vpp-ivtc](./NVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2).
- Add planes to [--vpp-nnedi](./NVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2).
- Add temporal radius and improve temporal processing in [--vpp-knn](./NVEncC_Options.en.md#--vpp-knn-param1value1param2value2).
- Fix yuv444→y410 conversion.
- Fix mask output in [--vpp-msmooth](./NVEncC_Options.en.md#--vpp-msmooth-param1value1param2value2).
- Fix chroma processing in [--vpp-vinverse](./NVEncC_Options.en.md#--vpp-vinverse-param1value1param2value2).
- Propagate Yadif copyFrameAsync error in [--vpp-yadif](./NVEncC_Options.en.md#--vpp-yadif-param1value1).
- Fix nvvfx output crop height check.
- Fix alpha input buffer width.
- Fix smooth QP table reference coordinate clamp.
- Fix Anime4K spline36 linear term in [--vpp-anime4k-shader](./NVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2).
- Fix AFS mie_spot8 4th element reference in [--vpp-afs](./NVEncC_Options.en.md#--vpp-afs-param1value1param2value2).
- Fix colorspace LUT3D green axis scale in [--vpp-colorspace](./NVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2).
- Fix libplacebo radius warning argument in [--vpp-libplacebo-shader](./NVEncC_Options.en.md#--vpp-libplacebo-shader-param1value1param2value2).
- Fix libplacebo deband grain target in [--vpp-libplacebo-deband](./NVEncC_Options.en.md#--vpp-libplacebo-deband-param1value1param2value2).
- Fix delogo two-point least squares intercept in [--vpp-delogo](./NVEncC_Options.en.md#--vpp-delogo-stringparam1value1param2value2).
- Fix decimate diff grid height in [--vpp-decimate](./NVEncC_Options.en.md#--vpp-decimate-param1value1param2value2).
- Fix decomb stripe grid Y stride in [--vpp-decomb](./NVEncC_Options.en.md#--vpp-decomb-param1value1param2value2).
- Fix chroma reference line in RGB→YUV420 conversion.
- Apply denoise filter fixes.
- Fix threshold in [--vpp-convolution3d](./NVEncC_Options.en.md#--vpp-convolution3d-param1value1param2value2).

## 9.23

- Add libvmaf CUDA support. ( #781 )
- Improve precision of [--vpp-finedehalo](./NVEncC_Options.en.md#--vpp-finedehalo-param1value1param2value2). ( #777 )
- Mark [--vpp-finedehalo](./NVEncC_Options.en.md#--vpp-finedehalo-param1value1param2value2) as interlace unsupported. ( #782 )
- Fix frame corruption in [--vpp-ivtc](./NVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2) expand/mixed path.
- Fix chroma joint-bilateral OOB in [--vpp-anime4k-shader](./NVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2) on YUV444.
- Fix SRCPTR clamp upper limit in [--vpp-afs](./NVEncC_Options.en.md#--vpp-afs-param1value1param2value2) map_filter.
- Fix OOB write in [--vpp-subburn](./NVEncC_Options.en.md#--vpp-subburn-param1value1param2value2) when subtitle position is negative.
- Fix [--vpp-deflicker](./NVEncC_Options.en.md#--vpp-deflicker-param1value1param2value2) disabled after scene change.
- Fix audio track selection fallback loop in `--avs` input.
- Fix LUT boundary clamp and spline coefficient reference in [--vpp-curves](./NVEncC_Options.en.md#--vpp-curves-param1value1param2value2).
- Fix constant-luminance YUV→RGB conversion using wrong inverse matrix in [--vpp-colorspace](./NVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2).
- Fix YUV444/NV24 color conversion bugs.
- Fix degrain fallback analyze MV/SAD snapshot for scene-change delayed output.
- Fix candidate list in [--vpp-denoise-dct](./NVEncC_Options.en.md#--vpp-denoise-dct-param1value1param2value2).

## 9.22

- Improve post-tr2 correction in [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1). ( #777 )

## 9.21

- Add ONNX Runtime based filter [--vpp-onnx](./NVEncC_Options.en.md#--vpp-onnx-param1value1param2value2).
  - Model files can be downloaded from the link below.
    https://github.com/rigaya/HWEnc-onnx-models/releases
- Add Anime4K shader filter [--vpp-anime4k-shader](./NVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2).
- Fix chroma degrain processing in [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Fix source frame reference after RFF expansion in RTGMC.
- Add option to force `--parallel` with filters which use large memory. ([--parallel-force-large-memory-filters](./NVEncC_Options.en.md#--parallel-force-large-memory-filters), #780 )

## 9.20

- Add [--vpp-chromashift](./NVEncC_Options.en.md#--vpp-chromashift-param1value1param2value2).
- Add [--vpp-deblock](./NVEncC_Options.en.md#--vpp-deblock-param1value1param2value2).
- Add [--vpp-deflicker](./NVEncC_Options.en.md#--vpp-deflicker-param1value1param2value2).
- Add [--vpp-colorfix](./NVEncC_Options.en.md#--vpp-colorfix-param1value1param2value2).
- Add [--vpp-dehalo](./NVEncC_Options.en.md#--vpp-dehalo-param1value1param2value2), [--vpp-finedehalo](./NVEncC_Options.en.md#--vpp-finedehalo-param1value1param2value2), and [--vpp-hqdering](./NVEncC_Options.en.md#--vpp-hqdering-param1value1param2value2).
- Add [--vpp-maa](./NVEncC_Options.en.md#--vpp-maa-param1value1param2value2) filter.
- Add [--vpp-stab](./NVEncC_Options.en.md#--vpp-stab-param1value1param2value2).
- Add [--vpp-vinverse](./NVEncC_Options.en.md#--vpp-vinverse-param1value1param2value2).
- Add [--vpp-hqdn3d](./NVEncC_Options.en.md#--vpp-hqdn3d-param1value1param2value2), [--vpp-cas](./NVEncC_Options.en.md#--vpp-cas-param1value1param2value2), and [--vpp-descale](./NVEncC_Options.en.md#--vpp-descale-param1value1param2value2).
- Fix [--vpp-nlmeans](./NVEncC_Options.en.md#--vpp-nlmeans-param1value1param2value2) causing artifacts in some settings.
- Extend [--vpp-msmooth](./NVEncC_Options.en.md#--vpp-msmooth-param1value1param2value2), [--vpp-msharpen](./NVEncC_Options.en.md#--vpp-msharpen-param1value1param2value2), and [--vpp-warpsharp](./NVEncC_Options.en.md#--vpp-warpsharp-param1value1param2value2).
- Update [--vpp-ivtc](./NVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2).
- Add fsr1 to [--vpp-resize](./NVEncC_Options.en.md#--vpp-resize-string-or-param1value1param2value2).
- Apply [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1) order to actual deinterlacing.
- Fix [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1) slower source-match chroma correction.
- Fix [--vpp-deflicker](./NVEncC_Options.en.md#--vpp-deflicker-param1value1param2value2) scene change detection.
- Fix [--vpp-chromashift](./NVEncC_Options.en.md#--vpp-chromashift-param1value1param2value2) auto detection budget.
- Adjust [--vpp-colorfix](./NVEncC_Options.en.md#--vpp-colorfix-param1value1param2value2).
- Fix [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) realtime failure due to insufficient source cache.
- Fix [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) frame pool exhaustion when retaining search luma.
- Fix insufficient reference buffer allocation in [--vpp-nnedi](./NVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2).
- Correct mux timestamps when audio PTS is unset.
- Unify hqdn3d VPP option names.
- Fix pipeline control when many frames are output.

## 9.19

- Bundle nnedi3_weight.bin in the package.
- Fix vpp-kfm RTGMC preset medium error (vpp-nnedi nnsize=5) by reducing NNEDI register usage. ( #776 )
- Fix [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1) chroma_motion=false processing. ( #777 )
- Fix failed to copy edi side-data frame with chroma_motion=true, source_match=3.
- Fix Degrain analysis result reuse in [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Fix frame pool allocation in [--vpp-rtgmc-search-prefilter](./NVEncC_Options.en.md#--vpp-rtgmc-search-prefilter-param1value1).

## 9.18

- Add new high quality deinterlace filter [--vpp-kfm](./NVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) which supports 24/30/60 mixed VFR. ( #677 )
- Add new high quality deinterlace filter [--vpp-rtgmc](./NVEncC_Options.en.md#--vpp-rtgmc-param1value1). ( #161, #218, #267, #677)
- Add [--vpp-deint-csp](./NVEncC_Options.en.md#--vpp-deint-csp-string) to specify CSP for deinterlace filters.
- Add new filter [--vpp-degrain](./NVEncC_Options.en.md#--vpp-degrain-param1value1).　( #161, #218, #267, #677)
- Update [--vpp-nnedi](./NVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2) to new specification.
- Support odd crop values when output resolution must be even. ( #772 )
- Fix CUDA texture border handling in [--vpp-yadif](./NVEncC_Options.en.md#--vpp-yadif-param1value1).
- Fix audio desync when libavformat returns negative pts.

## 9.17

- Add [--vpp-bwdif](./NVEncC_Options.en.md#--vpp-bwdif-param1value1) and [--vpp-ivtc](./NVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2).
- Add [--vpp-detailsharpen](./NVEncC_Options.en.md#--vpp-detailsharpen-param1value1param2value2). ( #762 )
- Add [--vpp-degrain](./NVEncC_Options.en.md#--vpp-degrain-param1value1) motion-compensated degrain filter.
- Fix crop processing for yuv444 input where edge pixels were not written correctly. ( #763 )
- Fix neroaacenc 2pass output.
- Fix [--lowlatency](./NVEncC_Options.en.md#--lowlatency) corrupted on Linux from 9.15.
- Extend AV1 [--qvbr](./NVEncC_Options.en.md#--qvbr--float) upper limit to 63.

## 9.16

- Improve subtitle burn-in for Blu-ray and MPEG-TS inputs. ( #756 )
- Fix libopus encoding for 5.1 / 7.1 channel layouts.

## 9.15

- Add [--vpp-msmooth](./NVEncC_Options.en.md#--vpp-msmooth-param1value1param2value2) and [--vpp-msharpen](./NVEncC_Options.en.md#--vpp-msharpen-param1value1param2value2).
- Add quality metric evaluation using vship. ([--vship-ssimulacra2]((./NVEncC_Options.en.md#--vship-ssimulacra2)), [--vship-butteraugli](./NVEncC_Options.en.md#--vship-butteraugli-param1value1param2value2), [--vship-cvvdp](./NVEncC_Options.en.md#--vship-cvvdp-param1value1param2value2))
- Minimize latency with [--lowlatency](./NVEncC_Options.en.md#--lowlatency) by automatically disabling output thread.
- Add sigmoid-related options and input colorspace specification to [--vpp-libplacebo-shader](./NVEncC_Options.en.md#--vpp-libplacebo-shader-param1value1param2value2).
- Display warning using [--vpp-libplacebo-shader](./NVEncC_Options.en.md#--vpp-libplacebo-shader-param1value1param2value2) in when conditions requiring res specification are detected.
- Reduce latency when using pipes.
- Fix subtitles not being passed to vpp-subburn when no audio processing is performed. ( #756 )

## 9.14

- Add [--vmaf](./NVEncC_Options.en.md#--vmaf-param1value1param2value2) support for Linux systems. ( #755 )
- Improve vapoursynth error messages.

## 9.13

- Improve multi-channel audio channel layout handling when encoding with [--audio-codec](./NVEncC_Options.en.md#--audio-codec-intstringstringstringstringstringstring). ( #671 )
- Update documents for Dolby Vision options ([--dolby-vision-profile](./NVEncC_Options.en.md#--dolby-vision-profile-string-hevc-av1), [--dolby-vision-rpu](./NVEncC_Options.en.md#--dolby-vision-rpu-string-hevc-av1), etc.). ( #738 )

## 9.12

- Fix for DTS:X not being copyable.

## 9.11

- Add option to append input command line parameters to `encoding_tool` in muxer metadata. ([--muxer-add-cmd](./NVEncC_Options.en.md#--muxer-add-cmd))
- Fix potential SIGPIPE(141) error termination in Linux multi-GPU environment.
- Fix error on finalization when encoding E-AC3. ( #706 )
- Avoid mixing GPUs with different B-frame availability when using [--parallel](./NVEncC_Options.en.md#--parallel-int-or-param1value1param2value2).
- Migrate Linux build to meson.

## 9.10

- Add feature to set --audio-bitrate to different value depending on audio channels. ( #743 )

## 9.09

- Add support for Vapoursynth API V4. ( #747 )

## 9.08

- Add option to encode only when input audio codec differs from codec specified by [--audio-codec](./NVEncC_Options.en.md#--audio-codec-intstringstringstringstringstringstring). ([--audio-encode-other-codec-only](./NVEncC_Options.en.md#--audio-encode-other-codec-only), #743)
- Remove restriction on dolby vision output. ( #738 )

## 9.07

- Fix error when encoding H.264 for RTMP/FLV output.
- Fix mkv output failure when encoding with [-c](./NVEncC_Options.en.md#-c---codec-string) av_libsvtav1. ( #733 )
- Add option to show preset/tune parameters ([--check-preset-params](./NVEncC_Options.en.md#--check-preset-params)).

## 9.06

- Fix --vpp-resize bilinear,spline*,lanczos* creating artifacts depending on resize ratio. ( #698, #737 )

## 9.05

- Add option to enable unidirect B frame for lossless encoding ([--unidirectb](./NVEncC_Options.en.md#--unidirectb)).
- Add tune option. ([--tune](./NVEncC_Options.en.md#--tune-string))
- Change [--ref](./NVEncC_Options.en.md#--ref-int) default to 4(H.264)/5(HEVC,AV1).
- Now defaults for options below should differ by [--preset](./NVEncC_Options.en.md#-u---preset) and [--tune](./NVEncC_Options.en.md#--tune-string).
  - [--weightp](./NVEncC_Options.en.md#--weightp)
  - [-b, --bframes](./NVEncC_Options.en.md#-b---bframes-int)
  - [--strict-gop](./NVEncC_Options.en.md#--strict-gop)
  - [--no-i-adapt](./NVEncC_Options.en.md#--no-i-adapt)
  - [--no-b-adapt](./NVEncC_Options.en.md#--no-b-adapt)
  - [--aq](./NVEncC_Options.en.md#--aq)
  - [--aq-temporal](./NVEncC_Options.en.md#--aq-temporal)
  - [--aq-strength](./NVEncC_Options.en.md#--aq-strength-int)
  - [--nonrefP](./NVEncC_Options.en.md#--nonrefp)
  - [--lookahead](./NVEncC_Options.en.md#--lookahead-int)
  - [--lookahead-level](./NVEncC_Options.en.md#--lookahead-level-int)
  - [--tf-level](./NVEncC_Options.en.md#--tf-level-int)
  - [--temporal-layers](./NVEncC_Options.en.md#--temporal-layers-int)
- Add option to fallback to 8bit encoding when 10bit encoding is not supported by the hardware.([--fallback-bitdepth](./NVEncC_Options.en.md#--fallback-bitdepth))

## 9.04

- Improve DX11 device initialization to not detect virtual/remote adaptors. ( #725 )
- Improve progress indicator when using [--parallel](./NVEncC_Options.en.md#--parallel-int-or-param1value1param2value2).
- Add support for using [--parallel](./NVEncC_Options.en.md#--parallel-int-or-param1value1param2value2) with multiple pipes.

## 9.03

- Fix 9.02 did not incude NVEncNVSDKNGX.dll. ( #724 )

## 9.02

- Fix error when using both ngx-vsr and ngx-true-hdr together (issue since 9.00). ( #724 )
- Avoid unintended fps values when front of input file is corrupted.

## 9.01

- Improve handling when input files have negative pts.
- Improve quality of burned in subtitles in --vpp-subburn processing by changing libass initialization method. ( #717 )

## 9.00

- Add NVEnc.auo2 with native support for AviUtl2.
- Add feature to use filters with avcodec encoders.
  - Available with ```-c av_xxx```
    Example: [-c](./NVEncC_Options.en.md#-c---codec-string) av_libsvtav1 [--avcodec-prms](./NVEncC_Options.en.md#--avcodec-prms-string) "preset=6,crf=30,svtav1-params=enable-variance-boost=1:variance-boost-strength=2"
    Other usable options include av_libvvenc, av_libvpx-vp9, etc.
- Update ffmpeg libraries. (Windows)
  - ffmpeg 7.1+ (20240822) -> 8.0
  - libpng 1.6.44 -> 1.6.50
  - expat 2.6.2 -> 2.7.1
  - fribidi 1.0.11 -> 1.0.16
  - libogg 1.3.5 -> 1.3.6
  - libxml2 2.12.6 -> 2.14.5
  - libvpl 2.13.0 -> 2.15.0
  - libvpx 1.14.1 -> 1.15.2
  - dav1d 1.4.3 -> 1.5.1
  - libxxhash 0.8.2 -> 0.8.3
  - glslang 15.0.0 -> 15.4.0
  - dovi_tool 2.1.2 -> 2.3.1
  - libjpeg-turbo 2.1.0 -> 3.1.1
  - lcms2 2.16 -> 2.17
  - zimg 3.0.5 -> 3.0.6
  - libplacebo 7.349.0 -> 7.351.0
  - libsvtav1 3.1.0 (new!) x64 only
  - libvvenc 1.13.1 (new!) x64 only
  - libass 0.9.0 -> 0.17.4 (x64), 0.14.0 (x86)
  - harfbuzz 11.4.4 (new)
  - libunibreak 6.1 (new)
  - Remove mmt/tlv patch

## 8.11

- Added options to change CUDA optimization mode ([--cuda-stream](NVEncC_Options.en.md#--cuda-stream-int), [--cuda-mt](NVEncC_Options.en.md#--cuda-mt-int), #710)
  - To address CUDA_ERROR_MAP_FAILED which seems to occur on RTX50xx, multi-threaded calls to the same CUDA context are disabled by default (--cuda-mt 0)
- Fixed --vpp-rff not working properly in NVEnc 8.10.
- Add option for [--bitstream-padding](NVEncC_Options.en.md#--bitstream-padding) for AV1 CBR encoding ( #714 ).

## 8.10

- Fix filtering crushing when using with interlaced encoding.

## 8.09

- Updates for NVEnc.auo (AviUtl/AviUtl2 plugin).

## 8.08

- Fix processing in YUV444 for [--vpp-subburn](./NVEncC_Options.en.md#--vpp-subburn-string). ( #691 )
- Fix handling when end is omitted in [--dynamic-rc](./NVEncC_Options.en.md#--dynamic-rc-param1value1param2value2).

## 8.07

- Fix issues with raw output when using formats like yuv4mpegpipe. ( #699 )
- Fix potential freeze when using raw output.
- Add support for [--option-file](./NVEncC_Options.en.md#--option-file-string) on Linux.

## 8.06

- Fix performance degradation caused in 8.05. ( #696 )

## 8.05

- Add support for combining [--output-format](./NVEncC_Options.en.md#--output-format-string) with ```-c raw```. ( #693 )
  Now supports cases like ```-c raw --output-format nut```.
- Fix black/white processing in 10-bit depth for [--vpp-edgelevel](./NVEncC_Options.en.md#--vpp-edgelevel-param1value1param2value2).
- Improve interlace detection when using [--avsw](./NVEncC_Options.en.md#--avsw-string). ( #688 )

## 8.04

- Add ```inverse_tone_mapping``` option to [--vpp-libplacebo-tonemapping](./NVEncC_Options.en.md#--vpp-libplacebo-tonemapping-param1value1param2value2).
- Fix error when using ```st2094-10``` and ```st2094-40``` for ```tonemapping_function``` in [--vpp-libplacebo-tonemapping](./NVEncC_Options.en.md#--vpp-libplacebo-tonemapping-param1value1param2value2).
- Fix GPU selection defaulting to the first GPU when performance counter information is not available.
- Fix [--vpp-colorspace](./NVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2) creating green line when input is interlaced.
- Add [--task-perf-monitor](./NVEncC_Options.en.md#--task-perf-monitor) to collect per task time comsumption in main thread.
- Adjust log output format.

## 8.03

- Improve audio and video synchronization to achieve more uniform mixing when muxing with subtitles or data tracks.
- Improve invalid input data hadling to avoid freeze when "failed to run h264_mp4toannexb bitstream filter" error occurs.
  Now properly exits with error.
- Add support for uyvy as input color format. ( #678 )
- Fix application freezing when using readers other than avhw.
- Automatically disable --parallel when number of encoders is 1 when using ```--parallel auto```.

## 8.02

- Fix vpp-resize ngx-vsr, libplaceo* not working in 8.01. ( #683 )

## 8.01

- Fix insufficient frame buffer causing error termination when using readers other than avhw (issue since 8.00beta1).
- Fix crash on process termination in Linux environment (issue since 8.00beta1).
- Fix hw decode not working in Linux environment (issue since 8.00beta1).
- Improve stability of Vulkan initialization in Linux environment.
- Avoid unnecessary Dolby Vision RPU conversion.
- Add detailed logging for errors during Dolby Vision RPU conversion.
- Update documentation.

## 8.00beta7

- Fix crush when using ([--parallel](./NVEncC_Options.en.md#--parallel-int-or-param1value1param2value2)).

## 8.00beta6

- Add parallel encoding feature with file splitting. ([--parallel](./NVEncC_Options.en.md#--parallel-int-or-param1value1param2value2))
- Add support for ISO 639-2 T-codes in language code specification. ( #674 )
- Continue processing even when DirectX11/Vulkan initialization fails. ( #675 )
- Fix timestamps occasionally becoming incorrect when using --seek with certain input files.
- Increase priority of GPUs with multiple encoders in auto GPU selection.
- Fix potential freeze when encoder output thread encounters an error.
- Fix potential freeze when encoder terminates with an error.
- Fix incorrect handling of pts for frames before keyframe when decoding from middle of OpenGOP encoded files.

## 8.00beta5

- Fix [--dolby-vision-rpu](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--dolby-vision-rpu-string) in AV1 encoding. ( #672 )

## 8.00beta4

- Fix some codecs not being able to decode with avsw since 8.00b2.
- Fix interlaced encoding not working when using filters since 8.00b1.
- Add 10.0, 10.1, 10.2, 10.4 options to [--dolby-vision-profile](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--dolby-vision-profile-string-hevc-av1). ( #672 )

## 8.00beta3

- Fix [--dolby-vision-profile](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--dolby-vision-profile-string-hevc-av1) not working with readers other than avhw/avsw. ( #663 )
- Fix memory allocation failure when using yuv422 output. ( #670 )

## 8.00beta2

- Improve auto gpu selection for multi (NVIDIA) GPU environments.

## 8.00beta1

- Add support for NVENC SDK 13.0.
  Driver 570.00 or later is required.
  - add support for H.264/AV1 in [--tf-level](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--tf-level-int).
  - Add forced_4 to [--split-enc](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--split-enc-string).
  - Support HEVC [--temporal-layers](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--temporal-layers-int).
  - Add experimental support for yuv422 output. (but untested, as I have no Blackwell GPUs)
- Update CUDA for Windows build to CUDA 11.8.
  - Requires driver 452.39 or later.
  - Requires CC3.5 or later GPUs.
    - NVIDIA GPUs GeForce Maxwell generation or later and some Kepler (GTX Titan, 780(Ti), 730-710)
  - GPUs that do not support CC3.5 (GTX770, 760, 740, 6xx) are no longer supported.
- No longer supports builds with CUDA 10 or earlier.
  - Builds for Ubuntu 18.04 removed.
- Noe NVEnc will be able to handle "frame transfer from CPU to GPU", "filtering", and "frame submission to encoder" in parallel.
- Merge AV1 [--max-temporal-layers](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--temporal-layers-int) to [--temporal-layers](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--temporal-layers-int) to be same as other codecs.
- Improve dolby vision rpu handling. ( #663 ) 

## 7.82

- Now AV1 [--level](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--level-string) can be specified again.
- Added checks for [--max-bitrate](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--max-bitrate-int) and [--ref](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--ref-int) to avoid errors when specifying [--level](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--level-string).
- Avoid --qvbr not working properly when setting [--max-bitrate](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--max-bitrate-int) too big. ( #486 )
- Fix some case that audio not being able to play when writing to mkv using --audio-copy.
- Now more detailed encoder error information will be shown.


## 7.81

- Avoid width field in mp4 Track Header Box getting 0 when SAR is undefined. ( #680 )

## 7.80

- - Fix some of the paramters of [--vpp-libplacebo-tonemapping](https://github.com/rigaya/NVEnc/blob/master/NVEncC_Options.en.md#--vpp-libplacebo-tonemapping-param1value1param2value2) not working properly.

## 7.79

- Fix documents for --vpp-resize nvvfx-superres ( #658 ).
- Fix --trim being offset for a few frames when input file is a "cut" file (which does not start from key frame) and is coded using OpenGOP.
