// 登録表とテンプレートの明示的インスタンス化で同じ色形式の組を使う。
// P010のサンプルは上位詰めなので、変換時の精度は16ビットとして扱う。
#define CHROMA_420(pair, full, depth) \
    pair(full, depth, RGY_CSP_YV12,     8, false) \
    pair(full, depth, RGY_CSP_YV12_09,  9, false) \
    pair(full, depth, RGY_CSP_YV12_10, 10, false) \
    pair(full, depth, RGY_CSP_YV12_12, 12, false) \
    pair(full, depth, RGY_CSP_YV12_14, 14, false) \
    pair(full, depth, RGY_CSP_YV12_16, 16, false) \
    pair(full, depth, RGY_CSP_NV12,     8, true) \
    pair(full, depth, RGY_CSP_P010,    16, true)
CHROMA_420(CHROMA_PAIR, RGY_CSP_YUV444,     8)
CHROMA_420(CHROMA_PAIR, RGY_CSP_YUV444_09,  9)
CHROMA_420(CHROMA_PAIR, RGY_CSP_YUV444_10, 10)
CHROMA_420(CHROMA_PAIR, RGY_CSP_YUV444_12, 12)
CHROMA_420(CHROMA_PAIR, RGY_CSP_YUV444_14, 14)
CHROMA_420(CHROMA_PAIR, RGY_CSP_YUV444_16, 16)
CHROMA_420(PACKED_444, RGY_CSP_VUYA, 8)
CHROMA_420(PACKED_444, RGY_CSP_Y410, 10)
#undef CHROMA_420
