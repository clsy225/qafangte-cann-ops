#ifndef W4_A16_GEMV_CUSTOM_TILING_H
#define W4_A16_GEMV_CUSTOM_TILING_H
#include <cstdint>

// W4A16GemvCustom tiling（GPTQ 风格 per-group 对称 INT4，A16=fp16 激活）
//   x     : fp16 [M, K]
//   w     : uint8 [N, K/2]     2 个 int4 打包成 1 字节（低 nibble=k 偶数，高 nibble=k 奇数）
//   scale : fp16 [N, GcPad]    Gc = K/128；GcPad = ceil(Gc/16)*16；>= Gc 的列为 padding（忽略）
//   y     : fp16 [M, N]
struct W4A16GemvCustomTilingData {
    uint32_t hidden;     // K
    uint32_t outDim;     // N
    uint32_t rows;       // M
    uint32_t groups;     // K / 128（每 128 个输入通道一个 scale）
    uint32_t groupsPad;  // 实际 scale 行宽（fp16 元素数；DataCopy 需 32B 对齐）；v2 = GcPad+16
    uint32_t format;     // 0=旧布局(相邻 pair)，1=v2 half-pair 向量解包
    uint32_t groupSize;  // 量化 group 大小（128/64/32；v2 由 scale 行宽识别）
};

#endif // W4_A16_GEMV_CUSTOM_TILING_H
