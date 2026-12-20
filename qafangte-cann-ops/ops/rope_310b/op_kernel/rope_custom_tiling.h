#ifndef ROPE_CUSTOM_TILING_H
#define ROPE_CUSTOM_TILING_H
#include <cstdint>

// RopeCustom tiling（Qwen2.5 / LLaMA NeoX rotate_half 语义，fp16）
//   q   : fp16 [B, H, S, D]       attention 转置后的布局（head 在 seq 之前）
//   cos : fp16 [B, 1, Sc, D]      Sc == S（prefill）或 Sc == 1（decode 广播）
//   sin : fp16 [B, 1, Sc, D]
//   y   : fp16 [B, H, S, D]
struct RopeCustomTilingData {
    uint32_t batch;    // B
    uint32_t heads;    // H（q 的头数）
    uint32_t seq;      // S
    uint32_t cosSeq;   // Sc（1 或 S）
    uint32_t headDim;  // D（head_dim，64/128）
    uint32_t halfDim;  // D/2
    uint32_t rows;     // B*H*S（按行切分给 8 个 block）
};

#endif // ROPE_CUSTOM_TILING_H
