#ifndef W8_A16_GEMV_CUSTOM_TILING_H
#define W8_A16_GEMV_CUSTOM_TILING_H
#include <cstdint>

struct W8A16GemvCustomTilingData {
    uint32_t hidden;   // K（输入特征数）
    uint32_t outDim;   // N（输出特征数）
    uint32_t rows;     // M（x 的行数：decode=1，prefill=64）
};

#endif // W8_A16_GEMV_CUSTOM_TILING_H
