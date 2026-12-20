#ifndef RMS_NORM_CUSTOM_TILING_H
#define RMS_NORM_CUSTOM_TILING_H
#include <cstdint>

struct RmsNormCustomTilingData {
    uint32_t hidden;   // H（最后一维）
    uint32_t rows;     // M（x 总元素 / H）
    float invH;        // 1/H（host 端算好，避免 aicore 内 uint->float 转换限制）
};

#endif // RMS_NORM_CUSTOM_TILING_H
