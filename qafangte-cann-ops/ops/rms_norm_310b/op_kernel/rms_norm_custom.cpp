#include "kernel_operator.h"
#include "rms_norm_custom_tiling.h"

using namespace AscendC;

// RmsNormCustom：y[r,j] = x[r,j] * rsqrt(mean_j(x[r,j]^2) + eps) * w[j]
// x: fp16 [M, H]；w: fp16 [H]；y: fp16 [M, H]；eps=1e-6（与 Qwen2.5/Qwen3 一致）
// 310B 官方 ops 缺 RmsNorm kernel；这是补社区缺口的自研 Ascend C 算子。
// 当前为功能版：逐行标量求平方和（float 累加）+ 向量 Muls/Mul；性能优化留待后续（向量归约/多行并行）。
extern "C" __global__ __aicore__ void rms_norm_custom(GM_ADDR x, GM_ADDR w, GM_ADDR y,
                                                       GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(RmsNormCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const uint32_t H = tilingData.hidden;
    const uint32_t M = tilingData.rows;
    const uint32_t blockNum = GetBlockNum();
    const uint32_t blockIdx = GetBlockIdx();
    uint32_t rowsPerBlock = (M + blockNum - 1) / blockNum;
    const uint32_t rStart = blockIdx * rowsPerBlock;
    if (rStart >= M) {
        return;
    }
    uint32_t rEnd = rStart + rowsPerBlock;
    if (rEnd > M) {
        rEnd = M;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> xBuf, wBuf, yBuf;
    pipe.InitBuffer(xBuf, H * sizeof(half));
    pipe.InitBuffer(wBuf, H * sizeof(half));
    pipe.InitBuffer(yBuf, H * sizeof(half));
    LocalTensor<half> xL = xBuf.Get<half>();
    LocalTensor<half> wL = wBuf.Get<half>();
    LocalTensor<half> yL = yBuf.Get<half>();

    GlobalTensor<half> xGm, wGm, yGm;
    xGm.SetGlobalBuffer((__gm__ half*)x, (uint64_t)M * H);
    wGm.SetGlobalBuffer((__gm__ half*)w, H);
    yGm.SetGlobalBuffer((__gm__ half*)y, (uint64_t)M * H);

    DataCopy(wL, wGm, H);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t r = rStart; r < rEnd; ++r) {
        DataCopy(xL, xGm[(uint64_t)r * H], H);
        PipeBarrier<PIPE_ALL>();
        float sum = 0.0f;
        for (uint32_t j = 0; j < H; ++j) {
            float v = (float)xL.GetValue(j);
            sum += v * v;
        }
        float mean = sum * tilingData.invH + 1e-6f;
        float inv = 1.0f / sqrt(mean);
        Muls(yL, xL, (half)inv, H);
        PipeBarrier<PIPE_V>();
        Mul(yL, yL, wL, H);
        PipeBarrier<PIPE_ALL>();
        DataCopy(yGm[(uint64_t)r * H], yL, H);
        PipeBarrier<PIPE_ALL>();
    }
}
