#include "kernel_operator.h"
#include "si_lu_mul_custom_tiling.h"

using namespace AscendC;

// z = x * silu(y) = x * y / (1 + exp(-y))     （Qwen MLP: x=up, y=gate）
extern "C" __global__ __aicore__ void si_lu_mul_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(SiLUMulCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const uint32_t total = tilingData.size;
    const uint32_t blockNum = GetBlockNum();
    const uint32_t blockIdx = GetBlockIdx();
    uint32_t perBlock = (total + blockNum - 1) / blockNum;
    perBlock = (perBlock + 15) / 16 * 16;   // 16 half = 32B 对齐
    const uint32_t start = blockIdx * perBlock;
    if (start >= total) {
        return;
    }
    uint32_t end = start + perBlock;
    if (end > total) {
        end = total;
    }

    constexpr uint32_t TILE = 4096;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inX;
    TQue<QuePosition::VECIN, 1> inY;
    TQue<QuePosition::VECOUT, 1> outZ;
    pipe.InitBuffer(inX, 1, TILE * sizeof(half));
    pipe.InitBuffer(inY, 1, TILE * sizeof(half));
    pipe.InitBuffer(outZ, 1, TILE * sizeof(half));

    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    xGm.SetGlobalBuffer((__gm__ half*)x, total);
    yGm.SetGlobalBuffer((__gm__ half*)y, total);
    zGm.SetGlobalBuffer((__gm__ half*)z, total);

    for (uint32_t off = start; off < end; off += TILE) {
        uint32_t cnt = end - off;
        if (cnt > TILE) {
            cnt = TILE;
        }
        LocalTensor<half> xL = inX.AllocTensor<half>();
        LocalTensor<half> yL = inY.AllocTensor<half>();
        DataCopy(xL, xGm[off], cnt);
        DataCopy(yL, yGm[off], cnt);
        inX.EnQue(xL);
        inY.EnQue(yL);
        xL = inX.DeQue<half>();
        yL = inY.DeQue<half>();
        LocalTensor<half> zL = outZ.AllocTensor<half>();
        Muls(zL, yL, (half)(-1.0f), cnt);     // -y
        Exp(zL, zL, cnt);                     // exp(-y)
        Adds(zL, zL, (half)1.0f, cnt);        // 1+exp(-y)
        Reciprocal(zL, zL, cnt);              // sigmoid(y)
        Mul(zL, zL, yL, cnt);                 // y*sigmoid(y) = silu(y)
        Mul(zL, zL, xL, cnt);                 // x*silu(y)
        outZ.EnQue(zL);
        inX.FreeTensor(xL);
        inY.FreeTensor(yL);
        zL = outZ.DeQue<half>();
        DataCopy(zGm[off], zL, cnt);
        outZ.FreeTensor(zL);
    }
}
