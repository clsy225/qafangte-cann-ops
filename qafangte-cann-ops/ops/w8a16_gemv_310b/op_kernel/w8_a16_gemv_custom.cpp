#include "kernel_operator.h"
#include "w8_a16_gemv_custom_tiling.h"

using namespace AscendC;

// W8A16 GEMV/GEMM（M>=1）：y[m,n] = (sum_k x[m,k] * w_int8[n,k]) * scale[n]
// x: fp16 [M,K]；w: int8 [N,K] 行主序；scale: fp16 [N]；y: fp16 [M,N]
// 310B 官方 ops 没有 INT8 MatMul；这是自研 Ascend C 算子。
// M>1（prefill）走“MT=8 行 x-tile + 16 行 N-block 权重复用”路径：权重每 8 行只读一次（原逐行版每行都重读），
// 目标是把 1.5B prefill(64) 从 87s 降到 ~10s 量级；M=1（decode）同一路径，权重仍每输出行读一次。
// 数值稳定：x 预缩 1/256 做 fp16 部分和，fp32 标量 ×256 还原（避免深层 down_proj 部分和溢出）。
extern "C" __global__ __aicore__ void w8_a16_gemv_custom(GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR y,
                                                          GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(W8A16GemvCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const uint32_t K = tilingData.hidden;
    const uint32_t N = tilingData.outDim;
    const uint32_t M = tilingData.rows;
    const uint32_t blockNum = GetBlockNum();
    const uint32_t blockIdx = GetBlockIdx();
    uint32_t nPerBlock = (N + blockNum - 1) / blockNum;
    nPerBlock = (nPerBlock + 15) / 16 * 16;   // 每块输出数按 16 对齐（half 32B）
    const uint32_t nStart = blockIdx * nPerBlock;
    if (nStart >= N) {
        return;
    }
    uint32_t nEnd = nStart + nPerBlock;
    if (nEnd > N) {
        nEnd = N;
    }

    constexpr uint32_t MT = 8;   // x tile 行数（8 行权重复用；UB 最大约 185KB@K=8960）
    TPipe pipe;
    TBuf<TPosition::VECCALC> xT0, xT1, xT2, xT3, xT4, xT5, xT6, xT7;
    TBuf<TPosition::VECCALC> wIBuf, wHBuf, prodBuf, partBuf, scaleBuf;
    TBuf<TPosition::VECCALC> yT0, yT1, yT2, yT3, yT4, yT5, yT6, yT7;
    pipe.InitBuffer(xT0, K * sizeof(half));
    pipe.InitBuffer(xT1, K * sizeof(half));
    pipe.InitBuffer(xT2, K * sizeof(half));
    pipe.InitBuffer(xT3, K * sizeof(half));
    pipe.InitBuffer(xT4, K * sizeof(half));
    pipe.InitBuffer(xT5, K * sizeof(half));
    pipe.InitBuffer(xT6, K * sizeof(half));
    pipe.InitBuffer(xT7, K * sizeof(half));
    pipe.InitBuffer(wIBuf, ((K + 31) / 32) * 32 * sizeof(int8_t));
    pipe.InitBuffer(wHBuf, K * sizeof(half));
    pipe.InitBuffer(prodBuf, K * sizeof(half));
    pipe.InitBuffer(partBuf, 256 * sizeof(half));
    pipe.InitBuffer(scaleBuf, 16 * sizeof(half));
    pipe.InitBuffer(yT0, 16 * sizeof(half));
    pipe.InitBuffer(yT1, 16 * sizeof(half));
    pipe.InitBuffer(yT2, 16 * sizeof(half));
    pipe.InitBuffer(yT3, 16 * sizeof(half));
    pipe.InitBuffer(yT4, 16 * sizeof(half));
    pipe.InitBuffer(yT5, 16 * sizeof(half));
    pipe.InitBuffer(yT6, 16 * sizeof(half));
    pipe.InitBuffer(yT7, 16 * sizeof(half));

    LocalTensor<half> x0 = xT0.Get<half>();
    LocalTensor<half> x1 = xT1.Get<half>();
    LocalTensor<half> x2 = xT2.Get<half>();
    LocalTensor<half> x3 = xT3.Get<half>();
    LocalTensor<half> x4 = xT4.Get<half>();
    LocalTensor<half> x5 = xT5.Get<half>();
    LocalTensor<half> x6 = xT6.Get<half>();
    LocalTensor<half> x7 = xT7.Get<half>();
    LocalTensor<half> y0 = yT0.Get<half>();
    LocalTensor<half> y1 = yT1.Get<half>();
    LocalTensor<half> y2 = yT2.Get<half>();
    LocalTensor<half> y3 = yT3.Get<half>();
    LocalTensor<half> y4 = yT4.Get<half>();
    LocalTensor<half> y5 = yT5.Get<half>();
    LocalTensor<half> y6 = yT6.Get<half>();
    LocalTensor<half> y7 = yT7.Get<half>();
    LocalTensor<int8_t> wI = wIBuf.Get<int8_t>();
    LocalTensor<half> wH = wHBuf.Get<half>();
    LocalTensor<half> prod = prodBuf.Get<half>();
    LocalTensor<half> part = partBuf.Get<half>();
    LocalTensor<half> sc = scaleBuf.Get<half>();

    LocalTensor<half> xr[MT] = {x0, x1, x2, x3, x4, x5, x6, x7};
    LocalTensor<half> yr[MT] = {y0, y1, y2, y3, y4, y5, y6, y7};

    GlobalTensor<half> xGm;
    GlobalTensor<int8_t> wGm;
    GlobalTensor<half> scaleGm;
    GlobalTensor<half> yGm;
    xGm.SetGlobalBuffer((__gm__ half*)x, (uint64_t)M * K);
    wGm.SetGlobalBuffer((__gm__ int8_t*)w, (uint64_t)N * K);
    scaleGm.SetGlobalBuffer((__gm__ half*)scale, N);
    yGm.SetGlobalBuffer((__gm__ half*)y, (uint64_t)M * N);

    const uint32_t repeats = K / 128;

    for (uint32_t m0 = 0; m0 < M; m0 += MT) {
        uint32_t mCount = M - m0;
        if (mCount > MT) {
            mCount = MT;
        }
        // 载入并预缩 MT 行激活（x/256），之后在 N-block 循环里反复与权重相乘
        for (uint32_t r = 0; r < mCount; ++r) {
            DataCopy(xr[r], xGm[(uint64_t)(m0 + r) * K], K);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t r = 0; r < mCount; ++r) {
            Muls(xr[r], xr[r], (half)0.00390625f, K);
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t c0 = nStart; c0 < nEnd; c0 += 16) {
            uint32_t cnt = nEnd - c0;
            if (cnt > 16) {
                cnt = 16;
            }
            DataCopy(sc, scaleGm[c0], cnt);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t n = c0 + j;
                DataCopy(wI, wGm[(uint64_t)n * K], K);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(wH, wI, RoundMode::CAST_NONE, K);      // int8 -> half
                PipeBarrier<PIPE_V>();
                for (uint32_t r = 0; r < mCount; ++r) {
                    Mul(prod, xr[r], wH, K);                 // (x/256) * w
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(part, prod, 128, repeats, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    float sum = 0.0f;
                    for (uint32_t q = 0; q < repeats; ++q) {
                        sum += (float)part.GetValue(q);
                    }
                    float scv = (float)sc.GetValue(j) * 256.0f;
                    yr[r].SetValue(j, (half)(sum * scv));
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            for (uint32_t r = 0; r < mCount; ++r) {
                DataCopy(yGm[(uint64_t)(m0 + r) * N + c0], yr[r], cnt);
            }
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}
