#include "kernel_operator.h"
#include "w4_a16_gemv_custom_tiling.h"

using namespace AscendC;

// W4A16GemvCustom —— GPTQ 风格 group-wise 对称 INT4 GEMV（fp16 激活），310B AIV。
// 补 310B 缺重量化 matmul（WeightQuantBatchMatmulV2 不支持 Ascend310B）的缺口；
// 目标：3B 权重从 W8 的 ~3.7GB/图 降到 ~1.9GB/图，为 3B 进 8GB 铺路。
//
// 权重格式（本工程自定义，packer 见 scripts/make_w4a16_test_onnx.py 的参考实现）：
//   · w: uint8 [N, K/2]。字节 i 存放 (k=2i, k=2i+1) 两个 nibble：
//       low  nibble (b & 0x0F) = w[n, 2i]  对应的无符号码
//       high nibble (b >> 4)   = w[n, 2i+1] 对应的无符号码
//     码 v ∈ [0,15] 表示有符号 int4 值 (v - 8) ∈ [-8, 7]（对称量化，zero-point=8）。
//   · scale: fp16 [N, GcPad]，Gc = K/128；第 g 个 group 覆盖 k ∈ [128g, 128g+128)。
//       dequant: w_f32[n, k] = (int8(w_nibble) ) * scale[n, k/128]
//       （即 (v-8)*scale）。GcPad = ceil(Gc/16)*16，>= Gc 的列为 padding（kernel 不读）。
//
// 计算：y[m, n] = sum_k x_f16[m, k] * w_f32[n, k]
//              = sum_g scale[n, g] * sum_{k in group g} x[m,k] * (q[n,k]-8)
//
// 实现（功能版，正确性优先）：
//   · 8 个 block 按输出维 N 切分（每 block 的 n 范围按 16 对齐），N 需为 16 的倍数；
//   · 每个输出行 n：DataCopy packed 行 + scale 行进 UB → 标量解包到 fp16（用 16 项 LUT，
//     避免 AICore 里 uint→half 强转）→ Adds(-8) → Mul(x) → WholeReduceSum(mask=128, repeat=Gc)
//     得到每 group 部分和 → 标量 sum_g part[g]*scale[n,g] → 写 y；
//   · 约束：K 为 128 的倍数且 K/2 字节为 32B 倍数（K 为 64 倍数）；K/128 ≤ 255；
//           x 行 / 权重行 / 输出行一次 DataCopy 不超过 ~32KB（K ≤ 16384），3B 的 K=11008 满足；
//           M>1 为"逐行 GEMV"（每个 m 重读权重），性能优化留待后续。
//
// ⚠ 性能现状：标量解包（每输出行 K/2 次 GetValue + K 次 SetValue + K 次 LUT GetValue）
//   对 0.5B/1.5B 尚可接受，但对 N=151936 的 lm_head 会非常慢；本版定位为"格式+数值+ATC 验证"。
//   下一步：向量化解包（int4→half 的 Bitwise/Shift 或 Cast 路径）、M tile 权重复用、
//   权重双缓冲/一次搬多行，才谈得上替代 W8 进 3B 实时 decode。
extern "C" __global__ __aicore__ void w4_a16_gemv_custom(GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR y,
                                                          GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(W4A16GemvCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const uint32_t K = tilingData.hidden;
    const uint32_t N = tilingData.outDim;
    const uint32_t M = tilingData.rows;
    const uint32_t GC = tilingData.groups;
    const uint32_t GCP = tilingData.groupsPad;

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

    TPipe pipe;
    TBuf<TPosition::VECCALC> xBuf, xSBuf, wpBuf, wHBuf, prodBuf, partBuf, scBuf, yBuf, lutBuf;
    TBuf<TPosition::VECCALC> wpBBuf;
    TBuf<TPosition::VECCALC> lowHBuf, highHBuf, wpHBuf, tmpHBuf, tmpBBuf;
    pipe.InitBuffer(xBuf, K * sizeof(half));
    pipe.InitBuffer(xSBuf, K * sizeof(half));
    pipe.InitBuffer(wpBuf, K / 2);                          // packed bytes（K/2 为 32B 倍数）
    pipe.InitBuffer(wHBuf, K * sizeof(half));
    pipe.InitBuffer(prodBuf, K * sizeof(half));
    pipe.InitBuffer(partBuf, 256 * sizeof(half));           // 每组一个部分和，Gc <= 255
    pipe.InitBuffer(scBuf, 512 * sizeof(half));             // group=32 时 GcPad<=368
    pipe.InitBuffer(yBuf, 512 * sizeof(half));
    pipe.InitBuffer(lutBuf, 16 * sizeof(half));
    // v2 向量解包缓冲（K/2 字节 / K/2 half）
    pipe.InitBuffer(wpBBuf, K / 2);
    pipe.InitBuffer(lowHBuf, (K / 2) * sizeof(half));
    pipe.InitBuffer(highHBuf, (K / 2) * sizeof(half));
    pipe.InitBuffer(wpHBuf, (K / 2) * sizeof(half));
    pipe.InitBuffer(tmpHBuf, (K / 2) * sizeof(half));
    pipe.InitBuffer(tmpBBuf, K / 2);

    LocalTensor<half> xL = xBuf.Get<half>();
    LocalTensor<half> xS = xSBuf.Get<half>();
    LocalTensor<uint8_t> wp = wpBuf.Get<uint8_t>();
    LocalTensor<half> wH = wHBuf.Get<half>();
    LocalTensor<half> prod = prodBuf.Get<half>();
    LocalTensor<half> part = partBuf.Get<half>();
    LocalTensor<half> sc = scBuf.Get<half>();
    LocalTensor<half> yL = yBuf.Get<half>();
    LocalTensor<half> lut = lutBuf.Get<half>();
    LocalTensor<uint8_t> wpB = wpBBuf.Get<uint8_t>();
    LocalTensor<half> lowH = lowHBuf.Get<half>();
    LocalTensor<half> highH = highHBuf.Get<half>();
    LocalTensor<half> wpH = wpHBuf.Get<half>();
    LocalTensor<half> tmpH = tmpHBuf.Get<half>();
    LocalTensor<int8_t> tmpB = tmpBBuf.Get<int8_t>();
    // 0..15 的 half 查找表（用 float 常量初始化，规避 aicore 内 uint→half 强转限制）
    lut.SetValue(0, (half)0.0f);
    lut.SetValue(1, (half)1.0f);
    lut.SetValue(2, (half)2.0f);
    lut.SetValue(3, (half)3.0f);
    lut.SetValue(4, (half)4.0f);
    lut.SetValue(5, (half)5.0f);
    lut.SetValue(6, (half)6.0f);
    lut.SetValue(7, (half)7.0f);
    lut.SetValue(8, (half)8.0f);
    lut.SetValue(9, (half)9.0f);
    lut.SetValue(10, (half)10.0f);
    lut.SetValue(11, (half)11.0f);
    lut.SetValue(12, (half)12.0f);
    lut.SetValue(13, (half)13.0f);
    lut.SetValue(14, (half)14.0f);
    lut.SetValue(15, (half)15.0f);

    GlobalTensor<half> xGm, scaleGm, yGm;
    GlobalTensor<uint8_t> wGm;
    GlobalTensor<int8_t> wGmI;
    xGm.SetGlobalBuffer((__gm__ half*)x, (uint64_t)M * K);
    wGm.SetGlobalBuffer((__gm__ uint8_t*)w, (uint64_t)N * (K / 2));
    wGmI.SetGlobalBuffer((__gm__ int8_t*)w, (uint64_t)N * (K / 2));
    scaleGm.SetGlobalBuffer((__gm__ half*)scale, (uint64_t)N * GCP);
    yGm.SetGlobalBuffer((__gm__ half*)y, (uint64_t)M * N);

    const uint32_t FMT = tilingData.format;
    const uint32_t GS = tilingData.groupSize;
    constexpr uint32_t CHUNK = 512;

    if (FMT == 2) {
        // 微内核 dump：把第 0 行前 16 字节的 Cast/Shift/Sub 中间值写回 y[0..47]
        //   y[0..15]  = Cast(uint8 -> half) 结果（期望 = 原始字节 0..255）
        //   y[16..31] = ShiftRight(byte,4) 的 Cast 结果（期望 = 高 nibble 0..15）
        //   y[32..47] = lowH = wpH - 16*highH（期望 = 低 nibble 0..15）
        if (blockIdx == 0) {
            DataCopy(wpB, wGm[0], K / 2);
            DataCopy(sc, scaleGm[0], GCP);
            PipeBarrier<PIPE_ALL>();
            Cast(wpH, wpB, RoundMode::CAST_NONE, 16);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t i = 0; i < 16; ++i) {
                yL.SetValue(i, wpH.GetValue(i));       // bytes（uint8->half 已知 OK）
            }
            // C: half * 1/16 -> int8(CAST_TRUNC) -> half
            Muls(tmpH, wpH, (half)0.0625f, 16);
            PipeBarrier<PIPE_ALL>();
            Cast(tmpB, tmpH, RoundMode::CAST_TRUNC, 16);
            PipeBarrier<PIPE_ALL>();
            Cast(highH, tmpB, RoundMode::CAST_NONE, 16);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t i = 0; i < 16; ++i) {
                yL.SetValue(16 + i, highH.GetValue(i)); // C: 高位
            }
            // low = wpH - 16*highC
            Muls(tmpH, highH, (half)16.0f, 16);
            PipeBarrier<PIPE_ALL>();
            Sub(lowH, wpH, tmpH, 16);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t i = 0; i < 16; ++i) {
                yL.SetValue(32 + i, lowH.GetValue(i));  // low
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(yGm[0], yL, 48);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    if (FMT == 0) {
    for (uint32_t m = 0; m < M; ++m) {
        DataCopy(xL, xGm[(uint64_t)m * K], K);
        PipeBarrier<PIPE_ALL>();
        // 数值稳定：激活预缩 1/256 再做 fp16 组内乘加，最后在 fp32 标量里乘回 256。
        // 否则深层 down_proj（大激活、group=128）的 fp16 部分和会溢出（W8 已实测同因）。
        Muls(xS, xL, (half)0.00390625f, K);
        PipeBarrier<PIPE_V>();
        for (uint32_t c0 = nStart; c0 < nEnd; c0 += CHUNK) {
            uint32_t cnt = nEnd - c0;
            if (cnt > CHUNK) {
                cnt = CHUNK;
            }
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t n = c0 + j;
                DataCopy(wp, wGm[(uint64_t)n * (K / 2)], K / 2);
                DataCopy(sc, scaleGm[(uint64_t)n * GCP], GCP);
                PipeBarrier<PIPE_ALL>();
                // 标量解包：低 nibble -> k=2i，高 nibble -> k=2i+1（写入 0..15 的 half 码）
                for (uint32_t i = 0; i < K / 2; ++i) {
                    const uint8_t b = wp.GetValue(i);
                    wH.SetValue(2 * i, lut.GetValue((uint32_t)(b & 0x0FU)));
                    wH.SetValue(2 * i + 1, lut.GetValue((uint32_t)((b >> 4) & 0x0FU)));
                }
                PipeBarrier<PIPE_ALL>();
                Adds(wH, wH, (half)(-8.0f), K);       // 码 0..15 -> 有符号 -8..7
                PipeBarrier<PIPE_V>();
                Mul(prod, xS, wH, K);                 // (x/256)[m,k] * (q-8)
                PipeBarrier<PIPE_V>();
                WholeReduceSum(part, prod, GS, GC, 1, 1, GS / 16);   // 每 group 一个部分和
                PipeBarrier<PIPE_ALL>();
                float total = 0.0f;
                for (uint32_t g = 0; g < GC; ++g) {
                    total += (float)part.GetValue(g) * (float)sc.GetValue(g) * 256.0f;
                }
                yL.SetValue(j, (half)total);
                PipeBarrier<PIPE_ALL>();
            }
            DataCopy(yGm[(uint64_t)m * N + c0], yL, cnt);
            PipeBarrier<PIPE_ALL>();
        }
    }
    } else {
                // v2 向量解包（half-pair）：low=wp & 0x0F、high=(wp>>4)&0x0F；
                // 当前用 uint8 ShiftRight + Cast(uint8->half) + low=b-16*high 的写法，
                // 待微内核 dump（format=2）确认各步语义后再定稿；FMT==1 暂不可用于生产。
        const uint32_t KH = K / 2;
        const uint32_t GH = GC / 2;
        for (uint32_t m = 0; m < M; ++m) {
            DataCopy(xL, xGm[(uint64_t)m * K], KH);
            DataCopy(xS, xGm[(uint64_t)m * K + KH], KH);
            PipeBarrier<PIPE_ALL>();
            Muls(xL, xL, (half)0.00390625f, KH);
            Muls(xS, xS, (half)0.00390625f, KH);
            PipeBarrier<PIPE_V>();
            for (uint32_t c0 = nStart; c0 < nEnd; c0 += CHUNK) {
                uint32_t cnt = nEnd - c0;
                if (cnt > CHUNK) {
                    cnt = CHUNK;
                }
                for (uint32_t j = 0; j < cnt; ++j) {
                    const uint32_t n = c0 + j;
                    DataCopy(wpB, wGm[(uint64_t)n * KH], KH);
                    DataCopy(sc, scaleGm[(uint64_t)n * GCP], GCP);
                    PipeBarrier<PIPE_ALL>();
                    // 可行路径（微内核验证）：uint8->half；high=TRUNC(half/16) via half->int8->half；low=wp-16*high
                    Cast(wpH, wpB, RoundMode::CAST_NONE, KH);
                    PipeBarrier<PIPE_V>();
                    Muls(tmpH, wpH, (half)0.0625f, KH);
                    PipeBarrier<PIPE_V>();
                    Cast(tmpB, tmpH, RoundMode::CAST_TRUNC, KH);
                    PipeBarrier<PIPE_V>();
                    Cast(highH, tmpB, RoundMode::CAST_NONE, KH);
                    PipeBarrier<PIPE_V>();
                    Muls(tmpH, highH, (half)16.0f, KH);
                    Sub(lowH, wpH, tmpH, KH);
                    PipeBarrier<PIPE_V>();
                    Adds(lowH, lowH, (half)(-8.0f), KH);
                    Adds(highH, highH, (half)(-8.0f), KH);
                    PipeBarrier<PIPE_V>();
                    Mul(prod, xL, lowH, KH);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(part, prod, GS, GH, 1, 1, GS / 16);
                    PipeBarrier<PIPE_ALL>();
                    float total = 0.0f;
                    for (uint32_t g = 0; g < GH; ++g) {
                        total += (float)part.GetValue(g) * (float)sc.GetValue(g) * 256.0f;
                    }
                    Mul(prod, xS, highH, KH);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(part, prod, GS, GH, 1, 1, GS / 16);
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t g = 0; g < GH; ++g) {
                        total += (float)part.GetValue(g) * (float)sc.GetValue(GH + g) * 256.0f;
                    }
                    yL.SetValue(j, (half)total);
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopy(yGm[(uint64_t)m * N + c0], yL, cnt);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}
