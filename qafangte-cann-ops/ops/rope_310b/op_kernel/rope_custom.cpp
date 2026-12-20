#include "kernel_operator.h"
#include "rope_custom_tiling.h"

using namespace AscendC;

// RopeCustom —— Qwen2.5 / LLaMA(NeoX) rotate_half 语义的旋转位置编码（fp16，310B AIV）。
//
// 输入布局（与 proj/scripts/export_qwen_onnx.py 的 _rope_apply 完全一致）：
//   q   : fp16 [B, H, S, D]      attention 转置后的布局（head 在 seq 之前）
//   cos : fp16 [B, 1, Sc, D]     Sc == S 用于 prefill；Sc == 1 用于 decode（按位置广播）
//   sin : fp16 [B, 1, Sc, D]     通常 cos/sin 由 cat(freqs, freqs) 复制成 D 长度
//   y   : fp16 [B, H, S, D]
//
// rotate_half 语义（half = D/2，j ∈ [0, half)）：
//   y[..., j]      = q[..., j]      * cos[j]      - q[..., j+half] * sin[j]
//   y[..., j+half] = q[..., j+half] * cos[j+half] + q[..., j]      * sin[j+half]
//   等价于 y = q * cos + rotate_half(q) * sin，其中 rotate_half(q) = cat(-q_hi, q_lo)。
//   注意这**不是** GPT-J 的相邻交错（interleaved）语义；Qwen2/Qwen2.5/Qwen3 都是 rotate_half。
//
// 实现说明：
//   · 功能版：标量逐元素（float 中间量，fp16 读写），8 个 block 按 B*H*S 行切分；
//     每行把 q/cos/sin 三个 D 维向量搬进 UB，算完写回。
//   · RoPE 在单 token decode 中只有 (H + KV) 行 × D 元素（如 0.5B：16 行 × 64），
//     标量开销为 μs 量级，相对 GEMV 的 ~180ms/token 可忽略；prefill S=64 时约 1024 行，亦 <1ms。
//   · 需要更快的向量版时可编译时加 -DROPE_VEC_PATH（使用 Mul/Sub/Add 向量指令，见下方 #ifdef）。
//   · 约束：D 为偶数且 D/2 为 16 的倍数（32B 对齐；64/128 满足），D*2 字节为 32B 倍数。
extern "C" __global__ __aicore__ void rope_custom(GM_ADDR q, GM_ADDR cos, GM_ADDR sin, GM_ADDR y,
                                                  GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(RopeCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    const uint32_t B = tilingData.batch;
    const uint32_t H = tilingData.heads;
    const uint32_t S = tilingData.seq;
    const uint32_t Sc = tilingData.cosSeq;
    const uint32_t D = tilingData.headDim;
    const uint32_t halfD = tilingData.halfDim;
    const uint32_t rows = tilingData.rows;
    const uint32_t rowsPerBatch = H * S;

    const uint32_t blockNum = GetBlockNum();
    const uint32_t blockIdx = GetBlockIdx();
    const uint32_t rowsPerBlock = (rows + blockNum - 1) / blockNum;
    const uint32_t rStart = blockIdx * rowsPerBlock;
    if (rStart >= rows) {
        return;
    }
    uint32_t rEnd = rStart + rowsPerBlock;
    if (rEnd > rows) {
        rEnd = rows;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> qBuf, cosBuf, sinBuf, yBuf;
    pipe.InitBuffer(qBuf, D * sizeof(half));
    pipe.InitBuffer(cosBuf, D * sizeof(half));
    pipe.InitBuffer(sinBuf, D * sizeof(half));
    pipe.InitBuffer(yBuf, D * sizeof(half));
#ifdef ROPE_VEC_PATH
    TBuf<TPosition::VECCALC> tBuf;
    pipe.InitBuffer(tBuf, halfD * sizeof(half));
#endif
    LocalTensor<half> qL = qBuf.Get<half>();
    LocalTensor<half> cL = cosBuf.Get<half>();
    LocalTensor<half> sL = sinBuf.Get<half>();
    LocalTensor<half> yL = yBuf.Get<half>();
#ifdef ROPE_VEC_PATH
    LocalTensor<half> tL = tBuf.Get<half>();
#endif

    GlobalTensor<half> qGm, cosGm, sinGm, yGm;
    qGm.SetGlobalBuffer((__gm__ half*)q, (uint64_t)rows * D);
    cosGm.SetGlobalBuffer((__gm__ half*)cos, (uint64_t)B * Sc * D);
    sinGm.SetGlobalBuffer((__gm__ half*)sin, (uint64_t)B * Sc * D);
    yGm.SetGlobalBuffer((__gm__ half*)y, (uint64_t)rows * D);

    for (uint32_t r = rStart; r < rEnd; ++r) {
        const uint32_t b = r / rowsPerBatch;
        const uint32_t rem = r - b * rowsPerBatch;
        const uint32_t s = rem % S;
        const uint32_t sCos = (Sc == 1) ? 0 : s;
        const uint64_t qOff = (uint64_t)r * D;
        const uint64_t cOff = ((uint64_t)b * Sc + sCos) * D;

        DataCopy(qL, qGm[qOff], D);
        DataCopy(cL, cosGm[cOff], D);
        DataCopy(sL, sinGm[cOff], D);
        PipeBarrier<PIPE_ALL>();
#ifdef ROPE_VEC_PATH
        LocalTensor<half> qLo = qL[0];
        LocalTensor<half> qHi = qL[halfD];
        LocalTensor<half> cLo = cL[0];
        LocalTensor<half> cHi = cL[halfD];
        LocalTensor<half> sLo = sL[0];
        LocalTensor<half> sHi = sL[halfD];
        LocalTensor<half> yLo = yL[0];
        LocalTensor<half> yHi = yL[halfD];
        Mul(yLo, qLo, cLo, halfD);       // q_lo * cos_lo
        Mul(tL, qHi, sLo, halfD);        // q_hi * sin_lo
        PipeBarrier<PIPE_V>();
        Sub(yLo, yLo, tL, halfD);        // y_lo = q_lo*cos_lo - q_hi*sin_lo
        PipeBarrier<PIPE_V>();
        Mul(yHi, qHi, cHi, halfD);       // q_hi * cos_hi
        Mul(tL, qLo, sHi, halfD);        // q_lo * sin_hi
        PipeBarrier<PIPE_V>();
        Add(yHi, yHi, tL, halfD);        // y_hi = q_hi*cos_hi + q_lo*sin_hi
#else
        for (uint32_t j = 0; j < halfD; ++j) {
            const half qa = qL.GetValue(j);
            const half qb = qL.GetValue(j + halfD);
            const half ca = cL.GetValue(j);
            const half cb = cL.GetValue(j + halfD);
            const half sa = sL.GetValue(j);
            const half sb = sL.GetValue(j + halfD);
            const float o0 = (float)qa * (float)ca - (float)qb * (float)sa;
            const float o1 = (float)qb * (float)cb + (float)qa * (float)sb;
            yL.SetValue(j, (half)o0);
            yL.SetValue(j + halfD, (half)o1);
        }
#endif
        PipeBarrier<PIPE_ALL>();
        DataCopy(yGm[qOff], yL, D);
        PipeBarrier<PIPE_ALL>();
    }
}
