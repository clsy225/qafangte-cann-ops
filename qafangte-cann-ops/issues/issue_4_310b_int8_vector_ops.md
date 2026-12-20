# [310B] Ascend C 向量算子行为异常：ShiftRight(uint8/int8) 输出 0、Cast(half↔int32) 结果错误、Duplicate<int8> 不支持

**环境**：Ascend 310B4（OrangePi AIpro 8T）、CANN 9.1.0、自定义 AIV 算子（msopgen/AIV，kernel JSON coreType=VectorCore）。

## 现象（微内核 dump，format=2，板上实测）
1. `ShiftRight(dst, src_uint8, (uint8_t)4, count)` 结果全 0（不是右移）；`ShiftRight(int8)` 同样不可用。
2. `Cast(half→int32, CAST_TRUNC)` 再 `Cast(int32→half)` 往返：结果 [-0.35, -124.75, 4.4, 2322, …]，与输入 78,204,64,… 完全不对应。
3. `Duplicate<int8_t>(dst, (int8_t)0x0F, count)` 编译失败（不支持 signed char）。
4. 正常：`Cast(uint8→half)`（78,204,64,… 原样）、`Cast(int8→half)`、`Cast(half→int8, CAST_TRUNC)`、`Muls/Sub/Add`、`ReduceMax/Round/Clip`。

## Workaround（已在 W4A16 v2 上板验证，logits 与标量版逐位一致）
- 提取 nibble：`Cast(uint8→half)` → `Muls(1/16)` → `Cast(half→int8, CAST_TRUNC)` → `Cast(int8→half)` 得 high；`low = wpH - 16*high`；避开 `ShiftRight/And/Duplicate<int8>/Cast(half↔int32)`。
- 3B SQ-W4 decode：192.5s → **5.035s**（38×），cos 1.0 vs 标量版。
- 复现：`experiments/custom_ops/w4a16_gemv_310b/op_kernel/w4_a16_gemv_custom.cpp`（FMT==2 调试分支）；`docs/W4_VECTORIZATION_DESIGN.md` §5–§6。

## 期望
修复 310B 上 `ShiftRight` 8-bit 语义与 `Cast(half↔int32)`；或在文档明确这些 API 在 310B 的支持情况。