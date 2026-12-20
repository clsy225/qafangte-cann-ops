# 可提交的 Issue 清单（Ascend 310B4 / OrangePi AIpro 8T / CANN 9.1.0）

| 文件 | 标题 | 状态 | 证据 |
|---|---|---|---|
| `../../ISSUE_PR_DRAFT.md` Issue 1 | 310B 缺 W8A16/W4A16 GEMV 与融合算子（W8/W4/RMS/RoPE/SiLU 自研补齐） | 草稿 | `docs/310B_ONBOARD_RESULTS.md` §15–§16、`experiments/custom_ops/` |
| `issue_3_310b_custom_aic.md` | 自定义 AIC/MIX kernel 在 310B 被拒；但内置 int8 MatMulV2 可用（更正版） | **可提交（已更正）** | `docs/NPU_CORE_AND_TOPS_310B4.md` §7–§9 |
| `issue_4_310b_int8_vector_ops.md` | 310B 8-bit 向量算子异常：ShiftRight 输出 0、Cast(half↔int32) 错误、Duplicate<int8> 不支持 | **可提交** | `docs/W4_VECTORIZATION_DESIGN.md` §5–§6、`w4a16_gemv_310b` format=2 dump |

提交前：把对应 docs 段落作为附件/引用；Issue 3 必须使用本目录的“更正版”（原草稿的“无 int8 MatMul/8 TOPS 不可用”已作废）；Issue 4 附 workaround（W4 v2 已上板验证，3B 192.5s→5.035s，logits 与标量版逐位一致）。