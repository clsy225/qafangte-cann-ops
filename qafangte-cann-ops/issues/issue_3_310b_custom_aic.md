# [310B] 自定义 AIC/MIX kernel 被拒；但内置 int8 MatMulV2 可用（更正版）

**环境**：Ascend 310B4（OrangePi AIpro 8T，1 Cube + 1 Vector，8GB）、CANN 9.1.0、ATC 9.1.0。

## 现象 1（仍成立）：自定义 Cube kernel 无法编译
- `KERNEL_TYPE_AIC_ONLY`、`KERNEL_TYPE_AICORE`、`KERNEL_TYPE_MIX_AIC_1_1` 均报 `current kernel type: ... is not support in current core version`；
- ATC 工具链源码 `is_v220()` 只含 910B/910_93、`is_c310()` 只含 950/350；Ascend/samples 的 Cube 样例 `VERSION_LIST` 仅 310P/910B；Mmad 9.1 新 API 文档 310B Not supported。
- 复现：`experiments/custom_ops/cube_probe_310b/`（BOM 已清，见 `docs/NPU_CORE_AND_TOPS_310B4.md` §5–§8）。

## 更正（重要）：内置 int8 MatMulV2 可用，8 TOPS 可达
- 此前根据 `kernel/ascend310b/ops_legacy/mat_mul/` 只有 FP16 kernel，误判“310B 无 int8 MatMul / 8 TOPS 不可用”；**实测推翻**：
  - ONNX `MatMul`（int8×int8→int32）经 ATC 编译为内置 `MatMulV2` int8（Cube）；`MatMulInteger`/`QLinearMatMul` 无插件（E13010）。
  - 1×64×64 / 64×2048×2048 输出与参考逐位一致；64×2048×2048 execute ≈1ms（峰值 8 TOPS 档）。
  - 1.5B W8A8+RMS：decode 0.437s、prefill(64) 0.97s、cos vs ORT 0.9828/0.9930（OM 1.9/2.0GB）。
  - 3B 混合：lm_head+o+qkv W8A8 Cube + 其余 W4 v2 → decode 3.882s、cos 0.9281、OM 2.567GB。
- 复现：`docs/310B_ONBOARD_RESULTS.md` §15–§22；`scripts/w8a8_quantize.py`、`scripts/hybrid_lmhead_w8a8.py`、`proj/wsl_atc_*.sh`。
- 建议：官方文档明确“310B 是否支持自定义 AIC；内置 int8 MatMul 是否受支持及峰值口径”，避免用户误判 8 TOPS 不可用。