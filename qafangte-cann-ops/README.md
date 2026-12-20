# qafangte-cann-ops — Ascend 310B LLM 算子集（CANN 社区贡献包）

> 目标平台：**Ascend 310B4（OrangePi AIpro 8T，1 Cube + 1 Vector，8 TOPS INT8，8GB 统一内存）**
> 工具链：CANN 9.1.0 社区版；ATC `--soc_version=Ascend310B1 --precision_mode_v2=fp16`；WSL x86_64 编译、aarch64 板端运行。
> 来源：第十一届集创赛「华强×昇腾」方特文旅知识助手项目的 310B 端侧推理优化；**真机实测数据与负结果**均保留。
> 许可：MIT（见 `LICENSE`）。欢迎 CANN 社区维护者/同学复用、改进、合并进 310B LLM 示例或 `cann-ops-*` 工程。

## 1. 为什么做这 5 个算子

CANN 9.1.0 在 310B 上的官方 ops 缺少 LLM decode 关键能力，直接把 Qwen2.5 ONNX 转 OM 会得到错误或很慢的结果：

1. **没有 INT8/INT4 权重 GEMV、融合 RMSNorm、RoPE**（Qwen2.5 的 RMSNorm/RoPE 退化为一串小算子）。
2. **ATC fp16 对分解 RMSNorm 数值错误**：0.5B 基线 OM vs ORT CPU **cos=0.52475**（top1 不一致）；替换成单个 `RmsNormCustom` 后 **cos=0.99969**。
3. **W8A16 GEMV fp16 部分和溢出**：深层 down_proj 激活离群值导致整图 cos≈0.60；按 1/256 预缩放修复后 0.5B **cos 0.958**、1.5B **cos 0.932**。
4. **W4 量化误差**（非 kernel 问题）：3B 纯 W4 group128 vs ORT **cos 0.596**；SmoothQuant（8/16-token 校准，α=0.4）不改 kernel 显著恢复质量；再结合 W4 v2 半对打包 + 向量解包、group32，3B 达 **cos 0.9644**。
5. **8 TOPS 可用**：ONNX `MatMul`（int8 权重/激活）→ 内置 `MatMulV2` int8（Cube），大形状 ≈1ms、逐位一致；但**自定义 AIC/AICORE/MIX kernel 在 310B 被 ATC 拒绝**（`is_v220/is_c310` 不含 310B），所以自定义算子走 AIV/VectorCore。

## 2. 算子一览（`ops/`）

| 算子 | 作用 | 工程 | 真机结果 |
|---|---|---|---|
| **SiLUMulCustom** | `silu(a)*b` 融合 | `ops/silu_mul_310b/` | ATC ✅；早期集成验证 |
| **W8A16GemvCustom** | per-channel int8 权重 × fp16 激活 GEMV | `ops/w8a16_gemv_310b/` | ATC ✅；kernel 隔离全形状正确；0.5B cos 0.958 / 1.5B cos 0.932（修复 fp16 部分和溢出后） |
| **RmsNormCustom** | 融合 RMSNorm `x*rsqrt(mean(x²)+eps)*w` | `ops/rms_norm_310b/` | ATC ✅；0.5B 融合图 vs ORT **cos 0.99969**（基线 0.525） |
| **RopeCustom** | `rotate_half` 语义 RoPE；`q[B,H,S,D]`、`cos/sin[B,1,Sc,D]` | `ops/rope_310b/` | ATC 6 图 ✅；上板 3 case **max_abs_err=0**（vs numpy），vs ref ≤1 ULP |
| **W4A16GemvCustom** | uint8 打包 INT4（2 权重/字节）+ group128/64/32 fp16 scale；v2 半对打包 + 向量解包 | `ops/w4a16_gemv_310b/` | ATC M1/M16 ✅；m1 **0.00220** / m16 **0.00391**；3B 真实形状隔离正确 |

**安装包**：`dist/`（单算子/合并 `.run`；合并包避免 `libcust_onnx_parsers.so` 互相覆盖）。
**Issue 素材**：`issues/`（4 个 issue 草稿：RMSNorm 数值、缺失算子、自定义 AIC 被拒、W4/INT4 行为；尚未向社区提交，提交时按目标仓库模板调整）。

## 3. 重要工程结论（含负结果）

- **自定义 kernel 随 OM 自包含**：板端 `/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize` 不存在（未安装 custom opp）时，含 `RmsNormCustom` 的 1.5B OM 与 0.5B OM 仍能加载/执行；但**编译**仍需要安装 310B ops + custom opp 的镜像（或合并包）。分赛区现场可只跑 OM，无需安装 custom opp（仍需按赛区规则确认）。
- **310B 基镜像**：`ascendai/cann:9.1.0-310p` 是 310P opp，ATC 对 310B 图会报 `No supported Ops kernel ... TransData`/`Muls` 等；需从华为 conda 镜像安装 `ascend-cann-310b-ops-9.1.0-0.conda`（`https://repo.huaweicloud.com/ascend/repos/conda/linux-64/`）生成 `cann310b` 镜像。
- **W8A8 官方算子路线**：`export_qwen_onnx.py --weights-dtype fp16` → `w8a8_quantize.py --chain-fp16`（避免 310B 基础镜像无 fp32 `Muls` 引擎）→ ATC。0.5B W8A8 prefill/decode **无 custom opp**；真机 S=512 prefill **1.284s**、decode **0.136s/token（≈7.3 tok/s）**（0.5B W8+RMS 旧 decode 0.665s/token）。
- **1.5B 内存**：单模型 prefill `VmHWM 5.01GB`（load 91.2s，execute 0.613s）、decode `VmHWM 5.13GB`（load 54.8s，execute 0.245s）；**prefill+decode 双模型同时驻留 8GB 会 OOM**（停桌面仍 OOM）。因此 8GB 在线服务用 0.5B，1.5B/3B 作离线质量/创新证据。
- **1.5B/3B 离线结果**：1.5B W8A8 decode 0.437s / cos 0.9828（prefill S=64 0.97s / 真实 prompt cos 0.9930）；3B 纯 W4 g32 12.773s / cos 0.965323；3B g32 + lm_head/o/qkv 共 73 个 Cube 节点 10.064s / cos 0.964417（最优质量/速度平衡）；3B hybrid g128 3.882s / cos 0.9281；3B g128 双模型 prefill(64) 231.7s。
- **KV/预填充语义**：导出图的 decode mask 只允许缓存末尾 `p+1`；prefill KV 右对齐写入 2048 缓存；**prefill 长度必须等于 `position_ids`**；用 pad 冒充短 prompt 是负结果（左填充 prefill logits vs ORT **cos 0.591**）。RAG prompt 要精确构造成 S tokens（长资料头尾裁剪、短 prompt 中性填充），或按长度动态选 S=256/512/1024。

## 4. 构建与验证

```bash
# 1) 准备 310B ops 基镜像（见 docs/cann-community-mapping.md）
# 2) 单算子（示例：RoPE）
wsl -d Ubuntu -- bash wsl_rope_build.sh
wsl -d Ubuntu -- bash wsl_rope_install.sh
wsl -d Ubuntu -- bash wsl_rope_atc.sh
# 3) 合并镜像（推荐）
wsl -d Ubuntu -- bash wsl_combined_build_install.sh    # W8+RMS
wsl -d Ubuntu -- bash wsl_w4rms_build_install.sh       # W4+RMS
wsl -d Ubuntu -- bash wsl_w8w4rms_build_install.sh     # W8+W4+RMS
```

- 板端数值脚本：`ops/rope_310b/board_rope_test.py`、`ops/w4a16_gemv_310b/board_w4a16_test.py`（ACL + numpy）。
- 完整测试记录/原始 logits 与 OM 构建脚本见主项目（本包仅放社区可复现的最小子集）；数据表见 `docs/benchmarks.md`。

## 5. 与 CANN 社区任务/规范的对应

- 2026-09 社区任务 `split_qkv_rmsnorm_mrope`、`kv_cache_turbo_quant`、`turbo_quant_attention_score`；
- 2026-10 社区任务 `RoPE优化`、`Wan2.2-I2V MatMul INT8 量化`、`daVinci-MagiHuman RoPE优化`；
- 2026-07 社区任务 `低比特量化算法开发`、`BatchedMatmulSoftmax`；
- 本包是 **Ascend 310B 上的 LLM 算子参考实现 + 真机基准 + 负结果**，可作为上述方向的 310B 样例或测试基线；详见 `docs/cann-community-mapping.md`。
- 社区入口：GitCode `cann/community`（治理/贡献流程）、`cann/cann-ops-competitions`（任务书）、昇腾社区贡献路径 <https://www.hiascend.com/cann/contrib-guide>。

## 6. 限制与后续

- W4A16 早期为标量解包（3B decode 192.5s）；v2 已做半对打包 + 向量解包与 group32/64/128，但仍有优化空间。
- 未做 310B 自定义 AIC/MIX kernel（编译器拒绝）；未做多 batch/连续 batching；未在 A2/A3/950 上验证这些自定义算子（本包专为 310B4）。
- 1.5B 在线服务（prefill+decode 同驻）受 8GB 限制；若需要 1.5B 在线，可研究单 OM 融合 prefill+decode 或更小 workspace/更低比特 prefill。
- 所有数据为 2026-12-20 前真机实测；板端 SD 卡高区损坏与 CANN 无关，未纳入本包。

## 7. 致谢与联系

- 华为昇腾 CANN 社区（310B ops 包、ATC、Ascend C 文档）。
- 项目仓库：<https://github.com/clsy225/qafangte-310b>（竞赛主仓库）；本社区包可独立发布/PR。
