# 310B4 真机基准（2026-12-19/20）

环境：OrangePi AIpro 8T（Ascend 310B4，1 Cube + 1 Vector，8 TOPS INT8，7.4GiB RAM），CANN 9.1.0（310B ops），ATC `--soc_version=Ascend310B1 --precision_mode_v2=fp16`，板端 ACL；编译 x86_64 WSL，运行 aarch64 板端。所有数字为真机实测；cos 为对 ORT CPU 参考 logits 的余弦相似度。

## 1. 自定义算子（AIV/VectorCore）

| 算子 | 测试 | 结果 |
|---|---|---|
| RmsNormCustom | 0.5B 整图 vs ORT | **cos 0.99969**；原分解 fp16 基线 **0.52475**（数值 bug） |
| W8A16GemvCustom | 0.5B / 1.5B 整图 | cos **0.958 / 0.932**（修复 fp16 部分和溢出：激活 1/256 预缩放） |
| W4A16GemvCustom | 隔离 kernel m1 / m16 | max_abs_err **0.00220 / 0.00391**（PASS） |
| RopeCustom | 3 case（np/custom/ref） | custom vs numpy **max_abs_err=0**；vs ref ≤1 ULP；ATC 6 图通过 |
| SiLUMulCustom | ATC/集成 | ATC ✅ |

## 2. 1.5B W8A8（离线质量/创新证据；8GB 不能双驻留）

| 项 | 值 |
|---|---|
| decode（单步 execute） | **0.437s**（cos 0.9828；OM 1.9GB） |
| prefill S=64 | **0.97s**（真实 prompt cos 0.9930；OM 2.02GB） |
| prefill 单模型内存（S=64） | load 91.2s；execute 0.613s；RSS 3.19GB；**VmHWM 5.01GB** |
| decode 单模型内存 | load 54.8s；execute 0.245s；RSS 3.28GB；**VmHWM 5.13GB** |
| prefill+decode 双模型同驻 | **OOM**（停 lightdm/清缓存后仍 OOM） |

## 3. 0.5B（在线服务）

| 方案 | prefill | decode | 备注 |
|---|---:|---:|---|
| W8+RMS（旧） | S=64 0.376s | 0.665–0.709s/token | 自定义 RMS/W8 |
| **W8A8 官方算子**（当前） | **S=256/512/1024** | **0.136s/token（≈7.3 tok/s）** | 无 custom opp；OM 741–743MB/740MB |
| W8A8 S=512 真机 | prefill **1.284s**；首 token（TTFT）≈2.0s（含服务开销） | 0.118–0.137s/token | ChatML 生成“郑州方特欢乐世界位于郑州市区以东，距郑州东站约三十公里，自驾可走郑开” |

- W8A8 编译：`export_qwen_onnx.py --weights-dtype fp16` → `w8a8_quantize.py --chain-fp16` → ATC（`cann310b:9.1.0`，56–62s/个）。
- 负结果：无 ChatML 纯文本 prompt → 复读资料 / “答：答：答”；pad 到 S 冒充短 prompt → prefill logits vs ORT cos 0.591；短 RAG prompt 被重复 filler 填充 → 0.5B 复读。

## 4. 3B（离线质量/研究）

| 方案 | decode | cos | OM |
|---|---:|---:|---:|
| 纯 W4 v2 g128 | 5.035s | — | 2.4GB |
| hybrid g128（lm_head+o+qkv W8A8 Cube，73 节点） | **3.882s** | 0.9281 | 2.567GB |
| 纯 W4 v2 g32 | 12.773s | **0.965323** | 2.403GB |
| g32 + lm_head（73 节点） | 11.488s | 0.964671 | 2.535GB |
| g32 + lm_head+o+qkv（73 节点） | 10.064s | 0.964417 | 2.681GB |
| 容量上限：g32 + lm_head+o+qkv+down（109 节点） | load 失败 | — | 3.033GB 超 8GB 可加载上限 |

- 3B prefill(64)：纯 W4 301.6s；hybrid lm_head+o+qkv 231.7s；3B 实时不可达（8GB 限制），仅离线质量证据。
- W4 质量关键：16-token 校准、α=0.4、group32；sim：g128 0.9328 / g64 0.9496 / g32 0.9689。

## 5. 关键负结果（保留）

- 自定义 AIC/AICORE/MIX kernel 在 310B 被 ATC 拒绝（`is_v220/is_c310` 不含 310B）；自定义算子只能 AIV。
- ATC fp16 分解 RMSNorm 数值错误；`--precision_mode_v2=origin` 也不修。
- 8 TOPS 经内置 int8 MatMulV2 可达（ONNX int8 MatMul → 内置 MatMulV2 int8；大形状 ~1ms 逐位一致）；`MatMulInteger/QLinearMatMul` 仍 E13010。
- 1.5B 双模型 OOM；SD 卡高区不可靠（与 CANN 无关，详见主仓库 `docs/ONBOARD_SERVING_FINDINGS.md`）。
