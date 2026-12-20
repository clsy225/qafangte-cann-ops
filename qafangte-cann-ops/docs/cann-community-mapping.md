# 与 CANN 社区的对齐与贡献路径

> 社区入口（2026-12 查证）：
> - 贡献路径：<https://www.hiascend.com/cann/contrib-guide>
> - 治理/贡献流程：<https://gitcode.com/cann/community>（`contributor/issue-operation.md`、`contributor/gitcode-workflow.md`、`contributor/code-of-conduct.md`）
> - 社区任务书：<https://gitcode.com/cann/cann-ops-competitions>（任务目录 `04_tasks/01_community-task-2026/`；任务发放页 <https://gitcode.com/org/cann/discussions/22>）
> - GitHub 镜像/历史仓库：`Ascend/cann_op_contrib`、`Ascend/samples`、`Ascend/cann-container-image`

## 1. 我们的适配点

### 1.1 模型算子（本目录 `ops/`）
- 310B4 上缺失/有问题的 LLM 关键 ops：INT8/INT4 GEMV、融合 RMSNorm、RoPE、SiLU·Mul；
- 5 个 Ascend C 自定义算子（AIV）已 ATC 通过并完成板端数值验证（见 `docs/benchmarks.md`）；
- **不是**只写文档：提供源码、msopgen 工程、ONNX parser、合并安装包、板端测试脚本与负结果。

### 1.2 与 2026 社区任务方向的对应（可作 310B 参考实现/基线）
| 社区任务（任务书） | 我们的对应工作 |
|---|---|
| 2026-09 `split_qkv_rmsnorm_mrope` | `RmsNormCustom` + `RopeCustom`（310B AIV 融合/单算子实现；KV 布局与 prefill 语义已验证） |
| 2026-09 `kv_cache_turbo_quant`、`turbo_quant_attention_score` | W8/W4 GEMV + KV fp32/fp16 语义与 0.5B/1.5B/3B 实测（可作量化 attention 的 310B 基线） |
| 2026-10 `RoPE优化`、`daVinci-MagiHuman RoPE优化` | `RopeCustom`：max_abs_err=0；支持 GQA 广播形态（`q[B,H,S,D]`、`cos/sin[B,1,Sc,D]`）；310B 实测 |
| 2026-10 `Wan2.2-I2V MatMul INT8 量化`、`daVinci-MagiHuman MatMul INT8 量化` | 内置 int8 `MatMul`→`MatMulV2`（Cube）实测 8 TOPS 可用；W8A8 图/量化链/编译坑（fp32 Muls、`--chain-fp16`） |
| 2026-07 `低比特量化算法开发` | W4A16（group128/64/32、v2 半对打包+向量解包）、SmoothQuant 校准（16-token、α=0.4）、3B g32 cos 0.9644 / 1.5B g32 cos 0.9709 |
| 2026-10 `ops-nn/ops-math 算子 onnx 适配` | 我们的 `w8a8_quantize --chain-fp16`、`export_qwen_onnx.py`、ONNX 插件（`OriginOpType`）经验 |

> 注意：社区任务多面向 A2/A3/950 等 SoC；我们是 **Ascend 310B4** 的独立参考实现与真机数据，不声称已在其他 SoC 验证。

### 1.3 RAG 知识库（`../qafangte-cann-kb/`）
- 把“310B4 + CANN 9.1 + LLM 在线推理”的实测知识做成与主项目同 schema 的语料，接入同一套 BM25+bge-small 混合检索/拒答/评测管线；
- 目的：既能作为 CANN 社区问答/示例的知识底座，也证明 RAG 栈可跨领域（方特文旅 → CANN 技术）复用；
- 语料只收**我们的真机实测 + 官方公开链接**，每 chunk 带 `source_url/evidence_quote/effective_date`，可审计。

## 2. 建议的贡献步骤（GitCode CANN 社区）
1. 阅读贡献指南与 `cann/community` 的 issue 流程，确认目标仓库（`cann/ops-*` 或 `cann/samples`/`cann-learning-hub`）。
2. 在目标仓库开 issue：标题建议 `[Ascend310B][CANN9.1] 5 custom LLM ops (W8/W4/RMS/RoPE/SiLU) + 310B LLM serving findings`，正文引用本包与真机数据，说明：
   - 310B 官方 ops 缺失/数值问题（RMSNorm fp16、INT8/INT4 GEMV、RoPE）；
   - 自定义 AIC/MIX kernel 在 310B 被拒（`is_v220/is_c310` 不含 310B）；
   - OM 自包含（现场无 custom opp 亦可运行）与 8GB 双模型 OOM 等部署约束；
   - 可提供 MIT 许可的源码/安装包/测试脚本。
3. 按维护者意见提 PR（把 `ops/` 整理进对应仓库的 `examples/` 或 `ops/` 目录，保留 SPDX 头与测试）。
4. 若社区用 GitCode，需 fork `cann/cann-ops-competitions`/目标仓库并走 `gitcode-workflow.md`；本包可直接作为 PR 描述附件/链接。
5. 保留证据：issue 链接、PR 链接、CI/讨论截图、合并记录。

## 3. 已准备的提交材料
- `README.md`（本包总览 + 复现 + 负结果）
- `docs/benchmarks.md`（真机数据）
- `issues/`（4 个 issue 草稿，已按最新实测修正 8 TOPS 结论；提交前按目标仓库模板调整）
- 公开仓库：<https://github.com/clsy225/qafangte-cann-ops>（如已推送）

## 4. 合规/许可
- 本包为团队原创代码（自定义算子、测试脚本、文档）；依赖的 CANN/Ascend C 头文件与工具链遵循华为许可；
- 采用 MIT 许可，便于社区仓库引用/合并（如目标仓库要求 Apache-2.0，可由作者在 PR 中调整）。
