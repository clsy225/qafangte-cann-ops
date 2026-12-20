# CANN / Ascend 社区 issue 草稿

> 状态：**草稿（GitHub issue 已/待提交；GitCode CANN 社区需登录后按同一文本提交）**。
> GitHub 目标：`Ascend/samples`（CANN/Ascend 官方 GitHub 镜像，有真实技术 issue）；GitCode 目标：`cann/community`（CANN 社区 issue 指南：不确定归属时提交到 community 仓库，附 310B 证据与链接）。
> 公开作品仓库：<https://github.com/clsy225/qafangte-cann-ops>（MIT）。

## 建议标题
`[Ascend310B][CANN 9.1] 5 custom LLM ops (W8/W4/RMSNorm/RoPE/SiLU) + 310B serving findings + CANN community KB`

## 正文（GitHub / GitCode 通用）

### 背景

我们在 OrangePi AIpro 8T（**Ascend 310B4**：1 Cube + 1 Vector，8 TOPS INT8，8GB 统一内存）上用 **CANN 9.1.0 社区版** 做 Qwen2.5 端侧 RAG 问答。把 310B 的 LLM 推理经验整理成公开包（MIT）：<https://github.com/clsy225/qafangte-cann-ops>，希望：
1. 把 310B 缺失/有问题的 LLM 关键算子与修复反馈给 CANN 社区；
2. 判断是否适合作为 `samples` / `cann-ops-*` 的 310B 参考实现或测试基线；
3. 如方向合适，可按维护者意见整理成 PR。

### 我们遇到的问题（可复现）

1. **ATC fp16 分解 RMSNorm 数值错误**：同一 Qwen2.5-0.5B ONNX，`atc --framework=5 --soc_version=Ascend310B1 --precision_mode_v2=fp16` 后，板端 logits vs ORT CPU **cos=0.52475**、top1 不一致；将 norm 链替换为自研 `RmsNormCustom` 后 **cos=0.99969**；`--precision_mode_v2=origin` 不修复。
2. **310B 官方 ops 缺少 INT8/INT4 GEMV、融合 RMSNorm、RoPE**：Qwen2.5 的 RMSNorm/RoPE 退化为小算子；自研 5 个算子（W8A16GemvCustom、W4A16GemvCustom、RmsNormCustom、RopeCustom、SiLUMulCustom）已 ATC 通过并上板验证（W8 0.5B cos 0.958 / 1.5B 0.932；RoPE max_abs_err=0；W4 隔离 m1 0.00220 / m16 0.00391）。
3. **自定义 AIC/AICORE/MIX kernel 在 310B 被 ATC 拒绝**（`is_v220/is_c310` 不含 310B）；自定义算子只能走 AIV。
4. **8 TOPS 可用但缺少文档指引**：ONNX int8 权重/激活的 `MatMul` 会映射到内置 `MatMulV2` int8（Cube），大形状 ≈1ms 且逐位一致；`MatMulInteger/QLinearMatMul` 仍 E13010。推荐在 310B 文档中说明这条路线。
5. **W8A8 量化链编译坑**：基础镜像 `ascendai/cann:9.1.0-310p` 是 310P opp，直接编译 310B 图报 `TransData/Muls` 无引擎；需安装 310B ops 包（`ascend-cann-310b-ops-9.1.0-0.conda`）生成 `cann310b` 镜像；另 fp32 图的 W8A8 量化链 `Div(amax,127)` 被降为 `Muls` 后无 fp32 引擎，需 fp16 量化链（`--chain-fp16`）。
6. **8GB 部署约束**：1.5B W8A8 单模型 prefill VmHWM 5.01GB / decode 5.13GB；双模型同驻 **OOM**；0.5B W8A8 官方算子 OM（prefill S=256/512/1024 + decode，共约 3GB）可在线：prefill S=512 **1.284s**、decode **0.136s/token（≈7.3 tok/s）**。
7. **OM 自包含**：板端未安装 custom opp（`opp/vendors/customize` 不存在）时，含自定义算子的 OM 仍可加载/执行；但编译仍需 310B ops + custom opp 镜像（需确认这一行为与许可/分发政策）。

### 我们提供的材料（MIT）

- 5 个算子源码/msopgen 工程/ONNX 插件/合并安装包/板端测试：<https://github.com/clsy225/qafangte-cann-ops/tree/main/qafangte-cann-ops>
- 真机基准与负结果：`qafangte-cann-ops/docs/benchmarks.md`
- 4 个 issue 草稿：`qafangte-cann-ops/issues/`
- **CANN 社区技术知识库**：19 chunks（官方链接+真机数据，带来源/证据），BM25+bge-small 混合检索；16 题域内 hit@1 16/16、全部可答，4 题越界拒答 4/4：`qafangte-cann-kb/`
- 与 2026 社区任务的对应：`split_qkv_rmsnorm_mrope`、`RoPE优化`、`MatMul INT8 量化`、`低比特量化算法开发` 等（见 `qafangte-cann-ops/docs/cann-community-mapping.md`）。

### 希望得到的反馈

1. 这些 310B ops 是否有机会进入 `Ascend/samples` 或 `cann-ops-*`（或作为 310B 示例/参考实现）？需要按什么目录/许可/测试规范整理？
2. 310B 上 `MatMulInteger/QLinearMatMul` 不支持、需走 `MatMul`+量化链的结论，是否可补进文档？
3. 自定义 AIC/MIX kernel 在 310B 被拒、需走 AIV，是否符合预期？
4. CANN 社区任务（A2/A3/950）是否欢迎 310B 的参考实现与基准作为补充？

### 环境

OrangePi AIpro 8T（Ascend 310B4，8GB），CANN 9.1.0（310B ops），ATC `--soc_version=Ascend310B1 --precision_mode_v2=fp16`；x86_64 WSL 编译、aarch64 板端 ACL 运行；Qwen2.5-0.5B/1.5B/3B。

---

## 提交记录

- **GitHub `Ascend/samples` #24（已提交 2026-12-20）**：<https://github.com/Ascend/samples/issues/24>
- 公开作品仓库：<https://github.com/clsy225/qafangte-cann-ops>
- GitCode `cann/community`（待提交，需登录后按 `cann/community/contributor/issue-operation.md` 提交；可直接复用上面的正文）
- 说明：GitHub 上的 `Ascend/samples` 是官方镜像（更新较慢），真正的 CANN 社区在 GitCode `cann/`；issue 正文已注明希望维护者路由到合适 SIG/仓库，并附 GitCode 贡献指南链接。
