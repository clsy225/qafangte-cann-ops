# qafangte-cann-ops — Ascend 310B LLM 算子集 + CANN 社区知识库

> 第十一届集创赛「华强×昇腾」方特文旅知识助手项目的 **CANN 社区适配** 产出：
> 把 310B4 端侧 LLM 推理中缺失/有问题的算子、量化与部署经验，以及一套可复用的 CANN 技术知识库，整理成 MIT 许可的公开贡献包。
>
> 平台：**Ascend 310B4（OrangePi AIpro 8T，8 TOPS INT8，8GB）**，CANN 9.1.0 社区版。

## 目录

| 路径 | 内容 |
|---|---|
| [`qafangte-cann-ops/`](qafangte-cann-ops/) | 5 个自研 Ascend C 算子（W8A16 GEMV / W4A16 GEMV / RMSNorm / RoPE / SiLU·Mul）+ 合并安装包 + 真机基准 + 4 个 issue 草稿 |
| [`qafangte-cann-kb/`](qafangte-cann-kb/) | CANN 社区技术知识库（19 chunks，与主项目同 schema，带来源/证据）+ 16 题域内 + 4 题越界检索/拒答评测（hit@1 16/16、越界拒答 4/4） |
| [`CANN_COMMUNITY_ISSUE.md`](CANN_COMMUNITY_ISSUE.md) | 提交给 CANN / Ascend 社区的 issue 草稿（GitHub/GitCode） |

## 亮点（全部真机实测）

- **8 TOPS 可用**：ONNX int8 MatMul → 内置 `MatMulV2` int8（Cube）；大形状 ≈1ms、逐位一致；但自定义 AIC/AICORE/MIX kernel 在 310B 被 ATC 拒绝，因此自研算子走 AIV。
- **5 个自研算子**：RmsNormCustom 修复 ATC fp16 分解 RMSNorm 数值 bug（cos 0.52475 → **0.99969**）；W8A16 修复 fp16 部分和溢出（0.5B cos 0.958 / 1.5B 0.932）；W4A16 + SmoothQuant + group32 让 3B 达 **cos 0.9644 / 10.064s**；RoPE max_abs_err=0。
- **OM 自包含**：板端未安装 custom opp 时，含自定义算子的 OM 仍可加载/运行（但编译需 310B ops 镜像）。
- **0.5B W8A8 在线服务（无 custom opp）**：prefill S=512 **1.284s**、decode **0.136s/token（≈7.3 tok/s）**；ChatML 生成正确回答。
- **8GB 硬约束**：1.5B prefill 单模型 VmHWM **5.01GB**、decode 5.13GB，双模型同驻 **OOM**；因此 0.5B 在线、1.5B/3B 离线。
- **CANN 知识库**：19 chunks（官方链接 + 真机数据）；BM25+bge-small 混合检索；16 题域内全命中、全部可答；4 题越界全部拒答。

## 复现入口

- 算子：见 [`qafangte-cann-ops/README.md`](qafangte-cann-ops/README.md)（310B ops 镜像、msopgen 构建、安装包、板端测试）。
- 知识库：见 [`qafangte-cann-kb/README.md`](qafangte-cann-kb/README.md)（`python -m rag.build_index` + `eval_cann_kb.py`；`RAG_DOMAIN=cann` 接入现有 RAG）。

## 社区适配

依据 CANN 社区 issue 指南（[`cann/community/contributor/issue-operation.md`](https://gitcode.com/cann/community/blob/master/contributor/issue-operation.md)）：不确定归属时可提交到 `cann/community`。本包聚焦：
- 2026-09 任务 `split_qkv_rmsnorm_mrope`、`kv_cache_turbo_quant`、`turbo_quant_attention_score`
- 2026-10 任务 `RoPE优化`、`MatMul INT8 量化`
- 2026-07 任务 `低比特量化算法开发`
- 310B4 端侧 LLM 算子在 CANN 9.1 上的缺失/数值问题

详见 [`qafangte-cann-ops/docs/cann-community-mapping.md`](qafangte-cann-ops/docs/cann-community-mapping.md)。

## 许可

MIT（见 [`LICENSE`](LICENSE)）；各算子目录的原始版权/许可声明同样适用。

## 致谢

华为昇腾 CANN 社区（310B ops 包、ATC、Ascend C 文档）、GitCode CANN 社区与昇腾社区贡献指南；本包为团队原创，数据均为 OrangePi AIpro 8T 真机实测。
