# qafangte-cann-kb — CANN 社区技术知识库（RAG 适配）

> 与主项目 **同 schema** 的技术知识库，用来验证 RAG 栈可跨领域复用（方特文旅 → 昇腾 CANN），并为 CANN 社区提供可审计的 310B 知识底座。
> 语料只收：**CANN 官方/社区公开链接** + **本项目 310B 真机实测（2026-12-19/20）**；每条带 `source_url`、`evidence_quote`、`effective_date`。

## 1. 文件

| 文件 | 说明 |
|---|---|
| `corpus.jsonl` | 19 chunks，schema 严格通过 `common.schema.validate_chunk`（与方特主库一致） |
| `make_corpus.py` | 语料生成脚本（可审计、可复现） |
| `eval_questions.json` | 16 道域内 + 4 道越界（OOD）问题 |
| `eval_results.json` | 本次评测完整结果（top1/top5/拒答/置信度） |
| `cann_policy.py` | CANN 领域 answer policy（`RAG_DOMAIN=cann` 时启用；不改方特主库） |
| `eval_cann_kb.py` | 评测脚本（在主项目里运行；复用 Retriever + RagFacade） |

## 2. 结果（真机/离线，2026-12-20）

| 指标 | 结果 |
|---|---|
| 域内检索 hit@1 | **16/16** |
| 域内检索 hit@5 | **16/16** |
| 域内可答（refused=0） | **16/16** |
| 越界拒答（OOD） | **4/4** |
| 索引/语料 | 19 chunks；BM25 + bge-small 混合；`RAG_DOMAIN=cann` |

- 越界问题：`郑州方特门票多少钱？`（含“方特/门票”但无 CANN 领域词）、`今天天气怎么样？`、`红烧肉怎么做？`、`世界杯冠军是谁？`。
- 关键修复：原方特 policy 的领域词/越界判断全为方特写死，CANN 问题会被判 `R7` 越界全部拒答。新增 `rag/cann_policy.py`（`CANN_HINT_RE` 领域判定、越界拒答、引用、技术 system prompt、rel/confidence 公式）后，域内可答 16/16，越界仍 4/4 拒答；默认（不设 `RAG_DOMAIN`）方特主库回归正常（mode=rag、1739 chunks、热点/天气拒答不变）。
- **OOD top1 分数不具备可分性**（如“郑州方特门票多少钱”top1=1.0，因为命中含“郑州方特”的 0.5B 性能 chunk）。因此 CANN 域的拒答不能只靠检索分数，必须结合领域词/越界判定；这是本适配的关键负结果。

## 3. 构建与评测

```bash
cd proj
python -m rag.build_index --corpus community/qafangte-cann-kb/corpus.jsonl --out data/cann_kb_index --quiet
python scripts/cann_kb_eval.py            # 默认 RAG_DOMAIN=cann；结果写 data/cann_kb_eval.json
# 可选：把结果复制为 eval_results.json
```

## 4. 接入现有 RAG / app

```bash
# 用 CANN 知识库 + CANN policy 启动应用（方特主库不受影响：不设 RAG_DOMAIN 即原行为）
RAG_DOMAIN=cann \
CORPUS_PATH=community/qafangte-cann-kb/corpus.jsonl \
INDEX_DIR=data/cann_kb_index \
LLM_BASE_URL=http://127.0.0.1:18080/v1 \
python -m app.main --backend openai_compat --port 8000
# 或（OM 服务由 start.py 自动拉起）
OM_TOKENIZER=... OM_PREFILL_OMS=... OM_DECODE_OM=... python bin/start.py --backend om
```

- 适配点：`rag/policy.py` 的 `build_messages` 顶部按 `RAG_DOMAIN=cann` 委托给 `rag/cann_policy.py`；`RagFacade(index_dir, corpus_path)`/环境变量 `CORPUS_PATH`、`INDEX_DIR` 无需改动即可切换知识库。
- 与 OM 服务联调：CANN policy 的 messages 为 `[system, user]`，user 为 `【检索资料】…【问题】…`，由 `om_server.py` 精确构造 S=256/512/1024 的 ChatML prompt 并生成；引用与拒答由 `meta` 驱动（待板子重启后做 `/qa` 真机 e2e）。

## 5. 局限与后续

- 19 chunks 是“首批精选”，不是 CANN 全量文档；后续可接入 GitCode `cann/community`、`cann/cann-ops-competitions`、昇腾文档的公开页面（保持 `source_url/evidence_quote`）。
- OOD 判定目前是领域词规则 + 历史上下文；更通用的方案是训练/规则结合的分类器或 NLI 拒答（后续工作）。
- CANN policy 的 confidence/label 是工程近似，非官方标准；主项目方特 policy 的阈值/话术保持原样。
- 本包所有实测为 310B4 + CANN 9.1.0；其他 SoC（A2/A3/950）未验证。

## 6. 来源与许可

- 社区/官方链接：<https://gitcode.com/cann/community>、<https://gitcode.com/cann/cann-ops-competitions>、<https://www.hiascend.com/cann/contrib-guide>
- 真机数据来源：本项目 `docs/ONBOARD_SERVING_FINDINGS.md`、`community/qafangte-cann-ops/docs/benchmarks.md`
- 许可：MIT（语料中引用的官方页面内容版权归华为/原作者；本包只做事实性摘要并附来源链接）。
