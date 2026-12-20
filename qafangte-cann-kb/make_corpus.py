#!/usr/bin/env python3
"""生成 CANN 社区知识库 corpus.jsonl（与方特主库同 schema，字段严格对齐 common.schema.validate_chunk）。

只收录：CANN 官方/社区公开链接 + 本项目 310B 真机实测（2026-12-19/20）。
运行：python community/qafangte-cann-kb/make_corpus.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATE = "2026-12-20"
FETCHED = "2026-12-20T15:00:00+08:00"
REPO = "https://github.com/clsy225/qafangte-cann-ops"
MAIN = "https://github.com/clsy225/qafangte-310b"

def c(cid, title, content, url, name, tier="P2", doc="faq", quote=None, conf=0.9):
    return {
        "chunk_id": cid,
        "park_id": "cann",
        "park_name": "昇腾 CANN 社区",
        "city": "线上",
        "doc_type": doc,
        "title": title,
        "content": content,
        "source_url": url,
        "source_name": name,
        "source_tier": tier,
        "effective_date": DATE,
        "fetched_at": FETCHED,
        "freshness": "stable",
        "ttl_days": 365,
        "evidence_quote": quote or content[:160],
        "confidence": conf,
        "status": "active",
    }

ITEMS = [
    c("cann-0001", "CANN 社区入口与贡献路径",
      "CANN 社区在 GitCode 的 cann 组织（gitcode.com/cann），治理与贡献流程在 cann/community：contributor/issue-operation.md、contributor/gitcode-workflow.md、contributor/code-of-conduct.md；昇腾社区贡献路径页为 hiascend.com/cann/contrib-guide；社区任务发放页为 gitcode.com/org/cann/discussions/22。",
      "https://www.hiascend.com/cann/contrib-guide", "昇腾社区·CANN 贡献路径", tier="P1", doc="intro",
      quote="CANN 社区在 GitCode 的 cann 组织"),
    c("cann-0002", "CANN 2026 社区任务书（与 LLM 相关方向）",
      "社区任务书位于 gitcode.com/cann/cann-ops-competitions 的 04_tasks/01_community-task-2026/docs/README.md。与 LLM 端侧推理相关的任务包括：2026-09 的 split_qkv_rmsnorm_mrope、kv_cache_turbo_quant、turbo_quant_attention_score；2026-10 的 RoPE优化、Wan2.2-I2V MatMul INT8 量化、daVinci-MagiHuman RoPE优化、ops-nn/ops-math 算子 onnx 适配；2026-07 的低比特量化算法开发、BatchedMatmulSoftmax。",
      "https://gitcode.com/cann/cann-ops-competitions", "GitCode·CANN 社区任务书", tier="P1",
      quote="2026-09 的 split_qkv_rmsnorm_mrope、kv_cache_turbo_quant"),
    c("cann-0003", "Ascend 310B4 硬件与 8 TOPS",
      "本项目的 OrangePi AIpro 8T 使用 Ascend 310B4（1 Cube + 1 Vector 架构），INT8 峰值 8 TOPS，板载 8GB 统一内存，可用 ACL 做离线 OM 推理；CANN 9.1.0 下 ATC 目标为 --soc_version=Ascend310B1，编译在 x86_64 WSL、运行在 aarch64 板端。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2", doc="intro",
      quote="1 Cube + 1 Vector 架构"),
    c("cann-0004", "8 TOPS 可用：ONNX int8 MatMul → 内置 MatMulV2",
      "310B4 的 8 TOPS 可以通过内置 int8 MatMul 使用：ONNX 图中 int8 权重/激活的 MatMul 经 ATC 后映射为内置 MatMulV2 int8（Cube），真机大形状约 1ms 且与参考逐位一致；MatMulInteger/QLinearMatMul 仍报 E13010，需要改写为 MatMul + 量化/反量化链。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2",
      quote="映射为内置 MatMulV2 int8（Cube）"),
    c("cann-0005", "310B 不支持自定义 AIC/AICORE/MIX kernel",
      "在 Ascend 310B4 上，自定义 AIC/AICORE/MIX kernel 会被 ATC 拒绝（编译器 is_v220/is_c310 判断不包含 310B）；因此自研算子应走 AIV/VectorCore。本项目的 5 个自定义算子（W8/W4/RMS/RoPE/SiLU）均为 AIV 实现并通过 ATC。",
      REPO + "/issues", "qafangte-cann-ops·issues", tier="P2",
      quote="自定义 AIC/AICORE/MIX kernel 会被 ATC 拒绝"),
    c("cann-0006", "CANN 9.1 安装 310B ops 包（编译 310B 图必需）",
      "基础镜像 ascendai/cann:9.1.0-310p 只有 310P opp，直接编译 310B 图会报 TransData/Muls 等无引擎；需要从华为 conda 镜像 https://repo.huaweicloud.com/ascend/repos/conda/linux-64/ 下载 ascend-cann-310b-ops-9.1.0-0.conda，安装其中的 Ascend-cann-310b-ops_9.1.0_linux-x86_64.run 到 /usr/local/Ascend 后 commit 成 cann310b:9.1.0 镜像，ATC 才具备 310B ops。",
      REPO + "/blob/main/docs/cann-community-mapping.md", "qafangte-cann-ops·社区映射", tier="P2",
      quote="ascend-cann-310b-ops-9.1.0-0.conda"),
    c("cann-0007", "ATC fp16 分解 RMSNorm 数值错误",
      "CANN 9.1.0 / 310B 上，ATC --precision_mode_v2=fp16 对原始分解 RMSNorm（Pow→ReduceMean→Add→Sqrt→Div→Mul）数值错误：0.5B 基线 OM vs ORT CPU logits cos=0.52475、top1 不一致；把整条 norm 链替换为自研 RmsNormCustom 后 cos=0.99969；--precision_mode_v2=origin 不能修复。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2",
      quote="cos=0.52475"),
    c("cann-0008", "W8A8 量化链 ATC 报 Muls 引擎缺失的解决",
      "0.5B 基础图默认导出 fp32（weights.bin 2.4GB）时，ATC 会报 w8_*_sx/Muls 引擎缺失；改用 export_qwen_onnx.py --weights-dtype fp16，并给 w8a8_quantize.py 加 --chain-fp16（amax/scale/Round/Clip 在 fp16，MatMul 仍 int8）后，可在 cann310b:9.1.0 镜像下编译出官方算子、无 custom opp 的 W8A8 OM（prefill 741–743MB，decode 740MB）。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2",
      quote="--chain-fp16"),
    c("cann-0009", "W8A16 GEMV 的 fp16 部分和溢出与修复",
      "自研 W8A16GemvCustom 在深层 down_proj 遇到大离群激活时，fp16 部分和会溢出，导致整图 cos≈0.60（隔离小输入测试却全对）；修复方法是激活先乘 1/256 预缩放，fp16 乘加后再用 fp32 乘 256 还原；修复后 0.5B cos 0.958、1.5B cos 0.932。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2",
      quote="激活先乘 1/256 预缩放"),
    c("cann-0010", "W4A16 与 SmoothQuant 的质量提升",
      "W4A16GemvCustom 使用 uint8 打包（2 权重/字节）+ group scale，支持 group128/64/32；v2 使用半对打包+向量解包，早期标量解包 3B decode 需 192.5s。W4 纯量化质量差（3B 纯 W4 g128 cos≈0.596），经 16-token 校准、α=0.4 的 SmoothQuant 后显著恢复：3B g32 纯 W4 cos 0.965323（12.773s），g32+lm_head+o+qkv（73 Cube 节点）cos 0.964417（10.064s）；1.5B g32 cos 0.970857（6.783s）。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2",
      quote="16-token 校准、α=0.4"),
    c("cann-0011", "RopeCustom 的精度与形态",
      "RopeCustom 实现 rotate_half 语义的 RoPE；q 形状 [B,H,S,D]，cos/sin 形状 [B,1,Sc,D]，支持 GQA 广播；ATC 6 张图通过；板端 3 个 case 中 custom vs numpy max_abs_err=0，vs 参考实现 ≤1 ULP。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2",
      quote="max_abs_err=0"),
    c("cann-0012", "5 个算子与 OM 自包含（现场可不装 custom opp）",
      "qafangte-cann-ops 提供 5 个 Ascend C 算子：W8A16GemvCustom、W4A16GemvCustom、RmsNormCustom、RopeCustom、SiLUMulCustom，含源码/msopgen 工程/ONNX 插件/合并安装包/板端测试。板端实测：/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize 不存在（未安装 custom opp）时，含自定义算子的 1.5B OM 与 0.5B OM 仍能加载并执行；但 ATC 编译仍需安装 310B ops + custom opp 的镜像。",
      REPO, "qafangte-cann-ops", tier="P2", doc="service",
      quote="未安装 custom opp"),
    c("cann-0013", "0.5B W8A8 官方算子在线服务性能",
      "0.5B W8A8 官方算子 OM 支持 prefill S=256/512/1024（741/742/743MB）与 decode（740MB）；真机 S=512 prefill 1.284s，decode 0.136s/token（≈7.3 tok/s，旧 0.5B W8+RMS 0.665s/token 的 4.9×）；服务 TTFT（S=512，含 prefill）约 2.0s；ChatML 精确 512 prompt 生成“郑州方特欢乐世界位于郑州市区以东，距郑州东站约三十公里，自驾可走郑开”。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2",
      quote="prefill 1.284s，decode 0.136s/token"),
    c("cann-0014", "1.5B 在 8GB 板上的内存上限（双模型 OOM）",
      "1.5B W8A8 单模型：prefill load 91.2s、execute 0.613s、RSS 3.19GB、VmHWM 5.01GB；decode load 54.8s、execute 0.245s、RSS 3.28GB、VmHWM 5.13GB；acl.mdl.unload 可回落到约 1GB。prefill+decode 双模型同时驻留 8GB 板会 OOM（停 lightdm/清缓存后仍 OOM）；因此在线服务选 0.5B，1.5B/3B 作离线质量与创新证据。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2",
      quote="双模型同时驻留 8GB 板会 OOM"),
    c("cann-0015", "KV/prefill 语义与精确 S prompt",
      "导出图的 decode mask 只允许缓存末尾 p+1 个位置；prefill 的 KV 右对齐写入 2048 缓存；prefill 长度必须等于 position_ids。用 pad 冒充短 prompt 是负结果：左填充 [pad×63, 9707] 的 prefill logits 与 ORT 单 token 参考 cos 仅 0.591。RAG 服务应精确构造 S tokens（长资料保留头尾、短 prompt 中性填充），或按长度动态选 S=256/512/1024。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2", doc="project",
      quote="prefill 长度必须等于 position_ids"),
    c("cann-0016", "Qwen2.5 ChatML 与 tokenizer/stop",
      "Qwen2.5 需要 ChatML（<|im_start|>/<|im_end|>，stop token 151645/151643/151644）和 assistant 头；纯文本续写不遵循问答，0.5B 会复读资料或“答：答：答”。服务用 tokenizer.json 编码 ChatML，按完整 ChatML token 数选择 prefill S，并在生成时遇到 stop token 结束。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2",
      quote="需要 ChatML"),
    c("cann-0017", "3B 离线最优与 8GB 限制",
      "3B 离线：纯 W4 v2 g32 decode 12.773s / cos 0.965323；g32+lm_head+o+qkv（73 个 Cube 节点）10.064s / cos 0.964417，OM 2.681GB 可加载；再加 down（109 节点，3.033GB）加载失败；hybrid g128 3.882s / cos 0.9281；3B prefill(64) 231.7s。8GB 下 3B 实时不可达，仅作离线质量/创新证据。",
      REPO + "/blob/main/docs/benchmarks.md", "qafangte-cann-ops·benchmarks", tier="P2",
      quote="8GB 下 3B 实时不可达"),
    c("cann-0018", "qafangte-cann-kb 如何接入现有 RAG",
      "qafangte-cann-kb 与主项目同 schema（chunk_id/park_id/park_name/city/doc_type/title/content/source_url/source_name/source_tier/effective_date/fetched_at/freshness/ttl_days/evidence_quote/confidence/status）。建索引：python -m rag.build_index --corpus community/qafangte-cann-kb/corpus.jsonl --out data/cann_kb_index；接入：RagFacade(index_dir=..., corpus_path=...) 或环境变量 CORPUS_PATH/INDEX_DIR；检索为 BM25 + bge-small 混合。",
      REPO + "/blob/main/README.md", "qafangte-cann-ops", tier="P2", doc="service",
      quote="与主项目同 schema"),
    c("cann-0019", "qafangte-cann-ops 包与许可",
      "qafangte-cann-ops 是 CANN 社区贡献包：5 个自研 Ascend 310B LLM 算子的源码、msopgen 工程、ONNX 插件、合并安装包、board 测试脚本、真机基准与 4 个 issue 草稿；采用 MIT 许可。对应 CANN 2026 社区任务方向：split_qkv_rmsnorm_mrope、RoPE优化、MatMul INT8 量化、低比特量化等，可作为 310B 参考实现与基线。",
      REPO, "qafangte-cann-ops", tier="P2", doc="intro",
      quote="采用 MIT 许可"),
]

def main():
    out = HERE / "corpus.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in ITEMS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", out, "chunks", len(ITEMS))

if __name__ == "__main__":
    main()
