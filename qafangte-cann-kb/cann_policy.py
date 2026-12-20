"""CANN 社区技术知识库的 answer policy（`RAG_DOMAIN=cann` 时启用）。

与方特文旅 policy 解耦：
* 领域内判定：问题（或历史）含 CANN/昇腾/310B/算子/量化/OM/ChatML/RAG 等技术词；
* 越界/寒暄：直接拒答（资料未覆盖），避免用沾边 chunk 硬答；
* 技术 system prompt + 引用 [n]；confidence/label 复用与主库一致的 rel 公式；
* 输出 meta 字段与 `rag.policy.build_messages` 兼容（RagFacade/app 可直接使用）。
"""
from __future__ import annotations

import datetime as _dt
import os
import re

from common.schema import Hit

CONTEXT_MAX_CHARS = 1800
MIN_REL = 0.15

SYSTEM_PROMPT = (
    "你是「昇腾 CANN 社区技术助手」，面向开发者解答 Ascend 310B / CANN 9.1 / 端侧 LLM 推理相关问题。"
    "请严格依据下面提供的检索资料用简洁、准确的中文回答；引用资料时在句末标注 [编号]。"
    "如果资料不足以回答，请直接说明资料未覆盖，并建议查阅昇腾社区/CANN 官方文档；不要编造数据或接口。"
)

CANN_HINT_RE = re.compile(
    r"(CANN|昇腾|Ascend|310B|310P|ATC|OM\b|ONNX|算子|operator|kernel|MatMul|RMSNorm|RoPE|SiLU|"
    r"W4A16|W8A16|W8A8|INT8|INT4|int8|int4|量化|NPU|ACL|GitCode|qafangte|cann-|prefill|decode|"
    r"KV|ChatML|tokenizer|RAG|知识库|社区任务|issue|PR|contribut|AscendC|AIV|Cube|Vector|模型转换|"
    r"自定义|GEMV|SmoothQuant|社区|CANN社区|custom|1\.5B|0\.5B|3B|8GB|离线|在线|推理|部署|"
    r"benchmark|性能|加速)", re.I
)

REFUSE_TEXT = "该问题不在昇腾 CANN 社区知识库的覆盖范围内。请询问 CANN / Ascend 310B / 算子 / 量化 / OM 部署 / RAG 适配等相关问题；也可查阅昇腾社区（hiascend.com）或 GitCode CANN 社区文档。"


def _coerce_hit(obj):
    if isinstance(obj, Hit):
        return obj
    if isinstance(obj, dict):
        ch = obj.get("chunk")
        if isinstance(ch, dict):
            return Hit(chunk=ch, score=float(obj.get("score", 0.0)), dense=float(obj.get("dense", 0.0)), sparse=float(obj.get("sparse", 0.0)))
        if "chunk_id" in obj:
            return Hit(chunk=obj, score=float(obj.get("score", 0.0)), dense=float(obj.get("dense", 0.0)), sparse=float(obj.get("sparse", 0.0)))
    return None


def _coerce_hits(hits) -> list[Hit]:
    out = []
    for h in hits or []:
        x = _coerce_hit(h)
        if x is not None:
            out.append(x)
    return out


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _rel(hit: Hit) -> float:
    return 0.60 * _clamp01(hit.dense / 0.50) + 0.25 * _clamp01(hit.sparse / 10.0) + 0.15 * _clamp01(hit.score)


def _label(conf: float) -> str:
    return "high" if conf >= 0.72 else "medium" if conf >= 0.50 else "low" if conf >= 0.30 else "very_low"


def _citations(hits: list[Hit]) -> list[dict]:
    out = []
    for h in hits:
        ch = h.chunk
        out.append({
            "chunk_id": str(ch.get("chunk_id") or ""),
            "source_name": str(ch.get("source_name") or ""),
            "source_url": str(ch.get("source_url") or ""),
            "effective_date": str(ch.get("effective_date") or ""),
            "fetched_at": str(ch.get("fetched_at") or ""),
            "title": str(ch.get("title") or ""),
            "relevance": round(_rel(h), 4),
        })
    return out


def _tier(hits: list[Hit]) -> str:
    order = {"P0": 0, "P1": 1, "P2": 2, "P3": 3, "P4": 4}
    return min((str(h.chunk.get("source_tier") or "P4") for h in hits), key=lambda t: order.get(t, 9), default="P4")


def _context_block(hits: list[Hit]) -> str:
    lines, total = [], 0
    for i, h in enumerate(hits[:6], start=1):
        ch = h.chunk
        title = str(ch.get("title") or "").strip()
        content = str(ch.get("content") or "").strip().replace("\n", " ")
        piece = f"[{i}] {title}：{content}"
        if total + len(piece) > CONTEXT_MAX_CHARS and lines:
            break
        lines.append(piece)
        total += len(piece)
    return "\n".join(lines)


def _is_out_of_scope(question: str, history=None) -> bool:
    text = question or ""
    if CANN_HINT_RE.search(text):
        return False
    if history:
        hist = " ".join(str(x.get("content") or "") for x in history if isinstance(x, dict))
        if CANN_HINT_RE.search(hist):
            return False
    return True


def _refuse(question: str, hits: list[Hit], today_s: str, rule: str = "R7"):
    conf = round(min(0.25, 0.55 * (_rel(hits[0]) if hits else 0.0) + 0.15 * 0.84), 4)
    meta = {
        "confidence": conf, "label": _label(conf), "refuse": True, "refuse_template": "E'",
        "partial_answer": False, "citations": _citations(hits) if hits else [],
        "rule": rule, "refuse_text": REFUSE_TEXT, "notice": None, "timeliness": "stable",
        "slot": None, "top_score": round(float(hits[0].score), 6) if hits else 0.0,
        "top_relevance": round(_rel(hits[0]), 4) if hits else 0.0,
        "evidence_count": len(hits), "stale_count": 0, "tier": _tier(hits) if hits else "P4", "today": today_s,
    }
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"【检索资料】\n（无）\n\n【问题】\n{question}\n\n请只输出下面这句话，不要添加其他内容：\n{REFUSE_TEXT}"},
    ]
    return messages, meta


def build_messages(question: str, hits, *, today: str | None = None, history: list[dict] | None = None):
    q = (question or "").strip()
    today_d = _dt.date.fromisoformat(today) if today else _dt.date.today()
    today_s = today_d.isoformat()
    hit_list = _coerce_hits(hits or [])
    if _is_out_of_scope(q, history):
        return _refuse(q, hit_list, today_s, rule="R7")
    if not hit_list:
        return _refuse(q, hit_list, today_s, rule="R1")
    top_rel = _rel(hit_list[0])
    if top_rel < MIN_REL:
        return _refuse(q, hit_list, today_s, rule="R1")
    rels = [_rel(h) for h in hit_list[:3]]
    rel1 = rels[0]
    rel3 = sum(rels) / len(rels)
    tier_w = {"P0": 1.0, "P1": 0.92, "P2": 0.84, "P3": 0.74, "P4": 0.45}.get(_tier(hit_list), 0.45)
    conf = round(0.55 * rel1 + 0.30 * rel3 + 0.15 * tier_w, 4)
    meta = {
        "confidence": conf, "label": _label(conf), "refuse": False, "refuse_template": None,
        "partial_answer": False, "citations": _citations(hit_list), "rule": None, "refuse_text": None,
        "notice": None, "timeliness": "stable", "slot": None,
        "top_score": round(float(hit_list[0].score), 6), "top_relevance": round(top_rel, 4),
        "evidence_count": len(hit_list), "stale_count": 0, "tier": _tier(hit_list), "today": today_s,
    }
    user = f"【检索资料】\n{_context_block(hit_list)}\n\n【问题】\n{q}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    return messages, meta
