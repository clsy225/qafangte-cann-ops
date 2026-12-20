#!/usr/bin/env python3
"""CANN 社区知识库检索/拒答评测（离线；复用主项目 Retriever + RagFacade）。

用法：python scripts/cann_kb_eval.py [--index data/cann_kb_index] [--corpus community/qafangte-cann-kb/corpus.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RAG_DOMAIN", "cann")
PROJ = Path(__file__).resolve().parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))


def keyword_hit(text: str, keywords: list[str]) -> bool:
    return any(k.lower() in text.lower() for k in keywords)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(PROJ / "data" / "cann_kb_index"))
    ap.add_argument("--corpus", default=str(PROJ / "community" / "qafangte-cann-kb" / "corpus.jsonl"))
    ap.add_argument("--questions", default=str(PROJ / "community" / "qafangte-cann-kb" / "eval_questions.json"))
    ap.add_argument("--json-out", default=str(PROJ / "data" / "cann_kb_eval.json"))
    a = ap.parse_args()

    from app.rag_bridge import RagFacade
    fac = RagFacade(index_dir=a.index, corpus_path=a.corpus).load()
    qs = json.loads(Path(a.questions).read_text(encoding="utf-8"))
    print("facade:", {k: fac.health().get(k) for k in ("available", "retriever_ready", "policy_ready", "mode", "corpus_size", "errors")})
    results = []
    n_in = n_hit1 = n_hit5 = n_refuse_in = 0
    ood = []
    for q in qs:
        question = q["question"]
        hits = fac.retriever.search(question, top_n=5) if fac.retriever_ready else []
        top_text = " ".join((h.chunk.get("title", "") + " " + h.chunk.get("content", "")) for h in hits[:5])
        top1_text = (hits[0].chunk.get("title", "") + " " + hits[0].chunk.get("content", "")) if hits else ""
        kws = q.get("keywords") or []
        h1 = bool(hits) and keyword_hit(top1_text, kws) if kws else None
        h5 = keyword_hit(top_text, kws) if kws else None
        try:
            prep = fac.prepare(question)
            meta = prep.get("meta", {})
            mode = prep.get("mode")
        except Exception as e:
            meta = {"error": str(e)}
            mode = "err"
        row = {
            "id": q["id"], "question": question, "in_domain": q.get("in_domain", True),
            "hit@1": h1, "hit@5": h5,
            "top1": {"chunk_id": hits[0].chunk.get("chunk_id"), "title": hits[0].chunk.get("title"), "score": round(float(hits[0].score), 4)} if hits else None,
            "top5_ids": [h.chunk.get("chunk_id") for h in hits[:5]],
            "mode": mode, "refuse": meta.get("refuse"), "label": meta.get("label"), "confidence": meta.get("confidence"),
        }
        results.append(row)
        if q.get("in_domain", True):
            n_in += 1
            n_hit1 += int(bool(h1))
            n_hit5 += int(bool(h5))
            n_refuse_in += int(bool(meta.get("refuse")))
        else:
            ood.append({"id": q["id"], "top1_score": round(float(hits[0].score), 4) if hits else 0.0,
                        "top1": row["top1"], "refuse": meta.get("refuse"), "label": meta.get("label")})
        print(f"{q['id']:>3} in={q.get('in_domain', True)!s:5} h1={h1} h5={h5} refuse={meta.get('refuse')} label={meta.get('label')} top1={(row['top1'] or {}).get('chunk_id')} | {question[:36]}")
    summary = {
        "in_domain_n": n_in, "hit@1": f"{n_hit1}/{n_in}", "hit@5": f"{n_hit5}/{n_in}",
        "in_domain_refused": n_refuse_in,
        "ood": ood,
        "ood_max_top1_score": max([o["top1_score"] for o in ood], default=0.0),
        "in_domain_min_top1_score": min([r["top1"]["score"] for r in results if r["in_domain"] and r["top1"]], default=0.0),
    }
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    Path(a.json_out).write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
