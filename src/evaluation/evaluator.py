"""
End-to-end evaluator: runs test queries through the RAG pipeline,
then scores retrieval with ranx (NDCG, MAP, MRR, Hit Rate).

Usage:
  python -m src.evaluation.evaluator
  python -m src.evaluation.evaluator --config config.yaml --rag-workers 8
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from src.config import load_config
from src.chat.rag_chain import RAGChain
from src.evaluation.metrics import evaluate_retrieval, evaluate_generation


# ── Data loader ───────────────────────────────────────────────────────────────

def load_test_queries(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Phase 1: RAG pipeline (parallel) ─────────────────────────────────────────

def _run_rag(args: tuple) -> dict:
    import time
    idx, question, relevant_ids, chain = args
    for attempt in range(3):
        try:
            result = chain.query(question)
            return {
                "idx":           idx,
                "question":      question,
                "relevant_ids":  relevant_ids,
                "answer":        result["answer"],
                "sources":       result["sources"],
                "retrieved_ids": [s["chunk_id"] for s in result["sources"] if s.get("chunk_id")],
            }
        except Exception as e:
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
            else:
                return {
                    "idx":           idx,
                    "question":      question,
                    "relevant_ids":  relevant_ids,
                    "answer":        f"[ERROR: {e}]",
                    "sources":       [],
                    "retrieved_ids": [],
                }


def run_rag_phase(test_queries: list[dict], chain: RAGChain, max_workers: int) -> list[dict]:
    tasks = [(i, tq["question"], tq.get("relevant_ids", []), chain)
             for i, tq in enumerate(test_queries)]
    results = [None] * len(tasks)
    done = 0
    lock = threading.Lock()

    print(f"Phase 1 — RAG pipeline  ({len(tasks)} queries, {max_workers} workers)")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_run_rag, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            res = fut.result()
            results[res["idx"]] = res
            with lock:
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    print(f"  [{done}/{len(tasks)}] RAG done")

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def run_evaluation(config_path: str = "config.yaml", rag_workers: int = 8):
    cfg = load_config(config_path)
    eval_cfg = cfg["evaluation"]
    output_dir = Path(eval_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    test_queries = load_test_queries(eval_cfg["test_queries_path"])
    chain = RAGChain(config_path)

    print(f"Evaluating {len(test_queries)} queries\n" + "=" * 60)

    # ── Phase 1: RAG ──
    rag_results = run_rag_phase(test_queries, chain, rag_workers)

    # ── Phase 2: ranx retrieval metrics ──
    retrieval_inputs = [
        {
            "query":         r["question"],
            "relevant_ids":  r["relevant_ids"],
            "retrieved_ids": r["retrieved_ids"],
        }
        for r in rag_results if r["relevant_ids"]
    ]
    retrieval_agg = evaluate_retrieval(retrieval_inputs, eval_cfg["k_values"]) if retrieval_inputs else {}

    # ── Phase 3: ragas generation metrics ──
    import os
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    gen_agg = {}
    if openai_key:
        print("\nPhase 3 — ragas generation metrics")
        gen_agg = evaluate_generation(rag_results, openai_key)

    # ── Build per-query output ──
    per_query_results = [
        {
            "question":      r["question"],
            "answer":        r["answer"],
            "sources":       r["sources"],
            "retrieved_ids": r["retrieved_ids"],
            "relevant_ids":  r["relevant_ids"],
        }
        for r in rag_results
    ]

    summary = {
        "timestamp":          datetime.now().isoformat(),
        "n_queries":          len(test_queries),
        "retrieval_metrics":  retrieval_agg,
        "generation_metrics": gen_agg,
    }

    # ── Save ──
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    (output_dir / f"summary_{ts}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / f"details_{ts}.json").write_text(
        json.dumps(per_query_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ── Print ──
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    if retrieval_agg:
        print("\n── Retrieval Metrics (ranx) ──")
        for metric, val in sorted(retrieval_agg.items()):
            print(f"  {metric:<25}: {val:.4f}")
    if gen_agg:
        print("\n── Generation Metrics (ragas) ──")
        for metric, val in gen_agg.items():
            print(f"  {metric:<25}: {val:.4f}")
    print(f"\nResults saved to: {output_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--rag-workers", type=int, default=8)
    args = parser.parse_args()
    run_evaluation(args.config, args.rag_workers)
