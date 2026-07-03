"""
Evaluation metrics:
  - ranx   → retrieval metrics (NDCG, MAP, MRR, Hit Rate)
  - ragas  → generation metrics (Faithfulness, Answer Relevancy)
"""

from ranx import Qrels, Run, evaluate as ranx_evaluate


def evaluate_retrieval(queries: list[dict], k_values: list[int] = (1, 3, 5, 10)) -> dict:
    """
    queries: list of {query, relevant_ids: list[str], retrieved_ids: list[str]}
    Returns {metric_name: float} via ranx.
    """
    qrels_dict: dict[str, dict] = {}
    run_dict: dict[str, dict] = {}

    for i, q in enumerate(queries):
        if not q.get("relevant_ids"):
            continue
        qid = str(i)
        qrels_dict[qid] = {rid: 1 for rid in q["relevant_ids"]}
        run_dict[qid] = {rid: 1.0 / (j + 1) for j, rid in enumerate(q["retrieved_ids"])}

    if not qrels_dict:
        return {}

    qrels = Qrels(qrels_dict)
    run = Run(run_dict)

    metric_names = []
    for k in k_values:
        metric_names += [f"ndcg@{k}", f"map@{k}", f"mrr@{k}", f"hit_rate@{k}"]

    scores = ranx_evaluate(qrels, run, metric_names)
    return {name: float(val) for name, val in scores.items()}


def evaluate_generation(rag_results: list[dict], openai_api_key: str) -> dict:
    """
    rag_results: list of {question, answer, sources: [{text, ...}]}
    Returns {faithfulness, answer_relevancy} via ragas batch evaluate().
    """
    try:
        import os
        os.environ["OPENAI_API_KEY"] = openai_api_key

        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import faithfulness, answer_relevancy
        from ragas import RunConfig

        rows = [r for r in rag_results if r.get("answer") and not r["answer"].startswith("[ERROR")]
        if not rows:
            return {}

        dataset = Dataset.from_dict({
            "question": [r["question"] for r in rows],
            "answer":   [r["answer"] for r in rows],
            "contexts": [
                [s.get("text", s.get("page_content", "")) for s in r.get("sources", [])] or [""]
                for r in rows
            ],
        })

        run_cfg = RunConfig(max_workers=4, timeout=60)
        result = ragas_evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
            run_config=run_cfg,
        )
        df = result.to_pandas()
        return {
            "faithfulness":     float(df["faithfulness"].mean()),
            "answer_relevancy": float(df["answer_relevancy"].mean()),
        }
    except Exception as e:
        print(f"  [ragas] error: {e}")
        return {}
