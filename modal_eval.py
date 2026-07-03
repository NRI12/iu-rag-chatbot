"""
Modal evaluation runner — runs the full RAG eval pipeline on cloud GPU (A10G).

Usage:
    modal run modal_eval.py

First run downloads HF models (~3 GB) into a persistent Volume;
subsequent runs reuse the cache (~2-3 min startup → ~10-15 min total).
"""
import os
from pathlib import Path

import modal
from dotenv import dotenv_values

PROJECT_DIR = Path(__file__).parent

# Read secrets from .env at deploy-time only (never baked into the image)
_env = dotenv_values(PROJECT_DIR / ".env")

# ── Container image ────────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("gcc", "g++", "git")
    # CUDA-enabled PyTorch (A10G supports CUDA 12.1)
    .pip_install(
        "torch==2.3.1",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        # LangChain stack
        "langchain>=1.0.0",
        "langchain-classic>=0.1.0",
        "langchain-community>=0.4.0",
        "langchain-openai>=1.0.0",
        "langchain-huggingface>=0.1.0",
        "langchain-qdrant>=1.0.0",
        # ML / embeddings / reranker
        # sentence-transformers: any version — CrossEncoder falls back to _DirectCrossEncoder
        "sentence-transformers>=3.0.0",
        # transformers: 4.46-4.51 avoids nn NameError (>=4.52)
        "transformers>=4.46.0,<4.52.0",
        # sentencepiece needed by _DirectCrossEncoder (use_fast=False slow tokenizer)
        "sentencepiece>=0.1.99",
        "huggingface-hub>=0.23.0",
        # Vector store
        "qdrant-client>=1.9.0",
        # BM25 + Vietnamese tokenizer
        "rank-bm25>=0.2.2",
        "underthesea>=6.8.0",
        "numpy>=1.26.0",
        # OpenAI
        "openai>=1.30.0",
        # Evaluation
        "ranx>=0.3.0",
        "ragas==0.4.3",
        "datasets>=2.14.0",
        # Utilities
        "pyyaml>=6.0",
        "python-dotenv>=1.0.0",
        "pydantic>=2.0.0",
        "pandas>=2.0.0",
    )
    # Bake project source + data into image (rebuilt only on file changes)
    .add_local_dir(
        str(PROJECT_DIR / "src"),
        remote_path="/project/src",
        ignore=["__pycache__", "*.pyc", "*.pyo"],
    )
    .add_local_dir(
        str(PROJECT_DIR / "data" / "processed"),
        remote_path="/project/data/processed",
        ignore=["*.pyc"],
    )
    .add_local_file(
        str(PROJECT_DIR / "eval" / "test_queries.json"),
        remote_path="/project/eval/test_queries.json",
    )
    .add_local_file(
        str(PROJECT_DIR / "eval" / "test_queries_clean.json"),
        remote_path="/project/eval/test_queries_clean.json",
    )
    .add_local_file(
        str(PROJECT_DIR / "eval" / "test_queries_expanded.json"),
        remote_path="/project/eval/test_queries_expanded.json",
    )
    .add_local_file(
        str(PROJECT_DIR / "config.yaml"),
        remote_path="/project/config.yaml",
    )
)

# ── App ───────────────────────────────────────────────────────────────────────
app = modal.App("rag-eval", image=image)

# Persistent volume for HuggingFace model cache (BGE-M3 + Vietnamese_Reranker)
hf_cache_vol = modal.Volume.from_name("hf-model-cache", create_if_missing=True)
# Persistent volume for evaluation results (survives connection drops)
results_vol = modal.Volume.from_name("eval-results", create_if_missing=True)

# Secrets loaded from .env (OPENAI_API_KEY, QDRANT_URL, QDRANT_API_KEY only)
_secrets = modal.Secret.from_dict({
    k: v
    for k, v in _env.items()
    if k in ("OPENAI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY")
})


# ── GPU evaluation function ───────────────────────────────────────────────────
@app.function(
    gpu="A10G",
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
    },
    secrets=[_secrets],
    timeout=3600,
    memory=16384,
)
def run_evaluation_on_modal(rag_workers: int = 4):
    import sys
    import types
    import json
    import shutil
    from pathlib import Path
    from datetime import datetime

    sys.path.insert(0, "/project")
    os.chdir("/project")

    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ["HF_HOME"] = "/root/.cache/huggingface"
    os.environ["TRANSFORMERS_CACHE"] = "/root/.cache/huggingface"

    if "langchain_community.chat_models.vertexai" not in sys.modules:
        _stub = types.ModuleType("langchain_community.chat_models.vertexai")
        _stub.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules["langchain_community.chat_models.vertexai"] = _stub

    from src.evaluation.evaluator import run_evaluation
    result = run_evaluation("config.yaml", rag_workers=rag_workers)

    # Persist results to volume so they survive connection drops
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    vol_path = Path("/results")
    vol_path.mkdir(exist_ok=True)
    (vol_path / f"summary_{ts}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Also copy full details if they exist
    for f in Path("/project/eval/results").glob("*.json"):
        shutil.copy(f, vol_path / f.name)
    results_vol.commit()

    return result


# ── Local entrypoint ──────────────────────────────────────────────────────────
@app.local_entrypoint()
def main():
    import json
    print("Launching RAG evaluation on Modal (GPU: A10G)...")
    result = run_evaluation_on_modal.remote(rag_workers=4)
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(json.dumps(result, indent=2, ensure_ascii=False))
