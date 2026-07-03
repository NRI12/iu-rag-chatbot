# iu-rag-chatbot

RAG-based Q&A chatbot for Vietnamese university regulations (IU – ĐHQG-HCM).  
Hybrid dense + sparse retrieval with multilingual reranking, evaluated end-to-end on GPU.

## Results

| Metric | Score |
|---|---|
| Hit Rate @ 10 | **88.9%** |
| Hit Rate @ 5 | 80.3% |
| Hit Rate @ 1 | 54.7% |
| MRR @ 10 | 65.9% |
| Faithfulness (ragas) | **86.3%** |

Evaluated on 117 Vietnamese test queries over 1,107 chunks from university PDF regulations.

## Architecture

```
User query
    │
    ├─► Dense retrieval  (BAAI/BGE-M3, 1024-dim) ─┐
    │                                               ├─► RRF fusion (top-50)
    └─► Sparse retrieval (BM25Okapi + underthesea) ─┘
                                                    │
                                          Cross-encoder rerank
                                       (BAAI/bge-reranker-v2-m3)
                                                    │
                                            top-10 chunks
                                                    │
                                          GPT-4o-mini generation
```

## Tech Stack

- **Embeddings**: BAAI/BGE-M3 (1024-dim, multilingual)
- **Reranker**: BAAI/bge-reranker-v2-m3
- **Vector store**: Qdrant (cloud)
- **Sparse retrieval**: BM25Okapi + underthesea Vietnamese tokenizer
- **Fusion**: Reciprocal Rank Fusion (RRF, k=60)
- **LLM**: GPT-4o-mini
- **Backend**: FastAPI
- **UI**: Streamlit
- **Eval**: ranx (retrieval) + ragas (generation), run on Modal A10G GPU

## Project Structure

```
├── src/
│   ├── chat/           # RAG chain (query → answer)
│   ├── retrieval/      # Dense + sparse + RRF + reranker
│   ├── pipeline/       # PDF ingestion → chunking → embedding
│   ├── evaluation/     # ranx retrieval metrics + ragas generation metrics
│   └── config.py
├── api/                # FastAPI endpoints
├── ui/                 # Streamlit web UI
├── eval/
│   ├── test_queries_expanded.json   # 117 queries with ±1 adjacent chunk labels
│   └── generate_testset.py
├── data/
│   ├── processed/      # JSONL chunks (1,107 chunks from 35+ PDF files)
│   └── */              # Raw PDF documents by category
├── modal_eval.py       # Cloud GPU evaluation runner (Modal.com)
└── config.yaml
```

## Setup

```bash
cp .env.example .env   # fill OPENAI_API_KEY, QDRANT_URL, QDRANT_API_KEY

pip install -r requirements.txt

# Ingest PDFs → Qdrant + BM25
python -m src.pipeline.ingest

# Start API
uvicorn api.main:app --reload

# Start UI
streamlit run ui/app.py
```

## Evaluation

```bash
# Local
python -m src.evaluation.evaluator

# Cloud GPU (Modal A10G)
modal run modal_eval.py
```

## Data

University regulation PDFs from IU – International University, ĐHQG-HCM:
- Quy chế đào tạo (trường + ĐHQG-HCM)
- Quy chế công tác sinh viên
- Thông báo học phí, miễn giảm học phí
- Luật Giáo dục đại học
