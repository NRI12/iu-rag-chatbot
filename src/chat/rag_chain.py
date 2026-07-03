"""RAG chain – LangChain: Qdrant (dense) + BM25 (sparse) + EnsembleRetriever (RRF) + CrossEncoder reranker."""

import json
import os
import unicodedata
from pathlib import Path
from typing import Any, Optional, Sequence

from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun, Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import Field
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder

from src.config import load_config


# ── Pure-transformers CrossEncoder fallback ───────────────────────────────────
# Used when sentence-transformers fails to load the model (AutoProcessor / tiktoken issues).

class _DirectCrossEncoder:
    """CrossEncoder backed by transformers directly, no sentence-transformers."""

    def __init__(self, model_name: str, device: str = "cpu", dtype=None):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch

        if dtype is None:
            dtype = torch.float16 if device == "cuda" else torch.float32

        self._device = device
        # use_fast=False avoids the from_tiktoken=True bug in transformers 4.46-4.51
        # when loading XLM-RoBERTa-based models that have no tokenizer.json in the repo
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True, use_fast=False
            )
        except Exception:
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True, use_fast=True
            )
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_name, trust_remote_code=True, torch_dtype=dtype
            ).to(device).eval()
        )

    def predict(self, pairs: list, batch_size: int = 32) -> list:
        import torch

        scores = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            enc = self._tokenizer(
                [p[0] for p in batch],
                [p[1] for p in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self._device)
            with torch.no_grad():
                logits = self._model(**enc).logits
            scores.extend(logits.squeeze(-1).cpu().float().tolist())
        return scores


# ── Vietnamese tokenizer (BM25) ───────────────────────────────────────────────

def _tokenize_vi(text: str) -> list[str]:
    """Vietnamese word segmentation via underthesea + diacritic normalization for robust BM25."""
    from underthesea import word_tokenize
    words = word_tokenize(text.lower())
    result = []
    for w in words:
        w = w.replace(" ", "_").replace("đ", "d")  # compound words → single token
        w = unicodedata.normalize("NFD", w)
        w = "".join(c for c in w if unicodedata.category(c) != "Mn")
        if w:
            result.append(w)
    return result


# ── JSONL → LangChain Documents ───────────────────────────────────────────────

def _load_documents(processed_dir: str) -> list[Document]:
    docs: list[Document] = []
    for jsonl_file in sorted(Path(processed_dir).glob("*.jsonl")):
        with open(jsonl_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "text" not in rec:
                    continue
                docs.append(Document(
                    page_content=rec["text"],
                    metadata={
                        "chunk_id": rec.get("chunk_id", ""),
                        "source": rec.get("source", ""),
                        "page": rec.get("page", 0),
                    },
                ))
    return docs


# ── CrossEncoder compressor (CrossEncoderReranker was removed in langchain-community 0.4) ──

class _CrossEncoderCompressor(BaseDocumentCompressor):
    """Minimal BaseDocumentCompressor wrapper around sentence-transformers CrossEncoder."""

    model: Any = Field(default=None)
    top_n: int = 3

    model_config = {"arbitrary_types_allowed": True}

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Optional[Callbacks] = None,  # noqa: ARG002
    ) -> Sequence[Document]:
        if not documents:
            return []
        scores = self.model.predict([(query, d.page_content) for d in documents], batch_size=32)
        ranked = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)
        result = []
        for score, doc in ranked[: self.top_n]:
            doc = doc.model_copy(update={"metadata": {**doc.metadata, "relevance_score": float(score)}})
            result.append(doc)
        return result


class _CohereCompressor(BaseDocumentCompressor):
    """Minimal BaseDocumentCompressor wrapper around the Cohere rerank API."""

    client: Any = Field(default=None)
    model: str = ""
    top_n: int = 3

    model_config = {"arbitrary_types_allowed": True}

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Optional[Callbacks] = None,  # noqa: ARG002
    ) -> Sequence[Document]:
        if not documents:
            return []
        resp = self.client.rerank(
            query=query,
            documents=[d.page_content for d in documents],
            model=self.model,
            top_n=self.top_n,
        )
        result = []
        for r in resp.results:
            doc = documents[r.index].model_copy(
                update={"metadata": {**documents[r.index].metadata, "relevance_score": r.relevance_score}}
            )
            result.append(doc)
        return result


# ── Qdrant BaseRetriever (bridges existing flat-payload collection) ────────────

class _QdrantRetriever(BaseRetriever):
    """Thin LangChain wrapper for the existing Qdrant collection (flat payload schema)."""

    client: Any = Field(default=None)
    collection_name: str = ""
    embedder: Any = Field(default=None)
    top_k: int = 20

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        vector = self.embedder.embed_query(query)
        hits = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=self.top_k,
            with_payload=True,
        ).points
        return [
            Document(
                page_content=h.payload.get("text", ""),
                metadata={
                    "chunk_id": h.payload.get("chunk_id", ""),
                    "source": h.payload.get("source", ""),
                    "page": h.payload.get("page", 0),
                },
            )
            for h in hits
        ]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_context(docs: list[dict]) -> str:
    parts = [
        f"[{i}] Nguồn: {d.get('source', 'unknown')} (trang {d.get('page', '?')})\n{d.get('text', '')}"
        for i, d in enumerate(docs, start=1)
    ]
    return "\n\n---\n\n".join(parts)


# ── RAGChain ──────────────────────────────────────────────────────────────────

class RAGChain:
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
        self._retriever = self._build_retriever()
        llm_cfg = self.cfg["llm"]
        self.system_prompt = llm_cfg["system_prompt"]
        self._llm = ChatOpenAI(
            model=llm_cfg["model"],
            temperature=llm_cfg["temperature"],
            max_tokens=llm_cfg["max_tokens"],
        )  # reads OPENAI_API_KEY from env automatically

    def _build_retriever(self):
        cfg = self.cfg
        emb_cfg = cfg["embedding"]
        vs_cfg = cfg["vector_store"]
        ret_cfg = cfg["retrieval"]
        rr_cfg = cfg["reranking"]

        # ── Embeddings ──
        if emb_cfg["provider"] == "openai":
            embeddings = OpenAIEmbeddings(
                model=emb_cfg["openai_model"],
            )  # reads OPENAI_API_KEY from env automatically
        else:
            embeddings = HuggingFaceEmbeddings(
                model_name=emb_cfg["local_model"],
                encode_kwargs={"normalize_embeddings": True},
            )

        # ── Dense retriever (Qdrant) ──
        api_key = vs_cfg.get("qdrant_api_key") or None
        qdrant_client = QdrantClient(url=vs_cfg["qdrant_url"], api_key=api_key, timeout=60)
        dense = _QdrantRetriever(
            client=qdrant_client,
            collection_name=vs_cfg["collection_name"],
            embedder=embeddings,
            top_k=ret_cfg["top_k_dense"],
        )

        # ── Sparse retriever (BM25) ──
        docs = _load_documents(cfg["data"]["processed_dir"])
        sparse = BM25Retriever.from_documents(
            docs,
            k=ret_cfg["top_k_sparse"],
            preprocess_func=_tokenize_vi,
        )

        # ── Hybrid fusion (EnsembleRetriever = RRF) ──
        ensemble = EnsembleRetriever(
            retrievers=[dense, sparse],
            weights=[0.5, 0.5],
            c=ret_cfg["rrf_k"],
        )

        if not rr_cfg["enabled"]:
            return ensemble

        # ── Reranker ──
        if rr_cfg["provider"] == "cross-encoder":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
            cross_encoder = None
            # Try sentence-transformers >= 4.x (model_kwargs)
            try:
                cross_encoder = CrossEncoder(
                    rr_cfg["cross_encoder_model"],
                    trust_remote_code=True,
                    device=device,
                    max_length=512,
                    model_kwargs=model_kwargs,
                )
            except Exception:
                pass
            # Fallback: sentence-transformers 3.x (automodel_args)
            if cross_encoder is None:
                try:
                    cross_encoder = CrossEncoder(
                        rr_cfg["cross_encoder_model"],
                        trust_remote_code=True,
                        device=device,
                        max_length=512,
                        automodel_args=model_kwargs,
                    )
                except Exception:
                    pass
            # Fallback: direct transformers (bypasses sentence-transformers entirely)
            if cross_encoder is None:
                cross_encoder = _DirectCrossEncoder(
                    rr_cfg["cross_encoder_model"],
                    device=device,
                    dtype=model_kwargs.get("torch_dtype"),
                )
            compressor = _CrossEncoderCompressor(model=cross_encoder, top_n=rr_cfg["top_k"])
        elif rr_cfg["provider"] == "cohere":
            import cohere
            co = cohere.Client(os.environ["COHERE_API_KEY"])
            compressor = _CohereCompressor(client=co, model=rr_cfg["cohere_model"], top_n=rr_cfg["top_k"])
        else:
            raise ValueError(f"Unknown reranker provider: {rr_cfg['provider']}")

        return ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=ensemble,
        )

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        docs = self._retriever.invoke(query)
        return [
            {
                "_id": d.metadata.get("chunk_id", ""),
                "chunk_id": d.metadata.get("chunk_id", ""),
                "source": d.metadata.get("source", ""),
                "page": d.metadata.get("page"),
                "text": d.page_content,
                "_score_rrf": None,  # EnsembleRetriever does not expose per-doc RRF scores
                "_score_rerank": d.metadata.get("relevance_score"),
            }
            for d in docs
        ]

    def generate(self, query: str, docs: list[dict]) -> str:
        if not docs:
            return "Tôi không tìm thấy thông tin này trong tài liệu hiện có."
        prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("human",
             "Ngữ cảnh:\n{context}\n\n"
             "Câu hỏi: {question}\n\n"
             "Hướng dẫn trả lời:\n"
             "- Dựa hoàn toàn vào ngữ cảnh được cung cấp để trả lời.\n"
             "- Nếu ngữ cảnh có thông tin liên quan (dù chỉ một phần), hãy trả lời dựa trên thông tin đó và ghi rõ nguồn.\n"
             "- Chỉ trả lời \"Tôi không tìm thấy thông tin này trong tài liệu hiện có.\" khi ngữ cảnh hoàn toàn không có thông tin liên quan đến câu hỏi.\n"
             "- Tuyệt đối không thêm thông tin ngoài ngữ cảnh."),
        ])
        chain = prompt | self._llm | StrOutputParser()
        return chain.invoke({"context": _build_context(docs), "question": query})

    def query(self, question: str) -> dict[str, Any]:
        docs = self.retrieve(question)
        answer = self.generate(question, docs)
        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "chunk_id": d.get("chunk_id"),
                    "source": d.get("source"),
                    "page": d.get("page"),
                    "text": d.get("text", "")[:800],
                    "score_rrf": d.get("_score_rrf"),
                    "score_rerank": d.get("_score_rerank"),
                }
                for d in docs
            ],
        }
