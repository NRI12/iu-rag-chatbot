"""
Step 01 – Parse PDFs and chunk text into JSONL files.

Output: data/processed/<stem>.jsonl
Each line: {"chunk_id": str, "source": str, "page": int, "text": str}
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import fitz  # PyMuPDF
import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ─── PDF → raw text per page ───────────────────────────────────────────────────

def extract_pages(pdf_path: Path) -> list[dict]:
    """Return list of {page, text} dicts for a PDF."""
    doc = fitz.open(str(pdf_path))
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text")
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            pages.append({"page": i, "text": text})
    doc.close()
    return pages


# ─── Sentence-aware chunker ───────────────────────────────────────────────────

def _split_sentences(text: str) -> list[str]:
    """Split Vietnamese text into sentences on punctuation and newline boundaries."""
    parts = re.split(r'(?<=[.!?\n])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks that respect sentence boundaries."""
    sentences = _split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent)
        if current_len + sent_len > chunk_size and current:
            chunks.append(" ".join(current).strip())
            # Roll back to build overlap from tail of current window
            tail: list[str] = []
            tail_len = 0
            for s in reversed(current):
                if tail_len + len(s) + 1 > overlap:
                    break
                tail.insert(0, s)
                tail_len += len(s) + 1
            current, current_len = tail, tail_len
        current.append(sent)
        current_len += sent_len + 1

    if current:
        chunks.append(" ".join(current).strip())
    return [c for c in chunks if c]


def make_chunk_id(source: str, page: int, idx: int) -> str:
    raw = f"{source}::{page}::{idx}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


# ─── Main ──────────────────────────────────────────────────────────────────────

def process_pdf(pdf_path: Path, out_dir: Path, chunk_size: int, overlap: int) -> int:
    pages = extract_pages(pdf_path)
    out_path = out_dir / (pdf_path.stem + ".jsonl")
    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for page_data in pages:
            chunks = chunk_text(page_data["text"], chunk_size, overlap)
            for idx, chunk in enumerate(chunks):
                record = {
                    "chunk_id": make_chunk_id(pdf_path.name, page_data["page"], idx),
                    "source": pdf_path.name,
                    "source_path": str(pdf_path),
                    "page": page_data["page"],
                    "chunk_index": idx,
                    "text": chunk,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += 1
    return total


def run(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    raw_dir = Path(cfg["data"]["raw_dir"])
    out_dir = Path(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    chunk_size = cfg["chunking"]["chunk_size"]
    overlap = cfg["chunking"]["chunk_overlap"]

    pdf_files = list(raw_dir.rglob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files.")

    total_chunks = 0
    for pdf in pdf_files:
        n = process_pdf(pdf, out_dir, chunk_size, overlap)
        print(f"  {pdf.name}: {n} chunks")
        total_chunks += n

    print(f"\nDone. Total chunks: {total_chunks}")
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse and chunk PDFs")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    run(args.config)
