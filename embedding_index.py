import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .chunking import Chunk


class VectorIndex:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.embedder = SentenceTransformer(model_name)
        self.index = None
        self.chunks: List[Chunk] = []

    def build(self, chunks: List[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build index: no chunks found")

        self.chunks = chunks
        vectors = self.embedder.encode([c.text for c in chunks], convert_to_numpy=True)
        vectors = vectors.astype("float32")

        faiss.normalize_L2(vectors)
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)

    def save(self, index_dir: str) -> None:
        if self.index is None:
            raise ValueError("No FAISS index to save. Call build() first.")

        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(out / "docs.faiss"))
        (out / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], indent=2),
            encoding="utf-8",
        )

    def load(self, index_dir: str) -> None:
        in_dir = Path(index_dir)
        index_path = in_dir / "docs.faiss"
        chunks_path = in_dir / "chunks.json"

        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError("Index files not found. Run build first.")

        self.index = faiss.read_index(str(index_path))
        data = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunks = [Chunk(**item) for item in data]

    def search(self, query: str, top_k: int = 5) -> List[Tuple[float, Chunk]]:
        if self.index is None:
            raise ValueError("Index not loaded. Build or load index before search.")

        qv = self.embedder.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(qv)

        scores, ids = self.index.search(qv, top_k)
        results: List[Tuple[float, Chunk]] = []

        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            results.append((float(score), self.chunks[idx]))

        return results

    @staticmethod
    def snippets(results: List[Tuple[float, Chunk]], max_chars: int = 220) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        for score, chunk in results:
            snippet = chunk.text[:max_chars]
            out.append(
                {
                    "score": f"{score:.4f}",
                    "page": str(chunk.page_number),
                    "chunk_id": str(chunk.chunk_id),
                    "snippet": snippet,
                }
            )
        return out
