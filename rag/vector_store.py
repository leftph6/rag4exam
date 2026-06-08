"""ChromaDB 向量库封装。"""
from __future__ import annotations

from typing import Any

import chromadb
import numpy as np

from chunker import Chunk
from config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_DIM


class VectorStore:
    def __init__(self, persist_dir=None, collection_name: str = COLLECTION_NAME):
        self.persist_dir = str(persist_dir or CHROMA_DIR)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "description": "金融数学期末复习知识库",
            },
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """清空并重建集合。"""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk], embeddings: np.ndarray, batch_size: int = 64) -> None:
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i : i + batch_size]
            batch_emb = embeddings[i : i + batch_size]
            self._collection.add(
                ids=[c.id for c in batch_chunks],
                embeddings=batch_emb.tolist(),
                documents=[c.text for c in batch_chunks],
                metadatas=[_chunk_metadata(c) for c in batch_chunks],
            )

    def query_dense(
        self,
        query_embedding: np.ndarray,
        top_k: int = 20,
        where: dict[str, Any] | None = None,
    ) -> list[dict]:
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        result = self._collection.query(**kwargs)
        return _format_results(result)

    def get_all_for_bm25(self) -> tuple[list[str], list[dict]]:
        """导出全部文档供 BM25 索引。"""
        if self.count == 0:
            return [], []
        data = self._collection.get(include=["documents", "metadatas"])
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        ids = data.get("ids") or []
        records = []
        for doc_id, doc, meta in zip(ids, docs, metas):
            records.append({"id": doc_id, "text": doc, "metadata": meta or {}})
        texts = [r["text"] for r in records]
        return texts, records


def _chunk_metadata(chunk: Chunk) -> dict[str, str | int | float]:
    meta = {
        "source_path": chunk.source_path,
        "source_type": chunk.source_type,
        "section_title": chunk.section_title[:500],
        "operator_id": chunk.operator_id or "",
        "topic": chunk.topic[:500],
        "chunk_index": chunk.chunk_index,
        "parent_context": chunk.parent_context[:500],
    }
    if chunk.metadata.get("title"):
        meta["title"] = str(chunk.metadata["title"])[:200]
    if chunk.metadata.get("pdf_pages"):
        meta["pdf_pages"] = int(chunk.metadata["pdf_pages"])
    return meta


def _format_results(result: dict) -> list[dict]:
    if not result or not result.get("ids"):
        return []
    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result.get("distances", [[]])[0]
    out = []
    for i, doc_id in enumerate(ids):
        score = 1.0 - float(dists[i]) if dists else 0.0
        out.append(
            {
                "id": doc_id,
                "text": docs[i],
                "metadata": metas[i] or {},
                "dense_score": score,
            }
        )
    return out
