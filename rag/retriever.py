"""混合检索：稠密向量 + BM25 + RRF 融合。"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from config import (
    BM25_CACHE,
    BM25_TOP_K,
    DENSE_TOP_K,
    HYBRID_TOP_K,
    RRF_K,
)
from embedder import embed_query
from vector_store import VectorStore


class HybridRetriever:
    def __init__(self, store: VectorStore | None = None):
        self.store = store or VectorStore()
        self._bm25: BM25Okapi | None = None
        self._bm25_records: list[dict] = []
        self._tokenized_corpus: list[list[str]] = []

    def build_bm25_index(self, force: bool = False) -> None:
        if not force and BM25_CACHE.exists():
            with open(BM25_CACHE, "rb") as f:
                payload = pickle.load(f)
            self._bm25_records = payload["records"]
            self._tokenized_corpus = payload["tokenized"]
            self._bm25 = BM25Okapi(self._tokenized_corpus)
            return

        _, records = self.store.get_all_for_bm25()
        self._bm25_records = records
        self._tokenized_corpus = [_tokenize(r["text"]) for r in records]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

        with open(BM25_CACHE, "wb") as f:
            pickle.dump(
                {"records": self._bm25_records, "tokenized": self._tokenized_corpus},
                f,
            )

    def retrieve(
        self,
        query: str,
        top_k: int = HYBRID_TOP_K,
        operator_filter: str | None = None,
    ) -> list[dict]:
        where = None
        if operator_filter:
            where = {"operator_id": operator_filter.upper()}

        dense_hits = self.store.query_dense(
            embed_query(query),
            top_k=DENSE_TOP_K,
            where=where,
        )
        bm25_hits = self._bm25_search(query, top_k=BM25_TOP_K, operator_filter=operator_filter)
        fused = _reciprocal_rank_fusion([dense_hits, bm25_hits], k=RRF_K)
        return fused[:top_k]

    def _bm25_search(
        self,
        query: str,
        top_k: int = BM25_TOP_K,
        operator_filter: str | None = None,
    ) -> list[dict]:
        if self._bm25 is None:
            self.build_bm25_index()
        assert self._bm25 is not None

        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

        hits: list[dict] = []
        for idx, score in ranked:
            if score <= 0:
                continue
            rec = self._bm25_records[idx]
            op = (rec.get("metadata") or {}).get("operator_id", "")
            if operator_filter and op != operator_filter.upper():
                continue
            hits.append(
                {
                    "id": rec["id"],
                    "text": rec["text"],
                    "metadata": rec.get("metadata") or {},
                    "bm25_score": float(score),
                }
            )
            if len(hits) >= top_k:
                break
        return hits


def _tokenize(text: str) -> list[str]:
    """中文分词 + 保留算子编号/英文术语。"""
    text = text.lower()
    # 保留 O1-O19、YTM、TWR 等
    extras = re.findall(r"\bo\d{1,2}\b|ytm|twr|mwr|sharpe|sortino|calmar|bootstrap|act/365", text)
    tokens = list(jieba.cut(text))
    tokens.extend(extras)
    return [t.strip() for t in tokens if t.strip()]


def _reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """RRF 融合多路检索结果。"""
    scores: dict[str, float] = {}
    payload: dict[str, dict] = {}

    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            doc_id = item["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            if doc_id not in payload:
                payload[doc_id] = item

    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    fused = []
    for doc_id, rrf_score in ordered:
        item = dict(payload[doc_id])
        item["rrf_score"] = rrf_score
        fused.append(item)
    return fused
