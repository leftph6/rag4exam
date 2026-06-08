"""交叉编码器重排序。"""
from __future__ import annotations

from functools import lru_cache

from sentence_transformers import CrossEncoder

from config import RERANKER_MODEL, RERANK_TOP_K
from env_setup import get_device, setup_hf_cache


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    setup_hf_cache()
    device = get_device()
    print(f"重排序模型 {RERANKER_MODEL} 使用设备: {device}")
    return CrossEncoder(RERANKER_MODEL, trust_remote_code=True, device=device)


def rerank(query: str, candidates: list[dict], top_k: int = RERANK_TOP_K) -> list[dict]:
    if not candidates:
        return []
    model = get_reranker()
    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs, batch_size=16, show_progress_bar=False)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )
    results = []
    for item, score in ranked[:top_k]:
        enriched = dict(item)
        enriched["rerank_score"] = float(score)
        results.append(enriched)
    return results
