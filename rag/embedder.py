"""嵌入模型封装：BGE-M3，支持查询/文档不同前缀。"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBED_BATCH_SIZE, EMBED_NORMALIZE, EMBEDDING_MODEL
from env_setup import get_device, setup_hf_cache


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    setup_hf_cache()
    device = get_device()
    print(f"嵌入模型 {EMBEDDING_MODEL} 使用设备: {device}")
    return SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True, device=device)


def embed_documents(texts: list[str], show_progress: bool = False) -> np.ndarray:
    """为入库文档生成向量。"""
    model = get_embedding_model()
    vecs = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=show_progress,
        normalize_embeddings=EMBED_NORMALIZE,
        convert_to_numpy=True,
    )
    return np.asarray(vecs, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """为检索查询生成向量。"""
    model = get_embedding_model()
    prefixed = f"查询金融数学知识点：{query.strip()}"
    vec = model.encode(
        [prefixed],
        normalize_embeddings=EMBED_NORMALIZE,
        convert_to_numpy=True,
    )
    return np.asarray(vec[0], dtype=np.float32)
