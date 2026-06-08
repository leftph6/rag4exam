"""统一环境初始化：模型缓存目录与计算设备。"""
from __future__ import annotations

import os

from config import HF_CACHE_DIR


def setup_hf_cache() -> None:
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def get_device() -> str:
    """优先 CUDA，其次 Apple MPS，最后 CPU。"""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
