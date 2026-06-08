#!/usr/bin/env python3
"""构建/重建金融数学 RAG 向量索引。"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm

# 确保从 rag 目录运行时可导入
sys.path.insert(0, str(Path(__file__).resolve().parent))

from chunker import chunk_documents
from config import BM25_CACHE, DATA_ROOT
from document_loader import discover_source_files, load_all_documents
from embedder import embed_documents
from env_setup import get_device, setup_hf_cache
from retriever import HybridRetriever
from vector_store import VectorStore


def build(force: bool = False, data_root: Path | None = None) -> None:
    setup_hf_cache()
    print(f"计算设备: {get_device()}")

    root = data_root or DATA_ROOT
    print(f"数据目录: {root}")

    files = discover_source_files(root)
    print(f"发现源文件: {len(files)} 个")
    for f in files:
        print(f"  - {f.relative_to(root)}")

    docs = load_all_documents(root)
    print(f"成功加载文档: {len(docs)} 个")
    if not docs:
        print("未加载到任何文本，请检查 PDF 是否为扫描版。")
        return

    chunks = chunk_documents(docs)
    print(f"生成切片: {len(chunks)} 块")

    op_counter = Counter(c.operator_id for c in chunks if c.operator_id)
    if op_counter:
        print("算子覆盖:")
        for op, cnt in sorted(op_counter.items()):
            print(f"  {op}: {cnt} 块")

    store = VectorStore()
    if force:
        print("清空旧索引...")
        store.reset()
        if BM25_CACHE.exists():
            BM25_CACHE.unlink()

    print("生成嵌入向量（首次会下载模型，请耐心等待）...")
    texts = [c.text for c in chunks]
    embeddings = embed_documents(texts, show_progress=True)

    print("写入 ChromaDB...")
    store.add_chunks(chunks, embeddings)

    print("构建 BM25 稀疏索引...")
    retriever = HybridRetriever(store)
    retriever.build_bm25_index(force=True)

    print(f"完成！向量库共 {store.count} 条记录。")
    print(f"索引路径: {store.persist_dir}")


def main():
    parser = argparse.ArgumentParser(description="构建金融数学 RAG 索引")
    parser.add_argument("--force", action="store_true", help="强制重建索引")
    parser.add_argument("--data-root", type=str, default="", help="自定义数据根目录")
    args = parser.parse_args()
    data_root = Path(args.data_root) if args.data_root else None
    build(force=args.force, data_root=data_root)


if __name__ == "__main__":
    main()
