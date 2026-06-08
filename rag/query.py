#!/usr/bin/env python3
"""金融数学 RAG 检索查询 CLI。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import HYBRID_TOP_K, OPERATOR_TOPICS, RERANK_TOP_K
from env_setup import setup_hf_cache
from reranker import rerank
from retriever import HybridRetriever
from vector_store import VectorStore


def search(
    query: str,
    top_k: int = RERANK_TOP_K,
    operator_filter: str | None = None,
    no_rerank: bool = False,
    json_output: bool = False,
) -> list[dict]:
    setup_hf_cache()

    store = VectorStore()
    if store.count == 0:
        raise RuntimeError("向量库为空，请先运行: python build_index.py")

    retriever = HybridRetriever(store)
    retriever.build_bm25_index()

    candidates = retriever.retrieve(
        query,
        top_k=HYBRID_TOP_K,
        operator_filter=operator_filter,
    )

    if no_rerank:
        results = candidates[:top_k]
    else:
        results = rerank(query, candidates, top_k=top_k)

    if json_output:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        _print_results(query, results)
    return results


def _print_results(query: str, results: list[dict]) -> None:
    print(f"\n查询: {query}")
    print("=" * 72)
    if not results:
        print("未找到相关内容。")
        return

    for i, r in enumerate(results, 1):
        meta = r.get("metadata") or {}
        op = meta.get("operator_id", "")
        topic = meta.get("topic", "")
        source = meta.get("source_path", "")
        section = meta.get("section_title", "")
        score = r.get("rerank_score", r.get("rrf_score", r.get("dense_score", 0)))

        print(f"\n[{i}] 相关度 {score:.4f}")
        if op:
            print(f"    算子: {op} — {OPERATOR_TOPICS.get(op, topic)}")
        if section:
            print(f"    章节: {section}")
        print(f"    来源: {source}")

        text = r.get("text", "").strip()
        preview = text[:500] + ("..." if len(text) > 500 else "")
        print(f"    内容:\n{preview}")
        print("-" * 72)


def interactive_loop(operator_filter: str | None = None) -> None:
    print("金融数学 RAG 交互检索（输入 quit 退出）")
    if operator_filter:
        print(f"算子过滤: {operator_filter}")
    while True:
        try:
            q = input("\n请输入问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if not q or q.lower() in {"quit", "exit", "q"}:
            print("再见。")
            break
        search(q, operator_filter=operator_filter)


def main():
    parser = argparse.ArgumentParser(description="金融数学 RAG 检索")
    parser.add_argument("query", nargs="?", default="", help="检索问题")
    parser.add_argument("-k", "--top-k", type=int, default=RERANK_TOP_K, help="返回条数")
    parser.add_argument("-o", "--operator", type=str, default="", help="按算子过滤，如 O9")
    parser.add_argument("--no-rerank", action="store_true", help="跳过重排序")
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    parser.add_argument("-i", "--interactive", action="store_true", help="交互模式")
    args = parser.parse_args()

    op = args.operator.upper() if args.operator else None
    if args.interactive or not args.query:
        interactive_loop(operator_filter=op)
    else:
        search(
            args.query,
            top_k=args.top_k,
            operator_filter=op,
            no_rerank=args.no_rerank,
            json_output=args.json,
        )


if __name__ == "__main__":
    main()
