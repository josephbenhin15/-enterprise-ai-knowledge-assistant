"""Small, dependency-light evaluation harness for the local RAG API.

This reports keyword recall and citation coverage against a user-authored
JSONL dataset. It is a regression check, not a substitute for expert review
or a semantic RAGAS/LLM-as-judge evaluation.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import requests


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the local Enterprise RAG API")
    parser.add_argument("dataset", nargs="?", default="evaluation/eval_dataset.jsonl")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}\nCopy evaluation/eval_dataset.example.jsonl to evaluation/eval_dataset.jsonl and replace its placeholders.")
        return 2

    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        print("Dataset is empty.")
        return 2

    recalls, citation_hits, answer_hits, page_hits = [], [], [], []
    for index, row in enumerate(rows, start=1):
        payload = {"question": row["question"], "selected_document": row.get("document") or None, "history": []}
        response = requests.post(f"{args.api}/chat", json=payload, timeout=300)
        response.raise_for_status()
        result = response.json()
        answer = result.get("answer", "")
        answer_tokens = tokens(answer)
        expected = [str(k).lower() for k in row.get("expected_keywords", [])]
        matched = sum(1 for keyword in expected if keyword in answer.lower() or tokens(keyword).issubset(answer_tokens))
        recall = matched / len(expected) if expected else None
        sources = result.get("sources", [])
        citation_ok = bool(sources)
        expected_pages = {int(page) for page in row.get("expected_pages", [])}
        cited_pages = {int(source["page"]) for source in sources if str(source.get("page", "")).isdigit()}
        page_ok = (not expected_pages) or bool(expected_pages.intersection(cited_pages))
        answer_ok = bool(answer.strip())
        if recall is not None:
            recalls.append(recall)
        citation_hits.append(int(citation_ok))
        answer_hits.append(int(answer_ok))
        if expected_pages:
            page_hits.append(int(page_ok))
        print(f"[{index}] answer={'OK' if answer_ok else 'EMPTY'} | citations={'OK' if citation_ok else 'MISSING'} | expected_page={'OK' if page_ok else 'CHECK'} | keyword_recall={'N/A' if recall is None else f'{recall:.0%}'} | mode={result.get('retrieval_mode', 'unknown')}")

    print("\nEvaluation summary")
    print(f"Questions: {len(rows)}")
    print(f"Non-empty answer rate: {sum(answer_hits) / len(answer_hits):.1%}")
    print(f"Citation coverage: {sum(citation_hits) / len(citation_hits):.1%}")
    if recalls:
        print(f"Mean expected-keyword recall: {sum(recalls) / len(recalls):.1%}")
    if page_hits:
        print(f"Expected-page citation hit rate: {sum(page_hits) / len(page_hits):.1%}")
    print("Note: these are lightweight regression indicators, not semantic faithfulness scores.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except requests.RequestException as exc:
        print(f"API request failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
