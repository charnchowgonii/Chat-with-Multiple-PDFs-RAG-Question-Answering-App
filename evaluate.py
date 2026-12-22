"""Measure retrieval quality on your own PDFs and questions.

For each question you list the file and page that holds the answer. The
script checks whether each search mode retrieves that page in its top k
results, and reports:

- hit rate @k: share of questions whose answer page was retrieved at all
- MRR: mean of 1/rank of the first correct result (1.0 = always ranked first)

Usage:
    python evaluate.py --pdfs path/to/pdfs --questions eval/questions.json
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from rag import config
from rag.chain import make_embeddings
from rag.loader import load_pdf_pages
from rag.retrieval import HybridIndex, split_pages

MODES = ("dense", "bm25", "hybrid")


def first_hit_rank(docs, source: str, page: int) -> int | None:
    for rank, d in enumerate(docs, start=1):
        if d.metadata["source"] == source and d.metadata["page"] == page:
            return rank
    return None


def evaluate(index: HybridIndex, questions: list[dict], k: int) -> dict[str, dict[str, float]]:
    results = {}
    for mode in MODES:
        ranks = [
            first_hit_rank(index.search(q["question"], k=k, mode=mode), q["source"], q["page"])
            for q in questions
        ]
        results[mode] = {
            "hit_rate": sum(r is not None for r in ranks) / len(ranks),
            "mrr": sum(1 / r for r in ranks if r) / len(ranks),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdfs", type=Path, required=True, help="folder of PDF files")
    parser.add_argument("--questions", type=Path, required=True, help="JSON list of questions")
    parser.add_argument("-k", type=int, default=config.TOP_K, help="results per question")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ["OPENROUTER_API_KEY"]
    questions = json.loads(args.questions.read_text(encoding="utf-8"))

    pages = []
    for pdf in sorted(args.pdfs.glob("*.pdf")):
        with pdf.open("rb") as f:
            pages.extend(load_pdf_pages(f, pdf.name))
    index = HybridIndex(split_pages(pages), make_embeddings(api_key))

    print(f"{len(questions)} questions, {len(index.chunks)} chunks, k={args.k}\n")
    print(f"{'mode':<8} {'hit rate':>9} {'MRR':>6}")
    for mode, scores in evaluate(index, questions, args.k).items():
        print(f"{mode:<8} {scores['hit_rate']:>9.0%} {scores['mrr']:>6.2f}")


if __name__ == "__main__":
    main()
