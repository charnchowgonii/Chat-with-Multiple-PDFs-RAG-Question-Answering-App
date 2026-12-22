"""Chunking and hybrid (dense + BM25) retrieval with reciprocal rank fusion."""

import re
from typing import Literal

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from rag import config

SearchMode = Literal["dense", "bm25", "hybrid"]


def split_pages(
    pages: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Document]:
    """Split page Documents into chunks. Each chunk keeps its page's metadata
    and gets a `chunk_id`, its position in the returned list."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(pages)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Merge several ranked lists of ids into one.

    Each id scores sum(1 / (k + rank)) over the lists it appears in, so an id
    ranked well by several retrievers beats one ranked first by only one.
    k=60 is the constant from the original RRF paper (Cormack et al., 2009).
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: scores[item], reverse=True)


class HybridIndex:
    """Searches chunks by meaning (FAISS embeddings) and by keywords (BM25).

    Embeddings find paraphrases ("revenue" ~ "income"); BM25 finds exact
    terms that embeddings often miss, such as names, codes and numbers.
    """

    def __init__(self, chunks: list[Document], embeddings: Embeddings):
        if not chunks:
            raise ValueError("Cannot build an index without any text chunks.")
        self.chunks = chunks
        self.vectors = FAISS.from_documents(chunks, embeddings)
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])

    @property
    def sources(self) -> list[str]:
        return sorted({c.metadata["source"] for c in self.chunks})

    def _dense_ranking(self, query: str, fetch_k: int) -> list[int]:
        return [d.metadata["chunk_id"] for d in self.vectors.similarity_search(query, k=fetch_k)]

    def _bm25_ranking(self, query: str, fetch_k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [i for i in ranked[:fetch_k] if scores[i] > 0]

    def search(
        self,
        query: str,
        k: int = config.TOP_K,
        fetch_k: int = config.FETCH_K,
        mode: SearchMode = "hybrid",
    ) -> list[Document]:
        fetch_k = min(max(fetch_k, k), len(self.chunks))
        if mode == "dense":
            ids = self._dense_ranking(query, fetch_k)
        elif mode == "bm25":
            ids = self._bm25_ranking(query, fetch_k)
        else:
            ids = reciprocal_rank_fusion(
                [self._dense_ranking(query, fetch_k), self._bm25_ranking(query, fetch_k)]
            )
        return [self.chunks[i] for i in ids[:k]]
