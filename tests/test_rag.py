"""Offline tests: fake embeddings and a fake chat model, no API key needed."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from evaluate import evaluate, first_hit_rank
from rag.chain import condense_question, format_context, stream_answer
from rag.retrieval import HybridIndex, reciprocal_rank_fusion, split_pages


def page(text: str, source: str = "a.pdf", number: int = 1) -> Document:
    return Document(page_content=text, metadata={"source": source, "page": number})


@pytest.fixture
def index() -> HybridIndex:
    pages = [
        page("The warranty covers parts and labour for two years.", "manual.pdf", 1),
        page("Error code E42 means the water filter is blocked.", "manual.pdf", 2),
        page("Quarterly revenue grew because of strong exports.", "report.pdf", 7),
        page("The board met in March to approve the budget.", "report.pdf", 9),
    ]
    return HybridIndex(split_pages(pages), DeterministicFakeEmbedding(size=32))


def test_rrf_prefers_items_ranked_well_by_both_lists():
    # 2 is second in both lists; 1 and 3 are each first in only one list.
    assert reciprocal_rank_fusion([[1, 2], [3, 2]])[0] == 2


def test_rrf_keeps_items_found_by_only_one_list():
    assert set(reciprocal_rank_fusion([[1], [2]])) == {1, 2}


def test_split_keeps_source_and_page_on_every_chunk():
    chunks = split_pages([page("word " * 500, "big.pdf", 5)], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "big.pdf" and c.metadata["page"] == 5 for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))


def test_bm25_finds_exact_codes(index):
    # Fake embeddings carry no meaning, so this only passes through BM25.
    top = index.search("what does E42 mean", k=1, mode="bm25")[0]
    assert top.metadata["page"] == 2


def test_hybrid_includes_keyword_match(index):
    pages = [d.metadata["page"] for d in index.search("E42", k=2, mode="hybrid")]
    assert 2 in pages


def test_search_never_returns_more_than_k(index):
    for mode in ("dense", "bm25", "hybrid"):
        assert len(index.search("budget", k=2, mode=mode)) <= 2


def test_index_rejects_empty_input():
    with pytest.raises(ValueError):
        HybridIndex([], DeterministicFakeEmbedding(size=8))


def test_sources_lists_each_file_once(index):
    assert index.sources == ["manual.pdf", "report.pdf"]


def test_format_context_numbers_sources_with_file_and_page():
    text = format_context([page("alpha", "x.pdf", 3), page("beta", "y.pdf", 4)])
    assert "[1] (x.pdf, page 3)\nalpha" in text
    assert "[2] (y.pdf, page 4)\nbeta" in text


def test_first_question_is_not_rewritten():
    llm = FakeListChatModel(responses=["should not be used"])
    assert condense_question(llm, [], "What is E42?") == "What is E42?"


def test_follow_up_is_rewritten_using_history():
    llm = FakeListChatModel(responses=["How do I fix error E42?"])
    history = [
        {"role": "user", "content": "What is E42?"},
        {"role": "assistant", "content": "A blocked filter [1]."},
    ]
    assert condense_question(llm, history, "How do I fix it?") == "How do I fix error E42?"


def test_stream_answer_yields_the_full_reply():
    llm = FakeListChatModel(responses=["The filter is blocked [1]."])
    reply = "".join(stream_answer(llm, "What is E42?", [page("E42: filter blocked")]))
    assert reply == "The filter is blocked [1]."


def test_first_hit_rank():
    docs = [page("x", "a.pdf", 1), page("y", "b.pdf", 2)]
    assert first_hit_rank(docs, "b.pdf", 2) == 2
    assert first_hit_rank(docs, "c.pdf", 1) is None


def test_evaluate_reports_every_mode(index):
    questions = [{"question": "E42 error code", "source": "manual.pdf", "page": 2}]
    results = evaluate(index, questions, k=2)
    assert set(results) == {"dense", "bm25", "hybrid"}
    assert results["bm25"]["hit_rate"] == 1.0
