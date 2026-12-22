# Chat with Multiple PDFs – RAG Question Answering

A Streamlit chat app that answers questions about the PDFs you upload. Every answer cites the file and page it came from, and if the documents don't hold the answer, the app says so instead of guessing.

<!-- Add a screenshot or GIF of the app here: ![demo](docs/demo.gif) -->

## Features

- **Answers with citations.** Each claim is marked `[1]`, `[2]`, and a *Sources* panel shows the file, page and passage behind each number.
- **Real conversation.** Follow-ups like "how do I fix *it*?" are rewritten into standalone questions from the chat history before searching.
- **Hybrid retrieval.** Results from semantic search (FAISS embeddings) and keyword search (BM25) are merged with reciprocal rank fusion. Embeddings catch paraphrases; BM25 catches exact names, codes and numbers that embeddings miss.
- **Streaming answers**, token by token.
- **Measurable.** `evaluate.py` scores retrieval (hit rate and MRR) for dense, BM25 and hybrid search on your own questions.
- **Per-user, in-memory index.** Nothing is written to disk, and identical uploads reuse cached embeddings.
- Unit tests that run offline with fake models.

## How it works

```
PDFs ─► text per page (pypdf) ─► 1,000-char chunks, keeping file + page
                                          │
                       ┌──────────────────┴──────────────────┐
                 FAISS (embeddings)                     BM25 (keywords)
                       └──────────► reciprocal rank fusion ◄─┘
                                          │
question ─► rewrite with chat history ─► top 4 chunks ─► LLM ─► answer + [n] citations
```

## Project layout

| Path | What it does |
| --- | --- |
| `app.py` | Streamlit chat interface |
| `rag/loader.py` | Extracts text page by page, keeping file name and page number |
| `rag/retrieval.py` | Chunking, FAISS + BM25 hybrid index, reciprocal rank fusion |
| `rag/chain.py` | Prompts, question rewriting, streamed answers |
| `rag/config.py` | Models, chunk size, number of results |
| `evaluate.py` | Retrieval evaluation (hit rate @k, MRR) |
| `tests/` | Offline unit tests |

## Setup

1. Install dependencies (Python 3.10+):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY` (from https://openrouter.ai/). `OPENROUTER_CHAT_MODEL` and `OPENROUTER_EMBEDDING_MODEL` are optional.
3. Run:
   ```bash
   streamlit run app.py
   ```

## Tests

```bash
pip install pytest
pytest
```

## Evaluating retrieval

Write a JSON file of questions, each with the file and page that holds the answer (see `eval/questions.example.json`), then run:

```bash
python evaluate.py --pdfs path/to/pdfs --questions eval/questions.json
```

It prints hit rate and MRR for each search mode, which shows whether hybrid search actually helps on your documents.

## Deploying

On [Streamlit Community Cloud](https://streamlit.io/cloud), point a new app at `app.py` and add `OPENROUTER_API_KEY` under **Settings → Secrets**.

## Limitations

- Scanned PDFs have no text layer. Run OCR on them first.
- Tables and multi-column layouts may come out in a jumbled reading order.
- The index lives in memory and is rebuilt when the app restarts.
