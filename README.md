# Chat with Multiple PDFs – RAG Question-Answering App

A Streamlit web app that lets you upload one or more PDF files and ask questions about them. It uses **Retrieval-Augmented Generation (RAG)**, so answers come from the content of your documents.

## How it works

1. **Upload** PDFs in the sidebar and click **Submit & Process**.
2. The text is extracted with PyPDF2 and split into overlapping chunks.
3. Each chunk is turned into an embedding and stored in a local **FAISS** vector index.
4. When you ask a question, the most relevant chunks are retrieved and sent with your question to an LLM.
5. The LLM answers using only that context. If the answer isn't in the PDFs, it says so instead of guessing.

## Tech stack

- Python, Streamlit
- LangChain (text splitting, prompts, chains)
- FAISS vector store
- Embeddings and chat model through [OpenRouter](https://openrouter.ai/)

## Setup

1. Clone the repo and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your OpenRouter API key:
   - `OPENROUTER_API_KEY` from https://openrouter.ai/
   - `OPENROUTER_CHAT_MODEL` and `OPENROUTER_EMBEDDING_MODEL` (optional) override the default models
3. Run the app:
   ```bash
   streamlit run app.py
   ```

> Scanned PDFs (images only) have no extractable text. Run OCR on them first.
