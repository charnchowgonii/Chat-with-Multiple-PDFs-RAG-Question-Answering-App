import io
import os

import streamlit as st
from dotenv import load_dotenv

from rag import config
from rag.chain import condense_question, make_chat_model, make_embeddings, stream_answer
from rag.loader import load_pdf_pages
from rag.retrieval import HybridIndex, split_pages

load_dotenv()


def get_api_key() -> str | None:
    key = os.getenv("OPENROUTER_API_KEY")
    if key:
        return key
    try:  # Streamlit Community Cloud stores keys in st.secrets
        return st.secrets.get("OPENROUTER_API_KEY")
    except Exception:  # no secrets file: running locally without st.secrets
        return None


@st.cache_resource(max_entries=8, show_spinner=False)
def build_index(
    files: tuple[tuple[str, bytes], ...], embedding_model: str, _api_key: str
) -> tuple[HybridIndex | None, list[str]]:
    """Build an index for a set of PDFs. Cached on the files' contents, so
    re-uploading the same PDFs does not pay for embeddings again."""
    pages, unreadable = [], []
    for name, data in files:
        try:
            file_pages = load_pdf_pages(io.BytesIO(data), name)
        except Exception:  # encrypted or corrupt PDF: skip it, keep the rest
            unreadable.append(name)
            continue
        if file_pages:
            pages.extend(file_pages)
        else:
            unreadable.append(name)
    if not pages:
        return None, unreadable
    chunks = split_pages(pages)
    return HybridIndex(chunks, make_embeddings(_api_key, embedding_model)), unreadable


def show_sources(sources: list[dict]) -> None:
    with st.expander(f"Sources ({len(sources)})", icon=":material/description:"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['source']}**, page {s['page']}")
            st.caption(s["text"][:400] + ("…" if len(s["text"]) > 400 else ""))


st.set_page_config(page_title="Chat with your PDFs", page_icon=":material/chat:")

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.index = None

api_key = get_api_key()

with st.sidebar:
    st.header("Your documents")
    uploads = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Process PDFs", type="primary", disabled=not uploads or not api_key):
        with st.spinner("Reading and indexing…"):
            files = tuple((f.name, f.getvalue()) for f in uploads)
            index, unreadable = build_index(files, config.EMBEDDING_MODEL, api_key)
        for name in unreadable:
            st.warning(f"No text could be read from **{name}**. If it is scanned, run OCR first.")
        st.session_state.index = index
        st.session_state.messages = []
        if index:
            st.success(f"Indexed {len(index.chunks)} chunks.")

    if st.session_state.index:
        st.caption("Indexed: " + ", ".join(st.session_state.index.sources))
        if st.button("Clear chat", icon=":material/delete:"):
            st.session_state.messages = []
            st.rerun()

st.title("Chat with your PDFs")
st.caption("Answers come only from your documents, with page citations.")

if not api_key:
    st.error("Set `OPENROUTER_API_KEY` in your `.env` file (see `.env.example`).")
    st.stop()

if not st.session_state.index:
    st.info("Upload one or more PDFs in the sidebar and click **Process PDFs** to start.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

question = st.chat_input(
    "Ask a question about your PDFs", disabled=st.session_state.index is None
)

if question:
    with st.chat_message("user"):
        st.markdown(question)

    llm = make_chat_model(api_key)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents…"):
                search_query = condense_question(llm, st.session_state.messages, question)
                docs = st.session_state.index.search(search_query)
            answer = st.write_stream(stream_answer(llm, search_query, docs))
        except Exception as error:  # network or API failure: show it, keep the chat usable
            st.error(f"The model request failed: {error}")
            st.stop()
        sources = [
            {"source": d.metadata["source"], "page": d.metadata["page"], "text": d.page_content}
            for d in docs
        ]
        show_sources(sources)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
