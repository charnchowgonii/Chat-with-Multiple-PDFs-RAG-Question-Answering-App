"""Model clients, prompts, and the question-answering steps."""

from collections.abc import Iterator

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag import config

NOT_FOUND = "I couldn't find the answer to that in the uploaded PDFs."

ANSWER_SYSTEM_PROMPT = f"""You answer questions using only the numbered sources below, \
which are excerpts from PDFs the user uploaded.

Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- After each claim, cite the source it came from, like [1] or [2][3].
- If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be thorough but concise. Use bullet points for lists of facts.

Sources:
{{context}}"""

CONDENSE_PROMPT = """Rewrite the follow-up question so it can be understood \
without the conversation, by replacing words like "it", "that" or "the second one" \
with what they refer to. If it is already self-contained, return it unchanged. \
Reply with the question only.

Conversation:
{history}

Follow-up question: {question}"""


def make_embeddings(api_key: str, model: str = config.EMBEDDING_MODEL) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=model, api_key=api_key, base_url=config.OPENROUTER_BASE_URL)


def make_chat_model(api_key: str, model: str = config.CHAT_MODEL) -> ChatOpenAI:
    return ChatOpenAI(
        model=model, temperature=0.2, api_key=api_key, base_url=config.OPENROUTER_BASE_URL
    )


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] ({d.metadata['source']}, page {d.metadata['page']})\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


def condense_question(llm: BaseChatModel, history: list[dict], question: str) -> str:
    """Turn a follow-up such as "what about its price?" into a standalone
    question, so retrieval searches for the right thing. The first question
    of a chat is returned as is, without calling the model."""
    if not history:
        return question
    recent = history[-6:]  # the last three exchanges are enough context
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in recent)
    reply = llm.invoke(CONDENSE_PROMPT.format(history=transcript, question=question))
    return reply.content.strip() or question


def stream_answer(llm: BaseChatModel, question: str, docs: list[Document]) -> Iterator[str]:
    messages = [
        ("system", ANSWER_SYSTEM_PROMPT.format(context=format_context(docs))),
        ("human", question),
    ]
    for chunk in llm.stream(messages):
        if chunk.content:
            yield chunk.content
