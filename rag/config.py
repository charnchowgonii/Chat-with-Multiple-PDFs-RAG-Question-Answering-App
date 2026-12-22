"""Settings read from the environment, with defaults."""

import os

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CHAT_MODEL = os.getenv("OPENROUTER_CHAT_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL = os.getenv("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small")

# ~1000 characters is a few paragraphs: small enough that a retrieved chunk is
# about one topic, large enough to keep a sentence's surrounding context.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# How many chunks are sent to the LLM, and how many candidates each retriever
# contributes before the results are fused.
TOP_K = 4
FETCH_K = 20
