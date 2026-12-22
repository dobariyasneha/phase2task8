"""Embedding generation: read chunks.json (read-only) and turn text into vectors."""
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai").lower()
MODEL = "gemini-embedding-001" if PROVIDER == "gemini" else os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
DIMENSIONS = 1536          # must match vector(1536) in the migration
BATCH_SIZE = 50            # chunks per API request (72 chunks = 2 requests)
MAX_RETRIES = 3

CHUNK_FILES = [os.getenv("CHUNKS_PATH"), "data/output/chunks.json", "data/chunks.json"]
KNOWN_KEYS = {"chunk_id", "id", "source_url", "source", "chunk_index", "text"}


def find_chunks_file():
    for candidate in CHUNK_FILES:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise SystemExit("chunks.json not found. Put it in data/output/chunks.json (or set CHUNKS_PATH in .env).")


def load_chunks(path=None):
    """Read the Task 2.2 chunks. The file is only read, never changed."""
    path = Path(path) if path else find_chunks_file()
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path} is not valid JSON: {error}")

    chunks, seen = [], set()
    for position, item in enumerate(raw):
        text = (item.get("text") or "").strip()
        if not text:
            print(f"Skipping chunk at position {position}: empty text")
            continue
        chunk_id = str(item.get("chunk_id", item.get("id", position)))
        if chunk_id in seen:
            raise SystemExit(f"Duplicate chunk id {chunk_id!r} in {path}")
        seen.add(chunk_id)
        chunks.append({
            "chunk_id": chunk_id,
            "source_url": item.get("source_url") or item.get("source") or "unknown",
            "chunk_index": item.get("chunk_index"),
            "text": text,
            "metadata": {k: v for k, v in item.items() if k not in KNOWN_KEYS},
        })
    return chunks


def check_api_key():
    name = "GEMINI_API_KEY" if PROVIDER == "gemini" else "OPENAI_API_KEY"
    value = os.getenv(name, "")
    if not value or value.startswith("your-key"):
        raise SystemExit(f"Put your real {name} in the .env file.")


def _call_provider(texts, kind):
    if PROVIDER == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        task = "RETRIEVAL_DOCUMENT" if kind == "document" else "RETRIEVAL_QUERY"
        result = client.models.embed_content(
            model=MODEL, contents=texts,
            config=types.EmbedContentConfig(task_type=task, output_dimensionality=DIMENSIONS),
        )
        return [item.values for item in result.embeddings]

    from openai import OpenAI

    client = OpenAI(max_retries=0, timeout=60)   # retries are handled below
    response = client.embeddings.create(model=MODEL, input=texts)
    return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]


def _fatal_message(error):
    """Errors that retrying cannot fix. Returns a clear message, or None."""
    try:
        import openai
    except ImportError:
        return None
    text = str(error).lower()
    if isinstance(error, openai.AuthenticationError):
        return "OPENAI_API_KEY is wrong or revoked. Create a new key and update .env."
    if isinstance(error, openai.RateLimitError) and ("insufficient_quota" in text or "no credits" in text):
        return "Your OpenAI account has no credits. Add credits at platform.openai.com/settings/organization/billing."
    if isinstance(error, openai.BadRequestError):
        return f"OpenAI rejected the request: {error}"
    return None


def embed_texts(texts, kind="document"):
    """Return one 1536-number vector per text. Retries temporary errors."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            vectors = _call_provider(texts, kind)
            break
        except Exception as error:
            fatal = _fatal_message(error)
            if fatal:
                raise SystemExit(fatal)
            if attempt == MAX_RETRIES:
                raise SystemExit(f"Embedding failed after {MAX_RETRIES} attempts: {error}")
            wait = 5 * 2 ** (attempt - 1)
            print(f"  Temporary error ({error.__class__.__name__}). Retrying in {wait}s...")
            time.sleep(wait)

    if len(vectors) != len(texts):
        raise SystemExit(f"Provider returned {len(vectors)} vectors for {len(texts)} texts.")
    for vector in vectors:
        if len(vector) != DIMENSIONS:
            raise SystemExit(f"Expected {DIMENSIONS} dimensions but got {len(vector)}. Check the model name.")
    return vectors


def batched(items, size=BATCH_SIZE):
    for start in range(0, len(items), size):
        yield items[start:start + size]
