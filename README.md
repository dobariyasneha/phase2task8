# Task 2.3: Embeddings & Vector DB

Embeds the 72 chunks from Task 2.2 with Gemini `gemini-embedding-001` (Gemini `gemini-embedding-001` (OpenAI `text-embedding-3-small` also supported) also supported) (1536 dimensions),
stores them in PostgreSQL with pgvector, and searches them by cosine similarity.

## Setup
1. Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY` and `DATABASE_URL`.
2. Put the Task 2.2 output at `data/output/chunks.json` (read-only, never modified).
3. `python -m pip install -r requirements.txt`

## Run
    python migrate.py                                  # create extension, table, vector column, index
    python embed_chunks.py                             # embed and store all chunks
    python verify.py                                   # health check
    python similarity_search.py "What is RAG?"         # top 5 results

## Files
| File | Purpose |
|---|---|
| migrations/001_add_vector.sql | enables pgvector, creates document_chunks with vector(1536) and an HNSW cosine index |
| migrations/002_align_chunk_columns.sql | renames columns to chunk_id / source_url, adds metadata (JSONB) |
| db.py | database connection from .env |
| migrate.py | runs migrations once each |
| embeddings.py | reads chunks.json, calls the embedding API in batches, validates 1536 dimensions |
| embed_chunks.py | embeds and stores chunks (upsert, skips ones already done) |
| similarity_search.py | embeds a question and returns the top 5 nearest chunks |
| verify.py | checks count, dimensions, extension, index, search, secrets |
| docker-compose.yml | optional local Postgres with pgvector |

## Security
`.env` holds the API key and database password. It is in `.gitignore`. Never commit it.


