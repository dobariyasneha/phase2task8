"""Semantic search: embed a question and find the closest chunks (cosine distance)."""
import argparse

import psycopg
from pgvector import Vector

from db import get_connection
from embeddings import MODEL, check_api_key, embed_texts

QUERY = """
SELECT chunk_id, source_url, text, embedding <=> %s::vector AS distance
FROM document_chunks
ORDER BY embedding <=> %s::vector
LIMIT %s
"""


def main():
    parser = argparse.ArgumentParser(description="Search the stored chunks by meaning.")
    parser.add_argument("query", nargs="*", help="your question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--full", action="store_true", help="print the full chunk text")
    args = parser.parse_args()

    if args.query:
        question = " ".join(args.query).strip()
    else:
        question = input("Search query: ").strip()
    if not question:
        raise SystemExit("The search query is empty. Example: python similarity_search.py \"What is RAG?\"")

    check_api_key()
    with get_connection() as conn:
        try:
            models = {m for (m,) in conn.execute("SELECT DISTINCT metadata->>'embedding_model' FROM document_chunks") if m}
            if not models:
                raise SystemExit("No embeddings found. Run: python embed_chunks.py")
            if models != {MODEL}:
                raise SystemExit(f"Stored embeddings used {sorted(models)} but you are searching with {MODEL}. "
                                 "Use the same model, or re-run python embed_chunks.py --force.")
            vector = Vector(embed_texts([question], kind="query")[0])
            rows = conn.execute(QUERY, (vector, vector, args.top_k)).fetchall()
        except psycopg.errors.UndefinedTable:
            raise SystemExit("Table document_chunks not found. Run: python migrate.py")
        except psycopg.Error as error:
            raise SystemExit(f"Database error: {error}")

    print(f"\nQuery: {question}")
    print(f"Top {len(rows)} results (similarity = 1 - cosine distance; higher is better)\n")
    for rank, (chunk_id, source_url, text, distance) in enumerate(rows, start=1):
        body = text if args.full else (text[:300].replace("\n", " ") + ("..." if len(text) > 300 else ""))
        print(f"#{rank}  similarity {1 - distance:.4f}  (distance {distance:.4f})")
        print(f"    chunk_id : {chunk_id}")
        print(f"    source   : {source_url}")
        print(f"    text     : {body}\n")


if __name__ == "__main__":
    main()
