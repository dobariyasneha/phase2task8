"""Main script: read chunks, embed them, store them in PostgreSQL (pgvector)."""
import sys

import psycopg
from pgvector import Vector
from psycopg.types.json import Jsonb

from db import get_connection
from embeddings import MODEL, PROVIDER, batched, check_api_key, embed_texts, load_chunks

UPSERT = """
INSERT INTO document_chunks (chunk_id, source_url, chunk_index, text, metadata, embedding)
VALUES (%s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (chunk_id) DO UPDATE SET
    source_url  = EXCLUDED.source_url,
    chunk_index = EXCLUDED.chunk_index,
    text        = EXCLUDED.text,
    metadata    = EXCLUDED.metadata,
    embedding   = EXCLUDED.embedding
"""

ALREADY_DONE = """
SELECT chunk_id, text FROM document_chunks
WHERE embedding IS NOT NULL AND metadata->>'embedding_model' = %s
"""


def main():
    force = "--force" in sys.argv
    check_api_key()
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks | provider: {PROVIDER} | model: {MODEL}")

    stored = failed = 0
    with get_connection() as conn:
        try:
            done = dict(conn.execute(ALREADY_DONE, (MODEL,)).fetchall())
        except psycopg.errors.UndefinedTable:
            raise SystemExit("Table document_chunks not found. Run: python migrate.py")
        except psycopg.errors.UndefinedColumn:
            raise SystemExit("Table is outdated. Run: python migrate.py")
        conn.commit()

        todo = chunks if force else [c for c in chunks if done.get(c["chunk_id"]) != c["text"]]
        skipped = len(chunks) - len(todo)
        if skipped:
            print(f"Skipping {skipped} chunks that are already embedded (use --force to redo them).")

        batches = list(batched(todo))
        for number, batch in enumerate(batches, start=1):
            vectors = embed_texts([c["text"] for c in batch], kind="document")
            try:
                with conn.transaction():
                    for chunk, vector in zip(batch, vectors):
                        meta = {**chunk["metadata"], "embedding_model": MODEL, "embedding_provider": PROVIDER}
                        conn.execute(UPSERT, (
                            chunk["chunk_id"], chunk["source_url"], chunk["chunk_index"],
                            chunk["text"], Jsonb(meta), Vector(vector),
                        ))
                stored += len(batch)
                print(f"Batch {number}/{len(batches)}: embedded and stored {len(batch)} chunks")
            except psycopg.Error as error:
                failed += len(batch)
                print(f"Batch {number}/{len(batches)}: DATABASE ERROR, {len(batch)} chunks not stored: {error}")

        total = conn.execute("SELECT count(*) FROM document_chunks").fetchone()[0]

    print("\n--- Summary ---")
    print(f"Chunks in file          : {len(chunks)}")
    print(f"Skipped (up to date)    : {skipped}")
    print(f"Embedded and stored     : {stored}")
    print(f"Failed                  : {failed}")
    print(f"Rows in document_chunks : {total}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
