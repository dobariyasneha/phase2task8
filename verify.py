"""Health check for the whole project. Makes no API calls and changes nothing."""
import subprocess
from pathlib import Path

from db import get_connection
from embeddings import DIMENSIONS, MODEL, load_chunks

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ->  {detail}" if detail else ""))


def main():
    chunks = load_chunks()
    file_ids = {c["chunk_id"] for c in chunks}
    with get_connection(register=False) as conn:
        q = lambda sql, *p: conn.execute(sql, p).fetchall()

        check("pgvector extension enabled", bool(q("SELECT 1 FROM pg_extension WHERE extname = 'vector'")))
        applied = [r[0] for r in q("SELECT filename FROM schema_migrations ORDER BY filename")]
        check("migrations applied", len(applied) >= 2, ", ".join(applied))

        column = q("SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                   "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'")
        check(f"embedding column is vector({DIMENSIONS})", bool(column) and column[0][0] == f"vector({DIMENSIONS})",
              column[0][0] if column else "missing")
        check("HNSW cosine index exists", bool(q(
            "SELECT 1 FROM pg_indexes WHERE tablename = 'document_chunks' AND indexdef ILIKE '%%hnsw%%vector_cosine_ops%%'")))

        db_ids = {r[0] for r in q("SELECT chunk_id FROM document_chunks")}
        check(f"all {len(file_ids)} chunks from chunks.json are in the database",
              file_ids == db_ids, f"file {len(file_ids)}, database {len(db_ids)}, missing {len(file_ids - db_ids)}")

        nulls, wrong = q("SELECT count(*) FILTER (WHERE embedding IS NULL), "
                         "count(*) FILTER (WHERE vector_dims(embedding) <> %s) FROM document_chunks", DIMENSIONS)[0]
        check("every row has an embedding", nulls == 0, f"{nulls} missing")
        check(f"every embedding has {DIMENSIONS} dimensions", wrong == 0, f"{wrong} wrong")

        models = [r[0] for r in q("SELECT DISTINCT metadata->>'embedding_model' FROM document_chunks")]
        check("one embedding model used for all rows", models == [MODEL], str(models))

        print("\nChunks per source:")
        for source, count in q("SELECT source_url, count(*) FROM document_chunks GROUP BY 1 ORDER BY 1"):
            print(f"   {count:3d}  {source}")

        row = q("SELECT chunk_id FROM document_chunks WHERE embedding IS NOT NULL LIMIT 1")
        if row:
            best = q("SELECT chunk_id, 1 - (embedding <=> (SELECT embedding FROM document_chunks WHERE chunk_id = %s)) "
                     "FROM document_chunks ORDER BY embedding <=> (SELECT embedding FROM document_chunks WHERE chunk_id = %s) "
                     "LIMIT 1", row[0][0], row[0][0])[0]
            check("similarity search works (a chunk finds itself)", best[0] == row[0][0] and best[1] > 0.999,
                  f"similarity {best[1]:.4f}")

    ignore = Path(".gitignore")
    check(".env is listed in .gitignore", ignore.exists() and any(l.strip() == ".env" for l in ignore.read_text().splitlines()))
    try:
        tracked = subprocess.run(["git", "ls-files", ".env"], capture_output=True, text=True).stdout.strip()
        check(".env is not tracked by git", tracked == "")
    except FileNotFoundError:
        pass

    print(f"\n{sum(results)}/{len(results)} checks passed")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
