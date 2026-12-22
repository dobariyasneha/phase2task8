from pathlib import Path

from db import get_connection

MIGRATIONS = Path(__file__).parent / "migrations"


def main():
    with get_connection(register=False) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "filename TEXT PRIMARY KEY, applied_at TIMESTAMPTZ DEFAULT now())"
        )
        done = {row[0] for row in conn.execute("SELECT filename FROM schema_migrations")}
        for file in sorted(MIGRATIONS.glob("*.sql")):
            if file.name in done:
                print(f"Skipped (already applied): {file.name}")
                continue
            conn.execute(file.read_text(encoding="utf-8-sig"))
            conn.execute("INSERT INTO schema_migrations (filename) VALUES (%s)", (file.name,))
            print(f"Applied: {file.name}")
    print("Migrations finished.")


if __name__ == "__main__":
    main()
