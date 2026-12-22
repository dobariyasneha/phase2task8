import os

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()


def get_connection(register=True):
    """Open a PostgreSQL connection using DATABASE_URL from the .env file."""
    url = os.getenv("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is missing. Add it to your .env file.")
    try:
        conn = psycopg.connect(url, connect_timeout=15)
    except psycopg.OperationalError as error:
        first_line = str(error).strip().splitlines()[0]
        raise SystemExit(
            "Cannot connect to the database. Check DATABASE_URL in .env "
            f"and that the database is running.\nDetails: {first_line}"
        )
    if register:
        try:
            register_vector(conn)
        except psycopg.ProgrammingError:
            conn.close()
            raise SystemExit("The pgvector extension is missing. Run: python migrate.py")
    return conn
