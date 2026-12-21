import os

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from authorization import allowed_departments, require_admin, resolve_user

load_dotenv()

TABLE_NAME = "document_chunks"
VALID_DEPARTMENTS = ("HR", "IT", "General")
VALID_STATUSES = ("Pending Review", "Approved", "Rejected")
MAX_TOP_K = 20


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------
def get_connection():
    """Open a new connection to PostgreSQL using values from .env."""
    password = os.getenv("DB_PASSWORD")
    if not password:
        raise ValueError("DB_PASSWORD is missing. Please set it in your .env file.")

    return psycopg.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "employee_knowledge_db"),
        user=os.getenv("DB_USER", "postgres"),
        password=password,
    )


def test_connection():
    """Check that PostgreSQL works and the pgvector extension is usable."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            print("PostgreSQL:", cur.fetchone()[0])

            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.commit()

            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
            print("pgvector version:", cur.fetchone()[0])

        register_vector(conn)

        with conn.cursor() as cur:
            cur.execute("SELECT '[1,2,3]'::vector <=> '[1,2,4]'::vector;")
            print("Cosine distance test:", cur.fetchone()[0])

    print("Database connection test passed.")


# ---------------------------------------------------------------------------
# Table setup
# ---------------------------------------------------------------------------
def init_database(dimension: int):
    """
    Make sure the chunk table exists with the right vector size.
    The `documents` table must already exist (python migrate_database.py).
    """
    dimension = int(dimension)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            cur.execute("SELECT to_regclass('public.documents');")
            if cur.fetchone()[0] is None:
                raise ValueError("The 'documents' table is missing. Run: python migrate_database.py")

            cur.execute("SELECT to_regclass(%s);", (f"public.{TABLE_NAME}",))
            table_exists = cur.fetchone()[0] is not None

            if table_exists:
                cur.execute(
                    """
                    SELECT atttypmod FROM pg_attribute
                    WHERE attrelid = %s::regclass AND attname = 'embedding';
                    """,
                    (TABLE_NAME,),
                )
                existing_dimension = cur.fetchone()[0]
                if existing_dimension != dimension:
                    raise ValueError(
                        f"Table '{TABLE_NAME}' uses {existing_dimension}-dimensional vectors, "
                        f"but the embedding model produces {dimension}."
                    )

                cur.execute(
                    """
                    SELECT 1 FROM information_schema.columns
                    WHERE table_schema = 'public' AND table_name = %s
                      AND column_name = 'document_id';
                    """,
                    (TABLE_NAME,),
                )
                if cur.fetchone() is None:
                    raise ValueError(
                        f"'{TABLE_NAME}' has no document_id column. Run: python migrate_database.py"
                    )
            else:
                cur.execute(
                    f"""
                    CREATE TABLE {TABLE_NAME} (
                        id            SERIAL PRIMARY KEY,
                        document_id   INTEGER NOT NULL
                                      REFERENCES documents (id) ON DELETE CASCADE,
                        document_name TEXT    NOT NULL,
                        page_number   INTEGER,
                        chunk_index   INTEGER NOT NULL,
                        content       TEXT    NOT NULL,
                        embedding     vector({dimension}) NOT NULL
                    );
                    """
                )
                cur.execute(f"CREATE INDEX idx_chunks_document_id ON {TABLE_NAME} (document_id);")
        conn.commit()


def _table_exists(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s);", (f"public.{TABLE_NAME}",))
        return cur.fetchone()[0] is not None


# ---------------------------------------------------------------------------
# Internal pipeline functions (no user check: only rag_pipeline.py calls these,
# AFTER it has checked permissions)
# ---------------------------------------------------------------------------
def create_document_record(
    document_name: str,
    department: str,
    uploaded_by: str,
    status: str,
    inspection_score: int = 0,
    inspection_findings: str | None = None,
    stored_path: str | None = None,
) -> int:
    """Insert a row into `documents` and return its id."""
    if department not in VALID_DEPARTMENTS:
        raise ValueError(f"Invalid department '{department}'.")
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{status}'.")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents
                    (document_name, department, uploaded_by, status,
                     inspection_score, inspection_findings, stored_path)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (document_name, department, uploaded_by, status,
                 inspection_score, inspection_findings, stored_path),
            )
            document_id = cur.fetchone()[0]
        conn.commit()
    return document_id


def get_document(document_id: int) -> dict | None:
    """Internal: one document row, or None. Not for direct use by the UI."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, document_name, department, uploaded_by, status,
                       inspection_score, inspection_findings, stored_path,
                       uploaded_at, reviewed_by, reviewed_at
                FROM documents WHERE id = %s;
                """,
                (document_id,),
            )
            row = cur.fetchone()
    if row is None:
        return None
    keys = ["id", "document_name", "department", "uploaded_by", "status",
            "inspection_score", "inspection_findings", "stored_path",
            "uploaded_at", "reviewed_by", "reviewed_at"]
    return dict(zip(keys, row))


def update_document_status(
    document_id: int, new_status: str, reviewed_by: str, stored_path: str | None = None
) -> bool:
    """Internal: change a document's status. The caller must authorize first."""
    if new_status not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'.")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE documents
                SET status = %s, reviewed_by = %s, reviewed_at = now(),
                    stored_path = COALESCE(%s, stored_path)
                WHERE id = %s;
                """,
                (new_status, reviewed_by, stored_path, document_id),
            )
            updated = cur.rowcount == 1
        conn.commit()
    return updated


def count_document_chunks(document_id: int) -> int:
    with get_connection() as conn:
        if not _table_exists(conn):
            return 0
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE document_id = %s;", (document_id,)
            )
            return cur.fetchone()[0]


def store_embeddings(chunks: list[dict], embeddings: list[list[float]], document_id: int) -> int:
    """
    Save the chunks and vectors of ONE document.

    Chunks are linked to the document by document_id, so they inherit its
    department and status. Old chunks of the same document_id are replaced.
    (Matching by file name, as before, would let one user overwrite another's file.)
    """
    if not chunks:
        return 0
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Got {len(chunks)} chunks but {len(embeddings)} embeddings. They must match."
        )

    init_database(len(embeddings[0]))

    rows = [
        (
            document_id,
            chunk["metadata"]["source"],
            chunk["metadata"]["page"],
            chunk["metadata"]["chunk_index"],
            chunk["text"],
            np.array(vector, dtype=np.float32),
        )
        for chunk, vector in zip(chunks, embeddings)
    ]

    with get_connection() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM documents WHERE id = %s;", (document_id,))
            if cur.fetchone() is None:
                raise ValueError(f"Document {document_id} does not exist.")

            cur.execute(f"DELETE FROM {TABLE_NAME} WHERE document_id = %s;", (document_id,))
            cur.executemany(
                f"""
                INSERT INTO {TABLE_NAME}
                    (document_id, document_name, page_number, chunk_index, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s);
                """,
                rows,
            )
        conn.commit()

    return len(rows)


# ---------------------------------------------------------------------------
# Secure search
# ---------------------------------------------------------------------------
def search_similar_chunks(query_embedding: list[float], user: dict, top_k: int = 5) -> list[dict]:
    """
    Return the top_k most similar chunks THIS USER is allowed to see.

    SECURITY:
    - The departments come from the trusted role (allowed_departments), never
      from a function argument or the UI.
    - Only documents with status 'Approved' are searched.
    - Both rules are applied inside PostgreSQL's WHERE clause, so unauthorized
      chunks are never loaded into Python and never reach the LLM.
    """
    departments = allowed_departments(user)  # raises AuthorizationError if not logged in
    if not departments:
        return []

    top_k = max(1, min(int(top_k), MAX_TOP_K))
    query_vector = np.array(query_embedding, dtype=np.float32)

    with get_connection() as conn:
        if not _table_exists(conn):
            return []

        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT d.id, d.document_name, d.department, c.page_number,
                       c.chunk_index, c.content,
                       1 - (c.embedding <=> %s) AS similarity
                FROM {TABLE_NAME} c
                JOIN documents d ON d.id = c.document_id
                WHERE d.status = 'Approved'
                  AND d.department = ANY(%s::text[])
                ORDER BY c.embedding <=> %s
                LIMIT %s;
                """,
                (query_vector, departments, query_vector, top_k),
            )
            results = cur.fetchall()

    return [
        {
            "document_id": doc_id,
            "document_name": name,
            "department": department,
            "page_number": page,
            "chunk_index": index,
            "content": content,
            "similarity": float(similarity),
        }
        for doc_id, name, department, page, index, content, similarity in results
    ]


# ---------------------------------------------------------------------------
# Listing and admin actions (these check the user themselves)
# ---------------------------------------------------------------------------
def list_documents(user: dict) -> list[dict]:
    """
    Documents this user may know about.
      Admin  : every document, with inspection findings.
      Others : approved documents in their departments, plus their own uploads.
    """
    trusted = resolve_user(user)
    is_admin = trusted["role"] == "Admin"

    with get_connection() as conn:
        chunks_exist = _table_exists(conn)
        # These two fragments are constants chosen here, not user input.
        count_sql = "COUNT(c.id)" if chunks_exist else "0"
        join_sql = f"LEFT JOIN {TABLE_NAME} c ON c.document_id = d.id" if chunks_exist else ""

        if is_admin:
            where_sql, params = "TRUE", ()
        else:
            where_sql = (
                "((d.status = 'Approved' AND d.department = ANY(%s::text[])) "
                "OR d.uploaded_by = %s)"
            )
            params = (allowed_departments(trusted), trusted["username"])

        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT d.id, d.document_name, d.department, d.uploaded_by, d.status,
                       d.inspection_score, d.inspection_findings, d.uploaded_at,
                       d.reviewed_by, {count_sql}
                FROM documents d
                {join_sql}
                WHERE {where_sql}
                GROUP BY d.id
                ORDER BY d.uploaded_at DESC, d.id DESC;
                """,
                params,
            )
            rows = cur.fetchall()

    keys = ["id", "document_name", "department", "uploaded_by", "status",
            "inspection_score", "inspection_findings", "uploaded_at",
            "reviewed_by", "chunks"]
    documents = [dict(zip(keys, row)) for row in rows]

    if not is_admin:
        for doc in documents:
            doc["inspection_findings"] = None  # findings quote document text: admin only
    return documents


def update_document_department(document_id: int, department: str, user: dict) -> bool:
    """Admin only. All chunks follow automatically because they inherit from the document."""
    require_admin(user)
    if department not in VALID_DEPARTMENTS:
        raise ValueError(f"Invalid department '{department}'.")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE documents SET department = %s WHERE id = %s;", (department, document_id)
            )
            updated = cur.rowcount == 1
        conn.commit()
    return updated


# ---------------------------------------------------------------------------
# Manual commands
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    command = sys.argv[1] if len(sys.argv) > 1 else "test"

    if command == "test":
        test_connection()

    elif command == "stats":
        # Direct database view for the project owner (not available inside the app).
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT d.id, d.document_name, d.department, d.status, COUNT(c.id)
                    FROM documents d
                    LEFT JOIN {TABLE_NAME} c ON c.document_id = d.id
                    GROUP BY d.id ORDER BY d.id;
                    """
                )
                for doc_id, name, department, status, chunks in cur.fetchall():
                    print(f"  id={doc_id}  {name} | {department} | {status} | {chunks} chunks")
    else:
        print("Usage: python vector_database.py [test | stats]")