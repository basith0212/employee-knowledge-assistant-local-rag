"""
One-time (and safe to repeat) database migration for the security upgrade.

  python migrate_database.py --check   -> only inspect, change nothing
  python migrate_database.py           -> inspect, migrate, verify

Everything runs in ONE transaction. If any step or the final verification
fails, PostgreSQL rolls all changes back and your data stays as it was.
"""
import sys

from vector_database import TABLE_NAME, get_connection

# Columns the existing code created in Phase 6. We refuse to migrate if any
# of them is missing, because that would mean the table is not what we expect.
REQUIRED_COLUMNS = {
    "id", "document_name", "page_number", "chunk_index", "content", "embedding",
}

LEGACY_OWNER = "system (legacy import)"


# ---------------------------------------------------------------------------
# Step 1: inspect (read-only)
# ---------------------------------------------------------------------------
def table_exists(cur, table_name: str) -> bool:
    cur.execute("SELECT to_regclass(%s);", (f"public.{table_name}",))
    return cur.fetchone()[0] is not None


def get_columns(cur, table_name: str) -> list[tuple]:
    cur.execute(
        """
        SELECT column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = %s
        ORDER BY ordinal_position;
        """,
        (table_name,),
    )
    return cur.fetchall()


def inspect_database(cur) -> dict:
    """Print what exists today. Returns facts the migration needs."""
    print("=== Inspection (nothing is changed here) ===")
    state = {"chunks_exist": False, "chunk_count": 0, "embedding_count": 0}

    if not table_exists(cur, TABLE_NAME):
        print(f"Table '{TABLE_NAME}' does not exist yet. Nothing to preserve.")
        return state

    state["chunks_exist"] = True
    columns = get_columns(cur, TABLE_NAME)
    print(f"Columns of {TABLE_NAME}:")
    for name, data_type in columns:
        print(f"  - {name} ({data_type})")

    missing = REQUIRED_COLUMNS - {name for name, _ in columns}
    if missing:
        raise SystemExit(
            f"\nSTOP: {TABLE_NAME} is missing expected columns: {sorted(missing)}.\n"
            "Nothing was changed. Paste this output so we can adapt the migration."
        )

    cur.execute(f"SELECT COUNT(*), COUNT(embedding) FROM {TABLE_NAME};")
    state["chunk_count"], state["embedding_count"] = cur.fetchone()
    print(f"\nChunks: {state['chunk_count']}   With embeddings: {state['embedding_count']}")

    if state["chunk_count"]:
        cur.execute(f"SELECT vector_dims(embedding) FROM {TABLE_NAME} LIMIT 1;")
        print(f"Vector dimension: {cur.fetchone()[0]}")

    cur.execute(
        f"""
        SELECT document_name, COUNT(*) FROM {TABLE_NAME}
        GROUP BY document_name ORDER BY document_name;
        """
    )
    print("\nExisting documents:")
    for name, count in cur.fetchall():
        print(f"  - {name}: {count} chunks")

    return state


# ---------------------------------------------------------------------------
# Step 2: migrate
# ---------------------------------------------------------------------------
def create_documents_table(cur):
    """One row per uploaded document. Permissions live here, not in the chunks."""
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id                  SERIAL PRIMARY KEY,
            document_name       TEXT        NOT NULL,
            department          TEXT        NOT NULL
                CHECK (department IN ('HR', 'IT', 'General')),
            uploaded_by         TEXT        NOT NULL,
            status              TEXT        NOT NULL DEFAULT 'Pending Review'
                CHECK (status IN ('Pending Review', 'Approved', 'Rejected')),
            inspection_score    INTEGER     NOT NULL DEFAULT 0,
            inspection_findings TEXT,
            stored_path         TEXT,
            uploaded_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
            reviewed_by         TEXT,
            reviewed_at         TIMESTAMPTZ
        );
        """
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_documents_status_department "
        "ON documents (status, department);"
    )


def link_existing_chunks(cur):
    """Add document_id to the chunks and attach every existing chunk to a document."""
    # ADD COLUMN IF NOT EXISTS: running the script again does nothing here.
    cur.execute(
        f"""
        ALTER TABLE {TABLE_NAME}
        ADD COLUMN IF NOT EXISTS document_id INTEGER
            REFERENCES documents (id) ON DELETE CASCADE;
        """
    )
    
    # Every chunk now has a document. Make that a rule the database enforces.
    cur.execute(f"ALTER TABLE {TABLE_NAME} ALTER COLUMN document_id SET NOT NULL;")

    # One documents row per legacy document name.
    # SECURITY: they start as 'Pending Review', so they are NOT searchable until
    # an admin approves them (retrieval only returns status = 'Approved').
    # Department 'General' is only a placeholder; the admin sets the real one.
    cur.execute(
        f"""
        INSERT INTO documents
            (document_name, department, uploaded_by, status, inspection_findings)
        SELECT DISTINCT c.document_name, 'General', %s, 'Pending Review',
               'Existing document from before the security upgrade. '
               'Admin must review it and set the correct department.'
        FROM {TABLE_NAME} c
        WHERE c.document_id IS NULL
          AND NOT EXISTS (
              SELECT 1 FROM documents d
              WHERE d.document_name = c.document_name AND d.uploaded_by = %s
          );
        """,
        (LEGACY_OWNER, LEGACY_OWNER),
    )

    # Point each unlinked chunk at its document.
    cur.execute(
        f"""
        UPDATE {TABLE_NAME} c
        SET document_id = d.id
        FROM documents d
        WHERE c.document_id IS NULL
          AND d.document_name = c.document_name
          AND d.uploaded_by = %s;
        """,
        (LEGACY_OWNER,),
    )

    cur.execute(
        f"CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON {TABLE_NAME} (document_id);"
    )


# ---------------------------------------------------------------------------
# Step 3: verify (any failure raises, which rolls back the whole migration)
# ---------------------------------------------------------------------------
def verify(cur, before: dict):
    print("\n=== Verification ===")

    if not before["chunks_exist"]:
        print("No chunk table yet, so there is nothing to compare.")
        return

    cur.execute(f"SELECT COUNT(*), COUNT(embedding) FROM {TABLE_NAME};")
    chunks_after, embeddings_after = cur.fetchone()
    print(f"Chunks     : before={before['chunk_count']}  after={chunks_after}")
    print(f"Embeddings : before={before['embedding_count']}  after={embeddings_after}")

    if chunks_after != before["chunk_count"] or embeddings_after != before["embedding_count"]:
        raise RuntimeError("Row or embedding count changed. Rolling back.")

    cur.execute(f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE document_id IS NULL;")
    unlinked = cur.fetchone()[0]
    print(f"Chunks without a document: {unlinked}")
    if unlinked:
        raise RuntimeError("Some chunks are not linked to a document. Rolling back.")

    cur.execute(
        "SELECT id, document_name, department, status FROM documents ORDER BY id;"
    )
    print("\ndocuments table:")
    for doc_id, name, department, status in cur.fetchall():
        print(f"  id={doc_id}  {name}  | {department} | {status}")

    print("\nVerification passed.")


def main():
    check_only = "--check" in sys.argv

    # "with conn" commits on success and rolls back if an exception escapes.
    with get_connection() as conn:
        with conn.cursor() as cur:
            before = inspect_database(cur)

            if check_only:
                print("\n--check given: no changes were made.")
                return

            print("\n=== Migrating ===")
            create_documents_table(cur)
            if before["chunks_exist"]:
                link_existing_chunks(cur)
            verify(cur, before)

        conn.commit()
        print("\nMigration committed.")


if __name__ == "__main__":
    main()