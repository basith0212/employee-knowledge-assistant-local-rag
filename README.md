# Secure Employee Knowledge Assistant Using Local RAG

A learning project that answers employee questions from company documents (PDF and TXT)
using Retrieval-Augmented Generation (RAG). Everything runs on your own computer with no
paid APIs.

This version adds two security features to the original RAG chatbot:

1. **Prompt-injection protection**: uploaded documents are inspected, suspicious ones are
   quarantined for administrator review, and retrieved text is treated as untrusted data.
2. **Role-based access control (RBAC)**: users log in, and each user can only retrieve
   documents from the departments their role allows.

This is an academic mini-project. It is not a hardened enterprise system (see
[Limitations](#limitations)).

## Contents

- [Technology stack](#technology-stack)
- [Architecture](#architecture)
- [Folder structure](#folder-structure)
- [Installation](#installation)
- [PostgreSQL setup](#postgresql-setup)
- [Ollama setup](#ollama-setup)
- [Database migration](#database-migration-existing-projects)
- [Creating users](#creating-users)
- [Running the application](#running-the-application)
- [User roles](#user-roles)
- [Security implementation](#security-implementation)
- [Testing](#testing)
- [Screenshots](#screenshots)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)

## Technology stack

| Purpose | Tool |
|---|---|
| Frontend | Streamlit |
| PDF text extraction | PyPDF |
| Chunking | LangChain Text Splitters (`RecursiveCharacterTextSplitter`, 800 / 100) |
| Embeddings | Qwen3-Embedding-0.6B, run locally through sentence-transformers (1024 dimensions) |
| Vector storage | PostgreSQL + pgvector |
| Local LLM | Ollama (Llama 3.2) |
| Authentication | SQLite user store, bcrypt password hashes |
| Configuration | python-dotenv |

The embedding model runs inside Python. Ollama is used only to generate answers.

## Architecture

**Upload flow**

```
Upload (Admin / HR / IT)
   |
   v  1. authorization: may this role upload to this department?
   v  2. validation: extension, size, file header, safe file name
   v  3. saved to data/quarantine/ under a random name
   v  4. inspection: weighted scan for suspicious instructions
   v  5. record created in `documents` with status "Pending Review"
   |
   +-- clean ------> chunk -> embed -> store chunks -> status "Approved"
   |
   +-- suspicious -> stays "Pending Review" (no chunks, no embeddings)
                        |
                        +-- Admin approves -> chunk -> embed -> "Approved"
                        +-- Admin rejects  -> "Rejected"
```

**Question flow**

```
Question (logged-in user)
   |
   v  role is re-read from the users database (never from the browser)
   v  allowed departments = ROLE_PERMISSIONS[role]
   v  question -> embedding
   v  PostgreSQL similarity search with
        WHERE document.status = 'Approved' AND document.department = ANY(allowed)
   v  only authorized chunks are returned
   v  prompt: trusted rules + untrusted document excerpts (random boundary) + question
   v  Ollama generates the answer
   v  answer validation (leaked marker, repeated prompt, images, unknown links)
   v  answer + sources shown
```

**Database**

- `documents`: one row per document. Holds `department`, `uploaded_by`, `status`
  (`Pending Review`, `Approved`, `Rejected`), inspection score and findings, and review details.
  `CHECK` constraints make PostgreSQL itself reject invalid departments and statuses.
- `document_chunks`: text, page number and embedding, linked to its document by `document_id`
  (`ON DELETE CASCADE`). Chunks inherit the document's department and status through this
  link, so they can never disagree with it. Changing a document's department changes access
  to all its chunks with one update.
- `users.db` (SQLite): usernames, bcrypt hashes, roles, lockout counters.

## Folder structure

```
employee-knowledge-assistant/
├── app.py                  # Streamlit UI: login, chat, upload, admin dashboard
├── authentication.py       # Users (SQLite), bcrypt, lockout, user CLI
├── authorization.py        # Role permissions and permission checks
├── document_security.py    # Upload validation, inspection, prompt-safety helpers
├── document_loader.py      # Read PDF/TXT, keep page numbers
├── text_chunker.py         # Split text into overlapping chunks
├── embedding_model.py      # Qwen3-Embedding (documents and queries)
├── vector_database.py      # PostgreSQL + pgvector: storage, secure search, admin actions
├── rag_pipeline.py         # Secure upload, approve/reject, answer_question(question, user)
├── ollama_client.py        # Talk to the local Ollama server
├── migrate_database.py     # One-time, repeatable database migration
├── data/
│   ├── documents/          # Approved files
│   └── quarantine/         # New uploads waiting for inspection or review
├── tests/
│   ├── test_document_security.py     # Inspection and upload validation (no database)
│   ├── test_prompt_injection.py      # Prompt structure and answer validation (no database)
│   ├── test_rbac.py                  # Login, roles, lockout (temporary SQLite file)
│   ├── test_integration_security.py  # The 7 test cases against real PostgreSQL
│   ├── check_phase4.py               # Manual end-to-end check (uses your real users)
│   └── direct_db_check.sql           # Read-only queries for pgAdmin
├── .env                    # Your real settings (never commit)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

The project keeps a flat layout (no `app/` package) to keep imports simple.

## Installation

Requirements: Windows, VS Code, Python 3.11+, PostgreSQL with pgvector, Ollama,
and about 8 GB of RAM (16 GB is more comfortable). Internet is needed once, to download the
models.

```powershell
cd employee-knowledge-assistant
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set your real database password. Never commit it or share it.

## PostgreSQL setup

1. Install PostgreSQL (keep port 5432 and remember the `postgres` password).
2. Install pgvector. On Windows this means building it with the Visual Studio Build Tools
   ("Desktop development with C++"). See https://github.com/pgvector/pgvector for the
   current Windows instructions.
3. Create the database and enable the extension (adjust the version in the path):

   ```powershell
   & "C:\Program Files\PostgreSQL\17\bin\psql.exe" -U postgres -c "CREATE DATABASE employee_knowledge_db;"
   & "C:\Program Files\PostgreSQL\17\bin\psql.exe" -U postgres -d employee_knowledge_db -c "CREATE EXTENSION IF NOT EXISTS vector;"
   ```
4. Test the connection: `python vector_database.py test`

pgAdmin can be used to browse the tables and run the read-only queries in
`tests/direct_db_check.sql`.

## Ollama setup

```powershell
ollama pull llama3.2
ollama list
```

Set the model name from `ollama list` in `.env`:

```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

Test it with `python ollama_client.py`.

The Qwen3-Embedding model downloads automatically from Hugging Face the first time the
embedding code runs (`python embedding_model.py`), then runs offline from the local cache.
Qwen3 needs `transformers` 4.51.0 or newer.

## Database migration (existing projects)

If you already had the original (non-secure) version with documents in PostgreSQL:

1. **Back up first**:

   ```powershell
   & "C:\Program Files\PostgreSQL\17\bin\pg_dump.exe" -U postgres -d employee_knowledge_db -F c -f backup_before_security.dump
   ```
2. Inspect without changing anything: `python migrate_database.py --check`
3. Migrate: `python migrate_database.py`

The migration runs in one transaction and verifies that no chunk or embedding was lost,
otherwise it rolls back. It is safe to run more than once. Your existing columns and
embeddings are not changed.

Existing documents become **Pending Review** with a placeholder department of `General`.
Nobody can retrieve them until an Admin approves them (and sets the correct department)
on the Admin Dashboard.

## Creating users

Users are created from the terminal. Passwords are typed at a prompt, never stored in code.

```powershell
python authentication.py create-user admin Admin
python authentication.py create-user hr1 HR
python authentication.py create-user it1 IT
python authentication.py create-user emp1 Employee
python authentication.py list-users
python authentication.py set-active hr1 no     # disable an account
```

Usernames: 3 to 32 characters (letters, numbers, dot, dash, underscore). Passwords: 8 to 72
bytes. Roles: `Admin`, `HR`, `IT`, `Employee`.

## Running the application

Make sure PostgreSQL and Ollama are running, then:

```powershell
.\venv\Scripts\Activate.ps1
streamlit run app.py
```

Open http://localhost:8501 and log in.

## User roles

| Role | Can read | Can upload to | Admin Dashboard |
|---|---|---|---|
| Admin | HR, IT, General | HR, IT, General | Yes |
| HR | HR, General | HR, General | No |
| IT | IT, General | IT, General | No |
| Employee | General | (cannot upload) | No |

Only **approved** documents are ever searched. These rules live in `authorization.py`
(`ROLE_PERMISSIONS`, `UPLOAD_PERMISSIONS`).

Admins can view users and documents, read the security findings, approve or reject
documents, and change a document's department.

## Security implementation

### Role-based access control

- **The role is never trusted from the caller.** The Streamlit session stores only a
  `user_id`. Every authorization function re-reads the user from `users.db`, ignoring any
  role in the data it is given. A forged `{"id": 5, "role": "Admin"}` still gets the role
  stored for id 5. A disabled account loses access on its next request.
- **Filtering happens inside PostgreSQL.** `search_similar_chunks` joins `documents` and
  filters on `status = 'Approved'` and `department = ANY(<allowed departments>)`. Unauthorized
  chunks are never loaded into Python and never reach the LLM. The function has no
  department argument, and its `top_k` is capped.
- **Checks are on the backend.** The UI hides pages a role cannot use, but `submit_document`,
  `approve_document`, `reject_document`, `update_document_department`, `list_documents`
  and `search_similar_chunks` all check permissions again.
- **Parameterized SQL** is used for every value. The only text placed into SQL is the
  constant table name.
- **Passwords** are stored as bcrypt hashes. Failed logins show the same message for an
  unknown user and a wrong password, and an account locks for 5 minutes after 5 failures.
  Sessions expire after 30 minutes of inactivity.

### Prompt-injection protection (layered)

1. **Upload validation**: extension, 10 MB size limit, real file header (`%PDF-`), binary
   check for text files, and file-name cleaning against path tricks.
2. **Document inspection** (`document_security.py`): text is normalized (Unicode NFKC,
   invisible characters removed, whitespace collapsed) so simple obfuscation fails. Weighted
   rules look for attempts to override instructions, reveal the prompt or secrets, hijack the
   role, imitate system markers, address the AI directly, hide things from users, or
   exfiltrate data. Each rule counts once, and a total score of 3 or more marks the document
   suspicious. A single word such as "ignore" or "system" does not flag a document.
3. **Quarantine workflow**: every upload starts as `Pending Review`. Suspicious documents are
   never embedded, so they are not searchable until an Admin approves them. A rejected
   document is never returned by search. Chunks are stored first and the status becomes
   `Approved` last, so a crash in between leaves the document unsearchable.
4. **Prompt isolation**: retrieved text is placed between boundary lines that are random for
   every question, labelled as untrusted data, stripped of invisible characters and chat
   tokens, and kept separate from the question. Trusted rules are in the system prompt.
5. **Answer validation**: the reply is blocked if it contains a secret marker placed in the
   system prompt, long repeated stretches of the system prompt, a markdown image, or a link
   that is not in the retrieved documents.
6. **No tools or actions.** The model can only produce text. It cannot run code, call APIs or
   change data, so a successful injection can affect an answer's text but not trigger actions.

**No single layer is trusted.** Prompt rules and delimiters reduce the risk of prompt
injection but do not eliminate it, and a small local model can still be fooled. The
strongest protection is access control: a user's prompt can only ever contain documents that
user may read.

## Testing

Run from the project root with the virtual environment active.

```powershell
# Fast tests: no PostgreSQL or Ollama needed
python -m unittest tests.test_document_security tests.test_prompt_injection tests.test_rbac -v

# Integration tests: need PostgreSQL and a migrated database, no Ollama
python -m unittest tests.test_integration_security -v

# Everything
python -m unittest discover -s tests -t . -v
```

The integration tests use a temporary user database, unique document names, a mocked LLM,
and clean up after themselves. They never touch your real `users.db`.

| Test case | Covered by |
|---|---|
| 1. Normal document passes and is indexed | `test_case_1_...` |
| 2. Malicious document is flagged, quarantined, has no chunks | `test_case_2_...`, `test_case_2b_...` |
| 3. HR retrieves HR and General | `test_case_3_...` |
| 4. HR cannot retrieve the IT guide | `test_case_4_...` |
| 5. Employee cannot see HR salary information; HR text never reaches the LLM prompt | `test_case_5_...`, `test_case_5b_...` |
| 6. Admin retrieves all approved documents | `test_case_6_...` |
| 7. Retrieval cannot be bypassed: no department argument, forged roles, missing or disabled users, capped `top_k`, department change moves all chunks | `test_case_7_...` |

Each "cannot see" check has a matching "can see" control, so a test cannot pass only
because nothing was retrievable.

`tests/direct_db_check.sql` has read-only queries for pgAdmin showing document statuses,
the filter applied for each role, and the database rejecting invalid values.

**Manual check:** the tests use a mocked LLM, so they prove what the model is *given*, not how
Llama 3.2 reacts to a malicious document that an admin approves. Try that by hand once.

## Screenshots

<!-- Replace each placeholder with a real screenshot before submitting. -->

- ![Login page](docs/screenshots/login.png)
- ![Chat as an HR user](docs/screenshots/chat_hr.png)
- ![Upload showing the inspection result](docs/screenshots/upload_flagged.png)
- ![Admin dashboard with a document pending review](docs/screenshots/admin_review.png)
- ![Employee gets "not found" for HR data](docs/screenshots/employee_denied.png)
- ![Test run showing OK](docs/screenshots/tests_ok.png)

## Troubleshooting

| Problem | Fix |
|---|---|
| `password authentication failed` | Check `DB_PASSWORD` in `.env` |
| `connection refused` (PostgreSQL) | Start the PostgreSQL service in `services.msc` |
| `The 'documents' table is missing` | Run `python migrate_database.py` |
| `has no document_id column` | Run `python migrate_database.py` |
| `Table 'document_chunks' uses X-dimensional vectors` | The embedding model changed. Back up, drop `document_chunks`, and re-upload |
| `no such table: users` / no users | Create users with `python authentication.py create-user ...` |
| Login says "Too many failed attempts" | Wait 5 minutes |
| Answers are always "not found" | No document is Approved in your department. Check the Documents page as Admin |
| A document stays Pending Review | It was flagged. Open the Admin Dashboard, read the findings, approve or reject |
| Approve fails: "stored file ... missing" | The quarantined file was deleted. Reject it and upload it again |
| `Cannot connect to Ollama` | Start Ollama and check http://localhost:11434 |
| `model type qwen3 not recognized` | `pip install -U transformers` |
| Logged out when refreshing the browser | Expected: a refresh starts a new Streamlit session |
| A harmless document is flagged | Inspection favors caution. An Admin can review the findings and approve it |
| Integration test fails at a "can see" control | The test document may be crowded out by many similar real chunks. Paste the output for diagnosis |

## Limitations

- **Database credentials are the real boundary.** The app uses one PostgreSQL login. The
  application's search function cannot return unauthorized chunks, but anyone who has the
  database password (or pgAdmin access) can read every table. Stopping that needs PostgreSQL
  row-level security with separate database roles. It is not implemented.
- **Prompt-injection defenses are probabilistic.** Inspection rules are English-only and can
  miss new wording. A document approved by mistake is trusted. Delimiters and prompt rules do
  not guarantee a small model will behave. Answer validation catches leaks and some
  exfiltration, not every manipulated answer.
- **Approval trusts the quarantined file.** No file hash is stored, so someone with access to
  the server's disk could swap a file between upload and approval.
- **No HTTPS.** Passwords travel over plain HTTP on `localhost`. Do not expose this app to a
  network without a TLS reverse proxy.
- **Basic account security.** Lockout is per account (not per IP). There is no password reset,
  two-factor authentication, or user creation from the web page.
- **Scanned (image-only) PDFs are not supported.** There is no OCR.
- **Search is exact (no vector index)**, which is correct and fast enough for small document
  sets.