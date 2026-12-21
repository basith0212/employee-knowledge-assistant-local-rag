import time

import psycopg
import streamlit as st

from authentication import AuthError, authenticate, list_users
from authorization import UPLOAD_PERMISSIONS, AuthorizationError, resolve_user
from embedding_model import EmbeddingError
from ollama_client import OllamaError
from rag_pipeline import (
    answer_question,
    approve_document,
    reject_document,
    submit_document,
)
from vector_database import (
    VALID_DEPARTMENTS,
    list_documents,
    update_document_department,
)

IDLE_TIMEOUT_SECONDS = 30 * 60

st.set_page_config(page_title="Secure Employee Knowledge Assistant", page_icon="🔐")


# ---------------------------------------------------------------------------
# Session helpers
# SECURITY: session_state holds only the user's id. The role is always
# re-read from the trusted users database, never stored in the session.
# ---------------------------------------------------------------------------
def logout(message: str | None = None):
    st.session_state.clear()
    if message:
        st.session_state["login_notice"] = message
    st.rerun()


def get_current_user() -> dict | None:
    """Return the trusted, logged-in user, or None."""
    user_id = st.session_state.get("user_id")
    if user_id is None:
        return None

    if time.time() - st.session_state.get("last_active", 0) > IDLE_TIMEOUT_SECONDS:
        logout("You were logged out after 30 minutes of inactivity.")

    try:
        user = resolve_user({"id": user_id})  # fresh role from the database
    except AuthorizationError:
        logout("Your session is no longer valid. Please log in again.")

    st.session_state["last_active"] = time.time()
    return user


def show_error(error: Exception):
    """Turn expected errors into readable messages instead of a crash."""
    if isinstance(error, AuthorizationError):
        st.error(f"Access denied: {error}")
    elif isinstance(error, EmbeddingError):
        st.error(f"Embedding problem: {error}")
    elif isinstance(error, OllamaError):
        st.error(f"Ollama problem: {error}")
    elif isinstance(error, psycopg.Error):
        st.error(f"Database problem. Is PostgreSQL running and migrated? ({error})")
    else:  # ValueError and similar: the message was written for users
        st.error(str(error))


EXPECTED_ERRORS = (
    AuthorizationError, ValueError, EmbeddingError, OllamaError, psycopg.Error,
)


def flash(kind: str, message: str):
    """Show a message after the next rerun (used after admin actions)."""
    st.session_state["flash"] = (kind, message)


def show_flash():
    if "flash" in st.session_state:
        kind, message = st.session_state.pop("flash")
        getattr(st, kind)(message)


# ---------------------------------------------------------------------------
# Login page
# ---------------------------------------------------------------------------
def login_page():
    st.title("🔐 Employee Knowledge Assistant")
    st.caption("Please log in to continue.")

    notice = st.session_state.pop("login_notice", None)
    if notice:
        st.info(notice)

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")

    if submitted:
        try:
            user = authenticate(username, password)
        except AuthError as error:
            st.error(str(error))  # same message for unknown user and wrong password
            return
        st.session_state.clear()
        st.session_state["user_id"] = user["id"]
        st.session_state["last_active"] = time.time()
        st.rerun()


# ---------------------------------------------------------------------------
# Page: Ask Questions
# ---------------------------------------------------------------------------
def chat_page(user: dict):
    st.header("Ask a Question")
    st.caption(
        "Answers use only approved documents that your role is allowed to read."
    )

    with st.form("question_form"):
        question = st.text_input(
            "Ask a Question:",
            placeholder="How many annual leave days are available?",
        )
        ask_clicked = st.form_submit_button("Ask")

    if not ask_clicked:
        return
    if not question.strip():
        st.warning("Please type a question.")
        return

    try:
        with st.spinner("Searching documents and generating the answer..."):
            result = answer_question(question, user)
    except EXPECTED_ERRORS as error:
        show_error(error)
        return

    if result["blocked"]:
        st.warning(result["answer"])
        return

    st.subheader("AI Answer:")
    st.write(result["answer"])

    if result["sources"]:
        st.subheader("Source:")
        for source in result["sources"]:
            page = source["page_number"] if source["page_number"] else "N/A"
            st.write(f"**{source['document_name']}**  \nPage: {page}")


# ---------------------------------------------------------------------------
# Page: Upload Document
# ---------------------------------------------------------------------------
def upload_page(user: dict):
    st.header("Upload Documents")

    # The dropdown only OFFERS what this role may do. The backend re-checks.
    departments = UPLOAD_PERMISSIONS.get(user["role"], [])
    if not departments:
        st.warning("Your role cannot upload documents.")
        return

    department = st.selectbox("Document department", departments)
    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files (maximum 10 MB each)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    st.caption(
        "Every file is inspected for suspicious instructions. Clean files are "
        "approved automatically; suspicious files wait for an administrator."
    )

    if not st.button("Submit Documents"):
        return
    if not uploaded_files:
        st.warning("Please choose at least one file first.")
        return

    for uploaded_file in uploaded_files:
        try:
            with st.spinner(f"Inspecting and processing {uploaded_file.name}..."):
                result = submit_document(
                    user, uploaded_file.name, uploaded_file.getvalue(), department
                )
        except EXPECTED_ERRORS as error:
            st.error(f"{uploaded_file.name}: {error}")
            continue

        if result["status"] == "Approved":
            st.success(
                f"{result['document_name']} ({result['department']}): inspection passed "
                f"(score {result['score']}). Status: **Approved**, {result['chunks']} chunks stored."
            )
        else:
            st.warning(
                f"{result['document_name']} ({result['department']}): flagged as suspicious "
                f"(score {result['score']}). Status: **Pending Review**. "
                "It is not searchable until an administrator approves it."
            )
        # Plain text only: this summary contains rule names, not document text.
        st.caption(result["summary"])


# ---------------------------------------------------------------------------
# Page: Documents
# ---------------------------------------------------------------------------
def documents_page(user: dict):
    st.header("Documents")
    try:
        documents = list_documents(user)
    except EXPECTED_ERRORS as error:
        show_error(error)
        return

    if not documents:
        st.info("No documents available for your role yet.")
        return

    st.dataframe(
        [
            {
                "Name": d["document_name"],
                "Department": d["department"],
                "Status": d["status"],
                "Uploaded by": d["uploaded_by"],
                "Chunks": d["chunks"],
            }
            for d in documents
        ],
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Page: Admin Dashboard
# ---------------------------------------------------------------------------
def admin_page(user: dict):
    st.header("Admin Dashboard")
    show_flash()

    users_tab, documents_tab = st.tabs(["Registered users", "Documents and review"])

    with users_tab:
        # list_users() never returns password hashes.
        st.dataframe(
            [
                {
                    "ID": u["id"],
                    "Username": u["username"],
                    "Role": u["role"],
                    "Active": "Yes" if u["is_active"] else "No",
                    "Created": u["created_at"],
                }
                for u in list_users()
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Create or disable users from the terminal: python authentication.py")

    with documents_tab:
        try:
            documents = list_documents(user)  # Admin: every document
        except EXPECTED_ERRORS as error:
            show_error(error)
            return

        pending = sum(1 for d in documents if d["status"] == "Pending Review")
        st.write(f"**{len(documents)}** documents, **{pending}** waiting for review.")

        choice = st.selectbox(
            "Show", ["Pending Review", "All", "Approved", "Rejected"]
        )
        shown = [d for d in documents if choice == "All" or d["status"] == choice]
        if not shown:
            st.info("No documents in this view.")

        for doc in shown:
            label = f"#{doc['id']}  {doc['document_name']}  |  {doc['department']}  |  {doc['status']}"
            with st.expander(label, expanded=doc["status"] == "Pending Review"):
                st.write(
                    f"Uploaded by **{doc['uploaded_by']}** on {doc['uploaded_at']:%Y-%m-%d %H:%M}. "
                    f"Chunks stored: {doc['chunks']}. Inspection score: {doc['inspection_score']}."
                )
                if doc["reviewed_by"]:
                    st.write(f"Last reviewed by: {doc['reviewed_by']}")

                st.write("Security inspection findings:")
                # st.code shows text exactly as is (no markdown, no HTML).
                st.code(doc["inspection_findings"] or "(none)", language=None)

                new_department = st.selectbox(
                    "Department",
                    VALID_DEPARTMENTS,
                    index=VALID_DEPARTMENTS.index(doc["department"]),
                    key=f"department_{doc['id']}",
                )

                approve_col, reject_col, save_col = st.columns(3)

                if doc["status"] != "Approved" and approve_col.button(
                    "Approve", key=f"approve_{doc['id']}"
                ):
                    try:
                        with st.spinner("Indexing the document..."):
                            approve_document(doc["id"], user, department=new_department)
                        flash("success", f"{doc['document_name']} approved.")
                        st.rerun()
                    except EXPECTED_ERRORS as error:
                        show_error(error)

                if doc["status"] != "Rejected" and reject_col.button(
                    "Reject", key=f"reject_{doc['id']}"
                ):
                    try:
                        reject_document(doc["id"], user)
                        flash("warning", f"{doc['document_name']} rejected.")
                        st.rerun()
                    except EXPECTED_ERRORS as error:
                        show_error(error)

                if doc["status"] == "Approved" and new_department != doc["department"]:
                    if save_col.button("Save department", key=f"save_{doc['id']}"):
                        try:
                            update_document_department(doc["id"], new_department, user)
                            flash("success", f"{doc['document_name']} moved to {new_department}.")
                            st.rerun()
                        except EXPECTED_ERRORS as error:
                            show_error(error)


# ---------------------------------------------------------------------------
# Main: decide what to show
# ---------------------------------------------------------------------------
current_user = get_current_user()

if current_user is None:
    login_page()
    st.stop()  # nothing below runs for anonymous visitors

pages = {"Ask Questions": chat_page}
if UPLOAD_PERMISSIONS.get(current_user["role"]):
    pages["Upload Document"] = upload_page
pages["Documents"] = documents_page
if current_user["role"] == "Admin":
    pages["Admin Dashboard"] = admin_page

with st.sidebar:
    st.title("🔐 Knowledge Assistant")
    st.write(f"Logged in as **{current_user['username']}**")
    st.write(f"Role: **{current_user['role']}**")
    selected_page = st.radio("Menu", list(pages))
    if st.button("Logout"):
        logout("You have been logged out.")

pages[selected_page](current_user)