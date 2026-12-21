"""
Authentication: who is this person?

Users live in a small SQLite file (users.db). Passwords are stored only as
bcrypt hashes, never as plain text. Roles are stored here and are the single
trusted source for a user's role.

Command line (used to create the first admin and other users):
    python authentication.py create-user <username> <role>
    python authentication.py list-users
    python authentication.py set-active <username> yes|no
"""
import getpass
import os
import re
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import bcrypt
from dotenv import load_dotenv

load_dotenv()

ROLES = ("Admin", "HR", "IT", "Employee")
DB_PATH = Path(os.getenv("USERS_DB_PATH") or (Path(__file__).resolve().parent / "users.db"))

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_BYTES = 72  # bcrypt ignores everything after 72 bytes
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_MINUTES = 5
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")

GENERIC_LOGIN_ERROR = "Invalid username or password."
LOCKED_ERROR = f"Too many failed attempts. Please try again in {LOCKOUT_MINUTES} minutes."

# Built from the constant ROLES tuple above (never from user input).
_ROLE_LIST = ", ".join(f"'{role}'" for role in ROLES)
_CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    password_hash   TEXT    NOT NULL,
    role            TEXT    NOT NULL CHECK (role IN ({_ROLE_LIST})),
    is_active       INTEGER NOT NULL DEFAULT 1,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until    TEXT,
    created_at      TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

# Used to spend the same time on unknown usernames as on real ones, so response
# time does not reveal which usernames exist.
_DUMMY_HASH = bcrypt.hashpw(b"dummy-password", bcrypt.gensalt())


class AuthError(Exception):
    """Raised when a login fails. The message is safe to show to the user."""


@contextmanager
def _db():
    """Open the users database, commit on success, roll back on error."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(_CREATE_TABLE_SQL)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _public(row) -> dict:
    """The only user fields the rest of the app ever sees (never the hash)."""
    return {"id": row["id"], "username": row["username"], "role": row["role"]}


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    data = (password or "").encode("utf-8")
    if len(password or "") < MIN_PASSWORD_LENGTH or len(data) > MAX_PASSWORD_BYTES:
        raise ValueError(
            f"Password must be {MIN_PASSWORD_LENGTH} to {MAX_PASSWORD_BYTES} bytes long."
        )
    return bcrypt.hashpw(data, bcrypt.gensalt()).decode("ascii")


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------
def create_user(username: str, password: str, role: str) -> int:
    """Create an account. Returns the new user id."""
    username = (username or "").strip()
    if not USERNAME_PATTERN.match(username):
        raise ValueError(
            "Username must be 3-32 characters: letters, numbers, dot, dash or underscore."
        )
    if role not in ROLES:
        raise ValueError(f"Role must be one of: {', '.join(ROLES)}.")

    password_hash = hash_password(password)
    try:
        with _db() as conn:
            cursor = conn.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                (username, password_hash, role),
            )
            return cursor.lastrowid
    except sqlite3.IntegrityError:
        raise ValueError(f"User '{username}' already exists.")


def authenticate(username: str, password: str) -> dict:
    """
    Check a username and password. Returns {"id", "username", "role"}.
    Raises AuthError (with a safe message) on any failure.
    """
    username = (username or "").strip()
    password_bytes = (password or "").encode("utf-8")

    with _db() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

        if row is None or not row["is_active"]:
            bcrypt.checkpw(b"x", _DUMMY_HASH)  # same cost as a real check
            raise AuthError(GENERIC_LOGIN_ERROR)

        if row["locked_until"] and datetime.fromisoformat(row["locked_until"]) > datetime.now(timezone.utc):
            raise AuthError(LOCKED_ERROR)

        password_ok = len(password_bytes) <= MAX_PASSWORD_BYTES and bcrypt.checkpw(
            password_bytes, row["password_hash"].encode("ascii")
        )

        if not password_ok:
            attempts = row["failed_attempts"] + 1
            if attempts >= MAX_FAILED_ATTEMPTS:
                locked_until = (datetime.now(timezone.utc) + timedelta(minutes=LOCKOUT_MINUTES)).isoformat()
                conn.execute(
                    "UPDATE users SET failed_attempts = 0, locked_until = ? WHERE id = ?",
                    (locked_until, row["id"]),
                )
            else:
                conn.execute(
                    "UPDATE users SET failed_attempts = ? WHERE id = ?", (attempts, row["id"])
                )
            conn.commit()  # must save the counter BEFORE raising (raising rolls back)
            raise AuthError(GENERIC_LOGIN_ERROR)

        conn.execute(
            "UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?",
            (row["id"],),
        )
        return _public(row)


def get_user_by_id(user_id: int) -> dict | None:
    """
    Load a user from the trusted database. Returns None if the user does not
    exist or has been disabled. Authorization re-reads the user through this
    function on every request, so a disabled account loses access at once.
    """
    with _db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE id = ? AND is_active = 1", (user_id,)
        ).fetchone()
    return _public(row) if row else None


def find_user(username: str) -> dict | None:
    """Look up an active user by name (used by scripts and tests)."""
    with _db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? AND is_active = 1", (username,)
        ).fetchone()
    return _public(row) if row else None


def list_users() -> list[dict]:
    """For the admin dashboard. Never includes password hashes."""
    with _db() as conn:
        rows = conn.execute(
            "SELECT id, username, role, is_active, created_at FROM users ORDER BY id"
        ).fetchall()
    return [dict(row) for row in rows]


def set_user_active(username: str, active: bool) -> bool:
    with _db() as conn:
        cursor = conn.execute(
            "UPDATE users SET is_active = ? WHERE username = ?", (1 if active else 0, username)
        )
        return cursor.rowcount == 1


# ---------------------------------------------------------------------------
# Command line tool
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    usage = (
        "Usage:\n"
        "  python authentication.py create-user <username> <role>\n"
        "  python authentication.py list-users\n"
        "  python authentication.py set-active <username> yes|no"
    )
    args = sys.argv[1:]

    try:
        if args[:1] == ["create-user"] and len(args) == 3:
            password = getpass.getpass("Password: ")
            if password != getpass.getpass("Repeat password: "):
                raise ValueError("Passwords do not match.")
            user_id = create_user(args[1], password, args[2])
            print(f"Created user '{args[1]}' with role {args[2]} (id {user_id}).")

        elif args[:1] == ["list-users"]:
            for u in list_users():
                print(f"{u['id']:>3}  {u['username']:<20} {u['role']:<9} active={bool(u['is_active'])}")

        elif args[:1] == ["set-active"] and len(args) == 3 and args[2] in ("yes", "no"):
            print("Updated." if set_user_active(args[1], args[2] == "yes") else "User not found.")

        else:
            print(usage)
    except ValueError as error:
        print("Error:", error)