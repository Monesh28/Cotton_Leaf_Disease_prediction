"""SQLite database: users (with salted password hashes) and prediction history.

Passwords are never stored in plain text. They are hashed with PBKDF2-HMAC-SHA256
(standard library) using a random per-user salt.
"""
import hashlib
import hmac
import re
import secrets
import sqlite3
from contextlib import closing
from pathlib import Path

from . import config

PBKDF2_ITERATIONS = 600_000
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.@+-]{3,50}$")
MIN_PASSWORD_LENGTH = 8


class DatabaseError(Exception):
    """Raised for unexpected database failures (shown to the user as a friendly message)."""


def get_connection(db_path=None) -> sqlite3.Connection:
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path=None) -> None:
    """Create the database file and tables if they do not exist."""
    try:
        with closing(get_connection(db_path)) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    name          TEXT    NOT NULL,
                    username      TEXT    NOT NULL UNIQUE,
                    password_hash TEXT    NOT NULL,
                    created_at    TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    filename   TEXT,
                    disease    TEXT    NOT NULL,
                    confidence REAL    NOT NULL,
                    created_at TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
    except sqlite3.Error as exc:
        raise DatabaseError(f"Could not initialise the database: {exc}") from exc


# ---- Password hashing --------------------------------------------------------
def hash_password(password: str, salt: bytes = None, iterations: int = PBKDF2_ITERATIONS) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_hex, hash_hex = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                     bytes.fromhex(salt_hex), int(iterations))
        return hmac.compare_digest(digest.hex(), hash_hex)
    except (ValueError, TypeError):
        return False


# ---- Users --------------------------------------------------------------------
def register_user(name: str, username: str, password: str, db_path=None):
    """Create a user. Returns (success, message)."""
    name, username = (name or "").strip(), (username or "").strip().lower()
    if not name:
        return False, "Please enter your name."
    if not USERNAME_PATTERN.match(username):
        return False, ("Username/email must be 3-50 characters and may contain letters, "
                       "digits and . _ @ + -")
    if len(password or "") < MIN_PASSWORD_LENGTH:
        return False, f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
    try:
        with closing(get_connection(db_path)) as conn, conn:
            conn.execute("INSERT INTO users (name, username, password_hash) VALUES (?, ?, ?)",
                         (name, username, hash_password(password)))
        return True, "Registration successful. You can now log in."
    except sqlite3.IntegrityError:
        return False, "This username/email is already registered."
    except sqlite3.Error as exc:
        raise DatabaseError(f"Registration failed because of a database error: {exc}") from exc


# Pre-computed hash used to keep login timing similar for unknown usernames.
_DUMMY_HASH = hash_password("dummy-password", salt=b"0" * 16)


def authenticate_user(username: str, password: str, db_path=None):
    """Return the user as a dict if credentials are valid, otherwise None."""
    username = (username or "").strip().lower()
    try:
        with closing(get_connection(db_path)) as conn:
            row = conn.execute(
                "SELECT id, name, username, password_hash, created_at FROM users WHERE username = ?",
                (username,)).fetchone()
    except sqlite3.Error as exc:
        raise DatabaseError(f"Login failed because of a database error: {exc}") from exc

    if row is None:
        verify_password(password or "", _DUMMY_HASH)
        return None
    if verify_password(password or "", row["password_hash"]):
        return {"id": row["id"], "name": row["name"], "username": row["username"],
                "created_at": row["created_at"]}
    return None


# ---- Prediction history ------------------------------------------------------
def save_prediction(user_id: int, filename: str, disease: str, confidence: float, db_path=None) -> None:
    try:
        with closing(get_connection(db_path)) as conn, conn:
            conn.execute(
                "INSERT INTO predictions (user_id, filename, disease, confidence) VALUES (?, ?, ?, ?)",
                (user_id, filename, disease, float(confidence)))
    except sqlite3.Error as exc:
        raise DatabaseError(f"Could not save the prediction: {exc}") from exc


def get_user_predictions(user_id: int, limit: int = 10, db_path=None):
    try:
        with closing(get_connection(db_path)) as conn:
            rows = conn.execute(
                "SELECT filename, disease, confidence, created_at FROM predictions "
                "WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user_id, limit)).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.Error as exc:
        raise DatabaseError(f"Could not load prediction history: {exc}") from exc
