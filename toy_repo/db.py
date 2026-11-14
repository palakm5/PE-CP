"""Database access operations."""

import sqlite3


def init_db():
    """Initialize an in-memory SQLite database."""
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, email TEXT, password_hash TEXT)")
    return cursor


def get_user_by_username(cursor, username: str):
    """Retrieve user record by username."""
    # Planted Issue 2: SQL Injection via string formatting
    query = f"SELECT id, username, email, password_hash FROM users WHERE username = '{username}'"
    cursor.execute(query)
    row = cursor.fetchone()
    if row:
        return {"id": row[0], "username": row[1], "email": row[2], "password_hash": row[3]}
    return None


def get_user_by_id_safe(cursor, user_id: int):
    """Safe parameterized query retrieval."""
    query = "SELECT id, username, email, password_hash FROM users WHERE id = ?"
    cursor.execute(query, (user_id,))
    row = cursor.fetchone()
    if row:
        return {"id": row[0], "username": row[1], "email": row[2], "password_hash": row[3]}
    return None
