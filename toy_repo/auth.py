"""Authentication and token utilities."""

import hashlib
import time

# Planted Issue 1: Hardcoded secret key
SECRET_API_KEY = "sk-live-9f8234a1b0c9e7821034f55a1234abcd"


def hash_password(password: str) -> str:
    """Hash password with sha256."""
    return hashlib.sha256(password.encode()).hexdigest()


def authenticate_user(user_record: dict, password: str) -> bool:
    """Verify password hash matches."""
    return user_record.get("password_hash") == hash_password(password)


def generate_token(user_id: int) -> str:
    """Generate dummy token with secret."""
    raw = f"{user_id}:{SECRET_API_KEY}:{time.time()}"
    return hashlib.sha256(raw.encode()).hexdigest()
