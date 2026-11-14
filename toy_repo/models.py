"""Domain models."""

from dataclasses import dataclass


@dataclass
class User:
    id: int
    username: str
    email: str
    password_hash: str


@dataclass
class Session:
    token: str
    user_id: int
    created_at: float
