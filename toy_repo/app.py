"""Application entry point and router."""

from toy_repo.auth import authenticate_user, generate_token
from toy_repo.db import get_user_by_username, init_db
from toy_repo.helpers import format_timestamp


def handle_login(cursor, username: str, password: str) -> dict:
    """Handle user login flow."""
    user = get_user_by_username(cursor, username)
    if not user:
        return {"status": "error", "message": "User not found"}

    if authenticate_user(user, password):
        token = generate_token(user["id"])
        return {
            "status": "success",
            "token": token,
            "logged_in_at": format_timestamp(),
        }
    return {"status": "error", "message": "Invalid credentials"}


if __name__ == "__main__":
    cursor = init_db()
    res = handle_login(cursor, "admin", "secret")
    print(res)
