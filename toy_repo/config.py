"""Application configuration values."""

import os

APP_ENV = os.environ.get("APP_ENV", "development")
DEBUG = APP_ENV == "development"
PORT = int(os.environ.get("PORT", "8080"))
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///:memory:")
