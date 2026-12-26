"""Unit tests use explicit fixtures instead of a developer's local .env file."""

import os

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
