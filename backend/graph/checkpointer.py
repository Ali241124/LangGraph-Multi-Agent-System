import os
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.redis import RedisSaver


# CHECKPOINTER CONFIGURATION

CHECKPOINT_DIRECTORY = Path("checkpoints")
CHECKPOINT_DIRECTORY.mkdir(parents=True, exist_ok=True)
DATABASE_PATH = CHECKPOINT_DIRECTORY / "workflow.sqlite"

DEFAULT_REDIS_URL = "redis://localhost:6379"


# CREATE CHECKPOINTER CONTEXT

def get_checkpointer(backend: str | None = None):
    """Return a LangGraph checkpointer context manager for SQLite or Redis.

    Selects the backend from the explicit ``backend`` argument or the
    ``CHECKPOINTER_BACKEND`` environment variable (defaults to ``"sqlite"``).
    """
    selected = (backend or os.getenv("CHECKPOINTER_BACKEND", "sqlite")).strip().lower()

    if selected == "redis":
        redis_url = os.getenv("REDIS_URL", DEFAULT_REDIS_URL)
        return RedisSaver.from_conn_string(redis_url)

    if selected == "sqlite":
        return SqliteSaver.from_conn_string(str(DATABASE_PATH))

    raise ValueError(
        f"Unsupported checkpointer backend: {selected!r}. Expected 'sqlite' or 'redis'."
    )
