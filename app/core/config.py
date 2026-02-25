"""
Configuration — all tunable constants in one place.
Override any value via environment variables (same name, upper-case).
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
    )

    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    SIMILARITY_LOW_THRESHOLD: float = 0.35
    SIMILARITY_HIGH_THRESHOLD: float = 0.65
    MIN_HISTORY_FOR_COMPARISON: int = 1
    CONTEXT_WINDOW_SIZE: int = 5

    VAGUE_WORDS: List[str] = [
        "soon", "later", "asap", "quickly", "eventually",
        "sometime", "shortly", "whenever", "someday",
        "in a bit", "in a while", "not long", "before long",
        "maybe", "perhaps", "possibly", "probably", "might",
        "around", "approximately", "roughly", "about",
        "few", "several", "many", "a lot",
        "someone", "something", "somewhere", "somehow",
        "everyone", "anyone", "the team",
        "a bit", "a little", "kind of", "sort of", "basically",
        "it", "this", "that",
        "good", "bad", "better", "worse", "okay", "fine",
        "normal", "usual", "typical", "standard",
    ]

    TEMPORAL_VAGUE: List[str] = [
        "soon", "later", "asap", "quickly", "eventually",
        "sometime", "shortly", "whenever", "someday",
        "in a bit", "in a while", "not long", "before long",
    ]

    MAX_CONVERSATION_MESSAGES: int = 100
    MAX_CONVERSATIONS: int = 1000

    # CORS: must list every origin the browser frontend is served from.
    # Wildcards ("*") are rejected by browsers when allow_credentials=True.
    # HTML/JS frontend default ports:
    #   5500 — VS Code Live Server (recommended for local dev)
    #   3000 — any Node static server (npx serve, http-server, etc.)
    # Add your own port here or override via ALLOWED_ORIGINS in .env.
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    API_KEY: str = ""
    API_KEY_HEADER: str = "X-API-Key"
    AUTH_TOKEN_SECRET: str = "change-me-in-production"
    AUTH_TOKEN_TTL_MINUTES: int = 720

    RATE_LIMIT_RPM: int = 60
    WS_RATE_LIMIT_RPM: int = 30

    SQLITE_URL: str = "sqlite:///./context_collapse.db"
    DISABLE_SQLITE: bool = False

    LOG_LEVEL: str = "INFO"
    LOG_JSON: bool = False

    # Frontend URL shown in startup log
    FRONTEND_URL: str = "http://localhost:5500"
    # Backend host/port (informational — not enforced by backend)
    BACKEND_PORT: int = 8000
    BACKEND_HOST: str = "localhost"
    # Development flag: when true, the heavy sentence-transformers model is
    # not loaded and a deterministic dummy embedder is used instead.
    DEV_NO_MODEL: bool = False


settings = Settings()
