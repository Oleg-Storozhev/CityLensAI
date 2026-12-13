from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    # Application
    app_name: str = "CityLens AI"
    app_version: str = "0.1.0"
    environment: Literal["dev", "test", "prod"] = "dev"
    debug: bool = False

    # API
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=9999, ge=1, le=65535)

    # LLM
    llm_provider: Literal["groq", "ollama"] = "groq"
    llm_model: str = "openai/gpt-oss-20b"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_timeout: float = Field(default=60.0, gt=0)

    # Providers
    groq_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = "citylens"
    postgres_user: str = "citylens"
    postgres_password: SecretStr | None = None

    # RAG
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "nyc311_documents"

    embedding_model: str = "intfloat/multilingual-e5-small"

    rag_top_k: int = Field(default=5, ge=1, le=20)

    # Memory
    checkpoint_backend: Literal["memory", "redis"] = "memory"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    redis_ttl_minutes: int = Field(
        default=10080,
        ge=1,
    )

    redis_refresh_on_read: bool = True

    # Context Management
    history_token_budget: int = Field(
        default=4096,
        ge=256,
        le=32768,
    )

    # Security
    api_key: SecretStr | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
