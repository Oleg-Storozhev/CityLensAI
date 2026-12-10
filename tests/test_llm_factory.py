import pytest
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from pydantic import SecretStr

from citylens.core.config import Settings
from citylens.llm.factory import LLMFactory


def test_groq() -> None:
    settings = Settings(
        llm_provider="groq",
        groq_api_key=SecretStr("test-key"),
    )

    assert isinstance(LLMFactory.create(settings), ChatGroq)


def test_ollama() -> None:
    settings = Settings(
        llm_provider="ollama",
        llm_model="qwen3.5:4b",
    )

    assert isinstance(LLMFactory.create(settings), ChatOllama)


def test_missing_api_key() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key=None,
    )

    with pytest.raises(ValueError):
        LLMFactory.create(settings)
