import pytest
from pydantic import SecretStr, ValidationError

from citylens.core.config import Settings


def test_settings_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_PORT", "8080")
    monkeypatch.setenv("DEBUG", "true")

    settings = Settings(_env_file=None)

    assert settings.api_port == 8080
    assert settings.debug is True


def test_invalid_port() -> None:
    with pytest.raises(ValidationError):
        Settings(api_port=70000, _env_file=None)


def test_secret_masking() -> None:
    settings = Settings(
        _env_file=None,
        groq_api_key=SecretStr("test-secret"),
    )

    assert str(settings.groq_api_key) == "**********"
