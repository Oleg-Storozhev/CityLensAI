from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from citylens.api import app
from citylens.llm.chat import Chat

client = TestClient(app)


def test_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        Chat,
        "send_message",
        AsyncMock(return_value="Hello!"),
    )

    response = client.post("/chat", json={"message": "Hi"})

    assert response.status_code == 200
    assert response.json() == {"message": "Hello!"}


def test_empty_message() -> None:
    response = client.post("/chat", json={"message": ""})

    assert response.status_code == 422
