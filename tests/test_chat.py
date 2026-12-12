import asyncio
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from citylens.api import app
from citylens.graph.nodes.general_chat import GeneralChat
from citylens.llm.chat import Chat

client = TestClient(app)


def test_send_message(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = Mock()
    llm.ainvoke = AsyncMock(return_value=AIMessage(content="Hello!"))

    monkeypatch.setattr(GeneralChat, "get_llm", lambda: llm)

    response = asyncio.run(Chat.send_message("Hi", thread_id=str(uuid4())))

    assert response == "Hello!"

    messages = llm.ainvoke.call_args.args[0]

    assert messages[0].type == "system"
    assert messages[1].type == "human"
    assert messages[1].content == "Hi"


def test_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        Chat,
        "send_message",
        AsyncMock(return_value="Hello!"),
    )

    response = client.post(
        "/chat",
        json={
            "message": "Hi",
            "thread_id": str(uuid4()),
        },
    )

    assert response.status_code == 200
    assert response.json() == {"message": "Hello!"}


def test_empty_message() -> None:
    response = client.post("/chat", json={"message": ""})

    assert response.status_code == 422


def test_generate_response(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = Mock()
    llm.ainvoke = AsyncMock(return_value=AIMessage(content="Hello!"))

    monkeypatch.setattr(GeneralChat, "get_llm", lambda: llm)

    messages: list[AnyMessage] = [HumanMessage(content="Hi")]

    result = asyncio.run(GeneralChat.generate_response({"messages": messages}))

    assert len(result["messages"]) == 1
    assert result["messages"][0].content == "Hello!"


def test_conversation_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = Mock()
    llm.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(content="Nice to meet you!"),
            AIMessage(content="Your name is Oleh."),
        ]
    )

    monkeypatch.setattr(GeneralChat, "get_llm", lambda: llm)

    thread_id = str(uuid4())

    async def run_chat() -> None:
        await Chat.send_message("My name is Oleh.", thread_id)

        response = await Chat.send_message(
            "What is my name?",
            thread_id,
        )

        assert response == "Your name is Oleh."

    asyncio.run(run_chat())

    messages = llm.ainvoke.call_args.args[0]

    assert len(messages) == 4
    assert messages[0].type == "system"
    assert messages[1].content == "My name is Oleh."
    assert messages[2].content == "Nice to meet you!"
    assert messages[3].content == "What is my name?"
