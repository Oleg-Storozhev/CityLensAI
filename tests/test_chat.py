import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from pydantic import ValidationError

from citylens.api import app
from citylens.graph.nodes.general_chat import GeneralChat
from citylens.graph.nodes.intent import IntentClassifier, IntentResult
from citylens.llm.chat import Chat
from citylens.state.chat import Intent

client = TestClient(app)


@pytest.fixture(autouse=True)
def intent_model(monkeypatch: pytest.MonkeyPatch) -> Mock:
    llm = Mock()

    llm.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=IntentResult(intent="general")
    )

    monkeypatch.setattr(IntentClassifier, "get_llm", lambda: llm)

    return llm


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
    response = client.post(
        "/chat",
        json={
            "message": "",
            "thread_id": str(uuid4()),
        },
    )

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", "message"] for error in response.json()["detail"]
    )


def test_generate_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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


def test_invalid_intent() -> None:
    with pytest.raises(ValidationError):
        IntentResult.model_validate({"intent": "unknown"})


def test_intent_classifier(intent_model: Mock) -> None:
    messages: list[AnyMessage] = [HumanMessage(content="Hello!")]

    result = asyncio.run(IntentClassifier.classify({"messages": messages}))

    assert result == {"intent": "general"}

    intent_model.with_structured_output.assert_called_once_with(
        IntentResult,
        method="json_schema",
    )


@pytest.mark.parametrize(
    ("intent", "expected"),
    [
        ("sql", "SQL analytics is not available yet."),
        ("rag", "Document retrieval is not available yet."),
    ],
)
def test_conditional_routing(
    intent: Intent,
    expected: str,
    intent_model: Mock,
) -> None:
    intent_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=IntentResult(intent=intent)
    )

    response = asyncio.run(Chat.send_message("Test request", str(uuid4())))

    assert response == expected


def test_stream_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeListChatModel(responses=["Hello!"])

    monkeypatch.setattr(GeneralChat, "get_llm", lambda: llm)

    async def run_stream() -> None:
        chunks: list[str] = []

        async for chunk in Chat.stream_message("Hi", str(uuid4())):
            chunks.append(chunk)

        assert "".join(chunks) == "Hello!"
        assert len(chunks) > 1

    asyncio.run(run_stream())


def test_stream_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_stream(
        message: str,
        thread_id: str,
    ) -> AsyncIterator[str]:
        yield "Hello"
        yield "!"

    monkeypatch.setattr(Chat, "stream_message", fake_stream)

    response = client.post(
        "/chat/stream",
        json={
            "message": "Hi",
            "thread_id": str(uuid4()),
        },
    )

    assert response.status_code == 200
    assert response.text == "Hello!"
    assert response.headers["content-type"].startswith("text/plain")


@pytest.mark.parametrize(
    ("intent", "expected"),
    [
        ("sql", "SQL analytics is not available yet."),
        ("rag", "Document retrieval is not available yet."),
    ],
)
def test_stream_conditional_routing(
    intent: Intent,
    expected: str,
    intent_model: Mock,
) -> None:
    intent_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=IntentResult(intent=intent)
    )

    async def run_stream() -> None:
        chunks: list[str] = []

        async for chunk in Chat.stream_message(
            "Test request",
            str(uuid4()),
        ):
            chunks.append(chunk)

        assert "".join(chunks) == expected

    asyncio.run(run_stream())
