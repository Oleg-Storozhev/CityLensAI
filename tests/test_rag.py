import asyncio
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AnyMessage, HumanMessage

from citylens.graph.nodes.intent import IntentClassifier, IntentResult
from citylens.graph.nodes.rag import RAGWorkflow
from citylens.graph.nodes.sql import SQLWorkflow
from citylens.llm.chat import Chat
from citylens.state.rag import RAGChunk
from citylens.state.sql import SQLParameters

DOCUMENT: RAGChunk = {
    "title": "Noise Complaints",
    "url": "https://example.com/noise",
    "text": "Example noise reporting procedure.",
    "score": 0.91,
}


@pytest.fixture
def rag_mocks(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Mock, Mock]:
    intent_llm = Mock()

    intent_llm.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=IntentResult(intent="rag")
    )

    monkeypatch.setattr(
        IntentClassifier,
        "get_llm",
        lambda: intent_llm,
    )

    search = Mock(return_value=[DOCUMENT])

    monkeypatch.setattr(
        RAGWorkflow,
        "search",
        search,
    )

    llm = FakeListChatModel(responses=["You can report noise through NYC311 [1]."])

    monkeypatch.setattr(
        RAGWorkflow,
        "get_llm",
        lambda: llm,
    )

    return intent_llm, search


def test_rag_context() -> None:
    context = RAGWorkflow.format_context([DOCUMENT])

    assert DOCUMENT["title"] in context
    assert DOCUMENT["text"] in context


def test_source_citations() -> None:
    sources = RAGWorkflow.format_sources([DOCUMENT, DOCUMENT])

    assert sources.count(DOCUMENT["url"]) == 1
    assert DOCUMENT["title"] in sources


def test_rag_retrieval(
    rag_mocks: tuple[Mock, Mock],
) -> None:
    _, search = rag_mocks

    messages: list[AnyMessage] = [HumanMessage(content="How can I report noise?")]

    result = asyncio.run(
        RAGWorkflow.retrieve(
            {
                "messages": messages,
                "intent": "rag",
            }
        )
    )

    assert result["rag_documents"] == [DOCUMENT]

    search.assert_called_once_with("How can I report noise?")


@pytest.mark.parametrize("stream", [False, True])
def test_rag_workflow(
    rag_mocks: tuple[Mock, Mock],
    stream: bool,
) -> None:
    thread_id = str(uuid4())

    async def run_chat() -> str:
        if stream:
            chunks = [
                chunk
                async for chunk in Chat.stream_message(
                    "How can I report noise?",
                    thread_id,
                )
            ]

            return "".join(chunks)

        return await Chat.send_message(
            "How can I report noise?",
            thread_id,
        )

    answer = asyncio.run(run_chat())

    assert "You can report noise" in answer
    assert DOCUMENT["url"] in answer
    assert answer.count(DOCUMENT["url"]) == 1


def test_combined_workflow(
    monkeypatch: pytest.MonkeyPatch,
    rag_mocks: tuple[Mock, Mock],
) -> None:
    intent_llm, search = rag_mocks

    intent_llm.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=IntentResult(intent="sql_rag")
    )

    sql_llm = Mock()

    sql_llm.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=SQLParameters(
            aggregation="top",
            borough="BROOKLYN",
            group_by="complaint_type",
        )
    )

    monkeypatch.setattr(
        SQLWorkflow,
        "get_llm",
        lambda: sql_llm,
    )

    fetch_rows = AsyncMock(
        return_value=[
            {
                "group_name": "Noise",
                "value": 100,
            }
        ]
    )

    monkeypatch.setattr(
        SQLWorkflow,
        "fetch_rows",
        fetch_rows,
    )

    answer = asyncio.run(
        Chat.send_message(
            "What are the most common complaints in Brooklyn and how can I report them?",
            str(uuid4()),
        )
    )

    fetch_rows.assert_awaited_once()

    search.assert_called_once_with("How can I report Noise to NYC311?")

    assert DOCUMENT["url"] in answer
