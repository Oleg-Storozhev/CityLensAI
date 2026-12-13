import asyncio
from datetime import date
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from citylens.graph.graph import graph
from citylens.graph.nodes.intent import IntentClassifier, IntentResult
from citylens.graph.nodes.sql import SQLWorkflow
from citylens.llm.chat import Chat
from citylens.state.sql import SQLParameters


@pytest.fixture
def sql_mocks(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Mock, Mock, AsyncMock]:
    intent_llm = Mock()

    intent_llm.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=IntentResult(intent="sql")
    )

    monkeypatch.setattr(
        IntentClassifier,
        "get_llm",
        lambda: intent_llm,
    )

    sql_llm = Mock()

    sql_llm.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=SQLParameters(aggregation="count")
    )

    monkeypatch.setattr(
        SQLWorkflow,
        "get_llm",
        lambda: sql_llm,
    )

    fetch_rows = AsyncMock(return_value=[{"group_name": None, "value": 100}])

    monkeypatch.setattr(
        SQLWorkflow,
        "fetch_rows",
        fetch_rows,
    )

    answer_llm = FakeListChatModel(responses=["There were 100 service requests."])

    monkeypatch.setattr(
        SQLWorkflow,
        "get_answer_llm",
        lambda: answer_llm,
    )

    return intent_llm, sql_llm, fetch_rows


def test_sql_default_parameters() -> None:
    parameters = SQLParameters(aggregation="count")

    result = SQLWorkflow.validate(
        {
            "messages": [],
            "sql_parameters": parameters.model_dump(mode="json"),
        }
    )

    validated = SQLParameters.model_validate(result["sql_parameters"])

    assert validated.start_date == date(2025, 1, 1)
    assert validated.end_date == date(2025, 1, 31)
    assert result["sql_question"] is None


def test_missing_sql_parameters() -> None:
    parameters = SQLParameters(aggregation="top")

    result = SQLWorkflow.validate(
        {
            "messages": [],
            "sql_parameters": parameters.model_dump(mode="json"),
        }
    )

    assert result["sql_missing_fields"] == ["group_by"]
    assert result["sql_question"] is not None


def test_invalid_date_range() -> None:
    parameters = SQLParameters(
        aggregation="count",
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 31),
    )

    result = SQLWorkflow.validate(
        {
            "messages": [],
            "sql_parameters": parameters.model_dump(mode="json"),
        }
    )

    assert result["sql_question"] is not None


def test_build_query() -> None:
    parameters = SQLParameters(
        aggregation="count",
        borough="MANHATTAN",
        complaint_type="Noise",
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 31),
    )

    query, values = SQLWorkflow.build_query(parameters)

    assert "COUNT(*)" in query.as_string()
    assert "borough = %s" in query.as_string()

    assert values == [
        date(2025, 1, 1),
        date(2025, 2, 1),
        "MANHATTAN",
        "Noise",
    ]


def test_parameterized_query() -> None:
    complaint = "Noise' OR 1=1 --"

    parameters = SQLParameters(
        aggregation="count",
        complaint_type=complaint,
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 31),
    )

    query, values = SQLWorkflow.build_query(parameters)

    assert complaint not in query.as_string()
    assert complaint in values


def test_grouped_query() -> None:
    parameters = SQLParameters(
        aggregation="top",
        group_by="complaint_type",
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 31),
        limit=5,
    )

    query, values = SQLWorkflow.build_query(parameters)

    assert 'GROUP BY "complaint_type"' in query.as_string()
    assert "LIMIT %s" in query.as_string()
    assert values[-1] == 5


def test_sql_execution(
    sql_mocks: tuple[Mock, Mock, AsyncMock],
) -> None:
    _, _, fetch_rows = sql_mocks

    response = asyncio.run(
        Chat.send_message(
            "How many requests were reported?",
            str(uuid4()),
        )
    )

    assert response == "There were 100 service requests."

    fetch_rows.assert_awaited_once()


@pytest.mark.parametrize("stream", [False, True])
def test_sql_interrupt_and_resume(
    sql_mocks: tuple[Mock, Mock, AsyncMock],
    stream: bool,
) -> None:
    intent_llm, sql_llm, fetch_rows = sql_mocks

    sql_llm.with_structured_output.return_value.ainvoke = AsyncMock(
        side_effect=[
            SQLParameters(
                aggregation="top",
                borough="MANHATTAN",
            ),
            SQLParameters(
                aggregation="top",
                borough="MANHATTAN",
                group_by="complaint_type",
            ),
        ]
    )

    thread_id = str(uuid4())
    config = Chat.get_config(thread_id)

    async def send(message: str) -> str:
        if stream:
            chunks = [
                chunk
                async for chunk in Chat.stream_message(
                    message,
                    thread_id,
                )
            ]

            return "".join(chunks)

        return await Chat.send_message(message, thread_id)

    async def run_chat() -> None:
        response = await send("Show me the top 5 in Manhattan")

        assert response == ("What would you like to group the results by?")

        snapshot = await graph.aget_state(config)

        assert snapshot.interrupts
        fetch_rows.assert_not_awaited()

        response = await send("By complaint type")

        assert response == "There were 100 service requests."

        snapshot = await graph.aget_state(config)

        assert not snapshot.interrupts

        fetch_rows.assert_awaited_once()

        parameters = fetch_rows.call_args.args[0]

        assert parameters.borough == "MANHATTAN"
        assert parameters.group_by == "complaint_type"
        assert parameters.limit == 5

    asyncio.run(run_chat())

    intent_llm.with_structured_output.return_value.ainvoke.assert_awaited_once()
