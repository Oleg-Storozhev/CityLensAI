import asyncio
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import MessagesState

from citylens.graph.agent_graph import agent_graph
from citylens.graph.nodes.agent import ToolAgent


def test_agent_tool_call(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = Mock()

    llm.bind_tools.return_value.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate_percentage",
                        "args": {"part": 25, "total": 100},
                        "id": "call_001",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The result is 25%."),
        ]
    )

    monkeypatch.setattr(ToolAgent, "get_llm", lambda: llm)

    state = cast(
        MessagesState,
        asyncio.run(agent_graph.ainvoke({"messages": [HumanMessage(content="Calculate 25 of 100")]})),
    )

    messages = state["messages"]

    assert len(messages) == 4
    assert isinstance(messages[2], ToolMessage)
    assert messages[2].content == "25.0"
    assert messages[-1].content == "The result is 25%."
