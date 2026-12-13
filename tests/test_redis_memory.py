import asyncio
import os
from typing import TypedDict
from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class TestState(TypedDict):
    value: str


def ask(state: TestState) -> TestState:
    answer = interrupt(state["value"])

    return {"value": str(answer)}


def test_redis_checkpoint_resume() -> None:
    redis_url = os.getenv("TEST_REDIS_URL")

    if not redis_url:
        pytest.skip("TEST_REDIS_URL is not configured")

    async def run_test(url: str) -> None:
        builder = StateGraph(TestState)

        builder.add_node("ask", ask)
        builder.add_edge(START, "ask")
        builder.add_edge("ask", END)

        config: RunnableConfig = {
            "configurable": {
                "thread_id": str(uuid4()),
            }
        }

        ttl = {
            "default_ttl": 10,
            "refresh_on_read": True,
        }

        async with AsyncRedisSaver.from_conn_string(
            url,
            ttl=ttl,
        ) as checkpointer:
            await checkpointer.asetup()

            graph = builder.compile(
                checkpointer=checkpointer,
            )

            await graph.ainvoke(
                {"value": "What is your name?"},
                config=config,
            )

            snapshot = await graph.aget_state(config)

            assert snapshot.interrupts

        async with AsyncRedisSaver.from_conn_string(
            url,
            ttl=ttl,
        ) as checkpointer:
            await checkpointer.asetup()

            graph = builder.compile(
                checkpointer=checkpointer,
            )

            snapshot = await graph.aget_state(config)

            assert snapshot.interrupts

            result = await graph.ainvoke(
                Command(resume="Oleh"),
                config=config,
            )

            assert result["value"] == "Oleh"

            snapshot = await graph.aget_state(config)

            assert not snapshot.interrupts

    asyncio.run(run_test(redis_url))
