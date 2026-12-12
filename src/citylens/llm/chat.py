from collections.abc import AsyncIterator
from typing import cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from citylens.graph.graph import graph
from citylens.state.chat import ChatState


class Chat:
    @staticmethod
    def get_config(thread_id: str) -> RunnableConfig:
        return {
            "configurable": {
                "thread_id": thread_id,
            },
            "run_name": "CityLens Chat",
            "tags": ["chat"],
            "metadata": {
                "thread_id": thread_id,
            },
        }

    @staticmethod
    async def send_message(message: str, thread_id: str) -> str:
        messages: list[AnyMessage] = [HumanMessage(content=message)]

        state = cast(
            ChatState,
            await graph.ainvoke(
                {"messages": messages},
                config=Chat.get_config(thread_id),
            ),
        )

        return state["messages"][-1].text

    @staticmethod
    async def stream_message(
        message: str,
        thread_id: str,
    ) -> AsyncIterator[str]:
        messages: list[AnyMessage] = [HumanMessage(content=message)]

        emitted = False
        final_state: ChatState | None = None

        async for part in graph.astream(
            {"messages": messages},
            config=Chat.get_config(thread_id),
            stream_mode=["messages", "values"],
            version="v2",
        ):
            if part["type"] == "messages":
                chunk, metadata = part["data"]

                if (
                    metadata.get("langgraph_node") == "general_chat"
                    and isinstance(chunk, AIMessage)
                    and chunk.text
                ):
                    emitted = True
                    yield chunk.text

            elif part["type"] == "values":
                final_state = cast(ChatState, part["data"])

        if not emitted and final_state is not None:
            yield final_state["messages"][-1].text
