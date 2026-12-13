from collections.abc import AsyncIterator
from typing import cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from citylens.graph.graph import graph as default_graph
from citylens.state.chat import ChatState


class Chat:
    graph = default_graph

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
    async def get_input(message: str, config: RunnableConfig) -> ChatState | Command:
        snapshot = await Chat.graph.aget_state(config)

        if snapshot.interrupts:
            return Command(resume=message)

        messages: list[AnyMessage] = [HumanMessage(content=message)]

        return {"messages": messages}

    @staticmethod
    async def get_response(config: RunnableConfig) -> str:
        snapshot = await Chat.graph.aget_state(config)

        if snapshot.interrupts:
            return str(snapshot.interrupts[0].value)

        state = cast(ChatState, snapshot.values)

        return state["messages"][-1].text

    @staticmethod
    async def send_message(message: str, thread_id: str) -> str:
        config = Chat.get_config(thread_id)

        graph_input = await Chat.get_input(message, config)

        await Chat.graph.ainvoke(graph_input, config=config)

        return await Chat.get_response(config)

    @staticmethod
    async def stream_message(message: str, thread_id: str) -> AsyncIterator[str]:
        config = Chat.get_config(thread_id)

        graph_input = await Chat.get_input(message, config)

        chunks: list[str] = []

        async for part in Chat.graph.astream(graph_input, config=config, stream_mode="messages", version="v2"):
            if part["type"] != "messages":
                continue

            chunk, metadata = part["data"]

            if (
                metadata.get("langgraph_node") in ("general_chat", "sql_answer", "rag_answer")
                and isinstance(chunk, AIMessage)
                and chunk.text
            ):
                text = str(chunk.text)

                chunks.append(text)

                yield text

        final_response = await Chat.get_response(config)

        if not chunks:
            yield final_response

        else:
            streamed_response = "".join(chunks)

            if final_response.startswith(streamed_response):
                remaining = final_response[len(streamed_response) :]

                if remaining:
                    yield remaining
