from typing import cast

from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from citylens.graph.graph import graph
from citylens.state.chat import ChatState


class Chat:
    @staticmethod
    async def send_message(message: str, thread_id: str) -> str:
        messages: list[AnyMessage] = [HumanMessage(content=message)]

        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
            },
            "run_name": "CityLens Chat",
            "tags": ["chat"],
            "metadata": {
                "thread_id": thread_id,
            },
        }

        state = cast(
            ChatState,
            await graph.ainvoke({"messages": messages}, config=config),
        )

        return state["messages"][-1].text
