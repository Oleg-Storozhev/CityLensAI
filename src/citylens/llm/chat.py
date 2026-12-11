from typing import cast

from langchain_core.messages import AnyMessage, HumanMessage

from citylens.graph.graph import graph
from citylens.state.chat import ChatState


class Chat:
    @staticmethod
    async def send_message(message: str) -> str:
        messages: list[AnyMessage] = [HumanMessage(content=message)]

        state = cast(
            ChatState,
            await graph.ainvoke({"messages": messages}),
        )

        return state["messages"][-1].text
