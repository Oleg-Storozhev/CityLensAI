import asyncio
from typing import cast

from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState

from citylens.graph.agent_graph import agent_graph


async def main() -> None:
    state = cast(
        MessagesState,
        await agent_graph.ainvoke(
            {
                "messages": [
                    HumanMessage(content=("Use a tool to calculate what percentage 8753 represents out of 348241."))
                ]
            },
            config={"recursion_limit": 10},
        ),
    )

    for message in state["messages"]:
        message.pretty_print()


if __name__ == "__main__":
    asyncio.run(main())
