from functools import lru_cache
from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from citylens.core.config import get_settings
from citylens.llm.factory import LLMFactory
from citylens.state.chat import ChatState

SYSTEM_PROMPT = """
You are CityLens AI, an urban analytics assistant focused on
New York City.

Your responsibilities:
- Answer questions about urban infrastructure and public services.
- Provide clear, concise, and factual explanations.
- Respond in the user's language.
- Do not fabricate statistics or official city information.
- Do not claim to have access to databases or external sources.
- Acknowledge uncertainty when necessary.
""".strip()


class Chat:
    @staticmethod
    @lru_cache(maxsize=1)
    def get_llm() -> BaseChatModel:
        return LLMFactory.create(get_settings())

    @staticmethod
    async def send_message(message: str) -> str:
        messages: list[AnyMessage] = [HumanMessage(content=message)]

        state = cast(
            ChatState,
            await graph.ainvoke({"messages": messages}),
        )

        return state["messages"][-1].text

    @staticmethod
    async def generate_response(state: ChatState) -> ChatState:
        messages: list[AnyMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]

        llm = Chat.get_llm()
        response = await llm.ainvoke(messages)

        result: list[AnyMessage] = [response]

        return {"messages": result}


builder = StateGraph(ChatState)

builder.add_node("general_chat", Chat.generate_response)

builder.add_edge(START, "general_chat")
builder.add_edge("general_chat", END)

graph = builder.compile()
