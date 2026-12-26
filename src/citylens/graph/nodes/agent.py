from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import MessagesState

from citylens.core.config import get_settings
from citylens.llm.factory import LLMFactory
from citylens.tools.analytics import calculate_percentage

TOOLS = [calculate_percentage]

SYSTEM_PROMPT = """
You are CityLens AI, an urban analytics assistant.

Use available tools when necessary.
Do not fabricate tool results.
Respond in the user's language.
""".strip()


class ToolAgent:
    @staticmethod
    @lru_cache(maxsize=1)
    def get_llm() -> BaseChatModel:
        return LLMFactory.create(get_settings())

    @staticmethod
    async def generate_response(state: MessagesState) -> MessagesState:
        llm = ToolAgent.get_llm().bind_tools(TOOLS)

        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]

        response = await llm.ainvoke(messages)

        if not isinstance(response, AIMessage):
            raise TypeError("Expected AIMessage")

        return {"messages": [response]}
