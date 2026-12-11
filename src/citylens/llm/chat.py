from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage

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
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=message),
        ]

        llm = Chat.get_llm()
        response = await llm.ainvoke(messages)

        return response.text

    @staticmethod
    async def generate_response(state: ChatState) -> ChatState:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]

        llm = Chat.get_llm()
        response = await llm.ainvoke(messages)

        result: list[AnyMessage] = [response]

        return {"messages": result}
