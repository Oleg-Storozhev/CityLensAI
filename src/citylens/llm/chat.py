from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from citylens.core.config import get_settings
from citylens.llm.factory import LLMFactory


class Chat:
    @staticmethod
    @lru_cache(maxsize=1)
    def get_llm() -> BaseChatModel:
        return LLMFactory.create(get_settings())

    @staticmethod
    async def send_message(message: str) -> str:
        llm = Chat.get_llm()
        response = await llm.ainvoke([HumanMessage(content=message)])

        return response.text
