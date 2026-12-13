from langchain_core.messages import (
    AnyMessage,
    BaseMessage,
    trim_messages,
)
from langchain_core.messages.utils import (
    count_tokens_approximately,
)

from citylens.core.config import get_settings


class ContextManager:
    @staticmethod
    def trim(messages: list[AnyMessage], max_tokens: int | None = None) -> list[BaseMessage]:
        if not messages:
            return []

        if max_tokens is None:
            max_tokens = get_settings().history_token_budget

        trimmed = trim_messages(
            messages,
            max_tokens=max_tokens,
            token_counter=count_tokens_approximately,
            strategy="last",
            start_on="human",
            allow_partial=False,
        )

        if not trimmed:
            return [messages[-1]]

        return trimmed
