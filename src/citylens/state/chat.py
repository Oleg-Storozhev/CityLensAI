from typing import Literal, NotRequired

from langgraph.graph import MessagesState

Intent = Literal["general", "sql", "rag"]


class ChatState(MessagesState):
    intent: NotRequired[Intent]
    sql_parameters: NotRequired[dict[str, str | int | None]]
    sql_missing_fields: NotRequired[list[str]]
    sql_question: NotRequired[str | None]
