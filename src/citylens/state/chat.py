from typing import Literal, NotRequired

from langgraph.graph import MessagesState

Intent = Literal["general", "sql", "rag"]


class ChatState(MessagesState):
    intent: NotRequired[Intent]
