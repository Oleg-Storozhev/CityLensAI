from typing import Literal, NotRequired

from langgraph.graph import MessagesState

from citylens.state.rag import RAGChunk
from citylens.state.sql import SQLRow

Intent = Literal["general", "sql", "rag", "sql_rag"]


class ChatState(MessagesState):
    intent: NotRequired[Intent]
    sql_parameters: NotRequired[dict[str, str | int | None]]
    sql_missing_fields: NotRequired[list[str]]
    sql_question: NotRequired[str | None]
    sql_result: NotRequired[list[SQLRow]]
    rag_query: NotRequired[str]
    rag_documents: NotRequired[list[RAGChunk]]
