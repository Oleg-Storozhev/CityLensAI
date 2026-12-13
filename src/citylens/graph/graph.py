from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from citylens.graph.nodes.general_chat import GeneralChat
from citylens.graph.nodes.intent import IntentClassifier
from citylens.graph.nodes.rag import RAGWorkflow
from citylens.graph.nodes.sql import SQLWorkflow
from citylens.state.chat import ChatState

builder = StateGraph(ChatState)

builder.add_node("intent_classifier", IntentClassifier.classify)
builder.add_node("general_chat", GeneralChat.generate_response)

# SQL
builder.add_node("sql_extract", SQLWorkflow.extract)
builder.add_node("sql_validate", SQLWorkflow.validate)
builder.add_node("sql_ask", SQLWorkflow.ask)
builder.add_node("sql_execute", SQLWorkflow.execute)
builder.add_node("sql_answer", SQLWorkflow.generate_answer)

# RAG
builder.add_node("rag_retrieve", RAGWorkflow.retrieve)
builder.add_node("rag_answer", RAGWorkflow.generate_answer)

# Combined workflow
builder.add_node(
    "sql_rag_prepare",
    RAGWorkflow.prepare_combined,
)

builder.add_edge(START, "intent_classifier")

builder.add_conditional_edges(
    "intent_classifier",
    IntentClassifier.route,
    {
        "general": "general_chat",
        "sql": "sql_extract",
        "rag": "rag_retrieve",
        "sql_rag": "sql_rag_prepare",
    },
)

builder.add_edge("general_chat", END)

# SQL workflow
builder.add_edge("sql_extract", "sql_validate")

builder.add_conditional_edges(
    "sql_validate",
    SQLWorkflow.route,
    {
        "sql_ask": "sql_ask",
        "sql_execute": "sql_execute",
    },
)

builder.add_edge("sql_ask", "sql_extract")

builder.add_conditional_edges(
    "sql_execute",
    RAGWorkflow.route_after_sql,
    {
        "rag_retrieve": "rag_retrieve",
        "sql_answer": "sql_answer",
    },
)

builder.add_edge("sql_answer", END)

# RAG workflow
builder.add_edge("rag_retrieve", "rag_answer")
builder.add_edge("rag_answer", END)

# Combined workflow
builder.add_edge("sql_rag_prepare", "sql_extract")

checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)
