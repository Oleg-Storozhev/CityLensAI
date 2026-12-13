from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from citylens.graph.nodes.general_chat import GeneralChat
from citylens.graph.nodes.intent import IntentClassifier
from citylens.graph.nodes.pending import PendingWorkflow
from citylens.graph.nodes.sql import SQLWorkflow
from citylens.state.chat import ChatState

builder = StateGraph(ChatState)

builder.add_node("intent_classifier", IntentClassifier.classify)
builder.add_node("general_chat", GeneralChat.generate_response)
builder.add_node("sql_extract", SQLWorkflow.extract)
builder.add_node("sql_validate", SQLWorkflow.validate)
builder.add_node("sql_respond", SQLWorkflow.respond)
builder.add_node("rag", PendingWorkflow.respond)

builder.add_edge(START, "intent_classifier")

builder.add_conditional_edges(
    "intent_classifier",
    IntentClassifier.route,
    {
        "general": "general_chat",
        "sql": "sql_extract",
        "rag": "rag",
    },
)

builder.add_edge("sql_extract", "sql_validate")
builder.add_edge("sql_validate", "sql_respond")

builder.add_edge("general_chat", END)
builder.add_edge("sql_respond", END)
builder.add_edge("rag", END)

checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)
