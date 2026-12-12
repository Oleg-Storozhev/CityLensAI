from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from citylens.graph.nodes.general_chat import GeneralChat
from citylens.graph.nodes.intent import IntentClassifier
from citylens.graph.nodes.pending import PendingWorkflow
from citylens.state.chat import ChatState

builder = StateGraph(ChatState)

builder.add_node("intent_classifier", IntentClassifier.classify)
builder.add_node("general_chat", GeneralChat.generate_response)
builder.add_node("sql", PendingWorkflow.respond)
builder.add_node("rag", PendingWorkflow.respond)

builder.add_edge(START, "intent_classifier")

builder.add_conditional_edges(
    "intent_classifier",
    IntentClassifier.route,
    {
        "general": "general_chat",
        "sql": "sql",
        "rag": "rag",
    },
)

builder.add_edge("general_chat", END)
builder.add_edge("sql", END)
builder.add_edge("rag", END)

checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)
