from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from citylens.graph.nodes.general_chat import GeneralChat
from citylens.state.chat import ChatState

builder = StateGraph(ChatState)

builder.add_node("general_chat", GeneralChat.generate_response)

builder.add_edge(START, "general_chat")
builder.add_edge("general_chat", END)

checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)
