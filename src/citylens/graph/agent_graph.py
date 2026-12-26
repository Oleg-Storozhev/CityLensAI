from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from citylens.graph.nodes.agent import TOOLS, ToolAgent

builder = StateGraph(MessagesState)

builder.add_node("agent", ToolAgent.generate_response)
builder.add_node("tools", ToolNode(TOOLS, handle_tool_errors="Tool execution failed. Check the arguments"))

builder.add_edge(START, "agent")

builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})

builder.add_edge("tools", "agent")

agent_graph = builder.compile()
