from langchain_core.messages import AIMessage, AnyMessage

from citylens.state.chat import ChatState


class PendingWorkflow:
    @staticmethod
    def respond(state: ChatState) -> ChatState:
        if state["intent"] == "sql":
            response = "SQL analytics is not available yet."
        else:
            response = "Document retrieval is not available yet."

        messages: list[AnyMessage] = [AIMessage(content=response)]

        return {"messages": messages}
