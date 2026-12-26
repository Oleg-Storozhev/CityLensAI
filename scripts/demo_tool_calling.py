from langchain_core.messages import AIMessage, HumanMessage

from citylens.core.config import get_settings
from citylens.llm.factory import LLMFactory
from citylens.tools.analytics import calculate_percentage


def main() -> None:
    llm = LLMFactory.create(get_settings())

    llm_with_tools = llm.bind_tools([calculate_percentage])

    message = HumanMessage(content=("Use the percentage calculation tool. What percentage is 8753 out of 348241?"))

    response = llm_with_tools.invoke([message])

    if not isinstance(response, AIMessage):
        raise TypeError("Expected AIMessage")

    print("Content:", response.content)
    print("Tool calls:", response.tool_calls)

    for tool_call in response.tool_calls:
        result = calculate_percentage.invoke(tool_call)

        print("Tool result:", result)

        final_response = llm_with_tools.invoke([message, response, result])

        print("Final response:", final_response.content)


if __name__ == "__main__":
    main()
