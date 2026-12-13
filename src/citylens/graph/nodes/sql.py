import json
from datetime import date
from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage

from citylens.core.config import get_settings
from citylens.llm.factory import LLMFactory
from citylens.state.chat import ChatState
from citylens.state.sql import SQLParameters

DATASET_START = date(2025, 1, 1)
DATASET_END = date(2025, 1, 31)

SYSTEM_PROMPT = """
Extract structured parameters from the user's NYC 311 analytics request.

Supported aggregations:
- count: number of service requests.
- avg_resolution_hours: average resolution time in hours.
- top: ranking groups by the number of requests.

Supported boroughs:
- MANHATTAN
- BROOKLYN
- QUEENS
- BRONX
- STATEN ISLAND

Supported group_by values:
- borough
- complaint_type
- agency
- status

Rules:
- Return null for unspecified parameters.
- An unspecified borough means all boroughs.
- An unspecified complaint_type means all complaint categories.
- Use dates in YYYY-MM-DD format.
- Both dates are inclusive.
- For a single day, use the same start_date and end_date.
- Do not change explicitly requested dates.
- Do not invent missing parameters.
- If the requested operation is unsupported or unclear,
  leave aggregation null.
- If previous parameters are provided, preserve them when
  the user is answering a clarification.
- If the user starts a new analytics request,
  extract new parameters instead.
- Do not generate SQL.
""".strip()


class SQLWorkflow:
    @staticmethod
    @lru_cache(maxsize=1)
    def get_llm() -> BaseChatModel:
        return LLMFactory.create(
            get_settings(),
            disable_streaming=True,
        )

    @staticmethod
    async def extract(state: ChatState) -> dict[str, object]:
        user_message = state["messages"][-1].text

        previous_question = state.get("sql_question")

        if (
            previous_question
            and len(state["messages"]) >= 2
            and state["messages"][-2].text == previous_question
        ):
            previous_parameters = json.dumps(
                state.get("sql_parameters", {}),
                ensure_ascii=False,
            )

            user_message = (
                f"Previous parameters: {previous_parameters}\n"
                f"Clarification question: {previous_question}\n"
                f"Latest user request: {user_message}"
            )

        messages: list[AnyMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_message),
        ]

        llm = SQLWorkflow.get_llm()

        extractor = llm.with_structured_output(
            SQLParameters,
            method="json_schema",
        )

        result = await extractor.ainvoke(
            messages,
            config={"tags": ["nostream"]},
        )

        if not isinstance(result, SQLParameters):
            raise ValueError("Invalid SQL parameters")

        return {
            "sql_parameters": result.model_dump(mode="json"),
        }

    @staticmethod
    def validate(state: ChatState) -> dict[str, object]:
        parameters = SQLParameters.model_validate(state["sql_parameters"])

        missing_fields: list[str] = []
        question: str | None = None

        if parameters.aggregation is None:
            missing_fields.append("aggregation")

        if parameters.aggregation == "top" and parameters.group_by is None:
            missing_fields.append("group_by")

        if parameters.start_date and parameters.end_date is None:
            missing_fields.append("end_date")

        if parameters.end_date and parameters.start_date is None:
            missing_fields.append("start_date")

        if "aggregation" in missing_fields:
            question = (
                "Would you like to count requests, calculate average "
                "resolution time, or rank groups of requests?"
            )

        elif "group_by" in missing_fields:
            question = "What would you like to group the results by?"

        elif "start_date" in missing_fields:
            question = "What is the start date?"

        elif "end_date" in missing_fields:
            question = "What is the end date?"

        elif (
            parameters.start_date
            and parameters.end_date
            and parameters.start_date > parameters.end_date
        ):
            question = "The start date must not be after the end date."

        elif (parameters.start_date and parameters.start_date < DATASET_START) or (
            parameters.end_date and parameters.end_date > DATASET_END
        ):
            question = (
                "The available dataset covers January 2025 only. "
                "Please specify a date range within this month."
            )

        elif parameters.limit is not None and not 1 <= parameters.limit <= 100:
            question = "Please specify a limit between 1 and 100."

        if question is None:
            if parameters.start_date is None:
                parameters.start_date = DATASET_START

            if parameters.end_date is None:
                parameters.end_date = DATASET_END

            if parameters.aggregation == "top" and parameters.limit is None:
                parameters.limit = 5

        return {
            "sql_parameters": parameters.model_dump(mode="json"),
            "sql_missing_fields": missing_fields,
            "sql_question": question,
        }

    @staticmethod
    def respond(state: ChatState) -> ChatState:
        question = state.get("sql_question")

        if question:
            response = question
        else:
            response = (
                "SQL parameters are ready. Query execution is not implemented yet."
            )

        messages: list[AnyMessage] = [AIMessage(content=response)]

        return {"messages": messages}
