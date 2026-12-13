import json
from datetime import date, timedelta
from functools import lru_cache
from typing import Literal

import psycopg
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt
from psycopg import sql

from citylens.core.config import get_settings
from citylens.llm.factory import LLMFactory
from citylens.state.chat import ChatState
from citylens.state.sql import SQLParameters, SQLRow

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

ANSWER_PROMPT = """
You are CityLens AI, an NYC urban analytics assistant.

Answer the user's question using only the supplied SQL results.

Rules:
- Respond in the user's language.
- Do not invent or modify numerical results.
- Clearly mention the analyzed date range.
- The dataset covers January 2025 only.
- Dates refer to service request creation time.
- Explain that average resolution time only includes
  requests with valid closing timestamps.
- Average resolution time is measured in hours.
- A null average means there is no valid resolution data.
- An empty result means no matching groups were found.
- Grouped results may be limited to the first N rows.
- Use Markdown tables when appropriate.
- Do not generate or execute SQL.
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
        user_message = str(state["messages"][-1].text)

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
    def route(state: ChatState) -> Literal["sql_ask", "sql_execute"]:
        if state.get("sql_question"):
            return "sql_ask"

        return "sql_execute"

    @staticmethod
    def ask(state: ChatState) -> ChatState:
        question = state.get("sql_question")

        if question is None:
            raise ValueError("SQL clarification question is missing")

        answer = interrupt(question)

        if not isinstance(answer, str):
            raise ValueError("Invalid clarification response")

        messages: list[AnyMessage] = [
            AIMessage(content=question),
            HumanMessage(content=answer),
        ]

        return {"messages": messages}

    @staticmethod
    def build_query(
        parameters: SQLParameters,
    ) -> tuple[sql.Composed, list[str | int | date]]:
        if parameters.aggregation is None:
            raise ValueError("Aggregation is required")

        if parameters.start_date is None or parameters.end_date is None:
            raise ValueError("Date range is required")

        if parameters.aggregation == "top" and parameters.group_by is None:
            raise ValueError("Grouping is required for top aggregation")

        if parameters.limit is not None and not 1 <= parameters.limit <= 100:
            raise ValueError("Invalid limit")

        if parameters.aggregation == "avg_resolution_hours":
            metric = sql.SQL(
                "AVG(EXTRACT(EPOCH FROM "
                "(closed_date - created_date)) / 3600)::double precision"
            )
        else:
            metric = sql.SQL("COUNT(*)")

        conditions = [
            sql.SQL("created_date >= %s"),
            sql.SQL("created_date < %s"),
        ]

        values: list[str | int | date] = [
            parameters.start_date,
            parameters.end_date + timedelta(days=1),
        ]

        if parameters.borough:
            conditions.append(sql.SQL("borough = %s"))
            values.append(parameters.borough)

        if parameters.complaint_type:
            conditions.append(sql.SQL("STRPOS(LOWER(complaint_type), LOWER(%s)) > 0"))
            values.append(parameters.complaint_type)

        if parameters.aggregation == "avg_resolution_hours":
            conditions.append(sql.SQL("closed_date IS NOT NULL"))
            conditions.append(sql.SQL("closed_date >= created_date"))

        where_clause = sql.SQL(" AND ").join(conditions)

        if parameters.group_by:
            group = sql.Identifier(parameters.group_by)

            query = sql.SQL("""
                            SELECT {group} AS group_name,
                                {metric} AS value
                            FROM service_requests
                            WHERE {where_clause}
                            GROUP BY {group}
                            ORDER BY value DESC NULLS LAST, group_name ASC NULLS LAST
                                LIMIT %s
                            """).format(
                group=group,
                metric=metric,
                where_clause=where_clause,
            )

            values.append(
                parameters.limit or (5 if parameters.aggregation == "top" else 100)
            )

        else:
            query = sql.SQL("""
                            SELECT NULL::text AS group_name,
                    {metric} AS value
                            FROM service_requests
                            WHERE {where_clause}
                            """).format(
                metric=metric,
                where_clause=where_clause,
            )

        return query, values

    @staticmethod
    async def fetch_rows(
        parameters: SQLParameters,
    ) -> list[SQLRow]:
        settings = get_settings()

        if settings.postgres_password is None:
            raise ValueError("POSTGRES_PASSWORD is required")

        query, values = SQLWorkflow.build_query(parameters)

        async with (
            await psycopg.AsyncConnection.connect(
                host=settings.postgres_host,
                port=settings.postgres_port,
                dbname=settings.postgres_db,
                user=settings.postgres_user,
                password=settings.postgres_password.get_secret_value(),
                connect_timeout=5,
            ) as conn,
            conn.cursor() as cursor,
        ):
            await cursor.execute("SET TRANSACTION READ ONLY")
            await cursor.execute("SET LOCAL statement_timeout = '10s'")

            await cursor.execute(query, values)

            rows = await cursor.fetchall()

        result: list[SQLRow] = [
            {
                "group_name": row[0],
                "value": row[1],
            }
            for row in rows
        ]

        return result

    @staticmethod
    async def execute(state: ChatState) -> dict[str, object]:
        if state.get("sql_question"):
            raise ValueError("SQL parameters are not valid")

        parameters = SQLParameters.model_validate(state["sql_parameters"])

        rows = await SQLWorkflow.fetch_rows(parameters)

        return {"sql_result": rows}

    @staticmethod
    @lru_cache(maxsize=1)
    def get_answer_llm() -> BaseChatModel:
        return LLMFactory.create(get_settings())

    @staticmethod
    async def generate_answer(state: ChatState) -> ChatState:
        context = json.dumps(
            {
                "parameters": state["sql_parameters"],
                "results": state["sql_result"],
                "grouped_result_limit": (
                    state["sql_parameters"].get("limit")
                    or (
                        5
                        if state["sql_parameters"].get("aggregation") == "top"
                        else 100
                    )
                ),
            },
            ensure_ascii=False,
        )

        messages: list[AnyMessage] = [
            SystemMessage(content=ANSWER_PROMPT),
            *state["messages"],
            HumanMessage(content=f"SQL results:\n{context}"),
        ]

        llm = SQLWorkflow.get_answer_llm()

        response = await llm.ainvoke(messages)

        result: list[AnyMessage] = [response]

        return {"messages": result}
