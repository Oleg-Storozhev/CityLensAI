from datetime import date

from langchain_core.tools import tool

from citylens.graph.nodes.sql import SQLParameters, SQLWorkflow
from citylens.tools.database import connect


@tool
async def get_top_complaints(start_date: date, end_date: date, limit: int = 5) -> list[dict[str, str | int | None]]:
    """Return the most frequent NYC 311 complaints within a date range."""

    if start_date > end_date:
        raise ValueError("Start date must not exceed end date")

    if not 1 <= limit <= 50:
        raise ValueError("Limit must be between 1 and 50")

    parameters = SQLParameters(
        aggregation="top", group_by="complaint_type", start_date=start_date, end_date=end_date, limit=limit
    )

    query, values = SQLWorkflow.build_query(parameters)

    async with await connect() as conn, conn.cursor() as cursor:
        await cursor.execute(query, values)

        rows = await cursor.fetchall()

    return [
        {
            "complaint_type": str(row[0]) if row[0] is not None else None,
            "count": int(row[1]),
        }
        for row in rows
    ]
