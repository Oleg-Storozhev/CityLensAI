from typing import Any

import psycopg
from langchain_core.tools import tool

from citylens.core.config import get_settings


async def connect() -> psycopg.AsyncConnection[tuple[Any, ...]]:
    settings = get_settings()

    if settings.postgres_password is None:
        raise ValueError("POSTGRES_PASSWORD is required")

    return await psycopg.AsyncConnection.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(),
        connect_timeout=5,
        options="-c default_transaction_read_only=on -c statement_timeout=10000",
    )


@tool
async def get_available_dates() -> dict[str, str | None]:
    """Return the earliest and latest dates available in the NYC 311 database."""
    async with await connect() as conn, conn.cursor() as cursor:
        await cursor.execute(
            """
                SELECT MIN(created_date)::date,
                       MAX(created_date)::date
                FROM service_requests
                """
        )

        row = await cursor.fetchone()

    if row is None:
        return {"start_date": None, "end_date": None}

    return {
        "start_date": str(row[0]) if row[0] is not None else None,
        "end_date": str(row[1]) if row[1] is not None else None,
    }


@tool
async def get_complaint_types(limit: int = 20) -> list[str]:
    """Return the most frequent NYC 311 complaint types. Limit between 1 and 50."""
    if not 1 <= limit <= 50:
        raise ValueError("Limit must be between 1 and 50")

    async with await connect() as conn, conn.cursor() as cursor:
        await cursor.execute(
            """
                SELECT complaint_type
                FROM service_requests
                WHERE complaint_type IS NOT NULL
                GROUP BY complaint_type
                ORDER BY COUNT(*) DESC, complaint_type ASC
                LIMIT %s
                """,
            (limit,),
        )

        rows = await cursor.fetchall()

    return [str(row[0]) for row in rows]
