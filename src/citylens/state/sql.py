from datetime import date
from typing import Literal, TypedDict

from pydantic import BaseModel

Aggregation = Literal["count", "avg_resolution_hours", "top"]

Borough = Literal[
    "MANHATTAN",
    "BROOKLYN",
    "QUEENS",
    "BRONX",
    "STATEN ISLAND",
]

GroupBy = Literal["borough", "complaint_type", "agency", "status"]


class SQLParameters(BaseModel):
    aggregation: Aggregation | None = None
    borough: Borough | None = None
    complaint_type: str | None = None
    group_by: GroupBy | None = None
    start_date: date | None = None
    end_date: date | None = None
    limit: int | None = None


class SQLRow(TypedDict):
    group_name: str | None
    value: int | float | None
