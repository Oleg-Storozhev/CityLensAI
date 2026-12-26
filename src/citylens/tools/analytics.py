from langchain_core.tools import tool


@tool
def calculate_percentage(part: int, total: int) -> float:
    """Calculate what percentage of the total is represented by the part."""
    if total <= 0:
        raise ValueError("Total must be positive")

    if part < 0 or part > total:
        raise ValueError("Part must be between zero and total")

    return round(part / total * 100, 2)
