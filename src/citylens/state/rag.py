from typing import TypedDict


class RAGChunk(TypedDict):
    title: str
    url: str
    text: str
    score: float
