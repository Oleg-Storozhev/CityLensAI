import asyncio
from unittest.mock import Mock

import pytest

from citylens.graph.nodes.rag import RAGWorkflow
from citylens.tools.retrieval import search_documents


def test_search_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    documents = [
        {
            "title": "Noise complaints",
            "url": "https://portal.311.nyc.gov/",
            "text": "Report noise through NYC311.",
            "score": 0.85,
        }
    ]

    search = Mock(return_value=documents)

    monkeypatch.setattr(RAGWorkflow, "search", search)

    result = asyncio.run(search_documents.ainvoke({"query": "Noise complaints"}))

    assert result == documents
    search.assert_called_once_with("Noise complaints")
