import pytest

from citylens.evaluation import Evaluator


def test_perfect_retrieval() -> None:
    result = Evaluator.retrieval_metrics(
        retrieved=["doc1", "doc2"],
        relevant=["doc1", "doc2"],
    )

    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["reciprocal_rank"] == 1.0


def test_partial_retrieval() -> None:
    result = Evaluator.retrieval_metrics(
        retrieved=["doc3", "doc1", "doc4"],
        relevant=["doc1", "doc2"],
    )

    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall"] == 0.5
    assert result["reciprocal_rank"] == 0.5


def test_empty_retrieval() -> None:
    result = Evaluator.retrieval_metrics(
        retrieved=[],
        relevant=["doc1"],
    )

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["reciprocal_rank"] == 0.0


def test_duplicate_documents() -> None:
    result = Evaluator.retrieval_metrics(
        retrieved=["doc1", "doc1", "doc2"],
        relevant=["doc1"],
    )

    assert result["precision"] == 0.5
    assert result["recall"] == 1.0
    assert result["reciprocal_rank"] == 1.0
