import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import cast
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import TypeAdapter

from citylens.core.config import get_settings
from citylens.evaluation import EvaluationCase, Evaluator
from citylens.graph.graph import builder
from citylens.state.chat import ChatState

JUDGE_MODEL = "openai/gpt-oss-120b"

METRICS = (
    "intent_accuracy",
    "precision",
    "recall",
    "reciprocal_rank",
    "correctness",
    "faithfulness",
    "relevance",
    "latency_seconds",
)


async def evaluate(output: Path) -> None:
    settings = get_settings()

    if settings.groq_api_key is None:
        raise ValueError("GROQ_API_KEY is required")

    dataset_path = Path("evaluation/dataset.json")
    dataset_bytes = dataset_path.read_bytes()

    adapter: TypeAdapter[list[EvaluationCase]] = TypeAdapter(list[EvaluationCase])

    cases = adapter.validate_json(dataset_bytes)

    if not cases:
        raise ValueError("Evaluation dataset is empty")

    graph = builder.compile(checkpointer=InMemorySaver())

    judge = ChatGroq(
        model_name=JUDGE_MODEL,
        groq_api_key=settings.groq_api_key,
        temperature=0,
        disable_streaming=True,
    )

    results = []

    for index, case in enumerate(cases, 1):
        started = perf_counter()

        state = cast(
            ChatState,
            await graph.ainvoke(
                {"messages": [HumanMessage(content=case.question)]},
                config={
                    "configurable": {"thread_id": str(uuid4())},
                    "run_name": "CityLens RAG Evaluation",
                    "tags": ["evaluation"],
                },
            ),
        )

        latency = perf_counter() - started

        intent = state.get("intent")
        correct_intent = intent == case.expected_intent

        documents = state.get("rag_documents", [])
        answer = str(state["messages"][-1].text)

        scores = Evaluator.retrieval_metrics(
            [document["title"] for document in documents],
            case.relevant_documents,
        )

        scores["intent_accuracy"] = float(correct_intent)
        scores["latency_seconds"] = latency

        if correct_intent:
            judgment = await Evaluator.judge(judge, case, answer, documents)

            scores.update(
                {
                    "correctness": judgment.correctness / 2,
                    "faithfulness": judgment.faithfulness / 2,
                    "relevance": judgment.relevance / 2,
                }
            )

            explanation = judgment.explanation

        else:
            scores.update(
                {
                    "precision": 0.0,
                    "recall": 0.0,
                    "reciprocal_rank": 0.0,
                    "correctness": 0.0,
                    "faithfulness": 0.0,
                    "relevance": 0.0,
                }
            )

            explanation = "Incorrect intent classification"

        results.append(
            {
                "id": case.id,
                "question": case.question,
                "intent": intent,
                "answer": answer,
                "retrieved_documents": documents,
                "scores": scores,
                "explanation": explanation,
            }
        )

        print(
            f"[{index}/{len(cases)}] "
            f"{case.id} | "
            f"Recall={scores['recall']:.2f} | "
            f"Correctness={scores['correctness']:.2f}",
            flush=True,
        )

    summary = {metric: mean(result["scores"][metric] for result in results) for metric in METRICS}

    summary["mrr"] = summary.pop("reciprocal_rank")

    report = {
        "app_version": settings.app_version,
        "embedding_model": settings.embedding_model,
        "top_k": settings.rag_top_k,
        "judge_model": JUDGE_MODEL,
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "dataset_size": len(cases),
        "summary": summary,
        "results": results,
    }

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"Report saved to {output}")


def compare(baseline_path: Path, candidate_path: Path) -> None:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))

    for key in ("dataset_sha256", "judge_model"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Incompatible evaluation reports: {key}")

    print("\nRegression comparison:\n")

    for metric, previous in baseline["summary"].items():
        current = candidate["summary"][metric]
        delta = current - previous

        print(f"{metric:20} {previous:.4f} -> {current:.4f} ({delta:+.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/baseline.json"),
    )

    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
    )

    args = parser.parse_args()
    if args.baseline is not None:
        compare(args.baseline, args.output)

    asyncio.run(evaluate(args.output))
    if args.baseline is not None:
        compare(args.baseline, args.output)
