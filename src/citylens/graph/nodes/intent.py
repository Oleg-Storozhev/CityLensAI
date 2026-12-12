from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage
from pydantic import BaseModel

from citylens.core.config import get_settings
from citylens.llm.factory import LLMFactory
from citylens.state.chat import ChatState, Intent

SYSTEM_PROMPT = """
Classify the latest user request using the conversation history.

Available intents:
- general: greetings, general conversation, general knowledge.
- sql: numerical statistics, counts, comparisons, and analysis
  of NYC 311 service requests.
- rag: questions about NYC public services, official procedures,
  rules, and documentation.

Classify the request. Do not answer it.
""".strip()


class IntentResult(BaseModel):
    intent: Intent


class IntentClassifier:
    @staticmethod
    @lru_cache(maxsize=1)
    def get_llm() -> BaseChatModel:
        return LLMFactory.create(
            get_settings(),
            disable_streaming=True,
        )

    @staticmethod
    async def classify(state: ChatState) -> dict[str, Intent]:
        messages: list[AnyMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]

        llm = IntentClassifier.get_llm()

        classifier = llm.with_structured_output(
            IntentResult,
            method="json_schema",
        )

        result = await classifier.ainvoke(
            messages,
            config={"tags": ["nostream"]},
        )

        if not isinstance(result, IntentResult):
            raise ValueError("Invalid intent classification result")

        return {"intent": result.intent}

    @staticmethod
    def route(state: ChatState) -> Intent:
        return state["intent"]
