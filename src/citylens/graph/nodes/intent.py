from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from citylens.core.config import get_settings
from citylens.llm.factory import LLMFactory
from citylens.state.chat import ChatState, Intent

SYSTEM_PROMPT = """
Classify the latest user request using the conversation history.

Available intents:
- general: greetings, casual conversation, general knowledge.
- sql: statistics, counts, rankings, comparisons, and analysis
  of NYC 311 service requests.
- rag: questions about public services, official procedures,
  regulations, and documentation.

Rules:
- Questions about the most common complaints require SQL.
- If a request requires both statistics and official procedures,
  classify it as sql until combined routing is available.
- If the user answers an SQL clarification question,
  classify it as sql.
- Return only the structured JSON result.
- Do not include explanations or additional text.

Examples:
- "Hello!" -> {"intent": "general"}
- "How many complaints?" -> {"intent": "sql"}
- "What are the most common complaints?" -> {"intent": "sql"}
- "How can I report noise?" -> {"intent": "rag"}
- "What are the most common complaints in Brooklyn
  and how can I report them?" -> {"intent": "sql"}
""".strip()


class IntentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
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

        if get_settings().llm_provider == "groq":
            classifier = llm.with_structured_output(
                IntentResult,
                method="json_schema",
                strict=True,
            )
        else:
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
