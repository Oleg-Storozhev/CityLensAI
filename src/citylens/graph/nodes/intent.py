from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from citylens.core.config import get_settings
from citylens.llm.context import ContextManager
from citylens.llm.factory import LLMFactory
from citylens.state.chat import ChatState, Intent

SYSTEM_PROMPT = """
Classify the latest user request using the conversation history.

Available intents:
- general: greetings, casual conversation, general knowledge.
- sql: statistics, counts, rankings, comparisons, and analysis
  of NYC 311 service requests.
- rag: questions about NYC public services, regulations,
  reporting procedures, and official documentation.
- sql_rag: requests requiring both statistical analysis
  and information from official documents.

Rules:
- Questions about the most common complaints require SQL.
- Questions about reporting complaints require RAG.
- Requests combining statistics and reporting procedures
  require sql_rag.
- Consider the conversation history for follow-up questions.
- Return only the structured JSON result.
- Do not include explanations.

Examples:
- "Hello!" -> {"intent": "general"}
- "How many complaints?" -> {"intent": "sql"}
- "How can I report noise?" -> {"intent": "rag"}
- "What are the most common complaints in Brooklyn
  and how can I report them?" -> {"intent": "sql_rag"}
""".strip()


class IntentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Intent


class IntentClassifier:
    @staticmethod
    @lru_cache(maxsize=1)
    def get_llm() -> BaseChatModel:
        return LLMFactory.create(get_settings(), disable_streaming=True)

    @staticmethod
    async def classify(state: ChatState) -> dict[str, Intent]:
        messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT), *ContextManager.trim(state["messages"])]

        llm = IntentClassifier.get_llm()

        if get_settings().llm_provider == "groq":
            classifier = llm.with_structured_output(IntentResult, method="json_schema", strict=True)
        else:
            classifier = llm.with_structured_output(IntentResult, method="json_schema")

        result = await classifier.ainvoke(messages, config={"tags": ["nostream"]})

        if not isinstance(result, IntentResult):
            raise ValueError("Invalid intent classification result")

        return {"intent": result.intent}

    @staticmethod
    def route(state: ChatState) -> Intent:
        return state["intent"]
