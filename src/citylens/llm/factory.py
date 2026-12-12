from langchain_core.language_models import BaseChatModel
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

from citylens.core.config import Settings


class LLMFactory:
    @staticmethod
    def create(settings: Settings, disable_streaming: bool = False) -> BaseChatModel:
        if settings.llm_provider == "groq":
            if settings.groq_api_key is None:
                raise ValueError("GROQ_API_KEY is required")

            return ChatGroq(
                model_name=settings.llm_model,
                groq_api_key=settings.groq_api_key,
                temperature=settings.llm_temperature,
                request_timeout=settings.llm_timeout,
                disable_streaming=disable_streaming,
            )

        elif settings.llm_provider == "ollama":
            return ChatOllama(
                model=settings.llm_model,
                base_url=settings.ollama_base_url,
                temperature=settings.llm_temperature,
                disable_streaming=disable_streaming,
                client_kwargs={"timeout": settings.llm_timeout},
            )

        else:
            raise ValueError(f"Unsupported provider: {settings.llm_provider}")
