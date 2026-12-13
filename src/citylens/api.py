from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from citylens.core.config import get_settings
from citylens.core.exceptions import handle_exception
from citylens.core.security import verify_api_key
from citylens.graph.graph import builder, graph
from citylens.llm.chat import Chat
from citylens.schemas.chat import ChatRequest, ChatResponse

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    if settings.environment == "production" and (
        settings.api_key is None or not settings.api_key.get_secret_value().strip()
    ):
        raise ValueError("API_KEY is required in production")

    if settings.checkpoint_backend == "memory":
        yield
        return

    ttl = {"default_ttl": settings.redis_ttl_minutes, "refresh_on_read": settings.redis_refresh_on_read}

    async with AsyncRedisSaver.from_conn_string(settings.redis_url, ttl=ttl) as checkpointer:
        await checkpointer.asetup()

        Chat.graph = builder.compile(checkpointer=checkpointer)

        try:
            yield
        finally:
            Chat.graph = graph


app = FastAPI(title=settings.app_name, version=settings.app_version, debug=settings.debug, lifespan=lifespan)
app.add_exception_handler(Exception, handle_exception)


@app.get("/health", tags=["Health"])
async def health() -> dict[str, str]:
    return {"message": "Healthy"}


@app.post("/chat", tags=["Chat"], dependencies=[Depends(verify_api_key)])
async def chat(request: ChatRequest) -> ChatResponse:
    response = await Chat.send_message(message=request.message, thread_id=request.thread_id)

    return ChatResponse(message=response)


@app.post("/chat/stream", tags=["Chat"], dependencies=[Depends(verify_api_key)])
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        Chat.stream_message(message=request.message, thread_id=request.thread_id), media_type="text/plain"
    )


if __name__ == "__main__":
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
