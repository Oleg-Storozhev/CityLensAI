from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from citylens.core.config import get_settings
from citylens.graph.graph import builder, graph
from citylens.llm.chat import Chat
from citylens.schemas.chat import ChatRequest, ChatResponse

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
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


@app.get("/health", tags=["Health"])
async def health() -> dict[str, str]:
    return {"message": "Healthy"}


@app.post("/chat", tags=["Chat"])
async def chat(request: ChatRequest) -> ChatResponse:
    response = await Chat.send_message(
        message=request.message,
        thread_id=request.thread_id,
    )

    return ChatResponse(message=response)


@app.post("/chat/stream", tags=["Chat"])
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        Chat.stream_message(
            message=request.message,
            thread_id=request.thread_id,
        ),
        media_type="text/plain",
    )


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
    )
