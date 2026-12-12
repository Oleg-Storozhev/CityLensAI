import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from citylens.core.config import get_settings
from citylens.llm.chat import Chat
from citylens.schemas.chat import ChatRequest, ChatResponse

settings = get_settings()

app = FastAPI(
    title=settings.app_name, version=settings.app_version, debug=settings.debug
)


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
