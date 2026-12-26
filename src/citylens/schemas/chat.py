from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=512)
    thread_id: str = Field(min_length=1, max_length=128)


class ChatResponse(BaseModel):
    message: str
