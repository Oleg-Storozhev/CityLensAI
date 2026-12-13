from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000, pattern=r"^[a-zA-Z0-9\s\.,!?;:'\"-]+$")
    thread_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")


class ChatResponse(BaseModel):
    message: str
