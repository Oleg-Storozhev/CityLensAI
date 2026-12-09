import uvicorn
from fastapi import FastAPI

from citylens.core.config import get_settings

settings = get_settings()

app = FastAPI(
    title=settings.app_name, version=settings.app_version, debug=settings.debug
)


@app.get("/health", tags=["Health"])
async def health() -> dict[str, str]:
    return {"message": "Healthy"}


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
    )
