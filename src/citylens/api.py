import uvicorn
from fastapi import FastAPI

app = FastAPI(
    title="CityLens AI",
    version="0.1.0")


@app.get("/health", tags=["Health"])
async def health() -> dict[str, str]:
    return {"message": "Healthy"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9999)