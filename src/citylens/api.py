import argparse

import uvicorn
from fastapi import FastAPI

app = FastAPI()


@app.get("/health")
async def health():
    return {"message": "Healthy"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9999)
