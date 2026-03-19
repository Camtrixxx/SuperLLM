from fastapi import FastAPI

from api.openai_api import router
from config.model_config import HOST, PORT

app = FastAPI(title="LLMService", version="3.0.0")
app.include_router(router)


@app.get("/")
async def root():
    return {"message": "LLMService is running"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=False,
    )