from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.prompts import SUPPORTED_STYLES
from src.rag_chain import generate_reply
from src.settings import settings


app = FastAPI(title="SwiftDesk IT Support Assistant", version="1.0")


class GenerateRequest(BaseModel):
    customer_issue: str = Field(..., min_length=5)
    prompt_style: str = Field("few_shot", pattern=f"^({'|'.join(SUPPORTED_STYLES)})$")
    use_rag: bool = True
    top_k: int = Field(3, ge=0, le=5)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "mock_mode": settings.mock_mode,
        "model": settings.gemini_model,
        "chroma_dir": str(settings.chroma_dir),
    }


@app.post("/generate")
def generate(request: GenerateRequest) -> dict:
    return generate_reply(
        customer_issue=request.customer_issue,
        prompt_style=request.prompt_style,
        use_rag=request.use_rag,
        top_k=request.top_k,
    )
