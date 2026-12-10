from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import config
from app.ingest import ingest_file, ingest_folder
from app.rag import answer_question
from app.vector_store import store

app = FastAPI(title="AI Knowledge Base Pipeline")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)


@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "chunks_in_store": store.count(), "sources": store.sources(),
            "llm_enabled": bool(config.GEMINI_API_KEY)}


@app.post("/ingest/folder", tags=["Ingest"])
def ingest_data_folder():
    """Ingest every .txt/.md/.pdf in the data/ folder."""
    results = ingest_folder()
    return {"status": "success", "files": results, "total_chunks_in_store": store.count()}


@app.post("/ingest/upload", tags=["Ingest"])
def ingest_upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Only .txt, .md and .pdf files are supported")
    dest = config.DATA_DIR / name
    dest.write_bytes(file.file.read())
    try:
        result = ingest_file(dest)
    except Exception as exc:
        raise HTTPException(500, f"Ingestion failed: {exc}")
    return {"status": "success", **result, "total_chunks_in_store": store.count()}


@app.post("/reset", tags=["Ingest"])
def reset():
    """Delete everything in the index (use after changing the embedding model)."""
    store.clear()
    return {"status": "success", "chunks_in_store": store.count()}


@app.post("/chat/", tags=["Chat"])
def chat_post(req: ChatRequest):
    try:
        return answer_question(req.question.strip(), req.top_k)
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")
