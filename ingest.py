from pathlib import Path

from app import config
from app.embeddings import embed_texts
from app.vector_store import store


def load_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = " ".join(text.split())  # normalise whitespace
    if not text:
        return []
    size = max(100, size)
    overlap = min(max(0, overlap), size // 2)  # guarantees step > 0
    step = size - overlap
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # try not to cut a word in half
            space = text.rfind(" ", start + step, end)
            if space != -1:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def ingest_file(path: Path) -> dict:
    path = Path(path)
    if path.suffix.lower() not in config.ALLOWED_EXTENSIONS:
        return {"file": path.name, "chunks": 0, "error": "unsupported file type"}
    text = load_text(path)
    pieces = chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    if not pieces:
        return {"file": path.name, "chunks": 0, "error": "no readable text (scanned PDF?)"}
    vectors = embed_texts(pieces)
    store.delete_source(path.name)  # re-ingesting replaces old chunks, no duplicates
    store.add(
        [{"source": path.name, "chunk_id": i, "text": t} for i, t in enumerate(pieces)],
        vectors,
    )
    return {"file": path.name, "chunks": len(pieces)}


def ingest_folder() -> list[dict]:
    results = []
    for p in sorted(config.DATA_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in config.ALLOWED_EXTENSIONS:
            try:
                results.append(ingest_file(p))
            except Exception as exc:
                results.append({"file": p.name, "chunks": 0, "error": str(exc)})
    return results
