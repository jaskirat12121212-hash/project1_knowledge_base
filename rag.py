from app import config
from app.embeddings import embed_texts
from app.vector_store import store

NOT_FOUND = "I could not find relevant information in the knowledge base."
EMPTY_KB = "The knowledge base is empty. Add files to the data folder and call POST /ingest/folder."


def _llm_answer(question: str, chunks: list[dict]) -> str:
    from google import genai

    context = "\n\n".join(f"[{i + 1}] ({c['source']}) {c['text']}" for i, c in enumerate(chunks))
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    client = genai.Client(api_key=config.GEMINI_API_KEY)
    resp = client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt)
    text = (resp.text or "").strip()
    if not text:
        raise RuntimeError("LLM returned an empty response")
    return text


def answer_question(question: str, top_k: int | None = None) -> dict:
    top_k = top_k or config.TOP_K
    result = {"status": "success", "question": question, "answer": "", "sources": [],
              "retrieved_chunks": 0}

    if store.count() == 0:
        result["answer"] = EMPTY_KB
        return result

    qvec = embed_texts([question])[0]
    chunks = store.search(qvec, top_k, config.MIN_SCORE)
    result["retrieved_chunks"] = len(chunks)
    if not chunks:
        result["answer"] = NOT_FOUND
        return result

    result["sources"] = [
        {"source": c["source"], "chunk_id": c["chunk_id"], "score": round(c["score"], 3)}
        for c in chunks
    ]

    if config.GEMINI_API_KEY:
        try:
            result["answer"] = _llm_answer(question, chunks)
            return result
        except Exception as exc:  # never hide the real error
            result["llm_error"] = f"{type(exc).__name__}: {exc}"
            print(f"[rag] LLM call failed: {result['llm_error']}")

    # Fallback (no API key, or LLM failed): return the best matching passages
    best = chunks[0]["score"]
    good = [c for c in chunks[:2] if c["score"] >= 0.7 * best]
    result["answer"] = "\n\n".join(c["text"] for c in good)
    return result
