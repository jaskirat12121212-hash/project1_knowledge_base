AI Knowledge Base Chatbot (RAG)
A FastAPI chatbot that answers questions from your own documents (`.txt`, `.md`, `.pdf`).
It splits documents into chunks, embeds them locally, finds the most relevant chunks for a question, and returns an answer with its sources.
How it works
```
Documents -> split into chunks -> embed (sentence-transformers) -> saved index
Question  -> embed -> cosine search -> top chunks -> LLM answer (or best passages)
```
Embeddings: local `all-MiniLM-L6-v2` (no embedding API key, nothing to deprecate)
Vector store: NumPy + JSON, saved in `store/`
Answers: Gemini if `GEMINI_API_KEY` is set; otherwise the best matching passages are returned
Errors are visible: if the LLM call fails, the response includes `llm_error`
Project structure
```
project1/
├── app/
│   ├── main.py          # FastAPI routes
│   ├── config.py        # settings from .env
│   ├── embeddings.py    # local embedding model
│   ├── vector_store.py  # save / search vectors
│   ├── ingest.py        # read files, chunk, store
│   └── rag.py           # retrieve + answer
├── data/                # put your documents here
├── requirements.txt
└── .env.example
```
Setup
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env         # Mac/Linux: cp .env.example .env
```
Optional: add `GEMINI_API_KEY` to `.env` for LLM-written answers.
Run
```bash
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs
Usage
Put `.txt`, `.md` or `.pdf` files in `data/`.
Call `POST /ingest/folder` (or `POST /ingest/upload` to upload a file).
Call `POST /chat/`:
```json
{ "question": "What is the capital of Testland?" }
```
Example response:
```json
{
  "status": "success",
  "question": "What is the capital of Testland?",
  "answer": "The capital of Testland is Zorbia.",
  "sources": [{ "source": "test.txt", "chunk_id": 0, "score": 0.71 }],
  "retrieved_chunks": 1
}
```
API
Method	Endpoint	Purpose
GET	`/health`	Status and number of stored chunks
POST	`/ingest/folder`	Ingest all files in `data/`
POST	`/ingest/upload`	Upload and ingest one file
POST	`/chat/`	Ask a question
POST	`/reset`	Clear the index
Troubleshooting
`retrieved_chunks: 0`: check `/health`. If `chunks_in_store` is 0, run `/ingest/folder` first.
`llm_error` in the response: retrieval works; the LLM call failed. Check `GEMINI_API_KEY` and `GEMINI_MODEL`.
Changed `EMBEDDING_MODEL`: call `/reset`, then ingest again.
Tech stack
Python, FastAPI, Uvicorn, sentence-transformers, NumPy, pypdf, Google Gemini (optional)
