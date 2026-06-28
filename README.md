# AI Resume/Job-Fit Analyzer

A LangChain-powered API that turns your resume and project history into a searchable
knowledge base, then scores any job posting against it — with cited evidence, a
gap analysis, tailored resume bullets, and a conversational follow-up layer.

Built to be more than a generic "chat with your PDFs" RAG demo: it combines
retrieval (FAISS), structured extraction (Pydantic + function-calling), a multi-step
matching pipeline, and session-based conversational memory.

## How it works

1. **Ingest** — drop resumes/project write-ups into `data/career/`. Each file is
   split into bullet-level chunks (one accomplishment per chunk, tagged with its
   section header) and embedded into a FAISS index persisted to disk.
2. **Analyze** — submit a job posting's text. The system extracts a structured
   requirements checklist (skill, category, required/preferred), retrieves the
   best-matching evidence from your indexed history for each item, classifies it
   as a match/partial/gap, and (for matches) rewrites a bullet in the posting's
   own language. Results roll up into a weighted fit score.
3. **Chat** — ask follow-up questions about a specific analysis (`session_id`),
   answered using both the cached analysis and the same FAISS index, with
   conversation history carried across turns.

```
POST /kb/ingest  ──>  reads data/career/, builds + persists the FAISS index
POST /analyze    ──>  { job_description } -> { session_id, fit_score, matches, gaps }
POST /chat       ──>  { session_id, message } -> { answer }
```

## Stack

- **FastAPI** — HTTP interface
- **LangChain** (`langchain-classic`, `langchain-community`, `langchain-openai`) — chains, retrieval, structured output
- **OpenAI** `gpt-4o-mini` (chat) + `text-embedding-3-small` (embeddings)
- **FAISS** — local vector store, persisted to `faiss_index/`
- **LangSmith** — tracing/observability (optional)

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # on Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your keys:

```
OPENAI_API_KEY=sk-...
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=resume-fit-analyzer
```

(LangSmith vars are optional — leave blank to skip tracing.)

## Running

```bash
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API.

## Usage

1. Drop your resume/project files (`.pdf`, `.txt`, `.md`) into `data/career/`
   (a sample resume is included for a quick test).
2. `POST /kb/ingest` — builds the knowledge base, returns the number of chunks indexed.
3. `POST /analyze`
   ```json
   { "job_description": "We need a backend engineer with Python, AWS, and team leadership experience..." }
   ```
   Response:
   ```json
   {
     "session_id": "5b1e...",
     "fit_score": 78,
     "matches": [
       { "skill": "Python", "importance": "required", "status": "match", "evidence": "...", "source": "sample_resume.txt", "suggested_bullet": "..." }
     ],
     "gaps": [
       { "skill": "Kubernetes", "importance": "preferred", "status": "gap" }
     ]
   }
   ```
4. `POST /chat`
   ```json
   { "session_id": "5b1e...", "message": "Why am I marked low on Kubernetes?" }
   ```

## Notes

- Knowledge base, chat history, and analysis cache are in-memory and reset on
  restart — only the FAISS index itself is persisted to disk.
- Re-run `/kb/ingest` any time you add or change files in `data/career/`.
