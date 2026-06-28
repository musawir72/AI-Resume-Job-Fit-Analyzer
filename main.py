from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import analysis
import chat as chat_module
import rag

load_dotenv()

app = FastAPI(title="AI Resume/Job-Fit Analyzer")

_vectorstore = rag.load_vectorstore()
_chat_chain = chat_module.build_chat_chain(_vectorstore) if _vectorstore is not None else None


@app.get("/")
def root():
    return {"name": "AI Resume/Job-Fit Analyzer", "endpoints": ["/kb/ingest", "/analyze", "/chat", "/docs"]}


class AnalyzeRequest(BaseModel):
    job_description: str
    session_id: str | None = None


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.post("/kb/ingest")
def ingest_knowledge_base():
    global _vectorstore, _chat_chain
    docs = rag.load_documents()
    if not docs:
        raise HTTPException(status_code=400, detail="No documents found in data/career")
    _vectorstore = rag.build_vectorstore(docs)
    _chat_chain = chat_module.build_chat_chain(_vectorstore)
    return {"chunks_indexed": len(docs)}


@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    if _vectorstore is None:
        raise HTTPException(status_code=400, detail="No knowledge base indexed yet, run /kb/ingest first")

    session_id = request.session_id or str(uuid4())
    result = analysis.analyze_job(request.job_description, _vectorstore)
    chat_module.set_session_analysis_summary(session_id, analysis.format_analysis_summary(result))

    return {
        "session_id": session_id,
        "fit_score": result.fit_score,
        "matches": result.matches,
        "gaps": result.gaps,
    }


@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    if _chat_chain is None:
        raise HTTPException(status_code=400, detail="No knowledge base indexed yet, run /kb/ingest first")

    answer = chat_module.chat(_chat_chain, request.session_id, request.message)
    return {"answer": answer}
