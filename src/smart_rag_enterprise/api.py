from fastapi import FastAPI
from pydantic import BaseModel

from .config import settings
from .vector_store import build_vector_store
from .ingest import load_documents, chunk_documents
from .retriever import build_retrieval_chain

app = FastAPI(title="Smart RAG Enterprise")

_vector_store = None
_qa_chain = None


class QueryRequest(BaseModel):
    question: str


@app.on_event("startup")
def startup_event():
    global _vector_store, _qa_chain
    docs = load_documents("data/")
    chunks = chunk_documents(docs)
    _vector_store = build_vector_store(chunks)
    _qa_chain = build_retrieval_chain(_vector_store)


@app.post("/query")
def query(request: QueryRequest):
    if _qa_chain is None:
        return {"error": "QA chain no initialized"}
    result = _qa_chain({"query": request.question})
    return {
        "answer": result["result"],
        "sources": [d.metadata for d in result["source_documents"]],
    }
