from fastapi import FastAPI
from pydantic import BaseModel
from retriever import Retriever
from generator import generate_answer

app = FastAPI(title="2-Scripts Chatbot", version="1.0.0")
retriever = Retriever()

class Query(BaseModel):
    query: str
    k: int | None = None

@app.post("/chat")
def chat(q: Query):
    hits = retriever.search(q.query, k=q.k)
    answer = generate_answer(hits, q.query)
    return {
        "query": q.query,
        "top_k": q.k or len(hits),
        "answer": answer,
        "contexts": [
            {"score": h["score"], "source": h["meta"]["source"], "snippet": h["text"][:400]}
            for h in hits
        ],
    }
