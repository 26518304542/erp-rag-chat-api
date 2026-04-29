from fastapi import FastAPI
from pydantic import BaseModel

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from fastapi.middleware.cors import CORSMiddleware

import redis
import hashlib
import json
from sentence_transformers import CrossEncoder
from fastapi.responses import StreamingResponse


# -------------------
# INIT (app start)
# -------------------
r = redis.Redis(host="localhost", port=6379, decode_responses=True)
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

app = FastAPI()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "index",
    embeddings,
    allow_dangerous_deserialization=True
)

llm = OllamaLLM(model="phi3", temperature=0.1)

# -------------------
# REQUEST MODEL
# -------------------

class QuestionRequest(BaseModel):
    question: str


def get_cache_key(question: str):
    return hashlib.md5(question.encode()).hexdigest()


def get_cached_answer(question: str):
    key = get_cache_key(question)
    data = r.get(key)
    return json.loads(data) if data else None


def set_cached_answer(question: str, response: dict):
    key = get_cache_key(question)
    r.setex(key, 3600, json.dumps(response))  # 1 saat cache

def build_prompt(context: str, question: str):
    return f"""
                SEN: ERP API dokümantasyon asistanısın.

                KURALLAR:
                - Sadece Türkçe cevap ver
                - Kısa ve net ol
                - Asla JSON, kod bloğu veya markdown kullanma
                - Endpoint uydurma
                - Sadece verilen bilgiyi kullan
                - Bilgi yoksa "Bu bilgi dokümanda yok" yaz

                BİLGİ:
                {context}

                SORU:
                {question}

                CEVAP:
                """

# -------------------
# RAG FUNCTION
# -------------------

def ask_rag(question: str):

    # 🔹 CACHE CHECK
    cached = get_cached_answer(question)
    if cached:
        return cached

    docs = db.similarity_search(question, k=5)
    docs = rerank(question, docs)
    context = "\n".join([d.page_content for d in docs])

    prompt = build_prompt(context, question)


    try:
        answer = clean_output(llm.invoke(prompt))

        response = {
            "answer": answer,
            "sources": [d.page_content for d in docs]
        }

        # 🔹 CACHE SAVE
        set_cached_answer(question, response)

        return response

    except Exception as e:
        return {
            "answer": "Sistem hatası oluştu.",
            "sources": [],
            "error": str(e)
        }


def clean_output(text: str):
    # JSON, code block, markdown temizleme
    forbidden = ["```", "{", "}", "json"]

    for f in forbidden:
        text = text.replace(f, "")

    return text.strip()


def rerank(question, docs):
    pairs = [(question, d.page_content) for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    return [d for d, _ in ranked[:2]]

# -------------------
# ENDPOINT
# -------------------

@app.post("/ask")
def ask(req: QuestionRequest):
    return ask_rag(req.question)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask-stream")
def ask_stream(req: QuestionRequest):

    def generate():
        docs = db.similarity_search(req.question, k=1)
        context = docs[0].page_content

        for chunk in llm.stream(f"{context}\n{req.question}"):
            yield chunk

    return StreamingResponse(generate(), media_type="text/plain")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)