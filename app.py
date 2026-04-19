from fastapi import FastAPI
from pydantic import BaseModel

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

# -------------------
# INIT (app start)
# -------------------

app = FastAPI()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "index",
    embeddings,
    allow_dangerous_deserialization=True
)

llm = OllamaLLM(model="phi3")

# -------------------
# REQUEST MODEL
# -------------------

class QuestionRequest(BaseModel):
    question: str


# -------------------
# RAG FUNCTION
# -------------------

def ask_rag(question: str):
    docs = db.similarity_search(question, k=1)
    context = docs[0].page_content

    # kısa ise direkt ver
    if len(context) < 200:
        return {
            "answer": context,
            "sources": [context]
        }

    # uzun ise LLM kullan
    answer = llm.invoke(f"""
    Aşağıdaki bilgiyi özetle:

    {context}

    Soru: {question}
    """).strip()

    return {
        "answer": answer,
        "sources": [context]
    }


# -------------------
# ENDPOINT
# -------------------

@app.post("/ask")
def ask(req: QuestionRequest):
    return ask_rag(req.question)

@app.get("/health")
def health():
    return {"status": "ok"}