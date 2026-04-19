from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

db = FAISS.load_local("index", embeddings, allow_dangerous_deserialization=True)

llm = OllamaLLM(model="phi3")

def ask_rag(question):
    docs = db.similarity_search(question, k=3)

    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
    Aşağıdaki bilgiden tek cümlelik cevap ver.

    Sadece aşağıdaki bilgilere dayanarak cevap ver.

    Kurallar:
    - Kısa ve net cevap ver
    - Bilgi yoksa "Bilmiyorum" de
    - Uydurma bilgi ekleme
    - Türkçe yaz

    Bilgiler:
    {context}

    Soru: {question}

    Cevap:
    """

    return llm.invoke(prompt)