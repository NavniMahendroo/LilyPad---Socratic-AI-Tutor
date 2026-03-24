import os
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient


def get_ncert_url(book_code: str, ch_no: int, total_ch: int) -> str:
    # Pattern requested: http://ncert.nic.in/textbook.php?bookcode=ch-total
    return f"http://ncert.nic.in/textbook.php?{book_code}={ch_no}-{total_ch}"


def get_socratic_prompt(question: str, context: str) -> str:
    return f"""
    You are a kind Socratic Mentor for a Class 6-8 student.
    Context from NCERT: {context}

    Rules:
    1. Do NOT give the direct answer immediately.
    2. Use the context to ask a guiding question back to the student.
    3. Keep language simple (12-year-old level).
    4. If the student is stuck, give a small hint from the textbook.

    Student Question: {question}
    Mentor Response:"""


# Existing implementations are in app/mongo_backend.py and can be imported where needed.
# from app.mongo_backend import live_sync_chapter, retrieve_context


def get_atlas_client() -> MongoClient:
    atlas_uri = os.getenv("MONGODB_ATLAS_URI", "").strip()
    if not atlas_uri:
        raise RuntimeError("Missing MONGODB_ATLAS_URI in environment")
    return MongoClient(atlas_uri)


def get_ollama_clients() -> tuple[ChatOllama, OllamaEmbeddings]:
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.2,
    )
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    return llm, embeddings


def get_vector_store(client: MongoClient, embeddings: OllamaEmbeddings) -> MongoDBAtlasVectorSearch:
    db_name = os.getenv("MONGODB_DB_NAME", "ncert_ai_tutor")
    index_name = os.getenv("MONGODB_VECTOR_INDEX", "textbooks_vector_index")
    collection = client[db_name]["textbooks"]
    return MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name=index_name,
        text_key="chunk_text",
        embedding_key="vector_embeddings",
    )
