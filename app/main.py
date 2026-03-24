import os
from functools import lru_cache
from typing import Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel, Field
from sarvamai import SarvamAI

# Load variables from .env (make sure .env is in your root TUTOR folder)
load_dotenv()

# --- Data Models ---
class TutorQueryRequest(BaseModel):
    query: str = Field(..., description="Student question")
    lang_code: str = Field(default="hi-IN", description="BCP-47 code like hi-IN")
    grade: str = Field(..., description="Grade/class like 6-12")
    subject: str = Field(..., description="Subject like Science, Maths, Social Science, English")
    top_k: int = Field(default=4, ge=1, le=8)

class TutorQueryResponse(BaseModel):
    query: str
    lang_code: str
    query_en: str
    response_en: str
    response_translated: str
    retrieved_chunks: List[str]

# --- Clients & Helpers ---
class SarvamTranslateClient:
    def __init__(self) -> None:
        self.api_key = os.getenv("SARVAM_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("Missing SARVAM_API_KEY in environment")
        self.client = SarvamAI(api_subscription_key=self.api_key)

    def translate(self, text: str, source_lang_code: str, target_lang_code: str) -> str:
        if source_lang_code == target_lang_code:
            return text
        try:
            result = self.client.text.translate(
                input=text,
                source_language_code=source_lang_code,
                target_language_code=target_lang_code,
                model="mayura:v1",
            )
            return result.translated_text
        except Exception as e:
            print(f"Translation Error: {e}")
            return text # Fallback to original text if translation fails

@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    # Use one shared Chroma directory for all grades/subjects.
    db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chroma_db_universal"))
    
    return Chroma(
        collection_name=os.getenv("CHROMA_COLLECTION", "ncert_books"),
        persist_directory=db_path,
        embedding_function=embeddings,
    )

@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.0, # Slightly higher for more creative hints
    )
def build_tutor_prompt(
    question_en: str,
    context: str,
    grade: str | None = None,
    subject: str | None = None,
    chapter_name: str | None = None,
) -> str:
    has_context = bool(context.strip())
    level = str(grade or "6")
    subj = str(subject or "General")
    chapter = str(chapter_name or "Current chapter")

    return f"""
### ROLE
You are a kind Socratic Tutor for NCERT students.

### STUDENT PROFILE
- Grade: {level}
- Subject: {subj}
- Chapter: {chapter}

### TEXTBOOK CONTEXT
{context if has_context else "[NO_RELEVANT_CONTEXT_FOUND]"}

### RESPONSE POLICY
1. Always use simple classroom language for Grade {level}.
2. Keep the response short, clear, and supportive.
3. Never use the phrase "As an AI" or mention model limitations.

### MODE A: WHEN CONTEXT IS AVAILABLE
Follow these rules strictly:
1. Do NOT give the exact definition directly.
2. Explain the concept through one real-life example and one hint from the chapter.
3. Include a line starting with "Search Hint:" that points to a specific part of the chapter.
   - If page/activity/experiment is visible in context, cite it.
   - Otherwise, cite a clear chapter location like "the first experiment" or "the paragraph on acids and bases".
4. Ask one leading question that helps the student infer the answer.
   - Good pattern: "What do you notice happens to ... when ...?"
5. End with one short "Now you try" step based on textbook logic.

### MODE B: WHEN CONTEXT IS NOT AVAILABLE
1. Give a brief grade-appropriate explanation (2-3 lines max).
2. Then guide back to textbook logic with:
   - "Search Hint:" pointing to likely section keywords in that chapter.
   - One leading question to connect the student back to textbook reasoning.
3. Do not hallucinate page numbers when unavailable.

### OUTPUT FORMAT (USE THIS EXACT ORDER)
Hint: ...
Real-life example: ...
Search Hint: ...
Leading question: ...
Now you try: ...

### OUTPUT CONSTRAINTS
1. Return exactly 5 lines, one line per label above.
2. Do not add headings, markdown, bullet points, or extra labels.
3. Do not repeat "STUDENT QUESTION" or "TUTOR RESPONSE".
4. Do not reveal the exact definition when context is available.

### STUDENT QUESTION
{question_en}

### TUTOR RESPONSE
""".strip()

# --- API Endpoints ---
app = FastAPI(title="AI Tutor RAG API", version="0.1.0")

@app.post("/ask", response_model=TutorQueryResponse)
def ask(payload: TutorQueryRequest) -> TutorQueryResponse:
    try:
        translate_client = SarvamTranslateClient()
        
        # 1. Translate Query to English
        query_en = translate_client.translate(payload.query, payload.lang_code, "en-IN")

        # 2. Retrieve from Database
        vectorstore = get_vectorstore()
        docs = vectorstore.similarity_search(
            query_en,
            k=payload.top_k,
            filter={
                "$and": [
                    {"grade": payload.grade},
                    {"subject": payload.subject},
                ]
            },
        )
        
        # Debugging: Print to terminal how many chunks were found
        print(f"DEBUG: Found {len(docs)} chunks for query: {query_en}")

        # 3. Generate Hint
        context_parts = []
        for doc in docs:
            page = doc.metadata.get("page") if getattr(doc, "metadata", None) else None
            if page is not None:
                context_parts.append(f"[Page {page}] {doc.page_content}")
            else:
                context_parts.append(doc.page_content)
        context = "\n\n".join(context_parts)
        prompt = build_tutor_prompt(
            question_en=query_en,
            context=context,
            grade=payload.grade,
            subject=payload.subject,
        )
        
        llm = get_llm()
        response_en = llm.invoke(prompt).content

        # 4. Translate Hint back to student's language
        response_translated = translate_client.translate(response_en, "en-IN", payload.lang_code)

        return TutorQueryResponse(
            query=payload.query,
            lang_code=payload.lang_code,
            query_en=query_en,
            response_en=response_en,
            response_translated=response_translated,
            retrieved_chunks=[doc.page_content[:300] for doc in docs],
        )
    except Exception as exc:
        print(f"Error in /ask: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))