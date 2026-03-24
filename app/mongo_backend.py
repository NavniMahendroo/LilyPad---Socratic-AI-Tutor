from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

import requests
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pymongo import ASCENDING, MongoClient
from pymongo.server_api import ServerApi

from app.main import SarvamTranslateClient
from app.ncert_socratic_utils import get_ncert_url

load_dotenv()

TEXTBOOKS_COLLECTION = "textbooks"
USER_ACTIVITY_COLLECTION = "user_activity"
GRADES = ["6", "7", "8"]
SUBJECTS = ["Science", "Maths", "SocialScience", "English"]
BOOK_CATALOG: Dict[tuple[str, str], Dict[str, Any]] = {
    ("6", "science"): {"book_code": "fecu1", "title": "Curiosity", "total_ch": 99},
    ("6", "maths"): {"book_code": "fegp1", "title": "Ganita Prakash", "total_ch": 99},
    ("6", "english"): {"book_code": "fepr1", "title": "Poorvi", "total_ch": 99},
    ("6", "socialscience"): {"book_code": "fees1", "title": "Exploring Society", "total_ch": 99},
    ("7", "science"): {"book_code": "gecu1", "title": "Science", "total_ch": 99},
    ("7", "maths"): {"book_code": "gegp1", "title": "Ganita Prakash", "total_ch": 99},
    ("7", "english"): {"book_code": "gepr1", "title": "Honeycomb/Poorvi", "total_ch": 99},
    ("7", "socialscience"): {"book_code": "gees1", "title": "Exploring Society I", "total_ch": 99},
    ("8", "science"): {"book_code": "hecu1", "title": "Science", "total_ch": 99},
    ("8", "maths"): {"book_code": "hegp1", "title": "Ganita Prakash", "total_ch": 99},
    ("8", "english"): {"book_code": "hepr1", "title": "Honeydew/Poorvi", "total_ch": 99},
    ("8", "socialscience"): {"book_code": "hees1", "title": "Exploring Society II", "total_ch": 99},
}
PDF_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/pdf,application/octet-stream,*/*",
    "Accept-Language": "en-IN,en;q=0.9",
    "Referer": "https://ncert.nic.in/textbook.php",
}

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _subject_variants(subject: str) -> List[str]:
    value = str(subject).strip()
    compact = value.replace(" ", "")
    spaced = " ".join(value.split())
    return list({value, compact, spaced, value.lower(), compact.lower(), spaced.lower()})


def _subject_key(subject: str) -> str:
    compact = str(subject or "").strip().replace(" ", "").lower()
    if compact in {"socialscience", "social", "socialstudies"}:
        return "socialscience"
    return compact


def _book_metadata(grade: str, subject: str) -> Dict[str, Any] | None:
    entry = BOOK_CATALOG.get((str(grade), _subject_key(subject)))
    if not entry:
        return None
    return {
        "book_code": entry["book_code"],
        "total_ch": int(entry.get("total_ch", 99)),
        "title": entry.get("title", "NCERT"),
        "book_name": entry.get("title", "NCERT"),
    }


@lru_cache(maxsize=1)
def get_mongo_client() -> MongoClient:
    uri = (
        os.getenv("MONGODB_ATLAS_URI", "").strip()
        or os.getenv("MONGODB_URI", "").strip()
        or os.getenv("MONGO_URI", "").strip()
    )
    if not uri:
        raise RuntimeError(
            "Missing MongoDB URI. Set MONGODB_ATLAS_URI (or MONGODB_URI / MONGO_URI)."
        )
    return MongoClient(uri, server_api=ServerApi("1"))


@lru_cache(maxsize=1)
def get_database_name() -> str:
    return os.getenv("MONGODB_DB_NAME", "ncert_ai_tutor").strip()


@lru_cache(maxsize=1)
def get_db():
    return get_mongo_client()[get_database_name()]


@lru_cache(maxsize=1)
def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.2,
    )


@lru_cache(maxsize=1)
def get_translator() -> SarvamTranslateClient:
    return SarvamTranslateClient()


def _extract_chapter_number(chapter_name: str) -> int:
    matches = re.findall(r"(\d{1,2})", str(chapter_name))
    if matches:
        return max(1, int(matches[-1]))
    return 1


def _url_is_pdf(url: str) -> bool:
    if os.path.exists(url):
        return Path(url).suffix.lower() == ".pdf"

    try:
        response = requests.get(url, timeout=20, stream=True, headers=PDF_HEADERS)
        if response.status_code != 200:
            return False
        content_type = (response.headers.get("Content-Type") or "").lower()
        if "pdf" in content_type:
            return True
        head = response.raw.read(5)
        return head.startswith(b"%PDF")
    except Exception:
        return False


def get_or_fetch_pdf_link(
    grade: str, subject: str, book_name: str, chapter_name: str
) -> tuple[str, bool]:
    db = get_db()

    metadata = _book_metadata(grade=grade, subject=subject)
    if not metadata:
        return "", False

    chapter_no = _extract_chapter_number(chapter_name)
    total_ch = int(metadata.get("total_ch", chapter_no))
    chapter_no = min(max(1, chapter_no), max(1, total_ch))
    book_code = str(metadata.get("book_code", "")).strip()
    if not book_code:
        return "", False

    ncert_link = get_ncert_url(book_code=book_code, ch_no=chapter_no, total_ch=total_ch)

    variants = _subject_variants(subject)
    existing = db[TEXTBOOKS_COLLECTION].find_one(
        {
            **_chapter_filter(grade, subject, chapter_name),
            "pdf_link": ncert_link,
            "chunk_text": {"$exists": False},
        },
        {"_id": 1},
    )

    # Store chapter metadata in a metadata-only document and do not mutate chunk docs.
    db[TEXTBOOKS_COLLECTION].update_one(
        {
            "grade": str(grade),
            "subject": str(subject),
            "chapter_no": chapter_no,
            "book_code": book_code,
            "chunk_text": {"$exists": False},
        },
        {
            "$set": {
                "pdf_link": ncert_link,
                "book_name": str(book_name or metadata.get("title") or "NCERT"),
                "book_code": book_code,
                "total_ch": total_ch,
                "chapter_no": chapter_no,
                "grade": str(grade),
                "subject": str(subject),
                "chapter_name": str(chapter_name),
            }
        },
        upsert=True,
    )

    return ncert_link, existing is None


def ensure_indexes() -> None:
    db = get_db()
    textbooks = db[TEXTBOOKS_COLLECTION]
    activity = db[USER_ACTIVITY_COLLECTION]

    textbooks.create_index(
        [("grade", ASCENDING), ("subject", ASCENDING), ("chapter_name", ASCENDING)]
    )
    textbooks.create_index([("pdf_link", ASCENDING)])
    activity.create_index([("date", ASCENDING)])
    activity.create_index([("subject", ASCENDING), ("date", ASCENDING)])


def list_chapters(grade: str, subject: str) -> List[Dict[str, str]]:
    variants = _subject_variants(subject)
    docs = list(
        get_db()[TEXTBOOKS_COLLECTION]
        .aggregate(
            [
                {
                    "$match": {
                        "grade": str(grade),
                        "subject": {"$in": variants},
                    }
                },
                {
                    "$group": {
                        "_id": "$chapter_name",
                        "book_name": {"$first": "$book_name"},
                        "pdf_link": {"$first": "$pdf_link"},
                    }
                },
                {"$project": {"_id": 0, "chapter_name": "$_id", "book_name": 1, "pdf_link": 1}},
                {"$sort": {"chapter_name": 1}},
            ]
        )
    )
    return docs


def _chapter_filter(grade: str, subject: str, chapter_name: str) -> Dict[str, Any]:
    chapter_label = str(chapter_name).strip()
    chapter_no = _extract_chapter_number(chapter_label)
    chapter_regex = rf"^\s*Chapter\s*0?{chapter_no}(\b|\s*[:\-])"

    return {
        "grade": str(grade),
        "subject": {"$in": _subject_variants(subject)},
        "$or": [
            {"chapter_no": chapter_no},
            {"chapter_name": chapter_label},
            {"chapter_name": {"$regex": chapter_regex, "$options": "i"}},
        ],
    }


def chapter_ingested(grade: str, subject: str, chapter_name: str, book_code: str = "") -> bool:
    query: Dict[str, Any] = {
        **_chapter_filter(grade, subject, chapter_name),
        "vector_embeddings": {"$exists": True, "$type": "array"},
    }
    if book_code:
        query["book_code"] = str(book_code)

    found = get_db()[TEXTBOOKS_COLLECTION].find_one(query, {"_id": 1})
    return found is not None


def _download_pdf(pdf_link: str, grade: str, subject: str) -> str:
    # Allow explicit local file paths only when passed directly.
    if os.path.exists(pdf_link):
        return pdf_link

    parsed = urlparse(str(pdf_link or ""))
    book_code = ""
    chapter_no: int | None = None

    # Prefer bookcode and chapter from textbook.php links: ?bookcode=chapter-total
    if parsed.path.endswith("textbook.php"):
        params = parse_qs(parsed.query)
        if params:
            book_code = next(iter(params.keys()))
            range_val = params[book_code][0] if params[book_code] else ""
            chapter_part = str(range_val).split("-", 1)[0]
            if chapter_part.isdigit():
                chapter_no = int(chapter_part)

    # If link is already a direct PDF URL, infer details from filename as fallback.
    if not book_code and parsed.path.lower().endswith(".pdf"):
        stem = Path(parsed.path).stem.lower()
        match = re.match(r"([a-z0-9]{5})?(\d{2})$", stem)
        if match:
            book_code = (match.group(1) or "").strip()
            chapter_no = int(match.group(2))

    # Final fallback from canonical grade+subject mapping.
    if not book_code:
        metadata = _book_metadata(grade=grade, subject=subject)
        book_code = str((metadata or {}).get("book_code", "")).strip()

    if chapter_no is None:
        chapter_no = _extract_chapter_number(str(pdf_link or ""))

    if not book_code or chapter_no <= 0:
        raise RuntimeError(
            f"Could not resolve book code/chapter for grade={grade}, subject={subject}, link={pdf_link}"
        )

    # Prefer strict local seeded downloads first:
    # ncert_recursive_downloads/grade_<grade>/<subject>/<book_code>/chapter_<XX>.pdf
    chapter_file = f"chapter_{chapter_no:02d}.pdf"
    subject_candidates = [
        str(subject),
        str(subject).replace(" ", "_"),
        str(subject).replace(" ", ""),
    ]
    local_candidates: List[Path] = []
    for subject_dir in subject_candidates:
        local_candidates.append(
            Path("ncert_recursive_downloads")
            / f"grade_{grade}"
            / subject_dir
            / book_code
            / chapter_file
        )

    for candidate in local_candidates:
        if candidate.exists() and candidate.suffix.lower() == ".pdf" and candidate.stat().st_size > 1024:
            try:
                if candidate.read_bytes()[:5].startswith(b"%PDF"):
                    return str(candidate.resolve())
            except Exception:
                continue

    # Build canonical NCERT PDF URL from base URL and bookcode.
    canonical_pdf_url = f"https://ncert.nic.in/textbook/pdf/{book_code}{chapter_no:02d}.pdf"

    cache_dir = Path(".ncert_cache") / f"grade_{grade}" / str(subject).replace(" ", "_") / book_code
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = cache_dir / f"chapter_{chapter_no:02d}.pdf"

    # Reuse cached file when valid.
    if pdf_path.exists() and pdf_path.stat().st_size > 1024:
        try:
            header = pdf_path.read_bytes()[:5]
            if header.startswith(b"%PDF"):
                return str(pdf_path.resolve())
        except Exception:
            pass

    last_error: str = ""
    for attempt in range(1, 5):
        try:
            response = requests.get(canonical_pdf_url, timeout=40, headers=PDF_HEADERS)
            if response.status_code == 200 and response.content.startswith(b"%PDF"):
                pdf_path.write_bytes(response.content)
                return str(pdf_path.resolve())
            last_error = f"status={response.status_code}"
        except requests.RequestException as exc:
            last_error = str(exc)

        # Backoff for transient network resets/rate limits.
        time.sleep(min(8, attempt * 2))

    raise RuntimeError(
        f"NCERT PDF fetch failed for url={canonical_pdf_url} error={last_error}"
    )


def _pdf_chunks(pdf_path: str) -> List[Dict[str, Any]]:
    reader = PdfReader(pdf_path)
    pages: List[Dict[str, Any]] = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": index + 1, "text": text})

    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=140)
    chunks: List[Dict[str, Any]] = []

    for page in pages:
        split_texts = splitter.split_text(page["text"])
        for chunk_index, chunk in enumerate(split_texts):
            cleaned = chunk.strip()
            if cleaned:
                chunks.append(
                    {
                        "page": page["page"],
                        "chunk_index": chunk_index,
                        "chunk_text": cleaned,
                    }
                )
    return chunks


def _pdf_matches_existing_sample(pdf_path: str, sample_chunk: str) -> bool:
    sample = " ".join(str(sample_chunk or "").lower().split())
    if not sample:
        return False

    try:
        first_page_text = (PdfReader(pdf_path).pages[0].extract_text() or "").lower()
    except Exception:
        return False

    first_page = " ".join(first_page_text.split())
    if not first_page:
        return False

    # Compare by meaningful token overlap.
    sample_tokens = {t for t in re.findall(r"[a-zA-Z]{5,}", sample)}
    page_tokens = {t for t in re.findall(r"[a-zA-Z]{5,}", first_page)}
    if not sample_tokens or not page_tokens:
        return False

    overlap = sample_tokens.intersection(page_tokens)
    return len(overlap) >= 5


def live_sync_chapter(
    grade: str,
    subject: str,
    chapter_name: str,
    book_name: str,
    pdf_link: str,
) -> Dict[str, Any]:
    chapter_no = _extract_chapter_number(chapter_name)

    metadata = _book_metadata(grade=grade, subject=subject)
    active_book_code = str((metadata or {}).get("book_code", "")).strip()
    total_ch = int((metadata or {}).get("total_ch", 99))

    try:
        pdf_path = _download_pdf(pdf_link, grade=grade, subject=subject)
    except Exception as exc:
        return {
            "ingested": False,
            "new_chunks": 0,
            "message": f"NCERT PDF download failed: {exc}",
        }

    chapter_query: Dict[str, Any] = {
        **_chapter_filter(grade, subject, chapter_name),
        "book_code": active_book_code,
    }

    if chapter_ingested(grade, subject, chapter_name, book_code=active_book_code):
        sample = get_db()[TEXTBOOKS_COLLECTION].find_one(
            {
                **chapter_query,
                "chunk_text": {"$exists": True, "$type": "string", "$ne": ""},
            },
            {"_id": 0, "chunk_text": 1},
        )
        sample_text = str((sample or {}).get("chunk_text", ""))

        if sample_text and _pdf_matches_existing_sample(pdf_path, sample_text):
            return {"ingested": True, "new_chunks": 0, "message": "Already available in MongoDB."}

        # Existing chapter data does not match current source PDF; replace it.
        get_db()[TEXTBOOKS_COLLECTION].delete_many(chapter_query)

    chunks = _pdf_chunks(pdf_path)
    if not chunks:
        return {
            "ingested": False,
            "new_chunks": 0,
            "message": "PDF was fetched, but no text chunks were extracted.",
        }

    vectors = get_embeddings().embed_documents([chunk["chunk_text"] for chunk in chunks])
    now = _utcnow()
    docs: List[Dict[str, Any]] = []

    for chunk, vector in zip(chunks, vectors):
        docs.append(
            {
                "grade": str(grade),
                "subject": str(subject),
                "book_name": str(book_name),
                "book_code": active_book_code,
                "total_ch": total_ch,
                "chapter_no": chapter_no,
                "chapter_name": str(chapter_name),
                "pdf_link": str(pdf_link),
                "page": chunk["page"],
                "chunk_index": chunk["chunk_index"],
                "chunk_text": chunk["chunk_text"],
                "vector_embeddings": vector,
                "created_at": now,
            }
        )

    if docs:
        get_db()[TEXTBOOKS_COLLECTION].insert_many(docs)

    return {
        "ingested": True,
        "new_chunks": len(docs),
        "message": "Live-Sync complete.",
    }


def retrieve_context(
    grade: str,
    subject: str,
    chapter_name: str,
    query_text: str,
    top_k: int = 4,
) -> List[Dict[str, Any]]:
    collection = get_db()[TEXTBOOKS_COLLECTION]
    vector = get_embeddings().embed_query(query_text)
    vector_index = os.getenv("MONGODB_VECTOR_INDEX", "textbooks_vector_index")
    subject_key = _subject_key(subject)
    metadata = _book_metadata(grade=grade, subject=subject)
    active_book_code = str((metadata or {}).get("book_code", "")).strip()

    # Filter to include only documents with actual chunk content and strict book mapping.
    base_filter = _chapter_filter(grade, subject, chapter_name)
    if active_book_code:
        chunk_filter = {
            "$and": [
                base_filter,
                {"chunk_text": {"$exists": True, "$type": "string", "$ne": ""}},
                {
                    "$or": [
                        {"book_code": active_book_code},
                        {"pdf_link": {"$regex": rf"[?&]{re.escape(active_book_code)}=", "$options": "i"}},
                    ]
                },
            ]
        }
    else:
        chunk_filter = {
            **base_filter,
            "chunk_text": {"$exists": True, "$type": "string", "$ne": ""},
        }

    pipeline = [
        {
            "$vectorSearch": {
                "index": vector_index,
                "path": "vector_embeddings",
                "queryVector": vector,
                "numCandidates": max(20, top_k * 10),
                "limit": top_k,
                "filter": chunk_filter,
            }
        },
        {
            "$project": {
                "_id": 0,
                "chunk_text": 1,
                "page": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    try:
        docs = list(collection.aggregate(pipeline))
    except Exception:
        # Atlas vector index may not be ready. Fallback is deterministic chapter chunks.
        docs = list(
            collection.find(chunk_filter, {"_id": 0, "chunk_text": 1, "page": 1})
            .sort("page", ASCENDING)
            .limit(top_k)
        )

    return docs


def get_chapter_chunks(
    grade: str,
    subject: str,
    chapter_name: str,
    limit: int = 400,
) -> List[Dict[str, Any]]:
    collection = get_db()[TEXTBOOKS_COLLECTION]
    chapter_no = _extract_chapter_number(chapter_name)
    metadata = _book_metadata(grade=grade, subject=subject)
    active_book_code = str((metadata or {}).get("book_code", "")).strip()

    query = {
        **_chapter_filter(grade, subject, chapter_name),
        "chunk_text": {"$exists": True, "$type": "string", "$ne": ""},
    }
    if active_book_code:
        query["book_code"] = active_book_code

    docs = list(
        collection.find(
            query,
            {"_id": 0, "chunk_text": 1, "page": 1, "chunk_index": 1, "chapter_no": 1, "chapter_name": 1},
        )
        .sort([("page", ASCENDING), ("chunk_index", ASCENDING)])
        .limit(max(1, int(limit)))
    )

    # If multiple chapter-name variants exist, keep only the requested chapter number.
    filtered_docs = [doc for doc in docs if int(doc.get("chapter_no", chapter_no)) == chapter_no]
    if filtered_docs:
        return filtered_docs

    return docs


def _first_sentence(text: str, max_chars: int = 180) -> str:
    value = " ".join(str(text or "").split()).strip()
    if not value:
        return ""
    match = re.split(r"(?<=[.!?])\s+", value, maxsplit=1)
    sentence = match[0] if match else value
    if len(sentence) > max_chars:
        return sentence[: max_chars - 3].rstrip() + "..."
    return sentence


def _extract_labeled_line(raw: str, label: str) -> str:
    pattern = rf"(?im)^\s*{re.escape(label)}\s*:\s*(.+)$"
    match = re.search(pattern, raw or "")
    return match.group(1).strip() if match else ""


def _meaningful_query_tokens(question_en: str) -> List[str]:
    stopwords = {
        "what",
        "when",
        "where",
        "which",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "of",
        "to",
        "for",
        "in",
        "on",
        "by",
        "with",
        "from",
        "about",
        "and",
        "or",
        "explain",
        "define",
        "meaning",
        "difference",
        "different",
        "between",
        "compare",
        "distinguish",
        "describe",
        "concept",
        "question",
    }
    tokens = [
        token
        for token in re.findall(r"[a-zA-Z]{3,}", str(question_en).lower())
        if token not in stopwords
    ]
    return list(dict.fromkeys(tokens))


def _text_tokens(value: str) -> List[str]:
    return [token for token in re.findall(r"[a-zA-Z]{4,}", str(value or "").lower())]


def _response_grounded_in_context(response_text: str, docs: List[Dict[str, Any]], min_hits: int = 2) -> bool:
    if not str(response_text or "").strip() or not docs:
        return False

    context_text = " ".join(str(doc.get("chunk_text", "")) for doc in docs)
    context_tokens = set(_text_tokens(context_text))
    response_tokens = set(_text_tokens(response_text))
    if not context_tokens or not response_tokens:
        return False

    overlap = response_tokens.intersection(context_tokens)
    return len(overlap) >= int(min_hits)


def _question_supported_by_context(question_en: str, docs: List[Dict[str, Any]]) -> bool:
    context_text = " ".join(str(doc.get("chunk_text", "")) for doc in docs).lower()
    if not context_text.strip():
        return False

    tokens = _meaningful_query_tokens(question_en)
    if not tokens:
        return True

    # Require strong lexical overlap on meaningful terms (e.g., acid/base),
    # not just generic connective words.
    unique_tokens = tokens
    matched = 0
    for token in unique_tokens:
        if re.search(rf"\b{re.escape(token)}\b", context_text):
            matched += 1

    # Threshold: at least 60% of meaningful question terms should appear.
    required = max(1, int(len(unique_tokens) * 0.6 + 0.999))
    return matched >= required


def _grade_level_fallback_answer(question_en: str, grade: str, subject: str) -> str:
    q = str(question_en or "").strip().lower()
    level = str(grade or "6")
    subj = str(subject or "General")

    if ("acid" in q or "acids" in q) and ("base" in q or "bases" in q):
        return (
            "An acid and a base differ in their properties: acids are usually sour and turn blue litmus red, "
            "while bases are usually bitter/soapy and turn red litmus blue. "
            "Examples: lemon juice is acidic, and soap solution is basic."
        )

    concept_map = [
        (
            ["acid", "acids"],
            "An acid is a substance that usually tastes sour and can change the color of indicators like litmus. "
            "In daily life, lemon juice and vinegar are common acidic substances.",
        ),
        (
            ["base", "bases", "alkali"],
            "A base is a substance that can feel soapy or bitter and changes indicator colors differently from acids. "
            "Soap solution and baking soda solution are common examples.",
        ),
        (
            ["photosynthesis"],
            "Photosynthesis is the process by which green plants make their own food using sunlight, water, and carbon dioxide.",
        ),
        (
            ["habitat"],
            "A habitat is the natural home of a plant or animal where it gets food, water, air, and shelter.",
        ),
        (
            ["nutrition"],
            "Nutrition is how living organisms take in food and use it for energy, growth, and repair.",
        ),
    ]

    for keywords, answer in concept_map:
        if any(token in q for token in keywords):
            return answer

    return (
        f"For Grade {level} {subj}, explain this idea in simple words using one everyday example, "
        "then connect it to the textbook concept."
    )


def _build_non_science_prompt(
    question_en: str,
    context: str,
    grade: str,
    subject: str,
    chapter_name: str,
    book_reference: str = "",
) -> str:
    subject_key = _subject_key(subject)
    has_context = bool(str(context).strip())
    safe_context = context if has_context else "[NO_RELEVANT_CONTEXT_FOUND]"

    if subject_key == "socialscience":
        return f"""
You are an NCERT Social Science tutor for Grade {grade}.

Use only the textbook context below to answer the student directly in very easy words for a child (ages 11-14).
If context is missing, clearly say you need the chapter text.
Do not invent facts, dates, names, or page numbers.

Textbook Context:
{safe_context}

Student Question:
{question_en}

Output format (exactly 4 lines):
Answer: ...
From chapter: ...
In easy words: ...
Quick recap: ...
""".strip()

    if subject_key == "maths":
        return f"""
You are an NCERT Maths tutor for Grade {grade}.

Use the textbook context to guide the student by giving the correct formula first, then how to apply it.
If context is missing, provide a safe grade-level formula guidance and mention that chapter evidence is unavailable.
Keep language simple for ages 11-14.

Textbook Context:
{safe_context}

Chapter: {chapter_name}
Student Question:
{question_en}

Output format (exactly 4 lines):
Formula: ...
Meaning: ...
How to apply: ...
Try this step: ...
""".strip()

    book_line = f"Book mapping: {book_reference}" if book_reference else "Book mapping: [NOT_AVAILABLE]"

    return f"""
You are an NCERT English tutor for Grade {grade}.

Use the mapped NCERT English book and chapter context below.
Analyze the text to explain theme, characters/voice, meaning, and a short summary of the story or poem.
Base the answer on chapter evidence only. If context is missing, clearly say chapter evidence was not found.

{book_line}

Textbook Context:
{safe_context}

Chapter: {chapter_name}
Student Question:
{question_en}

Output format (exactly 5 lines):
Book pointer: ...
Theme and meaning: ...
Characters or voice: ...
Summary: ...
Text evidence: ...
""".strip()


def _build_science_router_prompt(
    question_en: str,
    context: str,
    grade: str,
    chapter_name: str,
) -> str:
    has_context = bool(str(context).strip())
    safe_context = context if has_context else "[NO_RELEVANT_CONTEXT_FOUND]"

    return f"""
You are an NCERT Science Socratic tutor for Grade {grade}.

Task:
Use a natural, student-friendly response.
Never include internal reasoning text like "Step 1", "Logic", "Mode", or any meta-process language.
Always follow this order in one cohesive message:
- Start with a real-life anchor sentence.
- Give a Socratic hint that leads to the answer without directly defining it.
- Give a Search Hint that points to the right chapter section.
- End with one leading curiosity question.
If context is missing, give a simple Grade {grade} explanation and still guide them to the likely section in {chapter_name}.
Do not invent page numbers or facts not present in context.

Chapter: {chapter_name}
Textbook Context:
{safe_context}

Student Question:
{question_en}

Output constraints:
- Return one cohesive paragraph only.
- No bullet points, labels, or headings.
""".strip()


def _fallback_science_router_response(
    question_en: str,
    grade: str,
    chapter_name: str,
) -> str:
    return (
        "Have you noticed how everyday things like lemon juice, soap water, or turmeric change in different situations? "
        f"I could not find enough matching chapter evidence for this Grade {grade} question yet. "
        f"Check the section in {chapter_name} with key terms and activity boxes connected to your question so you can trace the textbook clue. "
        "What pattern do you notice in those examples that helps you infer the answer on your own?"
    )


def _science_context_fallback_response(docs: List[Dict[str, Any]], chapter_name: str) -> str:
    first_doc = next((doc for doc in docs if str(doc.get("chunk_text", "")).strip()), {})
    first_text = _first_sentence(str(first_doc.get("chunk_text", "")).strip(), max_chars=220)
    page = first_doc.get("page")
    anchor = f"Page {page}" if page is not None else chapter_name

    core_line = first_text or "the key idea explained in this chapter section"
    return (
        "Have you noticed how plants and animals around us have different ways of living in nature? "
        f"In this chapter ({anchor}), focus on this clue: {core_line} "
        f"Search Hint: read the section near {anchor} and identify the exact line connected to your question. "
        "What detail from that line helps you build the answer in your own words?"
    )


def _correct_common_science_facts(text: str) -> str:
    value = str(text or "")
    if not value.strip():
        return value

    # Correct common litmus-direction inversions.
    value = re.sub(
        r"(?i)acid(s)?\s+(turns?|changes?)\s+red\s+litmus\s+(to\s+)?blue",
        "acid turns blue litmus red",
        value,
    )
    value = re.sub(
        r"(?i)base(s)?\s+(turns?|changes?)\s+blue\s+litmus\s+(to\s+)?red",
        "base turns red litmus blue",
        value,
    )

    return value


def _science_response_consistent_with_context(response_text: str, docs: List[Dict[str, Any]]) -> bool:
    response = str(response_text or "").lower()
    if not response.strip() or not docs:
        return False

    context = " ".join(str(doc.get("chunk_text", "")) for doc in docs).lower()
    if not context.strip():
        return False

    # If response talks about acids/bases/indicators but context doesn't, treat as inconsistent.
    acid_base_terms = ["acid", "base", "litmus", "indicator"]
    mentions_acid_base = any(term in response for term in acid_base_terms)
    context_has_acid_base = any(term in context for term in acid_base_terms)
    if mentions_acid_base and not context_has_acid_base:
        return False

    return True


def _apply_science_fact_safety(response_text: str, docs: List[Dict[str, Any]], chapter_name: str) -> str:
    corrected = _correct_common_science_facts(response_text)
    if _science_response_consistent_with_context(corrected, docs):
        return corrected
    return _science_context_fallback_response(docs, chapter_name=chapter_name)


def _resolve_book_reference(grade: str, subject: str, chapter_name: str) -> str:
    metadata = _book_metadata(grade=grade, subject=subject)
    if not metadata:
        return ""

    book_title = str(metadata.get("title") or metadata.get("book_name") or "NCERT")
    book_code = str(metadata.get("book_code") or "").strip()
    total_ch = int(metadata.get("total_ch", 99))
    chapter_no = _extract_chapter_number(chapter_name)
    chapter_no = min(max(1, chapter_no), max(1, total_ch))

    if not book_code:
        return f"{book_title}"

    url = get_ncert_url(book_code=book_code, ch_no=chapter_no, total_ch=total_ch)
    return f"{book_title} | code={book_code} | url={url}"


def _fallback_non_science_response(
    question_en: str,
    grade: str,
    subject: str,
    chapter_name: str,
) -> str:
    subject_key = _subject_key(subject)
    generic = _grade_level_fallback_answer(question_en=question_en, grade=grade, subject=subject)
    book_reference = _resolve_book_reference(grade=grade, subject=subject, chapter_name=chapter_name)

    if subject_key == "socialscience":
        return "\n".join(
            [
                f"Answer: {generic}",
                f"From chapter: I could not find matching lines in {chapter_name}, so chapter proof is missing right now.",
                "In easy words: Think of this as an idea connected to people, places, and events in society.",
                "Quick recap: Share one chapter line and I will explain it simply.",
            ]
        )

    if subject_key == "maths":
        return "\n".join(
            [
                "Formula: Identify the chapter formula linked to the quantity asked in the question.",
                "Meaning: A formula is a shortcut relation between known values and the unknown value.",
                "How to apply: Write given values, substitute into the formula, then simplify step by step.",
                "Try this step: Send the exact textbook question and I will map each value into the right formula.",
            ]
        )

    if subject_key == "english":
        pointer = book_reference or f"Grade {grade} English NCERT chapter mapping"
        return "\n".join(
            [
                f"Book pointer: {pointer}",
                f"Theme and meaning: {generic}",
                "Characters or voice: Identify the main character, speaker, or narrative voice from the chapter lines.",
                "Summary: In 3-4 simple lines, describe what happens in the story/poem and its core idea.",
                f"Text evidence: Chapter evidence from {chapter_name} was not retrieved yet; share one passage and I will analyze it.",
            ]
        )

    return "\n".join(
        [
            f"Suitable answer: {generic}",
            f"Text evidence: I could not find matching chapter lines in {chapter_name} yet.",
            "Language tip: Use short sentences and include one key word from the chapter in your answer.",
            "Practice question: Which line from the chapter best supports your answer?",
        ]
    )


def _normalize_tutor_output(
    raw_response: str,
    docs: List[Dict[str, Any]],
    question_en: str,
    grade: str,
    subject: str,
    chapter_name: str,
    fallback_answer: str = "",
) -> str:
    first_doc = next((doc for doc in docs if str(doc.get("chunk_text", "")).strip()), {})
    first_text = str(first_doc.get("chunk_text", "")).strip()
    page = first_doc.get("page")
    chapter_anchor = f"Page {page}" if page is not None else f"{chapter_name}"

    lower_raw = (raw_response or "").lower()
    missing_context_signal = any(
        phrase in lower_raw
        for phrase in [
            "not in the textbook context",
            "not mentioned",
            "i don't know",
            "cannot find",
            "no relevant context",
        ]
    )

    has_chunk_context = bool(first_text)
    context_supports_question = _question_supported_by_context(question_en=question_en, docs=docs)
    use_fallback_mode = (not has_chunk_context) or missing_context_signal or (not context_supports_question)

    hint = _extract_labeled_line(raw_response, "Hint")
    real_life = _extract_labeled_line(raw_response, "Real-life example")
    search_hint = _extract_labeled_line(raw_response, "Search Hint")
    leading_q = _extract_labeled_line(raw_response, "Leading question")
    now_try = _extract_labeled_line(raw_response, "Now you try")

    if use_fallback_mode:
        key_terms = _meaningful_query_tokens(question_en)
        focus_term = key_terms[0] if key_terms else "this concept"
        focus_phrase = " and ".join(key_terms[:2]) if len(key_terms) >= 2 else focus_term
        hint = fallback_answer or (
            f"For Grade {grade} {subject}, start with a simple idea: explain {focus_term} using one everyday example."
        )
        real_life = "Think of a familiar home or school example, and identify what observation supports your idea."
        search_hint = (
            f"In {chapter_name}, check the section heading, solved examples, and end summary for keywords like '{focus_phrase}'."
        )
        leading_q = f"Which line in your chapter best supports your explanation of {focus_phrase}?"
        now_try = "Write one textbook line and one daily-life example, then connect both in your own words."
    else:
        context_sentence = _first_sentence(first_text)
        if not hint:
            hint = f"Use the observation in {chapter_anchor}: {context_sentence}" if context_sentence else f"Focus on the key observation in {chapter_anchor}."
        if not real_life:
            real_life = "Link it to a daily observation at home or school, then compare it with the textbook example."
        if not search_hint:
            search_hint = f"Look at {chapter_anchor}, especially the experiment/example connected to this idea."
        if not leading_q:
            leading_q = "What do you notice changes when the condition in the example is changed?"
        if not now_try:
            now_try = "Write one textbook clue and one real-life clue, then infer the concept yourself."

    return "\n".join(
        [
            f"Hint: {hint}",
            f"Real-life example: {real_life}",
            f"Search Hint: {search_hint}",
            f"Leading question: {leading_q}",
            f"Now you try: {now_try}",
        ]
    )


def tutor_response(
    question: str,
    lang_code: str,
    grade: str,
    subject: str,
    chapter_name: str,
    top_k: int = 4,
) -> Dict[str, Any]:
    translator = get_translator()
    question_en = translator.translate(question, lang_code, "en-IN")
    subject_key = _subject_key(subject)
    book_reference = _resolve_book_reference(grade=str(grade), subject=str(subject), chapter_name=str(chapter_name))

    docs = retrieve_context(
        grade=grade,
        subject=subject,
        chapter_name=chapter_name,
        query_text=question_en,
        top_k=top_k,
    )
    context_parts: List[str] = []
    for doc in docs:
        chunk_text = str(doc.get("chunk_text", "")).strip()
        if not chunk_text:
            continue
        page = doc.get("page")
        if page is not None:
            context_parts.append(f"[Page {page}] {chunk_text}")
        else:
            context_parts.append(chunk_text)
    context = "\n\n".join(context_parts)

    # Science subject-aware router without strict lexical topic filtering.
    if subject_key == "science":
        docs_for_answer = docs
        discarded_pages: List[int] = []
        discarded_references: List[Dict[str, Any]] = []

        prompt = _build_science_router_prompt(
            question_en=question_en,
            context=context,
            grade=str(grade),
            chapter_name=str(chapter_name),
        )
        raw_response_en = str(get_llm().invoke(prompt).content or "").strip()

        has_chunk_context = any(str(doc.get("chunk_text", "")).strip() for doc in docs_for_answer)
        if has_chunk_context and raw_response_en and _response_grounded_in_context(raw_response_en, docs_for_answer):
            response_en = raw_response_en
        elif has_chunk_context:
            response_en = _science_context_fallback_response(docs_for_answer, chapter_name=str(chapter_name))
        else:
            response_en = _fallback_science_router_response(
                question_en=question_en,
                grade=str(grade),
                chapter_name=str(chapter_name),
            )

        # Science-specific factual safety guard while preserving tutor style.
        if has_chunk_context:
            response_en = _apply_science_fact_safety(
                response_text=response_en,
                docs=docs_for_answer,
                chapter_name=str(chapter_name),
            )
        else:
            response_en = _correct_common_science_facts(response_en)

        response_translated = translator.translate(response_en, "en-IN", lang_code)

        evidence_note = ""
        if not docs:
            evidence_note = "No textbook chunks were retrieved for this chapter/question."

        return {
            "question": question,
            "question_en": question_en,
            "response_en": response_en,
            "response_translated": response_translated,
            "retrieved_chunks": docs_for_answer,
            "evidence_note": evidence_note,
            "discarded_pages": discarded_pages,
            "discarded_references": discarded_references,
        }

    # Non-science subjects use subject-specific response behavior and should
    # stay grounded in the selected grade+subject chapter context.
    docs_for_answer = docs
    discarded_pages: List[int] = []
    discarded_references: List[Dict[str, Any]] = []

    prompt = _build_non_science_prompt(
        question_en=question_en,
        context=context,
        grade=str(grade),
        subject=str(subject),
        chapter_name=str(chapter_name),
        book_reference=book_reference,
    )
    raw_response_en = str(get_llm().invoke(prompt).content or "").strip()

    has_chunk_context = any(str(doc.get("chunk_text", "")).strip() for doc in docs_for_answer)
    if has_chunk_context and raw_response_en:
        response_en = raw_response_en
    else:
        response_en = _fallback_non_science_response(
            question_en=question_en,
            grade=str(grade),
            subject=str(subject),
            chapter_name=str(chapter_name),
        )

    response_translated = translator.translate(response_en, "en-IN", lang_code)

    evidence_note = ""
    if not docs:
        evidence_note = "No textbook chunks were retrieved for this chapter/question."

    return {
        "question": question,
        "question_en": question_en,
        "response_en": response_en,
        "response_translated": response_translated,
        "retrieved_chunks": docs_for_answer,
        "evidence_note": evidence_note,
        "discarded_pages": discarded_pages,
        "discarded_references": discarded_references,
    }


def _parse_json_response(raw: str, fallback: Any) -> Any:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.replace("json", "", 1).strip()
    try:
        return json.loads(text)
    except Exception:
        return fallback


def _build_mcq_context(context_chunks: List[Dict[str, Any]], max_chars: int = 14000) -> str:
    if not context_chunks:
        return ""

    by_page: Dict[int, List[str]] = {}
    for chunk in context_chunks:
        text = str(chunk.get("chunk_text", "")).strip()
        if not text:
            continue
        page = chunk.get("page")
        page_no = int(page) if isinstance(page, int) else -1
        by_page.setdefault(page_no, []).append(text)

    ordered_pages = sorted(by_page.keys())
    snippets: List[str] = []

    # Ensure chapter-wide coverage by taking brief snippets from each page.
    for page_no in ordered_pages:
        page_chunks = by_page[page_no]
        if not page_chunks:
            continue
        merged = " ".join(page_chunks)
        merged = " ".join(merged.split())
        snippet = merged[:320]
        if page_no >= 0:
            snippets.append(f"[Page {page_no}] {snippet}")
        else:
            snippets.append(snippet)

    context = "\n\n".join(snippets)
    return context[:max_chars]


def _context_key_facts(context_chunks: List[Dict[str, Any]], max_facts: int = 8) -> List[str]:
    facts: List[str] = []
    seen: set[str] = set()

    for chunk in context_chunks:
        text = " ".join(str(chunk.get("chunk_text", "")).split()).strip()
        if not text:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for sentence in sentences:
            s = " ".join(sentence.split()).strip(" .")
            if len(s) < 35:
                continue
            key = re.sub(r"\s+", " ", s.lower())
            if key in seen:
                continue
            seen.add(key)
            facts.append(s)
            if len(facts) >= max_facts:
                return facts

    return facts


def _fallback_mcqs_from_context(context_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    fallback_items: List[Dict[str, Any]] = []
    facts = _context_key_facts(context_chunks=context_chunks, max_facts=10)
    if not facts:
        return []

    seen_questions: set[str] = set()
    for idx, fact in enumerate(facts, start=1):
        if len(fallback_items) >= 5:
            break

        question = f"How does the chapter explain this idea: {fact[:90]}...?"
        question_key = re.sub(r"\s+", " ", question.lower())
        if question_key in seen_questions:
            continue
        seen_questions.add(question_key)

        # Build three plausible but incorrect variants from the same fact structure.
        wrong_1 = f"It says the opposite of this idea: {fact[:70]}..."
        wrong_2 = "It says this idea depends only on luck, not chapter evidence."
        wrong_3 = "It says this concept belongs to another chapter and not this one."

        options = [fact, wrong_1, wrong_2, wrong_3]
        target_index = (idx - 1) % 4
        correct_option = options[0]
        other_options = options[1:]
        arranged = other_options.copy()
        arranged.insert(target_index, correct_option)

        fallback_items.append(
            {
                "question": question,
                "options": arranged,
                "answer_index": target_index,
                "feedback_wrong": "Review the exact chapter line and choose the option that matches it most closely.",
            }
        )

    return fallback_items


def generate_quiz_questions(context_chunks: List[Dict[str, Any]], lang_code: str) -> List[Dict[str, Any]]:
    context = _build_mcq_context(context_chunks=context_chunks, max_chars=14000)
    if not context.strip():
        return []

    prompt = f"""
Generate exactly 5 MCQ questions from the textbook context below.
Rules:
- Cover the chapter broadly (different concepts/sections), not one narrow part.
- Create questions that test UNDERSTANDING, not memory.
- Generate 5 UNIQUE MCQs; each question must test a DIFFERENT concept from the chapter.
- Use scenario-based stems (e.g., "If Rahul ... what happens and why?").
- Use real names (Rahul, Ananya) and concrete objects when relevant (Lemon, Soap, Turmeric).
- Use "Why" or "How" style questions only.
- Each question must have exactly 4 options.
- Options A, B, C, D must all be plausible and classroom-realistic.
- Exactly one correct option based only on textbook context.
- Do not use generic options like "unrelated topic".
- Never copy raw textbook lines as options.
- Avoid generic distractors like "depends on luck" or "memorizing definitions".
- Ensure correct answers are distributed; Option A must not always be correct.
- Keep language suitable for Grade 6-8 students.
- Keep tone encouraging and clear.
- Return strict JSON in this exact schema:
{{
  "mcqs": [
    {{
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "answer_index": 0,
      "feedback_wrong": "Short hint for students who got this wrong"
    }}
  ]
}}

Context:
{context}
""".strip()

    raw = ""
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(get_llm().invoke, prompt)
    try:
        raw = str(future.result(timeout=20).content)
    except FuturesTimeoutError:
        future.cancel()
        raw = ""
    except Exception:
        raw = ""
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    parsed = _parse_json_response(raw, {"mcqs": []})
    mcqs = parsed.get("mcqs", []) if isinstance(parsed, dict) else []

    cleaned: List[Dict[str, Any]] = []
    banned_phrases = [
        "depends on luck",
        "memorizing definitions",
        "unrelated topic",
    ]
    seen_question_stems: set[str] = set()
    for item in mcqs[:5]:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        options = item.get("options", [])
        feedback_wrong = str(item.get("feedback_wrong", "")).strip()
        try:
            answer_index = int(item.get("answer_index", 0))
        except Exception:
            answer_index = 0

        option_texts = [str(option).strip() for option in options if str(option).strip()]
        if not question or len(option_texts) != 4:
            continue
        if not question.lower().startswith(("why", "how")):
            continue
        if any(phrase in question.lower() for phrase in banned_phrases):
            continue
        if any(any(phrase in option.lower() for phrase in banned_phrases) for option in option_texts):
            continue

        # Keep MCQs unique by using normalized question stem signature.
        stem_key = re.sub(r"\s+", " ", question.lower())
        stem_key = re.sub(r"\b(rahul|ananya)\b", "<name>", stem_key)
        if stem_key in seen_question_stems:
            continue

        # Ensure all options are unique (case-insensitive normalized form).
        normalized_options = [re.sub(r"\s+", " ", opt.lower()) for opt in option_texts]
        if len(set(normalized_options)) != 4:
            continue

        if answer_index < 0 or answer_index > 3:
            answer_index = 0

        # Ensure the correct answer is actually one of the options.
        correct_option = option_texts[answer_index]
        if not correct_option:
            continue

        seen_question_stems.add(stem_key)
        if not feedback_wrong:
            feedback_wrong = "Revisit the related concept in this chapter and compare the options carefully."

        cleaned.append(
            {
                "question": question,
                "options": option_texts,
                "answer_index": answer_index,
                "feedback_wrong": feedback_wrong,
            }
        )

    # Reposition correct options to avoid predictable placement (A is not always correct).
    for idx, item in enumerate(cleaned):
        options = item.get("options", [])
        if not isinstance(options, list) or len(options) != 4:
            continue
        try:
            current_correct = int(item.get("answer_index", 0))
        except Exception:
            current_correct = 0
        if current_correct < 0 or current_correct >= 4:
            current_correct = 0
        target_correct = idx % 4
        if target_correct == current_correct:
            continue

        correct_option = options[current_correct]
        remaining = [opt for i, opt in enumerate(options) if i != current_correct]
        rebalanced = remaining.copy()
        rebalanced.insert(target_correct, correct_option)
        item["options"] = rebalanced
        item["answer_index"] = target_correct

    if len(cleaned) < 5:
        fallback_mcqs = _fallback_mcqs_from_context(context_chunks)
        for mcq in fallback_mcqs:
            if len(cleaned) >= 5:
                break
            question = str(mcq.get("question", "")).strip()
            options = mcq.get("options", [])
            answer_index = int(mcq.get("answer_index", 0)) if isinstance(mcq.get("answer_index", 0), int) else 0
            if not question or not isinstance(options, list) or len(options) != 4:
                continue
            normalized_options = [re.sub(r"\s+", " ", str(opt).strip().lower()) for opt in options]
            if len(set(normalized_options)) != 4:
                continue
            if answer_index < 0 or answer_index > 3:
                continue

            stem_key = re.sub(r"\s+", " ", question.lower())
            if stem_key in seen_question_stems:
                continue
            seen_question_stems.add(stem_key)
            cleaned.append(mcq)

    if lang_code != "en-IN":
        translator = get_translator()
        translated_mcqs: List[Dict[str, Any]] = []
        for item in cleaned:
            translated_options = [translator.translate(option, "en-IN", lang_code) for option in item["options"]]
            translated_mcqs.append(
                {
                    "question": translator.translate(item["question"], "en-IN", lang_code),
                    "options": translated_options,
                    "answer_index": item["answer_index"],
                    "feedback_wrong": translator.translate(item["feedback_wrong"], "en-IN", lang_code),
                }
            )
        return translated_mcqs

    return cleaned


def score_quiz_answers(
    questions: List[Dict[str, Any]],
    answers: List[int],
    context_chunks: List[Dict[str, Any]],
    lang_code: str,
) -> Dict[str, Any]:
    scores: List[int] = []
    feedback: List[str] = []
    correct_options: List[str] = []
    selected_options: List[str] = []

    for mcq, answer_index in zip(questions[:5], answers[:5]):
        options = mcq.get("options", []) if isinstance(mcq, dict) else []
        question = str(mcq.get("question", "")).strip() if isinstance(mcq, dict) else ""
        feedback_wrong = str(mcq.get("feedback_wrong", "")).strip() if isinstance(mcq, dict) else ""
        try:
            correct_index = int(mcq.get("answer_index", 0)) if isinstance(mcq, dict) else 0
        except Exception:
            correct_index = 0

        if not isinstance(options, list) or len(options) < 4:
            options = ["Option A", "Option B", "Option C", "Option D"]
            correct_index = 0

        if correct_index < 0 or correct_index >= len(options):
            correct_index = 0

        user_index = int(answer_index) if isinstance(answer_index, int) else -1
        is_correct = 1 if user_index == correct_index else 0
        scores.append(is_correct)

        correct_text = str(options[correct_index])
        selected_text = str(options[user_index]) if 0 <= user_index < len(options) else "No answer selected"
        correct_options.append(correct_text)
        selected_options.append(selected_text)

        if is_correct:
            feedback.append("Correct. Good job identifying the right concept from the chapter.")
        else:
            hint = feedback_wrong or "Revisit the chapter example connected to this question."
            feedback.append(
                f"Not correct. Correct answer: {correct_text}. {hint}"
            )

    while len(scores) < 5:
        scores.append(0)
        feedback.append("Not answered.")
        correct_options.append("N/A")
        selected_options.append("No answer selected")

    correct = sum(scores)
    total = 5
    percentage = round((correct / total) * 100, 2)

    return {
        "scores": scores,
        "feedback": feedback,
        "correct_options": correct_options,
        "selected_options": selected_options,
        "correct": correct,
        "total": total,
        "percentage": percentage,
    }


def log_user_activity(subject: str, duration: float, test_scores: Dict[str, Any] | None = None) -> None:
    now = _utcnow()
    doc = {
        "date": now.date().isoformat(),
        "subject": subject,
        "duration": float(max(duration, 0.0)),
        "test_scores": test_scores or {},
        "created_at": now,
    }
    get_db()[USER_ACTIVITY_COLLECTION].insert_one(doc)


def get_progress_snapshot(days: int = 30) -> Dict[str, Any]:
    end_date = _utcnow().date()
    start_date = end_date - timedelta(days=days - 1)

    rows = list(
        get_db()[USER_ACTIVITY_COLLECTION].find(
            {"date": {"$gte": start_date.isoformat(), "$lte": end_date.isoformat()}},
            {"_id": 0, "date": 1, "subject": 1, "duration": 1, "test_scores": 1},
        )
    )

    by_subject: Dict[str, float] = {}
    by_date: Dict[str, float] = {}
    quiz_scores: List[float] = []

    for row in rows:
        subject = str(row.get("subject", "Unknown"))
        duration = float(row.get("duration", 0.0))
        date = str(row.get("date"))

        by_subject[subject] = by_subject.get(subject, 0.0) + duration
        by_date[date] = by_date.get(date, 0.0) + duration

        score_obj = row.get("test_scores") or {}
        if isinstance(score_obj, dict) and "percentage" in score_obj:
            quiz_scores.append(float(score_obj["percentage"]))

    streak = 0
    cursor = end_date
    while cursor.isoformat() in by_date:
        if by_date[cursor.isoformat()] <= 0:
            break
        streak += 1
        cursor -= timedelta(days=1)

    timeline: List[Dict[str, Any]] = []
    for offset in range(days):
        day = start_date + timedelta(days=offset)
        timeline.append({"date": day.isoformat(), "duration": by_date.get(day.isoformat(), 0.0)})

    avg_score = round(sum(quiz_scores) / len(quiz_scores), 2) if quiz_scores else 0.0

    return {
        "streak": streak,
        "subject_distribution": by_subject,
        "daily_timeline": timeline,
        "average_test_score": avg_score,
        "attempts": len(quiz_scores),
    }
