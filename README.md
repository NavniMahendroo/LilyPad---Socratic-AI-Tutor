# LilyPad NCERT AI Mentor

A subject-aware, chapter-grounded AI tutor for Grades 6-8 built for low-cost, multilingual classroom support.

## Problem Statement
Many students in under-resourced classrooms need personalized explanations in simple language, but teacher attention is limited and generic AI answers are often not textbook-aligned. This project solves that by grounding responses in NCERT chapter PDFs and adapting pedagogy by subject.

## Core Idea
Build a retrieval-first tutor that:
- reads the correct NCERT chapter using grade + subject + chapter + book code mapping,
- retrieves relevant textbook chunks from a vector index,
- generates age-appropriate responses in different teaching styles per subject,
- tracks usage and quiz progress in a lightweight student-facing app.

## Resume-Ready Value
- Designed and shipped a production-style RAG tutor for K-8 education with subject-specific instruction policies.
- Implemented deterministic textbook routing (book code + chapter) to reduce retrieval drift and wrong-chapter leakage.
- Built a multi-page learning product (chat, assessments, progress analytics) with multilingual support.
- Added data integrity safeguards to replace stale chapter embeddings when source PDFs change.

## Subject-Aware Teaching Policy
- Science: Socratic guidance with chapter-grounded hints, search cues, and factual safety checks.
- Social Science: Direct, easy-to-read explanation grounded in chapter text.
- Maths: Formula-first guidance and method explanation (without giving full final solve in one shot).
- English: Textual interpretation (theme, voice/character, meaning, short summary) from mapped chapter source.

## System Architecture

### Frontend
- Streamlit app with three pages:
  - Study Room (chat tutor)
  - Knowledge Check (chapter MCQs + scoring)
  - My Progress (streaks, time distribution, quiz metrics)

### Backend
- FastAPI service for API-based querying workflows.
- Main Streamlit path uses MongoDB-backed retrieval and generation in app/mongo_backend.py.

### Retrieval and Storage
- MongoDB Atlas collections:
  - textbooks: chunk text, vector embeddings, grade, subject, chapter metadata, book code, page
  - user_activity: learning duration, dates, quiz outcomes
- Vector retrieval uses Atlas Vector Search with strict chapter filters.

### LLM + Embeddings
- Ollama local models for low-cost deployment:
  - Generation: llama3.2:1b (configurable)
  - Embeddings: nomic-embed-text (configurable)

### Translation
- Sarvam AI translation for multilingual query/response flow.

## Canonical NCERT Mapping (Grades 6-8)

The app routes chapters through fixed NCERT book codes:
- Grade 6: Science fecu1, Maths fegp1, English fepr1, Social Science fees1
- Grade 7: Science gecu1, Maths gegp1, English gepr1, Social Science gees1
- Grade 8: Science hecu1, Maths hegp1, English hepr1, Social Science hees1

## Data Flow
1. User selects grade, subject, chapter.
2. System resolves book code and chapter URL.
3. Chapter PDF is read from local seeded folder first:
   ncert_recursive_downloads/grade_<grade>/<subject>/<book_code>/chapter_<XX>.pdf
4. If missing locally, system falls back to NCERT URL fetch.
5. PDF text is chunked, embedded, and stored.
6. Query retrieves top chapter chunks and generates subject-style response.

## Setup

### 1) Install
```bash
pip install -r requirements.txt
```

### 2) Configure environment
Create .env with:
- MONGODB_ATLAS_URI
- MONGODB_DB_NAME (optional, default ncert_ai_tutor)
- MONGODB_VECTOR_INDEX (optional, default textbooks_vector_index)
- SARVAM_API_KEY
- OLLAMA_BASE_URL
- OLLAMA_MODEL
- OLLAMA_EMBED_MODEL

### 3) Pull local models
```bash
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

### 4) Seed/fetch chapter PDFs (recommended)
```bash
python download_ncert_recursive.py
```

### 5) Run backend
```bash
uvicorn app.main:app --reload --port 8000
```

### 6) Run frontend
```bash
streamlit run streamlit_app.py
```

## Key Files
- streamlit_app.py: product UI and user flow
- app/mongo_backend.py: retrieval, live sync, subject-aware response orchestration
- app/main.py: FastAPI API service
- download_ncert_recursive.py: canonical NCERT chapter downloader

## Demo Talking Points
- Ask the same concept across subjects and show distinct pedagogy styles.
- Switch chapter number and verify chapter-specific evidence references change.
- Show quiz generation from chapter context and progress dashboard updates.

## Future Enhancements
- Per-student memory and adaptive difficulty progression.
- Automated factual consistency scoring against retrieved chunks.
- Offline-first bundle for school lab deployments.
