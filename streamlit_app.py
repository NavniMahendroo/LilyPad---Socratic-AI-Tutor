from __future__ import annotations

import html
from datetime import datetime
from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from app.mongo_backend import (
    GRADES,
    SUBJECTS,
    ensure_indexes,
    generate_quiz_questions,
    get_chapter_chunks,
    get_or_fetch_pdf_link,
    get_progress_snapshot,
    live_sync_chapter,
    log_user_activity,
    retrieve_context,
    score_quiz_answers,
    tutor_response,
)

load_dotenv()

st.set_page_config(
    page_title="NCERT AI Tutor",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Quicksand:wght@400;500;600;700&display=swap');

:root {
    --lp-cream: #FDFCF0;
    --lp-primary: #FFB7C5;
    --lp-secondary: #B8D8BA;
    --lp-text: #5A6A82;
    --lp-assistant-bubble: #F0FFF4;
    --lp-user-bubble: #FFFFFF;
    --lp-soft-shadow: 0 10px 24px rgba(90, 106, 130, 0.12);
}

* {
    font-family: 'Quicksand', sans-serif;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: radial-gradient(circle at top right, #fff1f5 0%, var(--lp-cream) 38%, #f7fff7 100%);
    color: var(--lp-text);
}

[data-testid="stSidebar"] {
    background: transparent;
    border-right: none;
}

[data-testid="stSidebar"] > div {
    background: linear-gradient(180deg, #fff8fb 0%, #f2fff4 100%);
    border: none !important;
    border-radius: 24px;
    margin: 1rem 0.75rem 1rem 0.5rem;
    padding: 1rem 0.75rem 1.2rem 0.75rem;
    box-shadow: var(--lp-soft-shadow);
}

[data-testid="stSidebar"] * {
    color: var(--lp-text) !important;
}

[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div,
[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] .stTextArea textarea,
[data-testid="stSidebar"] .stRadio label {
    background: #ffffff !important;
    color: var(--lp-text) !important;
    border: 1px solid #ffd9e2 !important;
    border-radius: 14px !important;
}

[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, var(--lp-primary) 0%, #ffd3de 100%) !important;
    color: var(--lp-text) !important;
    border: 1px solid #ffc5d3 !important;
    box-shadow: 0 8px 16px rgba(255, 183, 197, 0.28) !important;
    border-radius: 14px !important;
    font-weight: 700 !important;
}

[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-1px);
    background: linear-gradient(135deg, #ffc3d0 0%, #ffe2ea 100%) !important;
    color: var(--lp-text) !important;
}

[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown div,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: var(--lp-text) !important;
}

h1, h2, h3, h4, h5, h6 {
    color: var(--lp-text) !important;
    font-weight: 600;
}

p, span, div, label, button {
    color: var(--lp-text) !important;
}

.main-container {
    background: rgba(255, 255, 255, 0.86);
    border-radius: 24px;
    padding: 2rem;
    box-shadow: var(--lp-soft-shadow);
    margin: 1rem 0;
}

.chat-bubble-user {
    position: relative;
    background: var(--lp-user-bubble);
    color: var(--lp-text);
    padding: 1rem;
    border-radius: 16px 16px 6px 16px;
    margin: 0.75rem 0;
    border: 2px solid #ffd8e3;
    box-shadow: 0 6px 16px rgba(90, 106, 130, 0.1);
}

.chat-bubble-user::after {
    content: "";
    position: absolute;
    right: 12px;
    bottom: -10px;
    width: 0;
    height: 0;
    border-left: 10px solid transparent;
    border-right: 0 solid transparent;
    border-top: 12px solid #ffffff;
}

.chat-bubble-tutor {
    position: relative;
    background: var(--lp-assistant-bubble);
    color: var(--lp-text);
    padding: 1rem;
    border-radius: 16px 16px 16px 6px;
    margin: 0.75rem 0;
    border: 1px solid #d4efd8;
    box-shadow: 0 6px 14px rgba(184, 216, 186, 0.45);
}

.chat-bubble-tutor::after {
    content: "";
    position: absolute;
    left: 12px;
    bottom: -10px;
    width: 0;
    height: 0;
    border-right: 10px solid transparent;
    border-left: 0 solid transparent;
    border-top: 12px solid var(--lp-assistant-bubble);
}

.stButton > button {
    background: linear-gradient(135deg, var(--lp-primary) 0%, #ffd8e3 100%);
    color: var(--lp-text);
    border: 1px solid #ffc3d0;
    border-radius: 14px;
    padding: 0.8rem 1.5rem;
    font-weight: 700;
    transition: all 0.3s;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 20px rgba(255, 183, 197, 0.32);
}

button.ask-lilypad-btn {
    animation: lilypadPulse 2s ease-in-out infinite;
}

@keyframes lilypadPulse {
    0% {
        box-shadow: 0 0 0 0 rgba(255, 183, 197, 0.5);
        transform: translateY(0);
    }
    50% {
        box-shadow: 0 0 0 10px rgba(255, 183, 197, 0);
        transform: translateY(-1px);
    }
    100% {
        box-shadow: 0 0 0 0 rgba(255, 183, 197, 0);
        transform: translateY(0);
    }
}

.metric-card {
    background: linear-gradient(135deg, #fff3f7 0%, #edfff0 100%);
    color: var(--lp-text);
    padding: 1.5rem;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #ffe0e8;
    box-shadow: var(--lp-soft-shadow);
}

.stSelectbox, .stTextArea, .stTextInput {
    border-radius: 14px !important;
}

.stRadio {
    gap: 1rem !important;
}

.page-title {
    font-size: 2.5rem;
        color: var(--lp-text);
    font-weight: 700;
    margin-bottom: 0.5rem;
}

.page-subtitle {
    font-size: 1rem;
        color: #6b7d97;
    margin-bottom: 1.5rem;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
        """
<script>
const attachLilyPadPulse = () => {
    const buttons = Array.from(window.parent.document.querySelectorAll('button'));
    buttons.forEach((btn) => {
        const text = (btn.innerText || '').trim();
        if (text.includes('Ask LilyPad')) {
            btn.classList.add('ask-lilypad-btn');
        }
    });
};
attachLilyPadPulse();
const observer = new MutationObserver(() => attachLilyPadPulse());
observer.observe(window.parent.document.body, { childList: true, subtree: true });
</script>
""",
        unsafe_allow_html=True,
)

LANGUAGES = {
    "English (India)": "en-IN",
    "हिंदी (Hindi)": "hi-IN",
    "मराठी (Marathi)": "mr-IN",
    "বাংলা (Bengali)": "bn-IN",
    "தமிழ் (Tamil)": "ta-IN",
    "తెలుగు (Telugu)": "te-IN",
    "ગુજરાતી (Gujarati)": "gu-IN",
    "ಕನ್ನಡ (Kannada)": "kn-IN",
    "മലയാളം (Malayalam)": "ml-IN",
    "ਪੰਜਾਬੀ (Punjabi)": "pa-IN",
}

SUBJECT_LABELS = {
    "Science": "Science",
    "Maths": "Maths",
    "SocialScience": "Social Science",
    "English": "English",
}

@st.cache_resource
def init_resources() -> tuple[bool, str]:
    try:
        ensure_indexes()
        return True, ""
    except Exception as exc:
        return False, str(exc)


MONGO_READY, MONGO_ERROR = init_resources()

if "lang_code" not in st.session_state:
    st.session_state.lang_code = "en-IN"
if "grade" not in st.session_state:
    st.session_state.grade = "6"
if "subject" not in st.session_state:
    st.session_state.subject = "Science"
if "chapter_name" not in st.session_state:
    st.session_state.chapter_name = ""
if "book_name" not in st.session_state:
    st.session_state.book_name = "NCERT"
if "chapter_number" not in st.session_state:
    st.session_state.chapter_number = 1
if "pdf_link" not in st.session_state:
    st.session_state.pdf_link = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "quiz_questions" not in st.session_state:
    st.session_state.quiz_questions = []
if "quiz_context_chunks" not in st.session_state:
    st.session_state.quiz_context_chunks = []
if "quiz_result" not in st.session_state:
    st.session_state.quiz_result = None
if "quiz_result_logged" not in st.session_state:
    st.session_state.quiz_result_logged = False
if "last_activity_ts" not in st.session_state:
    st.session_state.last_activity_ts = datetime.utcnow().timestamp()
if "current_page" not in st.session_state:
    st.session_state.current_page = "🌸 Study Room"


def elapsed_minutes() -> float:
    now_ts = datetime.utcnow().timestamp()
    previous = st.session_state.last_activity_ts
    delta = max(0.5, (now_ts - previous) / 60.0)
    st.session_state.last_activity_ts = now_ts
    return round(delta, 2)


def _format_chat_text(value: str) -> str:
    escaped = html.escape(str(value or ""))
    return escaped.replace("\n", "<br>")


def run_live_sync(grade: str, subject: str, chapter_name: str, book_name: str) -> bool:
    chapter_no = int(st.session_state.chapter_number)
    chapter_key = f"Chapter {chapter_no}"
    
    with st.spinner("Preparing chapter link and local PDF source..."):
        pdf_link, is_new = get_or_fetch_pdf_link(
            grade=grade,
            subject=subject,
            book_name=book_name or "NCERT",
            chapter_name=chapter_key,
        )
    
    if not pdf_link:
        st.error("Could not resolve chapter metadata. Please verify seed data for this grade/subject/book.")
        return False
    
    if is_new:
        st.success("✓ NCERT chapter link prepared from seeded metadata.")
    else:
        st.info("✓ Using cached chapter link from database.")
    
    st.session_state.pdf_link = pdf_link
    
    with st.spinner("Ingesting chapter into MongoDB..."):
        result = live_sync_chapter(
            grade=grade,
            subject=subject,
            chapter_name=chapter_key,
            book_name=book_name or "NCERT",
            pdf_link=pdf_link,
        )

    st.session_state.chapter_name = chapter_key
    
    if result.get("ingested"):
        if result.get("new_chunks", 0) > 0:
            st.success(f"✓ {result['new_chunks']} chunks added to MongoDB!")
        else:
            st.info("✓ Chapter already available in database.")
        return True
    
    st.error(f"Ingestion failed: {result.get('message')}")
    return False


with st.sidebar:
    st.markdown(
        """
    <div style="text-align: center; margin-bottom: 2rem;">
        <h1 style="font-size: 1.8rem; margin: 0; color: #FFB7C5;">🪷</h1>
        <h2 style="font-size: 1.5rem; margin: 0.5rem 0; color: #5A6A82;">LilyPad Mentor</h2>
        <p style="font-size: 0.9rem; color: #6b7d97; margin: 0.5rem 0;">Ages 11-14</p>
    </div>
    """,
        unsafe_allow_html=True,
    )
    
    st.markdown("---")
    
    st.markdown("**Navigate**")
    page_options = ["🌸 Study Room", "📝 Knowledge Check", "📊 My Progress"]
    index = page_options.index(st.session_state.current_page)
    selected_page = st.radio("Pages", options=page_options, index=index, label_visibility="collapsed")
    st.session_state.current_page = selected_page
    
    st.markdown("---")
    
    st.markdown("**📖 Curriculum**")
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.grade = st.selectbox(
            "Grade",
            options=GRADES,
            index=GRADES.index(st.session_state.grade),
            label_visibility="collapsed",
        )
    with col2:
        st.session_state.subject = st.selectbox(
            "Subject",
            options=SUBJECTS,
            format_func=lambda x: SUBJECT_LABELS.get(x, x),
            index=SUBJECTS.index(st.session_state.subject),
            label_visibility="collapsed",
        )

    st.markdown("**📘 Book Name**")
    st.session_state.book_name = st.text_input(
        "Book Name",
        value=st.session_state.book_name,
        placeholder="e.g., Honeycomb, Our Pasts-I",
        label_visibility="visible",
    )

    st.markdown("**#️⃣ Chapter Number**")
    st.session_state.chapter_number = st.number_input(
        "Chapter Number",
        min_value=1,
        max_value=99,
        value=int(st.session_state.chapter_number),
        step=1,
        label_visibility="visible",
    )
    
    st.markdown("**🔤 Chapter**")
    st.session_state.chapter_name = st.text_input(
        "Chapter Name",
        value=st.session_state.chapter_name,
        placeholder="Optional title, e.g., Food: Where Does It Come From?",
        label_visibility="visible",
    )
    
    st.markdown("**🌍 Language**")
    selected_lang = st.selectbox(
        "Language",
        options=list(LANGUAGES.keys()),
        index=list(LANGUAGES.values()).index(st.session_state.lang_code),
        label_visibility="collapsed",
    )
    st.session_state.lang_code = LANGUAGES[selected_lang]
    
    st.markdown("---")
    
    if st.button("🚀 Load Chapter (Auto-Fetch from NCERT)", use_container_width=True, type="primary"):
        run_live_sync(
            grade=st.session_state.grade,
            subject=st.session_state.subject,
            chapter_name=st.session_state.chapter_name,
            book_name=st.session_state.book_name,
        )


if not MONGO_READY:
    st.error("⚠️ MongoDB connection not configured")
    st.code(
        "Add to .env:\nMONGODB_ATLAS_URI=mongodb+srv://...\nMONGODB_DB_NAME=ncert_ai_tutor"
    )
    if MONGO_ERROR:
        st.caption(f"Error: {MONGO_ERROR}")
    st.stop()


if st.session_state.current_page == "🌸 Study Room":
    st.markdown('<div class="page-title">🌸 Study Room</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="page-subtitle">LilyPad Mentor • Gentle Socratic Help • Grade {st.session_state.grade} • {SUBJECT_LABELS.get(st.session_state.subject)}</div>',
        unsafe_allow_html=True,
    )
    
    if not st.session_state.chapter_name:
        st.info("👈 Select a chapter from the sidebar and click 'Load Chapter'")
    else:
        user_query = st.text_area(
            "Ask your question",
            placeholder="What would you like to know about this chapter?",
            height=100,
        )
        
        col1, col2 = st.columns(2)
        with col1:
            ask_button = st.button("Ask LilyPad", key="ask_lilypad", use_container_width=True, type="primary")
        with col2:
            clear_button = st.button("🗑️ Clear Chat", use_container_width=True)
        
        if clear_button:
            st.session_state.chat_history = []
            st.rerun()
        
        if ask_button:
            if not user_query.strip():
                st.warning("Please type a question.")
            else:
                if not run_live_sync(
                    grade=st.session_state.grade,
                    subject=st.session_state.subject,
                    chapter_name=st.session_state.chapter_name,
                    book_name=st.session_state.book_name,
                ):
                    st.stop()

                with st.status("LilyPad is thinking...", expanded=True) as status:
                    result = tutor_response(
                        question=user_query.strip(),
                        lang_code=st.session_state.lang_code,
                        grade=st.session_state.grade,
                        subject=st.session_state.subject,
                        chapter_name=st.session_state.chapter_name,
                    )
                    status.update(label="LilyPad is ready with a hint!", state="complete", expanded=False)
                
                st.session_state.chat_history.append(
                    {
                        "question": user_query.strip(),
                        "hint": result["response_translated"],
                        "retrieved_chunks": result.get("retrieved_chunks", []),
                        "evidence_note": result.get("evidence_note", ""),
                        "discarded_pages": result.get("discarded_pages", []),
                        "discarded_references": result.get("discarded_references", []),
                        "chapter_name": st.session_state.chapter_name,
                    }
                )
                log_user_activity(
                    subject=SUBJECT_LABELS.get(st.session_state.subject),
                    duration=elapsed_minutes(),
                )
                st.rerun()
        
        if st.session_state.chat_history:
            st.markdown("### 💬 Conversation")
            for index, item in enumerate(st.session_state.chat_history, start=1):
                user_text = _format_chat_text(item.get("question", ""))
                tutor_text = _format_chat_text(item.get("hint", ""))
                st.markdown(
                    f'<div class="chat-bubble-user"><b>You:</b> {user_text}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="chat-bubble-tutor"><b>LilyPad:</b><br>{tutor_text}</div>',
                    unsafe_allow_html=True,
                )
                
                with st.expander(f"📖 Evidence (Question {index})"):
                    chapter_name = str(item.get("chapter_name", "")).strip()
                    if chapter_name:
                        st.write(f"Chapter: {chapter_name}")

                    chunks = item.get("retrieved_chunks", [])
                    if not chunks:
                        discarded_refs = item.get("discarded_references", [])
                        if discarded_refs:
                            st.markdown("**References Checked:**")
                            for ref in discarded_refs:
                                st.write(f"- Section {ref.get('section', '?')} | Page {ref.get('page', '?')}")
                        else:
                            st.write("No section/page references available.")
                    else:
                        references: List[str] = []
                        for i, chunk in enumerate(chunks, start=1):
                            page = chunk.get("page", "?")
                            references.append(f"Section {i} | Page {page}")

                        # Keep order while removing duplicates.
                        unique_references: List[str] = []
                        seen_refs: set[str] = set()
                        for ref in references:
                            if ref not in seen_refs:
                                seen_refs.add(ref)
                                unique_references.append(ref)

                        st.markdown("**References Used:**")
                        for ref in unique_references:
                            st.write(f"- {ref}")


elif st.session_state.current_page == "📝 Knowledge Check":
    st.markdown('<div class="page-title">📝 Knowledge Check</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Test your understanding with 5 chapter-wide MCQs</div>',
        unsafe_allow_html=True,
    )
    
    if not st.session_state.chapter_name:
        st.info("👈 Select a chapter from the sidebar and click 'Load Chapter'")
    else:
        if st.button("🎯 Generate 5 Questions", use_container_width=True, type="primary"):
            if not run_live_sync(
                grade=st.session_state.grade,
                subject=st.session_state.subject,
                chapter_name=st.session_state.chapter_name,
                book_name=st.session_state.book_name,
            ):
                st.stop()

            with st.status("LilyPad is preparing your quiz...", expanded=True) as status:
                context_chunks = get_chapter_chunks(
                    grade=st.session_state.grade,
                    subject=st.session_state.subject,
                    chapter_name=st.session_state.chapter_name,
                    limit=220,
                )
                questions = generate_quiz_questions(
                    context_chunks=context_chunks,
                    lang_code=st.session_state.lang_code,
                )
                status.update(label="Quiz is ready!", state="complete", expanded=False)
            
            st.session_state.quiz_questions = questions
            st.session_state.quiz_context_chunks = context_chunks
            st.session_state.quiz_result = None
            st.session_state.quiz_result_logged = False
            st.rerun()
        
        if st.session_state.quiz_questions:
            st.markdown("### Your MCQ Questions")
            answers: List[int | None] = []
            
            for index, mcq in enumerate(st.session_state.quiz_questions, start=1):
                question_text = str(mcq.get("question", "")).strip()
                options = mcq.get("options", [])
                if not isinstance(options, list):
                    options = []

                st.markdown(f"**Q{index}.** {question_text}")
                choice = st.radio(
                    f"Choose an option for Q{index}",
                    options=list(range(len(options))),
                    format_func=lambda i: f"{chr(65 + i)}. {options[i]}",
                    index=None,
                    key=f"quiz_choice_{index}",
                    label_visibility="collapsed",
                )
                answers.append(choice)
            
            if st.button("✅ Submit Quiz", use_container_width=True, type="primary"):
                if any(answer is None for answer in answers):
                    st.warning("Please select one option for every question.")
                else:
                    with st.status("LilyPad is checking your answers...", expanded=True) as status:
                        result = score_quiz_answers(
                            questions=st.session_state.quiz_questions,
                            answers=[int(answer) for answer in answers if answer is not None],
                            context_chunks=st.session_state.quiz_context_chunks,
                            lang_code=st.session_state.lang_code,
                        )
                        status.update(label="Scorecard complete!", state="complete", expanded=False)
                    st.session_state.quiz_result = result

            if st.session_state.quiz_result:
                result = st.session_state.quiz_result
                    
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Score", f"{result['correct']}/{result['total']}")
                with col2:
                    st.metric("Percentage", f"{result['percentage']}%")
                with col3:
                    st.metric("Status", "✅ Complete")

                st.markdown("### Feedback")
                for i, (score, feedback) in enumerate(
                    zip(result["scores"], result["feedback"]), start=1
                ):
                    status = "✓" if score else "✗"
                    st.write(f"**Q{i} {status}:** {feedback}")

                if not st.session_state.quiz_result_logged:
                    log_user_activity(
                        subject=SUBJECT_LABELS.get(st.session_state.subject),
                        duration=elapsed_minutes(),
                        test_scores={
                            "correct": result["correct"],
                            "total": result["total"],
                            "percentage": result["percentage"],
                        },
                    )
                    st.session_state.quiz_result_logged = True


elif st.session_state.current_page == "📊 My Progress":
    st.markdown('<div class="page-title">📊 My Progress</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Track your learning journey</div>',
        unsafe_allow_html=True,
    )
    
    snapshot = get_progress_snapshot(days=30)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div class="metric-card"><div style="font-size: 2rem; font-weight: 700;">{snapshot["streak"]}</div><div>Day Streak</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card"><div style="font-size: 2rem; font-weight: 700;">{snapshot["average_test_score"]:.0f}%</div><div>Avg Quiz Score</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="metric-card"><div style="font-size: 2rem; font-weight: 700;">{snapshot["attempts"]}</div><div>Quizzes Taken</div></div>',
            unsafe_allow_html=True,
        )
    
    st.markdown("---")
    
    subj_dist = snapshot["subject_distribution"]
    if subj_dist:
        st.markdown("### Subject-wise Study Time")
        
        subj_df = pd.DataFrame(
            [{"Subject": k, "Minutes": v} for k, v in subj_dist.items()]
        )
        
        col1, col2 = st.columns(2)
        with col1:
            fig_bar = go.Figure(
                data=[
                    go.Bar(
                        x=subj_df["Subject"],
                        y=subj_df["Minutes"],
                        marker_color=["#FFB7C5", "#B8D8BA", "#F8C7D0", "#CFE8CF"],
                    )
                ]
            )
            fig_bar.update_layout(
                height=350,
                margin=dict(l=0, r=0, t=0, b=0),
                showlegend=False,
                yaxis_title="Minutes",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        with col2:
            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=subj_df["Subject"],
                        values=subj_df["Minutes"],
                        marker_colors=["#FFB7C5", "#B8D8BA", "#F8C7D0", "#CFE8CF"],
                    )
                ]
            )
            fig_pie.update_layout(height=350, margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig_pie, use_container_width=True)
    
    timeline_df = pd.DataFrame(snapshot["daily_timeline"])
    if not timeline_df.empty:
        st.markdown("### Daily Study Minutes")
        timeline_df["date"] = pd.to_datetime(timeline_df["date"])
        fig_line = go.Figure(
            data=[
                go.Bar(
                    x=timeline_df["date"],
                    y=timeline_df["duration"],
                    marker_color="#B8D8BA",
                )
            ]
        )
        fig_line.update_layout(
            height=350,
            margin=dict(l=0, r=0, t=0, b=0),
            xaxis_title="Date",
            yaxis_title="Minutes",
            showlegend=False,
        )
        st.plotly_chart(fig_line, use_container_width=True)
    else:
        st.info("No activity data yet. Start asking questions or taking quizzes!")


st.markdown("---")
st.caption("Built with ❤️ for NCERT students. MongoDB + Sarvam AI + Ollama")
