import os
import json
import base64
import re
import time
from datetime import datetime
from uuid import uuid4

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient
import certifi
from pymongo.errors import PyMongoError

try:
    from streamlit_lottie import st_lottie
except ImportError:
    st_lottie = None

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# ---------------------------------------------------------
# Setup (runs once, cached so it's fast on every interaction)
# ---------------------------------------------------------

load_dotenv()

MEMORY_SIZE = 3
SYLLABUS_DIR = "syllabus"
NOTES_DIR = "notes"
PAPERS_DIR = "papers"

os.makedirs(SYLLABUS_DIR, exist_ok=True)
os.makedirs(NOTES_DIR, exist_ok=True)
os.makedirs(PAPERS_DIR, exist_ok=True)

LIVE_CHATBOT_ANIMATION = "Live chatbot.json"
WELCOME_BOT_ANIMATION = "t5d42NEZJZ.json"
AI_MOTION_ANIMATION = "ai motion.json"
AI_MOTION_GIF = "ai_motion_gray.gif"
AI_MOTION_TRANSPARENT = "ai_motion_transparent.webp"
ADMIN_SESSION_TIMEOUT_SECONDS = 10 * 60
ADMISSION_SESSION = "2026-27"
GREETING_MESSAGE = (
    "Hello! 👋 Please choose an option below, or type your own question "
    "about UGIP Chaunaliya."
)
GREETINGS = {
    "hi",
    "hii",
    "hiii",
    "hlo",
    "hello",
    "hey",
    "hey there",
    "hi there",
    "hi bot",
    "hello bot",
    "namaste",
    "namaskar",
    "नमस्ते",
    "good morning",
    "good afternoon",
    "good evening",
}


@st.cache_resource
def get_mongo_collection():
    client = MongoClient(
        os.getenv("MONGODB_URI"),
        tls=True,
        tlsCAFile=certifi.where(),
        serverSelectionTimeoutMS=5000
    )

    db = client["ugip_chatbot"]
    return db["chat_logs"]


@st.cache_resource
def get_admissions_collection():
    client = MongoClient(
        os.getenv("MONGODB_URI"),
        tls=True,
        tlsCAFile=certifi.where(),
        serverSelectionTimeoutMS=5000
    )

    db = client["ugip_chatbot"]
    return db["admission_applications"]


@st.cache_resource
def get_resources_collection():
    client = MongoClient(
        os.getenv("MONGODB_URI"),
        tls=True,
        tlsCAFile=certifi.where(),
        serverSelectionTimeoutMS=5000
    )

    db = client["ugip_chatbot"]
    return db["resources"]


chat_logs_collection = get_mongo_collection()
admissions_collection = get_admissions_collection()
resources_collection = get_resources_collection()


@st.cache_resource
def load_pipeline():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_db = FAISS.load_local(
        "vector_db",
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0
    )

    return retriever, llm


retriever, llm = load_pipeline()


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

@st.cache_data
def load_lottie_file(filename: str):
    """Loads a Lottie JSON stored beside app.py."""
    file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)

    try:
        with open(file_path, "r", encoding="utf-8") as animation_file:
            return json.load(animation_file)
    except (OSError, json.JSONDecodeError):
        return None


def render_lottie(animation_data, height: int, key: str, width=None):
    """Renders an animation when streamlit-lottie and the JSON are available."""
    if st_lottie is not None and animation_data is not None:
        st_lottie(
            animation_data,
            height=height,
            width=width,
            key=key,
            loop=True,
            quality="high",
        )


def render_ai_motion(width: int, fallback_key: str):
    """Renders the transparent orb without a white component background."""
    transparent_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        AI_MOTION_TRANSPARENT,
    )
    gif_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        AI_MOTION_GIF,
    )

    if os.path.isfile(transparent_path):
        with open(transparent_path, "rb") as animation_file:
            encoded_animation = base64.b64encode(
                animation_file.read()
            ).decode("ascii")

        st.markdown(
            f'''<div style="width:100%;display:flex;justify-content:center;
                    align-items:center;background:transparent;overflow:hidden;">
                    <img src="data:image/webp;base64,{encoded_animation}"
                    alt="AI assistant animation"
                    style="display:block;width:{width}px;height:{width}px;
                    object-fit:contain;background:transparent;" />
                </div>''',
            unsafe_allow_html=True,
        )
    elif os.path.isfile(gif_path):
        st.image(gif_path, width=width)
    else:
        render_lottie(
            ai_motion_animation,
            height=width,
            width=width,
            key=fallback_key,
        )


def extract_text(response_content) -> str:
    if isinstance(response_content, str):
        return response_content.strip()

    if isinstance(response_content, list):
        parts = []
        for block in response_content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()

    return str(response_content).strip()


def format_chat_history(history) -> str:
    if not history:
        return "No previous conversation."

    lines = []
    for turn in history[-MEMORY_SIZE:]:
        lines.append(f"User: {turn['question']}")
        lines.append(f"Bot: {turn['answer']}")
    return "\n".join(lines)


def is_greeting(message: str) -> bool:
    """Returns True only when the complete message is a simple greeting."""
    normalized = re.sub(
        r"[^a-z0-9\u0900-\u097f\s]",
        "",
        message.lower(),
    )
    normalized = " ".join(normalized.split())
    return normalized in GREETINGS


def build_prompt(context: str, question: str, history) -> str:
    history_text = format_chat_history(history)

    return f"""You are a college information chatbot.

Answer the user's question using ONLY the information provided
in the context below.

Rules:
- Answer in English.
- Keep the answer clear, concise, and well formatted (use bullet points
  or numbered lists where it improves readability).
- Do not make up information.
- Use the conversation history below to understand follow-up questions.
- If the answer is not available in the context, say exactly:
  "I don't have this information in my knowledge base."

Conversation history (most recent last):
{history_text}

Context:
{context}

Current Question:
{question}
"""


def get_sources(documents) -> list[str]:
    sources = []
    for doc in documents:
        source_path = doc.metadata.get("source", "unknown")
        filename = os.path.basename(source_path)
        if filename not in sources:
            sources.append(filename)
    return sources


def get_syllabus_path(semester: int, branch: str = None) -> str:
    """
    Sem 1 and 2 share one common PDF. Sem 3-6 are branch-specific.
    """
    if semester in (1, 2):
        return os.path.join(SYLLABUS_DIR, "Sem1_2_Common.pdf")
    return os.path.join(SYLLABUS_DIR, f"{branch}_Sem{semester}.pdf")


def save_uploaded_pdf(uploaded_file, target_dir: str, filename: str) -> str:
    """Saves an uploaded PDF to disk and returns the file path."""
    os.makedirs(target_dir, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", filename)
    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"
    file_path = os.path.join(target_dir, safe_name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def save_resource_record(
    category: str,
    title: str,
    semester: int,
    branch: str,
    subject: str,
    file_path: str,
    year: str = ""
) -> bool:
    """Saves Notes or Papers metadata in MongoDB."""
    now = datetime.now()
    try:
        resources_collection.insert_one({
            "resource_id": f"{category[:3].upper()}-{now:%Y%m%d}-{uuid4().hex[:6].upper()}",
            "category": category,  # "notes" or "papers"
            "title": title.strip(),
            "semester": int(semester),
            "branch": branch if int(semester) >= 3 else "Common",
            "subject": subject.strip(),
            "year": year.strip(),
            "file_name": os.path.basename(file_path),
            "file_path": file_path,
            "uploaded_at": now.strftime("%d/%b/%Y %H:%M"),
            "sort_key": now,
        })
        return True
    except PyMongoError as error:
        print(f"MongoDB resource save failed: {error}")
        return False


def delete_resource_record(resource_id: str, file_path: str) -> bool:
    """Deletes file from disk and metadata from MongoDB."""
    try:
        if file_path and os.path.isfile(file_path):
            os.remove(file_path)
        resources_collection.delete_one({"resource_id": resource_id})
        return True
    except Exception as error:
        print(f"Delete resource failed: {error}")
        return False


def save_admission_application(data: dict) -> tuple[str, str]:
    """
    Saves a spot-counselling seat request and blocks duplicate requests.

    Returns (status, application_id), where status is saved, duplicate,
    or error.
    """
    now = datetime.now()
    normalized_mobile = "".join(filter(str.isdigit, data.get("mobile", "")))
    application_id = f"UGIP-{now:%Y%m%d}-{uuid4().hex[:6].upper()}"

    data["mobile"] = normalized_mobile
    data["application_id"] = application_id
    data["admission_session"] = ADMISSION_SESSION
    data["status"] = "Pending verification"
    data["date"] = now.strftime("%d/%b/%Y")
    data["time"] = now.strftime("%H:%M:%S")
    data["sort_key"] = now

    try:
        existing_application = admissions_collection.find_one(
            {
                "mobile": normalized_mobile,
                "course": data.get("course"),
                "admission_session": ADMISSION_SESSION,
            },
            {"_id": 0, "application_id": 1},
        )

        if existing_application:
            return "duplicate", existing_application.get("application_id", "")

        admissions_collection.insert_one(data)
        return "saved", application_id

    except PyMongoError as error:
        print(f"MongoDB admission save failed: {error}")
        return "error", ""


def log_interaction(question: str, answer: str, sources: list[str]):
    """
    MongoDB available hone par chat save karta hai.
    MongoDB connect na hone par chatbot ko crash nahi hone deta.
    """
    now = datetime.now()

    try:
        chat_logs_collection.insert_one({
            "date": now.strftime("%d/%b/%Y"),
            "time": now.strftime("%H:%M:%S"),
            "question": question,
            "answer": answer,
            "sources": ", ".join(sources),
            "sort_key": now
        })

        return True

    except PyMongoError as error:
        print(f"MongoDB chat logging failed: {error}")
        return False


def get_answer(question: str, history) -> tuple[str, list[str]]:
    documents = retriever.invoke(question)

    if not documents:
        answer = "I don't have this information in my knowledge base."
        log_interaction(question, answer, [])
        return answer, []

    context = "\n\n".join(doc.page_content for doc in documents)
    prompt = build_prompt(context, question, history)

    try:
        response = llm.invoke(prompt)
    except Exception as e:
        error_msg = f"⚠️ Something went wrong: {e}"
        return error_msg, []

    answer_text = extract_text(response.content)
    sources = get_sources(documents)

    if "don't have this information" in answer_text.lower():
        sources = []

    log_interaction(question, answer_text, sources)

    return answer_text, sources


# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI Chatbot - UGIP Chaunaliya",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

live_chatbot_animation = load_lottie_file(LIVE_CHATBOT_ANIMATION)
welcome_bot_animation = load_lottie_file(WELCOME_BOT_ANIMATION)
ai_motion_animation = load_lottie_file(AI_MOTION_ANIMATION)

# ---------------------------------------------------------
# Custom CSS — clean, official college-portal theme
# ---------------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --navy: #0b2545;
        --navy-2: #123b68;
        --gold: #d7a91e;
        --ink: #142033;
        --muted: #667085;
        --line: #e5eaf0;
        --surface: #ffffff;
    }

    html, body, [class*="css"] { font-family: "Inter", sans-serif; }

    .stApp {
        background:
            radial-gradient(circle at 90% 2%, rgba(215,169,30,.10), transparent 22rem),
            linear-gradient(180deg, #f8fafc 0%, #f3f6fa 100%);
        color: var(--ink);
    }

    header[data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1180px; padding-top: 1.2rem; padding-bottom: 6.5rem; }

    .college-header {
        position: relative;
        overflow: hidden;
        background: linear-gradient(125deg, #081f3c 0%, #123c68 100%);
        padding: 1.6rem 1.8rem;
        border: 1px solid rgba(255,255,255,.08);
        border-radius: 22px;
        box-shadow: 0 18px 45px rgba(11,37,69,.18);
        margin-bottom: 1.3rem;
    }
    .college-header:after {
        content: ""; position: absolute; width: 230px; height: 230px;
        right: -70px; top: -100px; border-radius: 50%;
        border: 35px solid rgba(215,169,30,.12);
    }
    .brand-row { display:flex; align-items:center; gap:14px; position:relative; z-index:1; }
    .brand-mark {
        width:52px; height:52px; border-radius:15px; display:grid; place-items:center;
        font-size:1.55rem; background:rgba(255,255,255,.11); border:1px solid rgba(255,255,255,.14);
    }
    .college-header .title {
        color: #ffffff;
        font-size: clamp(1.05rem, 2.2vw, 1.55rem);
        font-weight: 800;
        margin: 0;
    }
    .college-header .subtitle {
        color: #cfdaea; font-size: .83rem; margin-top: 4px;
    }
    .status-row { display:flex; gap:8px; flex-wrap:wrap; margin-top:1rem; position:relative; z-index:1; }
    .status-pill {
        color:#eaf1f8; background:rgba(255,255,255,.09); border:1px solid rgba(255,255,255,.12);
        padding:5px 10px; border-radius:999px; font-size:.72rem; font-weight:600;
    }
    .status-dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:#4ade80; margin-right:6px; }

    .welcome-card {
        background:rgba(255,255,255,.78); border:1px solid rgba(226,232,240,.9);
        padding:1.25rem 1.35rem; border-radius:18px; margin:.35rem 0 1rem;
        box-shadow:0 8px 25px rgba(15,23,42,.05); backdrop-filter:blur(8px);
    }
    .welcome-title { color:var(--navy); font-size:1.35rem; font-weight:800; margin:0 0 5px; }
    .welcome-copy { color:var(--muted); font-size:.88rem; margin:0; }

    .view-panel {
        background:#fff; border:1px solid var(--line); border-radius:18px;
        padding:1.2rem 1.25rem; box-shadow:0 8px 25px rgba(15,23,42,.05); margin-top:.7rem;
    }

    .hero-heading {
        font-size:1.2rem; font-weight:800; color:var(--navy); margin:.25rem 0 .2rem;
    }

    .section-label {
        font-size:.76rem; font-weight:700; color:#667085; text-transform:uppercase;
        letter-spacing:1px; margin:1.1rem 0 .65rem;
    }

    .stButton>button {
        min-height:54px; border-radius:14px !important; border:1px solid #dde5ee !important;
        background:#fff !important; color:var(--navy) !important; font-size:.86rem !important;
        font-weight:700 !important; padding:.72rem .9rem !important; width:100%;
        box-shadow:0 5px 14px rgba(15,23,42,.045); transition:all .18s ease !important;
    }
    .stButton>button:hover {
        color:#fff !important; background:linear-gradient(120deg,var(--navy),var(--navy-2)) !important;
        border-color:var(--navy) !important; transform:translateY(-2px); box-shadow:0 10px 22px rgba(11,37,69,.16);
    }

    div[data-testid="stChatMessage"] { background:transparent; padding:.35rem 0; }
    div[data-testid="stChatMessageContent"] {
        border-radius:16px 16px 16px 4px !important; padding:.75rem 1rem !important;
        background:#fff !important; border:1px solid var(--line) !important;
        box-shadow:0 5px 16px rgba(15,23,42,.04);
    }
    div[data-testid="stChatMessageContent"] p,
    div[data-testid="stChatMessageContent"] li,
    div[data-testid="stChatMessageContent"] span,
    div[data-testid="stChatMessageContent"] strong {
        color: var(--ink) !important;
        opacity: 1 !important;
    }

    /* Align user messages to the right, bot messages stay left */
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) div[data-testid="stChatMessageContent"] {
        background:linear-gradient(125deg,var(--navy),var(--navy-2)) !important;
        border: none !important;
        margin-left: auto;
        border-radius:16px 16px 4px 16px !important;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) div[data-testid="stChatMessageContent"] p {
        color: #ffffff !important;
    }

    div[data-testid="stChatInput"] {
        border-radius:16px !important; background:#fff !important; border:1px solid #d9e2ec !important;
        box-shadow:0 12px 35px rgba(11,37,69,.10) !important;
    }
    div[data-testid="stChatInput"] textarea,
    div[data-testid="stChatInput"] textarea *,
    div[data-testid="stChatInputTextArea"],
    section[data-testid="stChatInput"] textarea {
        color: #1a1a1a !important;
        -webkit-text-fill-color: #1a1a1a !important;
        background-color: transparent !important;
        caret-color: #1a1a1a !important;
    }
    div[data-testid="stChatInput"] textarea::placeholder {
        color: #9ca3af !important;
        -webkit-text-fill-color: #9ca3af !important;
        opacity: 1 !important;
    }

    .footer-note {
        text-align:center; color:#98a2b3; font-size:.72rem; margin-top:1.25rem;
    }

    section[data-testid="stSidebar"] { background:#f8fafc; border-right:1px solid var(--line); }
    div[data-baseweb="select"] > div, .stTextInput input, .stTextArea textarea {
        border-radius:12px !important; border-color:#dce4ed !important;
    }

    @media (max-width: 700px) {
        .block-container { padding: .8rem .75rem 6rem; }
        .college-header { border-radius:18px; padding:1.15rem; }
        .brand-mark { width:44px; height:44px; border-radius:13px; }
        .college-header .subtitle { font-size:.72rem; }
        div[data-testid="column"] { min-width:calc(50% - .5rem) !important; }
        .stButton>button { min-height:50px; padding:.55rem .5rem !important; font-size:.78rem !important; }
    }
</style>
""", unsafe_allow_html=True)

# Final portal-theme overrides.
st.markdown("""
<style>
    :root {
        --portal-blue: #0a3470;
        --portal-blue-2: #0f4a93;
        --portal-pale: #edf5ff;
        --portal-border: #dfe7f1;
    }

    .stApp { background: #f4f7fb; }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1260px;
        padding: .75rem 1.6rem 7rem;
    }

    .announcement-bar {
        min-height: 42px;
        background: linear-gradient(90deg, #082d65, #0b438b);
        border-radius: 0 0 13px 13px;
        color: #fff;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 18px;
        padding: 8px 16px;
        margin-bottom: 18px;
        box-shadow: 0 8px 24px rgba(10,52,112,.13);
        font-size: .76rem;
        font-weight: 600;
    }
    .announcement-badge {
        background: #fff;
        color: var(--portal-blue);
        border-radius: 8px;
        padding: 5px 12px;
        font-weight: 800;
        box-shadow: 0 3px 9px rgba(0,0,0,.12);
    }

    .portal-hero {
        position: relative;
        min-height: 178px;
        overflow: hidden;
        display: flex;
        align-items: center;
        background: linear-gradient(115deg, #ffffff 0%, #ffffff 56%, #eaf3ff 100%);
        border: 1px solid var(--portal-border);
        border-radius: 20px;
        padding: 26px 30px;
        box-shadow: 0 12px 35px rgba(16,43,79,.07);
        margin-bottom: 15px;
    }
    .hero-content { position: relative; z-index: 2; max-width: 68%; }
    .hero-eyebrow {
        color: #0d8b63; font-size: .74rem; font-weight: 800;
        letter-spacing: .08em; text-transform: uppercase; margin-bottom: 8px;
    }
    .portal-hero h1 {
        color: #112a4e; font-size: clamp(1.45rem, 3vw, 2.05rem);
        line-height: 1.15; letter-spacing: -.035em; margin: 0 0 9px; font-weight: 800;
    }
    .portal-hero p { color: #66758a; margin: 0; font-size: .88rem; line-height: 1.6; }
    .lottie-hero-copy {
        min-height: 168px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 18px 10px 18px 16px;
    }
    .lottie-welcome-wrap {
        background:#fff; border:1px solid var(--portal-border); border-radius:16px;
        padding:7px 10px; box-shadow:0 8px 22px rgba(16,43,79,.045); margin-top:11px;
    }
    .assistant-copy-card {
        min-height: 92px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 10px 12px;
    }
    .assistant-copy-card .assistant-label {
        color: var(--portal-blue);
        font-size: .76rem;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .assistant-copy-card p {
        color: #52657d;
        font-size: .83rem;
        line-height: 1.55;
        margin: 0;
    }
    .admission-hero-copy {
        min-height: 126px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 15px 12px 15px 18px;
    }
    .admission-hero-copy .hero-heading { font-size: 1.3rem; }
    .conversation-header-copy {
        min-height: 82px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 10px 12px 10px 17px;
    }
    .conversation-header-copy .conversation-title {
        color: #15355f;
        font-size: 1.05rem;
        font-weight: 800;
        margin-bottom: 4px;
    }
    .conversation-header-copy p {
        color: #6c7c90;
        font-size: .76rem;
        margin: 0;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.lottie-hero-copy) {
        background: #f4f7fb !important;
        border-color: #dbe4ef !important;
        border-radius: 20px !important;
        box-shadow: 0 12px 35px rgba(16,43,79,.07);
        overflow: hidden;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.lottie-hero-copy) iframe {
        width: 168px !important;
        max-width: 168px !important;
        height: 168px !important;
        background: #f4f7fb !important;
        border-radius: 18px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.lottie-hero-copy)
    div[data-testid="stCustomComponentV1"],
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.lottie-hero-copy)
    div[data-testid="stElementContainer"]:has(iframe) {
        width: min(168px, 100%) !important;
        max-width: 168px !important;
        height: 168px !important;
        margin-left: auto !important;
        margin-right: auto !important;
        overflow: hidden !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.admission-hero-copy) {
        background: #f4f7fb !important;
        border-color: #dbe4ef !important;
        border-radius: 18px !important;
        box-shadow: 0 10px 28px rgba(16,43,79,.06);
        overflow: hidden;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.admission-hero-copy) iframe {
        width: 126px !important;
        max-width: 126px !important;
        height: 126px !important;
        background: #f4f7fb !important;
        border-radius: 16px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.admission-hero-copy)
    div[data-testid="stCustomComponentV1"],
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.admission-hero-copy)
    div[data-testid="stElementContainer"]:has(iframe) {
        width: min(126px, 100%) !important;
        max-width: 126px !important;
        height: 126px !important;
        margin-left: auto !important;
        margin-right: auto !important;
        overflow: hidden !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.conversation-header-copy) {
        background: #f4f7fb !important;
        border-color: #dbe4ef !important;
        border-radius: 17px !important;
        box-shadow: 0 8px 24px rgba(16,43,79,.055);
        overflow: hidden;
        margin-bottom: 10px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.conversation-header-copy) iframe {
        width: 82px !important;
        max-width: 82px !important;
        height: 82px !important;
        background: #f4f7fb !important;
        border-radius: 14px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.conversation-header-copy)
    div[data-testid="stCustomComponentV1"],
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.conversation-header-copy)
    div[data-testid="stElementContainer"]:has(iframe) {
        width: min(82px, 100%) !important;
        max-width: 82px !important;
        height: 82px !important;
        margin-left: auto !important;
        margin-right: auto !important;
        overflow: hidden !important;
    }
    section[data-testid="stSidebar"] iframe {
        background: #ffffff !important;
        border-radius: 16px;
    }
    div[data-testid="stCustomComponentV1"] {
        display: flex;
        justify-content: center;
        align-items: center;
    }
    .bot-art {
        position: absolute; right: 4%; bottom: -10px; width: 230px; height: 170px;
        display: grid; place-items: center;
    }
    .bot-glow {
        position: absolute; width: 145px; height: 145px; border-radius: 50%;
        background: radial-gradient(circle, #ddecff 0%, rgba(221,236,255,.15) 65%, transparent 66%);
    }
    .bot-head {
        position: relative; z-index: 2; width: 94px; height: 72px; border-radius: 30px;
        background: linear-gradient(145deg, #fff, #dceaff); border: 5px solid #9dbde5;
        box-shadow: 0 15px 30px rgba(24,72,132,.2);
    }
    .bot-face {
        position: absolute; inset: 12px 10px; border-radius: 20px;
        background: linear-gradient(145deg, #092b61, #0c4e9d);
    }
    .bot-eye { position:absolute; top:15px; width:10px; height:16px; border-radius:8px; background:#7fe3ff; box-shadow:0 0 10px #7fe3ff; }
    .bot-eye.left { left:17px; } .bot-eye.right { right:17px; }
    .bot-smile { position:absolute; left:25px; bottom:11px; width:24px; height:9px; border-bottom:3px solid #7fe3ff; border-radius:0 0 20px 20px; }
    .bot-body { position:absolute; z-index:1; top:102px; width:75px; height:63px; border-radius:28px 28px 12px 12px; background:linear-gradient(145deg,#fff,#cfe1f8); border:4px solid #a6c2e4; }
    .bot-antenna { position:absolute; z-index:3; top:-17px; left:43px; width:4px; height:18px; background:#6f9dce; }
    .bot-antenna:before { content:""; position:absolute; width:9px; height:9px; left:-3px; top:-5px; border-radius:50%; background:#2d87dc; box-shadow:0 0 9px #58b7ff; }

    .quick-panel {
        background: #fff;
        border: 1px solid var(--portal-border);
        border-radius: 18px;
        padding: 15px 16px 8px;
        box-shadow: 0 10px 28px rgba(16,43,79,.055);
        margin-bottom: 13px;
    }
    .quick-title { color:#253a56; font-size:.78rem; font-weight:800; margin-bottom:1px; }

    div[data-testid="stHorizontalBlock"] { gap: .65rem; }
    .stButton>button {
        min-height: 58px;
        border-radius: 13px !important;
        border: 1px solid #e2e9f2 !important;
        color: #1f3859 !important;
        background: #fff !important;
        font-size: .76rem !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 12px rgba(16,43,79,.035);
    }
    .stButton>button:hover {
        color: var(--portal-blue) !important;
        background: #edf5ff !important;
        border-color: #aacaf1 !important;
        transform: translateY(-2px);
    }

    div[data-testid="stChatMessage"] { max-width: 860px; }
    div[data-testid="stChatMessageContent"] {
        background:#fff !important; border-color:#e1e8f1 !important;
        box-shadow:0 7px 20px rgba(16,43,79,.05) !important;
    }
    div[data-testid="stChatInput"] {
        max-width: 900px; margin: 0 auto;
        border-radius: 15px !important; border:1px solid #ccd9e8 !important;
        box-shadow:0 12px 30px rgba(16,43,79,.11) !important;
    }

    section[data-testid="stSidebar"] {
        background: #fff;
        border-right: 1px solid #dfe7f1;
        box-shadow: 7px 0 25px rgba(16,43,79,.035);
    }
    section[data-testid="stSidebar"] > div { padding-top: 1rem; }
    .sidebar-brand { display:flex; align-items:center; gap:10px; padding:4px 2px 14px; border-bottom:1px solid #e7edf4; margin-bottom:11px; }
    .sidebar-logo { width:42px; height:42px; border-radius:12px; display:grid; place-items:center; color:#fff; font-size:1.25rem; background:linear-gradient(145deg,#082d65,#1557a4); box-shadow:0 7px 15px rgba(10,52,112,.2); }
    .sidebar-name { color:#132d52; font-size:.91rem; font-weight:800; line-height:1.15; }
    .sidebar-sub { color:#7b8798; font-size:.65rem; margin-top:3px; }
    section[data-testid="stSidebar"] .stButton>button { min-height:42px; text-align:left; justify-content:flex-start; box-shadow:none; font-size:.78rem !important; }
    .sidebar-section { color:#8b97a8; font-size:.65rem; font-weight:800; letter-spacing:.08em; text-transform:uppercase; margin:17px 2px 8px; }
    .sidebar-help { background:#f5f8fc; border:1px solid #e2e9f2; border-radius:12px; padding:10px 11px; color:#6e7d91; font-size:.67rem; line-height:1.5; margin:13px 0; }

    @media (max-width: 900px) {
        .block-container { padding: .55rem .8rem 6.5rem; }
        .announcement-bar { border-radius: 0 0 10px 10px; margin-bottom:10px; font-size:.68rem; }
        .portal-hero { min-height:165px; padding:20px; border-radius:16px; }
        .hero-content { max-width:64%; }
        .portal-hero p { font-size:.76rem; }
        .bot-art { right:-2%; transform:scale(.78); transform-origin:right bottom; }
    }

    @media (max-width: 650px) {
        .announcement-bar { justify-content:space-between; gap:8px; padding:7px 9px; }
        .portal-hero { min-height:178px; align-items:flex-start; padding:18px 16px; }
        .hero-content { max-width:67%; }
        .portal-hero h1 { font-size:1.25rem; }
        .bot-art { right:-13%; bottom:-17px; transform:scale(.62); }
        div[data-testid="column"] { min-width: calc(33.33% - .6rem) !important; }
        .stButton>button { min-height:62px; font-size:.7rem !important; padding:.45rem .3rem !important; }
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.markdown("""
<div class="announcement-bar">
    <span>📢 Admissions Open 2026–27</span>
    <span class="announcement-badge">Ask the AI Assistant</span>
    <span>● Online</span>
</div>
""", unsafe_allow_html=True)

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "show_syllabus" not in st.session_state:
    st.session_state.show_syllabus = False

if "show_notes" not in st.session_state:
    st.session_state.show_notes = False

if "show_papers" not in st.session_state:
    st.session_state.show_papers = False

if "show_admission" not in st.session_state:
    st.session_state.show_admission = False

if "show_guided_menu" not in st.session_state:
    st.session_state.show_guided_menu = False

if "queued_question" not in st.session_state:
    st.session_state.queued_question = None

if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False

if "admin_panel_enabled" not in st.session_state:
    st.session_state.admin_panel_enabled = False

if "admin_login_time" not in st.session_state:
    st.session_state.admin_login_time = None


def reset_admin_session(clear_password=True):
    """Closes the admin panel and clears its authentication state."""
    st.session_state.admin_authenticated = False
    st.session_state.admin_panel_enabled = False
    st.session_state.admin_login_time = None
    st.session_state.show_admission = False
    if clear_password:
        st.session_state.pop("admin_password_input", None)


if st.session_state.pop("admin_timed_out", False):
    st.session_state.pop("admin_password_input", None)
    st.toast("Admin session expired. Please log in again.", icon="🔒")


def expire_admin_session_if_needed():
    login_time = st.session_state.admin_login_time
    if (
        st.session_state.admin_authenticated
        and login_time is not None
        and time.time() - login_time >= ADMIN_SESSION_TIMEOUT_SECONDS
    ):
        reset_admin_session(clear_password=False)
        st.session_state.admin_timed_out = True
        return True
    return False


if hasattr(st, "fragment"):
    @st.fragment(run_every="15s")
    def admin_session_timer():
        if expire_admin_session_if_needed():
            st.rerun()

    admin_session_timer()
elif expire_admin_session_if_needed():
    st.rerun()

# Home button — visible whenever a conversation or service view is open
if (
    st.session_state.messages
    or st.session_state.show_syllabus
    or st.session_state.show_notes
    or st.session_state.show_papers
    or st.session_state.show_admission
):
    nav_left, nav_right = st.columns([1, 4])
    with nav_left:
        go_home = st.button("← Back to home", key="home_btn_top")
    if go_home:
        reset_admin_session()
        st.session_state.messages = []
        st.session_state.show_syllabus = False
        st.session_state.show_notes = False
        st.session_state.show_papers = False
        st.session_state.show_admission = False
        st.session_state.show_guided_menu = False
        st.session_state.queued_question = None
        st.rerun()

# ---------------------------------------------------------
# Syllabus download section
# ---------------------------------------------------------

if st.session_state.show_syllabus:
    st.markdown('<div class="view-panel"><div class="hero-heading">📘 Download Syllabus</div><p class="welcome-copy">Choose your semester and branch to get the correct PDF.</p></div>', unsafe_allow_html=True)

    syllabus_col1, syllabus_col2 = st.columns(2)
    with syllabus_col1:
        semester = st.selectbox("Select Semester", [1, 2, 3, 4, 5, 6])

    branch = None
    if semester >= 3:
        with syllabus_col2:
            branch = st.selectbox("Select Branch", ["CSE", "Civil"])

    file_path = get_syllabus_path(semester, branch)

    if os.path.isfile(file_path):
        with open(file_path, "rb") as f:
            st.download_button(
                label="⬇️ Download Syllabus PDF",
                data=f,
                file_name=os.path.basename(file_path),
                mime="application/pdf"
            )
    else:
        st.warning("Syllabus for this selection is not available yet.")

# ---------------------------------------------------------
# Notes download section
# ---------------------------------------------------------

if st.session_state.show_notes:
    st.markdown('<div class="view-panel"><div class="hero-heading">📓 Download Notes</div><p class="welcome-copy">Filter by semester and branch to download subject notes.</p></div>', unsafe_allow_html=True)

    nc1, nc2 = st.columns(2)
    with nc1:
        filter_sem = st.selectbox("Select Semester", [1, 2, 3, 4, 5, 6], key="stu_note_sem")
    filter_branch = "Common"
    if filter_sem >= 3:
        with nc2:
            filter_branch = st.selectbox("Select Branch", ["CSE", "Civil"], key="stu_note_branch")

    notes = list(resources_collection.find({
        "category": "notes",
        "semester": filter_sem,
        "branch": filter_branch,
    }).sort("sort_key", -1))

    if notes:
        for item in notes:
            fp = item.get("file_path", "")
            if os.path.isfile(fp):
                with st.container(border=True):
                    st.markdown(f"**{item['title']}**  \nSubject: {item['subject']} • Uploaded: {item['uploaded_at']}")
                    with open(fp, "rb") as f:
                        st.download_button(
                            label=f"⬇️ Download {item['title']} (PDF)",
                            data=f,
                            file_name=item.get("file_name", "notes.pdf"),
                            mime="application/pdf",
                            key=f"dl_note_{item['resource_id']}",
                        )
    else:
        st.info("No notes available for this selection yet.")

# ---------------------------------------------------------
# Previous year papers download section
# ---------------------------------------------------------

if st.session_state.show_papers:
    st.markdown('<div class="view-panel"><div class="hero-heading">📄 Previous Year Papers</div><p class="welcome-copy">Filter by semester and branch to download exam papers.</p></div>', unsafe_allow_html=True)

    pc1, pc2 = st.columns(2)
    with pc1:
        p_filter_sem = st.selectbox("Select Semester", [1, 2, 3, 4, 5, 6], key="stu_paper_sem")
    p_filter_branch = "Common"
    if p_filter_sem >= 3:
        with pc2:
            p_filter_branch = st.selectbox("Select Branch", ["CSE", "Civil"], key="stu_paper_branch")

    papers = list(resources_collection.find({
        "category": "papers",
        "semester": p_filter_sem,
        "branch": p_filter_branch,
    }).sort("sort_key", -1))

    if papers:
        for item in papers:
            fp = item.get("file_path", "")
            if os.path.isfile(fp):
                with st.container(border=True):
                    st.markdown(
                        f"**{item['title']}** ({item.get('year', 'N/A')})  \n"
                        f"Subject: {item['subject']} • Uploaded: {item['uploaded_at']}"
                    )
                    with open(fp, "rb") as f:
                        st.download_button(
                            label=f"⬇️ Download {item['title']} (PDF)",
                            data=f,
                            file_name=item.get("file_name", "paper.pdf"),
                            mime="application/pdf",
                            key=f"dl_paper_{item['resource_id']}",
                        )
    else:
        st.info("No previous year papers available for this selection yet.")

# ---------------------------------------------------------
# Spot-counselling registration form
# ---------------------------------------------------------

if st.session_state.show_admission:
    with st.container(border=True):
        admission_copy_col, admission_animation_col = st.columns([4, 1])

        with admission_copy_col:
            st.markdown(
                '''<div class="admission-hero-copy">
                    <div class="hero-heading">🎓 Spot Counselling Registration</div>
                    <p class="welcome-copy">Submit a provisional seat request for
                    spot counselling. The college team will verify availability
                    and contact you about the next steps.</p>
                </div>''',
                unsafe_allow_html=True
            )

        with admission_animation_col:
            render_ai_motion(126, "ai_motion_admission")

    st.caption(
        "This registration records a seat request only. Admission is confirmed "
        "only after college verification, counselling and document checks."
    )

    with st.form("admission_form", clear_on_submit=True):
        form_col1, form_col2 = st.columns(2)

        with form_col1:
            full_name = st.text_input(
                "Full Name *",
                placeholder="Enter your full name"
            )

            email = st.text_input(
                "Email Address",
                placeholder="name@example.com"
            )

            entry_type = st.selectbox(
                "Admission Type *",
                ["Regular (1st Year)", "Lateral Entry"]
            )

            counselling_mode = st.selectbox(
                "Preferred Counselling Mode *",
                ["Online / Virtual", "On-campus"]
            )

        with form_col2:
            mobile = st.text_input(
                "Mobile Number *",
                placeholder="10-digit mobile number",
                max_chars=10
            )

            course = st.selectbox(
                "Course *",
                [
                    "Computer Science Engineering",
                    "Civil and Environmental Engineering"
                ]
            )

            qualification = st.selectbox(
                "Highest Qualification *",
                [
                    "High School (10th)",
                    "Intermediate (12th)",
                    "ITI",
                    "Diploma",
                    "Graduate",
                    "Other"
                ]
            )

        message = st.text_area("Message (optional)")
        consent = st.checkbox(
            "I agree that the college may use these details to contact me "
            "about admission and spot counselling. *"
        )

        submitted = st.form_submit_button("Register for Spot Counselling")

        if submitted:
            full_name = full_name.strip()
            mobile = mobile.strip()
            email = email.strip()
            message = message.strip()

            if not full_name or not mobile or not course:
                st.error("Please fill all required fields marked with *")

            elif not mobile.isdigit() or len(mobile) != 10:
                st.error("Please enter a valid 10-digit mobile number.")

            elif email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
                st.error("Please enter a valid email address or leave it blank.")

            elif not consent:
                st.error("Please accept the consent checkbox to continue.")

            else:
                application_status, application_id = save_admission_application({
                    "name": full_name,
                    "mobile": mobile,
                    "email": email,
                    "course": course,
                    "type": entry_type,
                    "counselling_mode": counselling_mode,
                    "qualification": qualification,
                    "message": message,
                    "consent_given": consent,
                    "registration_source": "UGIP AI Chatbot",
                })

                if application_status == "saved":
                    st.toast("Spot counselling request registered!", icon="✅")
                    st.success(
                        f"✅ Registration successful. Your Application ID is "
                        f"**{application_id}**. The college will contact you "
                        "after checking seat availability."
                    )

                elif application_status == "duplicate":
                    duplicate_reference = (
                        f" Application ID: **{application_id}**."
                        if application_id else ""
                    )
                    st.warning(
                        "A spot-counselling request for this mobile number and "
                        f"course already exists for {ADMISSION_SESSION}."
                        f"{duplicate_reference}"
                    )

                else:
                    st.error(
                        "Registration submit nahi ho payi. "
                        "Please check the MongoDB connection and try again."
                    )

# ---------------------------------------------------------
# Hero + suggested prompt cards (shown only before first message)
# ---------------------------------------------------------

clicked_suggestion = st.session_state.queued_question
st.session_state.queued_question = None

is_home = (
    not st.session_state.messages
    and not st.session_state.show_syllabus
    and not st.session_state.show_notes
    and not st.session_state.show_papers
    and not st.session_state.show_admission
)

if is_home:
    with st.container(border=True):
        hero_copy_col, hero_orb_col = st.columns([3, 1.1])

        with hero_copy_col:
            st.markdown(
                '''<div class="lottie-hero-copy">
                    <div class="hero-eyebrow">👋 Welcome to UGIP Chaunaliya</div>
                    <h1>Hello! How can I help you today?</h1>
                    <p>Ask me about admissions, courses, fees, eligibility, syllabus,
                    notes, papers, campus facilities or any other college information.</p>
                </div>''',
                unsafe_allow_html=True
            )

        with hero_orb_col:
            render_ai_motion(168, "ai_motion_home")
    st.markdown('<div class="quick-panel"><div class="quick-title">Popular Questions</div></div>', unsafe_allow_html=True)

    prompts = [
        ("🎓 Admission\nProcess", "How do I get admission?", "Learn admission steps", "chat"),
        ("📚 Courses\nOffered", "What courses are offered?", "Explore diploma programmes", "chat"),
        ("₹ Fee\nStructure", "What is the annual fee?", "Check available fee information", "chat"),
        ("✅ Eligibility\nCriteria", "What are the eligibility criteria for admission?", "Check admission eligibility", "chat"),
        ("📘 Download\nSyllabus", None, "Select and download syllabus", "syllabus"),
        ("📞 Contact\nInformation", "How can I contact the college?", "Get college contact details", "chat"),
    ]

    prompt_cols = st.columns(6)

    for i, (label, question, help_text, action) in enumerate(prompts):
        with prompt_cols[i]:
            if st.button(label, key=f"chip_{i}", help=help_text, use_container_width=True):
                if action == "syllabus":
                    st.session_state.show_guided_menu = False
                    st.session_state.show_notes = False
                    st.session_state.show_papers = False
                    st.session_state.show_syllabus = True
                    st.rerun()
                clicked_suggestion = question

    st.markdown('<div class="section-label">Student services</div>', unsafe_allow_html=True)
    service_col1, service_col2, service_col3, service_col4 = st.columns(4)
    with service_col1:
        if st.button("📘 Syllabus", key="chip_syllabus", use_container_width=True):
            reset_admin_session()
            st.session_state.show_guided_menu = False
            st.session_state.show_notes = False
            st.session_state.show_papers = False
            st.session_state.show_syllabus = True
            st.rerun()
    with service_col2:
        if st.button("📓 Notes", key="chip_notes", use_container_width=True):
            reset_admin_session()
            st.session_state.show_guided_menu = False
            st.session_state.show_syllabus = False
            st.session_state.show_papers = False
            st.session_state.show_notes = True
            st.rerun()
    with service_col3:
        if st.button("📄 Papers", key="chip_papers", use_container_width=True):
            reset_admin_session()
            st.session_state.show_guided_menu = False
            st.session_state.show_syllabus = False
            st.session_state.show_notes = False
            st.session_state.show_papers = True
            st.rerun()
    with service_col4:
        if st.button("📝 Spot Counselling", key="chip_admission", use_container_width=True):
            reset_admin_session()
            st.session_state.show_guided_menu = False
            st.session_state.show_syllabus = False
            st.session_state.show_notes = False
            st.session_state.show_papers = False
            st.session_state.show_admission = True
            st.rerun()

    with st.container(border=True):
        welcome_animation_col, welcome_message_col = st.columns([1, 5])

        with welcome_animation_col:
            render_lottie(
                welcome_bot_animation,
                height=92,
                key="welcome_bot_animation"
            )

        with welcome_message_col:
            st.markdown(
                '''<div class="assistant-copy-card">
                    <div class="assistant-label">AI Assistant</div>
                    <p>Hi! I can help you with admissions, courses, fees, syllabus,
                    notes, papers and contact information. What would you like to know?</p>
                </div>''',
                unsafe_allow_html=True
            )

if (
    st.session_state.messages
    and not st.session_state.show_syllabus
    and not st.session_state.show_notes
    and not st.session_state.show_papers
    and not st.session_state.show_admission
):
    with st.container(border=True):
        conversation_copy_col, conversation_orb_col = st.columns([5, 1])

        with conversation_copy_col:
            st.markdown(
                '''<div class="conversation-header-copy">
                    <div class="conversation-title">AI College Assistant</div>
                    <p>Ask a follow-up question or continue your current conversation.</p>
                </div>''',
                unsafe_allow_html=True
            )

        with conversation_orb_col:
            render_ai_motion(82, "ai_motion_chat_header")

# Display previous messages
for msg in st.session_state.messages:
    avatar = "🧑‍🎓" if msg["role"] == "user" else "🎓"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"📄 Source: {', '.join(msg['sources'])}")

# Guided menu shown when the user sends a simple greeting such as Hi/Hello.
if (
    st.session_state.show_guided_menu
    and not st.session_state.show_syllabus
    and not st.session_state.show_notes
    and not st.session_state.show_papers
    and not st.session_state.show_admission
):
    with st.container(border=True):
        st.markdown("#### What would you like help with?")
        st.caption("Choose an option below or type your own question.")

        guided_options = [
            ("🎓 Admission Process", "How do I get admission?"),
            ("📚 Branches / Courses", "What courses are offered by the college?"),
            ("₹ Fee Structure", "What is the fee structure of the college?"),
            ("✅ Eligibility", "What are the eligibility criteria for admission?"),
            ("🏫 Campus Facilities", "What facilities are available on campus?"),
            ("☎ Contact College", "How can I contact the college?"),
        ]

        for row_start in range(0, len(guided_options), 3):
            menu_columns = st.columns(3)
            for column_index, (label, question) in enumerate(
                guided_options[row_start:row_start + 3]
            ):
                with menu_columns[column_index]:
                    if st.button(
                        label,
                        key=f"guided_menu_{row_start + column_index}",
                        use_container_width=True,
                    ):
                        st.session_state.show_guided_menu = False
                        clicked_suggestion = question

        service_menu_col1, service_menu_col2, service_menu_col3, service_menu_col4 = st.columns(4)
        with service_menu_col1:
            if st.button("📘 Syllabus", key="guided_menu_syllabus", use_container_width=True):
                reset_admin_session()
                st.session_state.show_guided_menu = False
                st.session_state.show_notes = False
                st.session_state.show_papers = False
                st.session_state.show_syllabus = True
                st.rerun()
        with service_menu_col2:
            if st.button("📓 Notes", key="guided_menu_notes", use_container_width=True):
                reset_admin_session()
                st.session_state.show_guided_menu = False
                st.session_state.show_syllabus = False
                st.session_state.show_papers = False
                st.session_state.show_notes = True
                st.rerun()
        with service_menu_col3:
            if st.button("📄 Papers", key="guided_menu_papers", use_container_width=True):
                reset_admin_session()
                st.session_state.show_guided_menu = False
                st.session_state.show_syllabus = False
                st.session_state.show_notes = False
                st.session_state.show_papers = True
                st.rerun()
        with service_menu_col4:
            if st.button("📝 Spot Counselling", key="guided_menu_counselling", use_container_width=True):
                reset_admin_session()
                st.session_state.show_guided_menu = False
                st.session_state.show_syllabus = False
                st.session_state.show_notes = False
                st.session_state.show_papers = False
                st.session_state.show_admission = True
                st.rerun()

# Chat input box
typed_question = st.chat_input("Ask about admission, fees, courses, syllabus…")
user_question = typed_question or clicked_suggestion

if user_question:
    reset_admin_session()
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(user_question)
    st.session_state.messages.append({"role": "user", "content": user_question})

    if is_greeting(user_question):
        answer = GREETING_MESSAGE
        sources = []
        st.session_state.show_guided_menu = True
        log_interaction(user_question, answer, sources)

        with st.chat_message("assistant", avatar="🎓"):
            st.markdown(answer)

    else:
        st.session_state.show_guided_menu = False

        rolling_history = []
        temp_q = None
        for m in st.session_state.messages[:-1]:
            if m["role"] == "user":
                temp_q = m["content"]
            elif m["role"] == "assistant" and temp_q:
                rolling_history.append({"question": temp_q, "answer": m["content"]})
                temp_q = None

        with st.chat_message("assistant", avatar="🎓"):
            with st.spinner("Thinking..."):
                answer, sources = get_answer(user_question, rolling_history)
            st.markdown(answer)
            if sources:
                st.caption(f"📄 Source: {', '.join(sources)}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
    st.rerun()

st.markdown(
    '<p class="footer-note">UGIP Chaunaliya College Info Chatbot</p>',
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:
    render_lottie(
        live_chatbot_animation,
        height=105,
        width=128,
        key="sidebar_live_chatbot"
    )

    st.markdown(
        '''<div class="sidebar-brand">
            <div class="sidebar-logo">🎓</div>
            <div><div class="sidebar-name">UGIP CHAUNALIYA</div>
            <div class="sidebar-sub">AI Enquiry Assistant</div></div>
        </div>''',
        unsafe_allow_html=True
    )

    if st.button("⌂  Home", key="nav_home", use_container_width=True):
        reset_admin_session()
        st.session_state.messages = []
        st.session_state.show_syllabus = False
        st.session_state.show_notes = False
        st.session_state.show_papers = False
        st.session_state.show_admission = False
        st.session_state.show_guided_menu = False
        st.session_state.queued_question = None
        st.rerun()

    if st.button("✦  New Enquiry", key="nav_new", use_container_width=True):
        reset_admin_session()
        st.session_state.messages = []
        st.session_state.show_syllabus = False
        st.session_state.show_notes = False
        st.session_state.show_papers = False
        st.session_state.show_admission = False
        st.session_state.show_guided_menu = False
        st.session_state.queued_question = None
        st.rerun()

    if st.button("▣  Courses", key="nav_courses", use_container_width=True):
        reset_admin_session()
        st.session_state.show_syllabus = False
        st.session_state.show_notes = False
        st.session_state.show_papers = False
        st.session_state.show_admission = False
        st.session_state.show_guided_menu = False
        st.session_state.queued_question = "What courses are offered by the college?"
        st.rerun()

    if st.button("🎓  Spot Counselling", key="nav_admission", use_container_width=True):
        reset_admin_session()
        st.session_state.show_syllabus = False
        st.session_state.show_notes = False
        st.session_state.show_papers = False
        st.session_state.show_guided_menu = False
        st.session_state.show_admission = True
        st.rerun()

    if st.button("₹  Fee Structure", key="nav_fees", use_container_width=True):
        reset_admin_session()
        st.session_state.show_syllabus = False
        st.session_state.show_notes = False
        st.session_state.show_papers = False
        st.session_state.show_admission = False
        st.session_state.show_guided_menu = False
        st.session_state.queued_question = "What is the fee structure of the college?"
        st.rerun()

    if st.button("📘  Syllabus", key="nav_syllabus", use_container_width=True):
        reset_admin_session()
        st.session_state.show_admission = False
        st.session_state.show_notes = False
        st.session_state.show_papers = False
        st.session_state.show_guided_menu = False
        st.session_state.show_syllabus = True
        st.rerun()

    if st.button("📓  Notes", key="nav_notes", use_container_width=True):
        reset_admin_session()
        st.session_state.show_syllabus = False
        st.session_state.show_admission = False
        st.session_state.show_papers = False
        st.session_state.show_guided_menu = False
        st.session_state.show_notes = True
        st.rerun()

    if st.button("📄  Papers", key="nav_papers", use_container_width=True):
        reset_admin_session()
        st.session_state.show_syllabus = False
        st.session_state.show_admission = False
        st.session_state.show_notes = False
        st.session_state.show_guided_menu = False
        st.session_state.show_papers = True
        st.rerun()

    if st.button("☎  Contact Us", key="nav_contact", use_container_width=True):
        reset_admin_session()
        st.session_state.show_syllabus = False
        st.session_state.show_notes = False
        st.session_state.show_papers = False
        st.session_state.show_admission = False
        st.session_state.show_guided_menu = False
        st.session_state.queued_question = "How can I contact the college?"
        st.rerun()

    st.markdown('<div class="sidebar-section">Current session</div>', unsafe_allow_html=True)
    if st.session_state.messages:
        st.caption(f"💬 {len(st.session_state.messages) // 2} question(s) in this conversation")
    else:
        st.caption("No questions asked yet")

    st.markdown(
        '<div class="sidebar-help"><b>Need help?</b><br>Choose a menu option or type your question in the chat box.</div>',
        unsafe_allow_html=True
    )

    with st.expander("🔐 Admin access", expanded=st.session_state.admin_authenticated):
        if not st.session_state.admin_authenticated:
            admin_pass = st.text_input(
                "Password",
                type="password",
                placeholder="Enter admin password",
                key="admin_password_input",
            )

            if admin_pass:
                if admin_pass == os.getenv("ADMIN_PASSWORD"):
                    st.session_state.admin_authenticated = True
                    st.session_state.admin_panel_enabled = True
                    st.session_state.admin_login_time = time.time()
                    st.session_state.show_admission = False
                    st.rerun()
                else:
                    st.error("Wrong password")
        else:
            st.success("Admin access granted")
            st.caption("Automatically logs out after 10 minutes.")
            admin_panel_on = st.toggle(
                "Admin panel ON",
                key="admin_panel_enabled",
                help="Turn this off to close the admin panel and log out.",
            )

            if not admin_panel_on:
                reset_admin_session()
                st.rerun()

            if admin_panel_on and st.button(
                "⏪ Close admin & reset password",
                key="admin_logout_button",
                use_container_width=True,
            ):
                reset_admin_session()
                st.rerun()

    if st.session_state.admin_authenticated and st.session_state.admin_panel_enabled:
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "💬 Chat Logs",
            "📝 Spot Counselling",
            "📘 Syllabus",
            "📓 Notes",
            "📄 Papers",
        ])

        with tab1:
            records = list(chat_logs_collection.find({}, {"_id": 0, "sort_key": 0}).sort("sort_key", -1))
            if records:
                df = pd.DataFrame(records)
                st.write(f"Total questions asked: {len(df)}")
                st.dataframe(df, use_container_width=True)

                csv_data = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download chat logs (CSV)",
                    data=csv_data,
                    file_name="chat_logs.csv",
                    mime="text/csv"
                )
            else:
                st.info("No questions logged yet.")

        with tab2:
            applications = list(admissions_collection.find({}, {"_id": 0, "sort_key": 0}).sort("sort_key", -1))
            if applications:
                df2 = pd.DataFrame(applications)
                st.write(f"Total spot-counselling requests: {len(df2)}")
                st.dataframe(df2, use_container_width=True)

                csv_data2 = df2.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download admissions (CSV)",
                    data=csv_data2,
                    file_name="spot_counselling_requests.csv",
                    mime="text/csv"
                )
            else:
                st.info("No spot-counselling requests yet.")

        with tab3:
            st.markdown("#### Upload / Replace Syllabus PDF")
            with st.form("admin_syllabus_form", clear_on_submit=True):
                s_sem = st.selectbox("Semester", [1, 2, 3, 4, 5, 6], key="adm_syl_sem")
                s_branch = st.selectbox("Branch (Sem 3–6 only)", ["CSE", "Civil"], key="adm_syl_branch")
                s_file = st.file_uploader("Upload Syllabus PDF", type=["pdf"], key="adm_syl_file")
                s_submit = st.form_submit_button("Save Syllabus")

                if s_submit:
                    if not s_file:
                        st.error("Please select a PDF file.")
                    else:
                        target_name = (
                            "Sem1_2_Common.pdf" if s_sem in (1, 2)
                            else f"{s_branch}_Sem{s_sem}.pdf"
                        )
                        saved_path = save_uploaded_pdf(s_file, SYLLABUS_DIR, target_name)
                        st.success(f"✅ Saved as `{os.path.basename(saved_path)}`")

            st.caption("Existing syllabus files:")
            syl_files = sorted(f for f in os.listdir(SYLLABUS_DIR) if f.lower().endswith(".pdf"))
            if syl_files:
                for f in syl_files:
                    st.write(f"• `{f}`")
            else:
                st.info("No syllabus PDFs uploaded yet.")

        with tab4:
            st.markdown("#### Upload Notes PDF")
            with st.form("admin_notes_form", clear_on_submit=True):
                n_title = st.text_input("Notes Title *", placeholder="e.g. Python Unit 1 Notes")
                n_sem = st.selectbox("Semester *", [1, 2, 3, 4, 5, 6], key="adm_note_sem")
                n_branch = st.selectbox("Branch (Sem 3–6 only)", ["CSE", "Civil"], key="adm_note_branch")
                n_subject = st.text_input("Subject *", placeholder="e.g. Python Programming")
                n_file = st.file_uploader("Upload Notes PDF *", type=["pdf"], key="adm_note_file")
                n_submit = st.form_submit_button("Add Notes")

                if n_submit:
                    if not n_title.strip() or not n_subject.strip() or not n_file:
                        st.error("Please fill all required fields and upload a PDF.")
                    else:
                        fname = f"sem{n_sem}_{n_subject}_{int(time.time())}.pdf"
                        saved_path = save_uploaded_pdf(n_file, NOTES_DIR, fname)
                        if save_resource_record("notes", n_title, n_sem, n_branch, n_subject, saved_path):
                            st.success("✅ Notes added successfully!")
                            st.rerun()
                        else:
                            st.error("Failed to save notes metadata in MongoDB.")

            st.markdown("##### Uploaded Notes")
            notes_list = list(resources_collection.find({"category": "notes"}).sort("sort_key", -1))
            if notes_list:
                for item in notes_list:
                    c1, c2 = st.columns([4, 1])
                    with c1:
                        st.caption(
                            f"**{item['title']}** — Sem {item['semester']} ({item['branch']}) | {item['subject']}"
                        )
                    with c2:
                        if st.button("🗑️", key=f"del_note_{item['resource_id']}", help="Delete note"):
                            delete_resource_record(item["resource_id"], item.get("file_path", ""))
                            st.rerun()
            else:
                st.info("No notes uploaded yet.")

        with tab5:
            st.markdown("#### Upload Previous Year Paper")
            with st.form("admin_papers_form", clear_on_submit=True):
                p_title = st.text_input("Paper Title *", placeholder="e.g. DBMS 2025 Even Sem")
                p_sem = st.selectbox("Semester *", [1, 2, 3, 4, 5, 6], key="adm_paper_sem")
                p_branch = st.selectbox("Branch (Sem 3–6 only)", ["CSE", "Civil"], key="adm_paper_branch")
                p_subject = st.text_input("Subject *", placeholder="e.g. DBMS")
                p_year = st.text_input("Exam Year *", placeholder="e.g. 2025")
                p_file = st.file_uploader("Upload Paper PDF *", type=["pdf"], key="adm_paper_file")
                p_submit = st.form_submit_button("Add Paper")

                if p_submit:
                    if not p_title.strip() or not p_subject.strip() or not p_year.strip() or not p_file:
                        st.error("Please fill all required fields and upload a PDF.")
                    else:
                        fname = f"paper_sem{p_sem}_{p_subject}_{p_year}_{int(time.time())}.pdf"
                        saved_path = save_uploaded_pdf(p_file, PAPERS_DIR, fname)
                        if save_resource_record("papers", p_title, p_sem, p_branch, p_subject, saved_path, year=p_year):
                            st.success("✅ Paper added successfully!")
                            st.rerun()
                        else:
                            st.error("Failed to save paper metadata in MongoDB.")

            st.markdown("##### Uploaded Papers")
            papers_list = list(resources_collection.find({"category": "papers"}).sort("sort_key", -1))
            if papers_list:
                for item in papers_list:
                    c1, c2 = st.columns([4, 1])
                    with c1:
                        st.caption(
                            f"**{item['title']}** ({item.get('year', '')}) — Sem {item['semester']} ({item['branch']}) | {item['subject']}"
                        )
                    with c2:
                        if st.button("🗑️", key=f"del_paper_{item['resource_id']}", help="Delete paper"):
                            delete_resource_record(item["resource_id"], item.get("file_path", ""))
                            st.rerun()
            else:
                st.info("No papers uploaded yet.")