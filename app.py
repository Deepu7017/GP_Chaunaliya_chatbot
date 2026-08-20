import os
from datetime import datetime

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI


# ---------------------------------------------------------
# Setup (runs once, cached so it's fast on every interaction)
# ---------------------------------------------------------

load_dotenv()

MEMORY_SIZE = 3
SYLLABUS_DIR = "syllabus"


@st.cache_resource
def get_mongo_collection():
    """
    Connects to MongoDB Atlas once (cached) and returns the
    collection where chat logs are stored permanently.
    """
    client = MongoClient(os.getenv("MONGODB_URI"))
    db = client["ugip_chatbot"]
    return db["chat_logs"]


@st.cache_resource
def get_admissions_collection():
    """
    Returns the MongoDB collection where admission inquiry
    form submissions are stored permanently.
    """
    client = MongoClient(os.getenv("MONGODB_URI"))
    db = client["ugip_chatbot"]
    return db["admission_applications"]


chat_logs_collection = get_mongo_collection()
admissions_collection = get_admissions_collection()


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

    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-latest",
        temperature=0
    )

    return retriever, llm


retriever, llm = load_pipeline()


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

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


def save_admission_application(data: dict):
    """
    Saves an admission inquiry form submission permanently to MongoDB.
    """
    now = datetime.now()
    data["date"] = now.strftime("%d/%b/%Y")
    data["time"] = now.strftime("%H:%M:%S")
    data["sort_key"] = now
    admissions_collection.insert_one(data)


def log_interaction(question: str, answer: str, sources: list[str]):
    """
    Saves every question + answer permanently to MongoDB Atlas so you
    (the admin) can see everything users have asked, with date and time
    stored as separate fields. This data survives even if the app
    restarts or redeploys.
    """
    now = datetime.now()
    chat_logs_collection.insert_one({
        "date": now.strftime("%d/%b/%Y"),
        "time": now.strftime("%H:%M:%S"),
        "question": question,
        "answer": answer,
        "sources": ", ".join(sources),
        "sort_key": now  # actual datetime, used only for correct sorting
    })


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
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Custom CSS — dark theme inspired by reference design
# ---------------------------------------------------------

st.markdown("""
<style>
    /* Overall dark background */
    .stApp {
        background-color: #14141f;
        color: #f1f1f5;
    }

    /* Hide default Streamlit chrome for a cleaner app-like feel */
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Top title header */
    .app-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.5rem 0 1rem 0;
    }
    .app-header .title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #f1f1f5;
    }
    .app-header .avatar {
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background: linear-gradient(135deg, #f59e0b, #ef4444);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.1rem;
    }

    .hero-heading {
        font-size: 1.6rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0.6rem 0 1.2rem 0;
    }

    .section-label {
        font-size: 1rem;
        font-weight: 700;
        color: #f1f1f5;
        margin: 1.2rem 0 0.6rem 0;
    }

    /* Prompt cards */
    .prompt-card {
        border-radius: 16px;
        padding: 1rem;
        height: 118px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        color: #10131a;
        font-weight: 700;
        font-size: 0.9rem;
        margin-bottom: 0.7rem;
    }
    .prompt-card .desc {
        font-weight: 400;
        font-size: 0.72rem;
        opacity: 0.75;
    }

    .stButton>button {
        border-radius: 20px !important;
        border: none !important;
        background-color: rgba(255,255,255,0.08) !important;
        color: #f1f1f5 !important;
        font-size: 0.82rem !important;
        padding: 0.4rem 0.9rem !important;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: rgba(255,255,255,0.18) !important;
    }

    /* Chat message bubbles */
    div[data-testid="stChatMessage"] {
        background-color: transparent;
    }
    div[data-testid="stChatMessageContent"] {
        border-radius: 16px !important;
        padding: 0.6rem 0.9rem !important;
        background-color: #1d1f2b !important;
    }
    div[data-testid="stChatMessageContent"] p,
    div[data-testid="stChatMessageContent"] li,
    div[data-testid="stChatMessageContent"] span,
    div[data-testid="stChatMessageContent"] strong {
        color: #f1f1f5 !important;
        opacity: 1 !important;
    }

    /* Align user messages to the right, bot messages stay left */
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) div[data-testid="stChatMessageContent"] {
        background-color: #3182ce !important;
        margin-left: auto;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) div[data-testid="stChatMessageContent"] p {
        color: #ffffff !important;
    }

    /* Chat input pill */
    div[data-testid="stChatInput"] {
        border-radius: 24px !important;
        background-color: #ffffff !important;
        border: 1px solid #2c2f3f !important;
    }
    div[data-testid="stChatInput"] textarea,
    div[data-testid="stChatInput"] textarea *,
    div[data-testid="stChatInputTextArea"],
    section[data-testid="stChatInput"] textarea {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        background-color: transparent !important;
        caret-color: #000000 !important;
    }
    div[data-testid="stChatInput"] textarea::placeholder {
        color: #6b7280 !important;
        -webkit-text-fill-color: #6b7280 !important;
        opacity: 1 !important;
    }

    .footer-note {
        text-align: center;
        color: #5f6272;
        font-size: 0.72rem;
        margin-top: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.markdown("""
<div class="app-header">
    <div class="title">🎓 UGIP AI Chatbot</div>
    <div class="avatar">🎓</div>
</div>
""", unsafe_allow_html=True)

# Initialize chat history in session state (persists during the session)
if "messages" not in st.session_state:
    st.session_state.messages = []

if "show_syllabus" not in st.session_state:
    st.session_state.show_syllabus = False

if "show_admission" not in st.session_state:
    st.session_state.show_admission = False

# Home button — visible whenever a conversation is in progress
if st.session_state.messages or st.session_state.show_syllabus or st.session_state.show_admission:
    if st.button("🏠 Home", key="home_btn_top"):
        st.session_state.messages = []
        st.session_state.show_syllabus = False
        st.session_state.show_admission = False
        st.rerun()

# ---------------------------------------------------------
# Syllabus download section
# ---------------------------------------------------------

if st.session_state.show_syllabus:
    st.markdown('<div class="hero-heading">📘 Download Syllabus</div>', unsafe_allow_html=True)

    semester = st.selectbox("Select Semester", [1, 2, 3, 4, 5, 6])

    branch = None
    if semester >= 3:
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
# Admission inquiry form
# ---------------------------------------------------------

if st.session_state.show_admission:
    st.markdown('<div class="hero-heading">🎓 Admission Inquiry Form</div>', unsafe_allow_html=True)
    st.caption(
        "Fill this form to express interest in admission. Our college staff will "
        "contact you for the next steps and required documents."
    )

    with st.form("admission_form", clear_on_submit=True):
        full_name = st.text_input("Full Name *")
        mobile = st.text_input("Mobile Number *")
        email = st.text_input("Email Address")
        course = st.selectbox("Course *", ["Computer Science Engineering", "Civil and Environmental Engineering"])
        entry_type = st.selectbox("Admission Type *", ["Regular (1st Year)", "Lateral Entry"])
        qualification = st.selectbox(
            "Highest Qualification *",
            ["High School (10th)", "Intermediate (12th)", "ITI", "Diploma", "Graduate", "Other"]
        )
        message = st.text_area("Message (optional)")

        submitted = st.form_submit_button("Submit Application")

        if submitted:
            if not full_name or not mobile or not course:
                st.error("Please fill all required fields marked with *")
            else:
                save_admission_application({
                    "name": full_name,
                    "mobile": mobile,
                    "email": email,
                    "course": course,
                    "type": entry_type,
                    "qualification": qualification,
                    "message": message,
                })
                st.success("✅ Your application has been submitted! The college will contact you soon.")

# ---------------------------------------------------------
# Hero + suggested prompt cards (shown only before first message)
# ---------------------------------------------------------

clicked_suggestion = None

if not st.session_state.messages and not st.session_state.show_syllabus and not st.session_state.show_admission:
    st.markdown('<div class="hero-heading">How Can I Help You Today?</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Recommended Prompts</div>', unsafe_allow_html=True)

    prompts = [
        ("🎓", "Admission Process", "How do I get admission?"),
        ("💰", "Fee Details", "What is the annual fee?"),
        ("📚", "Courses Offered", "What courses are offered?"),
        ("📞", "Contact Info", "How can I contact the college?"),
    ]

    col1, col2 = st.columns(2)
    cols = [col1, col2]
    colors = ["#34d399", "#a78bfa", "#f472b6", "#5eead4"]

    for i, (icon, label, question) in enumerate(prompts):
        with cols[i % 2]:
            st.markdown(
                f"""<div class="prompt-card" style="background-color:{colors[i]};">
                        <div>{icon} {label}</div>
                        <div class="desc">Ask about {label.lower()}</div>
                    </div>""",
                unsafe_allow_html=True
            )
            if st.button(f"Use this", key=f"chip_{i}"):
                clicked_suggestion = question

    # Syllabus card — full width, opens the syllabus selection UI instead of chatting
    st.markdown(
        """<div class="prompt-card" style="background-color:#fbbf24;">
                <div>📘 Syllabus</div>
                <div class="desc">Download semester-wise syllabus PDF</div>
            </div>""",
        unsafe_allow_html=True
    )
    if st.button("Use this", key="chip_syllabus"):
        st.session_state.show_syllabus = True
        st.rerun()

    # Admission form card
    st.markdown(
        """<div class="prompt-card" style="background-color:#fb7185;">
                <div>📝 Apply for Admission</div>
                <div class="desc">Fill the admission inquiry form</div>
            </div>""",
        unsafe_allow_html=True
    )
    if st.button("Use this", key="chip_admission"):
        st.session_state.show_admission = True
        st.rerun()

# Display previous messages
for msg in st.session_state.messages:
    avatar = "🧑‍🎓" if msg["role"] == "user" else "🎓"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"📄 Source: {', '.join(msg['sources'])}")

# Chat input box
typed_question = st.chat_input("Type here...")
user_question = typed_question or clicked_suggestion

if user_question:
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(user_question)
    st.session_state.messages.append({"role": "user", "content": user_question})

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
    st.header("Options")
    if st.button("🏠 Home / Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("🔐 Admin Panel")
    admin_pass = st.text_input("Enter admin password", type="password")

    if admin_pass == os.getenv("ADMIN_PASSWORD"):
        st.success("Access granted")

        tab1, tab2 = st.tabs(["💬 Chat Logs", "📝 Admissions"])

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
                st.write(f"Total applications: {len(df2)}")
                st.dataframe(df2, use_container_width=True)

                csv_data2 = df2.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download admissions (CSV)",
                    data=csv_data2,
                    file_name="admission_applications.csv",
                    mime="text/csv"
                )
            else:
                st.info("No admission applications yet.")
    elif admin_pass:
        st.error("Wrong password")