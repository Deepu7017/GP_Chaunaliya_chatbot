import os
from dotenv import load_dotenv
 
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
 
 
# ---------------------------------------------------------
# Setup
# ---------------------------------------------------------
 
load_dotenv()
 
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
 
vector_db = FAISS.load_local(
    "vector_db",
    embeddings,
    allow_dangerous_deserialization=True
)
 
retriever = vector_db.as_retriever(
    search_kwargs={"k": 3}
)
 
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",
    temperature=0
)
 
# How many previous exchanges (question+answer pairs) to remember
MEMORY_SIZE = 3
 
# This list stores the conversation history
# Each item looks like: {"question": "...", "answer": "..."}
chat_history = []
 
 
def extract_text(response_content) -> str:
    """
    Newer Gemini models return response.content as a list of
    content blocks (e.g. [{'type': 'text', 'text': '...'}])
    instead of a plain string. This normalizes both cases.
    """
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
 
 
def format_chat_history() -> str:
    """
    Turns the stored chat_history list into plain text that can be
    inserted into the prompt, so the model can see past turns.
    """
    if not chat_history:
        return "No previous conversation."
 
    lines = []
    for turn in chat_history[-MEMORY_SIZE:]:
        lines.append(f"User: {turn['question']}")
        lines.append(f"Bot: {turn['answer']}")
    return "\n".join(lines)
 
 
def build_prompt(context: str, question: str) -> str:
    history_text = format_chat_history()
 
    return f"""You are a college information chatbot.
 
Answer the user's question using ONLY the information provided
in the context below.
 
Rules:
- Answer in English.
- Keep the answer clear, concise, and well formatted (use bullet points
  or numbered lists where it improves readability).
- Do not make up information.
- Use the conversation history below to understand follow-up questions
  (e.g. if the user says "its fee?" after asking about a course, "its"
  refers to that course).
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
    """
    Extracts unique source filenames (e.g. 'fees.txt') from the
    retrieved documents' metadata.
    """
    sources = []
    for doc in documents:
        source_path = doc.metadata.get("source", "unknown")
        filename = os.path.basename(source_path)
        if filename not in sources:
            sources.append(filename)
    return sources
 
 
def get_answer(question: str) -> tuple[str, list[str]]:
    """
    Returns (answer_text, list_of_source_filenames).
    Also updates chat_history so future questions have context.
    """
    documents = retriever.invoke(question)
 
    if not documents:
        answer = "I don't have this information in my knowledge base."
        chat_history.append({"question": question, "answer": answer})
        return answer, []
 
    context = "\n\n".join(doc.page_content for doc in documents)
    prompt = build_prompt(context, question)
 
    try:
        response = llm.invoke(prompt)
    except Exception as e:
        return f"⚠️ Something went wrong while contacting the model: {e}", []
 
    answer_text = extract_text(response.content)
    sources = get_sources(documents)
 
    if "don't have this information" in answer_text.lower():
        sources = []
 
    # Save this turn to memory
    chat_history.append({"question": question, "answer": answer_text})
 
    return answer_text, sources
 
 
# ---------------------------------------------------------
# Chat loop
# ---------------------------------------------------------
 
def main():
    print("✅ RAG chatbot is ready! (type 'exit' or 'quit' to stop)\n")
 
    while True:
        question = input("You: ").strip()
 
        if not question:
            continue
 
        if question.lower() in ["exit", "quit"]:
            print("Chatbot stopped.")
            break
 
        if question.lower() in ["clear", "reset"]:
            chat_history.clear()
            print("🧹 Conversation memory cleared.\n")
            continue
 
        answer, sources = get_answer(question)
 
        print(f"\nBot: {answer}")
        if sources:
            print(f"📄 Source: {', '.join(sources)}")
        print()
 
 
if __name__ == "__main__":
    main()
