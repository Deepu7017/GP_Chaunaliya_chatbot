from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
 
 
# 1. Load ALL .txt files from the "data" folder
#    (college.txt, admission.txt, fees.txt, hostel.txt, etc.)
loader = DirectoryLoader(
    "data",
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)
documents = loader.load()
 
print(f"📄 Loaded {len(documents)} file(s) from data/")
 
# 2. Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
 
chunks = text_splitter.split_documents(documents)
 
print(f"✂️  Split into {len(chunks)} chunk(s)")
 
# 3. Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
 
# 4. Create FAISS vector database
vector_db = FAISS.from_documents(chunks, embeddings)
 
# 5. Save vector database
vector_db.save_local("vector_db")
 
print("✅ Vector database created successfully!")
 