import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = "data"
CHROMA_DIR = "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QA_MODEL = "deepset/roberta-base-squad2"
TOP_K = 3

load_dotenv(BASE_DIR / ".env")

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found. Create a .env file and add HF_TOKEN=your_token")

if not HF_TOKEN.startswith("hf_"):
    raise ValueError("Invalid HF_TOKNE. HuggingFace token should start with hf_")

documents = []

documents += DirectoryLoader(
    str(DATA_DIR),
    glob="**/*.pdf",
    loader_cls=PyPDFLoader
).load()

documents += DirectoryLoader(
    str(DATA_DIR),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
).load()

documents += DirectoryLoader(
    str(DATA_DIR),
    glob="**/*.docx",
    loader_cls=Docx2txtLoader
).load()

print(f"Loaded documents/pages: {len(documents)}")

if not documents:
    raise ValueError("No documents found inside data folder.")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print(f"Split into chunks: {len(chunks)}")

if not chunks:
    raise ValueError("No chunks created from documents.")

embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)



print("Creating new Chroma DB...")

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=str(CHROMA_DIR)
)

print(f"New Chroma chunks: {vector_db._collection.count()}")

retriever = vector_db.as_retriever(
    search_kwargs={"k": TOP_K}
)

client = InferenceClient(token=HF_TOKEN)

try:
    while True:
        question = input("Question: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Stopped.")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        retrieved_docs = retriever.invoke(question)

        if not retrieved_docs:
            print("No relevant documents found for this question.")
            continue

        context = "\n\n".join(
            doc.page_content.strip()
            for doc in retrieved_docs
            if doc.page_content and doc.page_content.strip()
        )

        if not context:
            print("Context is empty. No valid text found from retrieved documents.")
            continue

        try:
            answer = client.question_answering(
                model=QA_MODEL,
                question=question,
                context=context
            )

            answer_text = answer.get("answer", answer) if isinstance(answer, dict) else getattr(answer, "answer", answer)

            print("\nAnswer:", answer_text)

            print("\nSources used:")
            for i, doc in enumerate(retrieved_docs, start=1):
                source = doc.metadata.get("source", "unknown source")
                page = doc.metadata.get("page", "")
                print(f"{i}. {source} page {page}")

        except Exception as e:
            print("\nError while answering:", e)

        print("-" * 60)

except KeyboardInterrupt:
    print("\nStopped.")