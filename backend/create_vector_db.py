from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


pdf_path = "uploads/benhins_new resume.pdf"


# Read PDF
reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    page_text = page.extract_text()

    if page_text:
        text += page_text + "\n"


# Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(text)

print("Total chunks:", len(chunks))


# Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Create ChromaDB
vector_store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# Add source metadata to every chunk
metadata = [
    {
        "source": "benhins_new resume.pdf"
    }
    for _ in chunks
]


# Store chunks and metadata
vector_store.add_texts(
    texts=chunks,
    metadatas=metadata
)


print("Documents successfully stored in ChromaDB!")
print("Source metadata added successfully!")