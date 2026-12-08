from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DOCS_DIR = "docs"
DB_DIR = "chroma_db"
COLLECTION = "knowledge_base"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_store():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=DB_DIR,
    )