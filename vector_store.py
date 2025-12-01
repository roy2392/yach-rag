"""
Vector Store for Yanmar SD60 Sail-Drive Manual RAG
Uses ChromaDB with Google Gemini embeddings
"""

import os
from typing import List, Dict, Any
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document
from dotenv import load_dotenv

load_dotenv()

CHROMA_PERSIST_DIR = "./chroma_db"


def create_vector_store(chunks: List[Dict[str, Any]], persist: bool = True) -> Chroma:
    """Create a ChromaDB vector store from document chunks"""

    # Initialize Gemini embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    # Convert chunks to LangChain Documents
    documents = [
        Document(
            page_content=chunk["content"],
            metadata=chunk["metadata"]
        )
        for chunk in chunks
    ]

    print(f"Creating vector store with {len(documents)} documents...")

    # Create ChromaDB vector store
    if persist:
        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
            collection_name="yanmar_sd60_manual"
        )
    else:
        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name="yanmar_sd60_manual"
        )

    print("Vector store created successfully!")
    return vector_store


def load_vector_store() -> Chroma:
    """Load existing vector store from disk"""
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    vector_store = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name="yanmar_sd60_manual"
    )

    return vector_store


def vector_store_exists() -> bool:
    """Check if vector store already exists"""
    return os.path.exists(CHROMA_PERSIST_DIR)


if __name__ == "__main__":
    from pdf_processor import process_manual

    # Process the manual and create vector store
    chunks = process_manual()
    vector_store = create_vector_store(chunks)

    # Test retrieval
    results = vector_store.similarity_search("How do I change the oil?", k=3)
    print("\n--- Test Search Results ---")
    for i, doc in enumerate(results):
        print(f"\nResult {i+1}:")
        print(f"Section: {doc.metadata.get('section', 'N/A')}")
        print(f"Page: {doc.metadata.get('page', 'N/A')}")
        print(f"Content: {doc.page_content[:300]}...")
