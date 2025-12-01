"""
Ingest Script - Process the Yanmar SD60 manual and create vector store
Run this script first before starting the chatbot
"""

import os
import sys
from pathlib import Path
from pdf_processor import process_manual
from vector_store import create_vector_store, CHROMA_PERSIST_DIR
import shutil


def main():
    """Main ingestion function"""
    pdf_path = "SD60_OPM_0ASDM-G00200.pdf"

    # Check if PDF exists
    if not os.path.exists(pdf_path):
        print(f"ERROR: PDF file not found: {pdf_path}")
        print("Please place the Yanmar SD60 Operation Manual PDF in the project directory.")
        sys.exit(1)

    print("\n" + "="*60)
    print("Yanmar SD60 Sail-Drive Manual - RAG Ingestion")
    print("="*60)
    print("\nThis will process all pages using Gemini Vision to extract")
    print("text and describe technical diagrams for the RAG system.")

    # Clear existing vector store if exists
    if os.path.exists(CHROMA_PERSIST_DIR):
        print(f"\nExisting vector store found at: {CHROMA_PERSIST_DIR}")
        shutil.rmtree(CHROMA_PERSIST_DIR)
        print("Deleted existing vector store.")

    print("\n" + "-"*60)
    print("Step 1: Processing PDF with Gemini Vision")
    print("-"*60)

    chunks = process_manual(pdf_path)

    if not chunks:
        print("ERROR: No chunks were extracted from the PDF!")
        sys.exit(1)

    print("\n" + "-"*60)
    print("Step 2: Creating vector store with embeddings")
    print("-"*60)

    vector_store = create_vector_store(chunks)

    print("\n" + "="*60)
    print("INGESTION COMPLETE!")
    print("="*60)
    print(f"\nProcessed {len(chunks)} document chunks")
    print(f"Vector store saved to: {CHROMA_PERSIST_DIR}")
    print("\nYou can now run the chatbot with:")
    print("  streamlit run app.py")


if __name__ == "__main__":
    main()
