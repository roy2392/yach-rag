# Yanmar SD60 Sail-Drive RAG Chatbot

An AI-powered troubleshooting assistant for the Yanmar SD60 Sail-Drive, built using RAG (Retrieval-Augmented Generation) with Google Gemini.

## Features

- **Multimodal PDF Processing**: Uses Gemini Vision to extract both text AND understand technical diagrams
- **Semantic Search**: Vector-based retrieval for finding relevant manual sections
- **Intelligent Responses**: Answers questions about troubleshooting, maintenance, and operation
- **Source Citations**: Shows which pages and sections the information comes from

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up API Key

Create a `.env` file with your Google API key:

```
GOOGLE_API_KEY=your_api_key_here
```

### 3. Ingest the Manual (First Time Only)

```bash
python ingest.py
```

This processes all 42 pages using Gemini Vision and creates a searchable vector database.

### 4. Run the Chatbot

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Sample Questions

- "How do I check the oil level?"
- "What causes high oil temperature?"
- "How do I remove the propeller?"
- "When should I change the oil?"
- "How do I replace the anode?"
- "What lubricating oil should I use?"
- "What are the safety precautions?"

## Project Structure

```
yach-rag/
├── SD60_OPM_0ASDM-G00200.pdf  # Yanmar manual (you provide)
├── app.py                      # Streamlit chatbot interface
├── pdf_processor.py            # PDF processing with Gemini Vision
├── vector_store.py             # ChromaDB vector store
├── rag_chain.py               # LangChain RAG implementation
├── ingest.py                   # Manual ingestion script
├── requirements.txt            # Python dependencies
├── .env                        # API key (create this)
└── chroma_db/                  # Vector database (auto-created)
```

## Technology Stack

- **Google Gemini 2.0 Flash**: For vision OCR and chat responses
- **LangChain**: RAG pipeline orchestration
- **ChromaDB**: Vector database for semantic search
- **Streamlit**: Web interface
- **PyMuPDF**: PDF to image conversion

## Notes

- The PDF is processed using Gemini Vision because it contains scanned images
- All technical diagrams are described in detail for better understanding
- Responses include page references for verification
