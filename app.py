"""
Streamlit Chatbot for Yanmar SD60 Sail-Drive Manual
Navy-themed design with citation carousel
"""

import streamlit as st
import os
import fitz  # PyMuPDF
from PIL import Image
import io
from dotenv import load_dotenv
from rag_chain import create_rag_chain
from vector_store import load_vector_store, vector_store_exists

load_dotenv()

PDF_PATH = "SD60_OPM_0ASDM-G00200.pdf"

# Page configuration
st.set_page_config(
    page_title="Yanmar SD60 Sail-Drive Assistant",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Navy Theme CSS
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* Main app styling */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Navy background for main area */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Header styling */
    .navy-header {
        background: linear-gradient(135deg, #0a1628 0%, #1a365d 50%, #0d2137 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(10, 22, 40, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }

    .navy-header h1 {
        color: #ffffff;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 0 2px 4px rgba(0,0,0,0.2);
    }

    .navy-header p {
        color: #94a3b8;
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
    }

    .gold-accent {
        color: #f59e0b !important;
    }

    /* Chat container */
    .chat-container {
        background: #f8fafc;
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border: 1px solid #e2e8f0;
    }

    /* User message */
    .user-message {
        background: linear-gradient(135deg, #1e3a5f 0%, #0f2744 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 16px 16px 4px 16px;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(30, 58, 95, 0.2);
    }

    /* Assistant message */
    .assistant-message {
        background: white;
        color: #1e293b;
        padding: 1.5rem;
        border-radius: 16px 16px 16px 4px;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        border: 1px solid #e2e8f0;
        line-height: 1.7;
    }

    /* Citation carousel */
    .citation-carousel {
        background: linear-gradient(180deg, #f1f5f9 0%, #e2e8f0 100%);
        border-radius: 16px;
        padding: 1.5rem;
        margin-top: 1rem;
        border: 1px solid #cbd5e1;
    }

    .citation-carousel-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 2px solid #1e3a5f;
    }

    .citation-carousel-title {
        color: #1e3a5f;
        font-size: 1.1rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Citation slide */
    .citation-slide {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
        border-left: 4px solid #1e3a5f;
    }

    .citation-slide-header {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #e2e8f0;
    }

    .citation-badge {
        background: linear-gradient(135deg, #1e3a5f 0%, #0f2744 100%);
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .citation-page {
        color: #f59e0b;
        font-weight: 600;
        font-size: 0.9rem;
    }

    .citation-text {
        color: #334155;
        font-size: 0.9rem;
        line-height: 1.8;
        max-height: 200px;
        overflow-y: auto;
        padding-right: 0.5rem;
        white-space: pre-wrap;
    }

    .citation-text::-webkit-scrollbar {
        width: 6px;
    }

    .citation-text::-webkit-scrollbar-track {
        background: #f1f5f9;
        border-radius: 3px;
    }

    .citation-text::-webkit-scrollbar-thumb {
        background: #94a3b8;
        border-radius: 3px;
    }

    /* Page image container */
    .page-image-box {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
        text-align: center;
    }

    .page-image-label {
        color: #1e3a5f;
        font-weight: 600;
        font-size: 0.9rem;
        margin-bottom: 0.5rem;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a1628 0%, #1a365d 100%);
    }

    section[data-testid="stSidebar"] .stMarkdown {
        color: #e2e8f0;
    }

    section[data-testid="stSidebar"] h3 {
        color: #f59e0b !important;
        font-size: 1rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    section[data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.1);
    }

    /* Sidebar buttons */
    section[data-testid="stSidebar"] .stButton > button {
        background: rgba(255, 255, 255, 0.05);
        color: #e2e8f0;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-size: 0.85rem;
        transition: all 0.2s ease;
        width: 100%;
        text-align: left;
    }

    section[data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(245, 158, 11, 0.2);
        border-color: #f59e0b;
        color: #f59e0b;
    }

    /* Chat input styling */
    .stChatInput > div {
        border-radius: 12px;
        border: 2px solid #1e3a5f;
    }

    .stChatInput input {
        font-size: 1rem;
    }

    /* Navigation dots for carousel */
    .carousel-nav {
        display: flex;
        justify-content: center;
        gap: 0.5rem;
        margin-top: 1rem;
    }

    .carousel-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #cbd5e1;
        cursor: pointer;
        transition: all 0.2s ease;
    }

    .carousel-dot.active {
        background: #1e3a5f;
        transform: scale(1.2);
    }

    /* Spinner */
    .stSpinner > div {
        border-top-color: #1e3a5f !important;
    }

    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Warning box in sidebar */
    section[data-testid="stSidebar"] .stAlert {
        background: rgba(245, 158, 11, 0.1);
        border: 1px solid rgba(245, 158, 11, 0.3);
        color: #fbbf24;
    }
</style>
""", unsafe_allow_html=True)


def get_pdf_page_image(page_num: int, zoom: float = 1.5) -> Image.Image:
    """Extract a page from the PDF as an image"""
    try:
        doc = fitz.open(PDF_PATH)
        page = doc[page_num - 1]
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
        doc.close()
        return Image.open(io.BytesIO(img_bytes))
    except Exception as e:
        return None


def initialize_session_state():
    """Initialize session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "current_citation_idx" not in st.session_state:
        st.session_state.current_citation_idx = 0


def load_rag_system():
    """Load the RAG chain and retriever"""
    if not vector_store_exists():
        return None, None
    try:
        rag_chain, retriever = create_rag_chain()
        return rag_chain, retriever
    except Exception as e:
        st.error(f"Error loading RAG system: {e}")
        return None, None


def ask_with_citations(question: str, rag_chain, retriever):
    """Ask a question and return answer with full citations"""
    source_docs = retriever.invoke(question)
    answer = rag_chain.invoke(question)

    citations = []
    seen_pages = set()

    for doc in source_docs:
        page = doc.metadata.get('page', 0)
        if page not in seen_pages:
            seen_pages.add(page)
            citations.append({
                "section": doc.metadata.get('section', 'General'),
                "page": page,
                "type": doc.metadata.get('type', 'text'),
                "full_text": doc.page_content
            })

    return {"answer": answer, "citations": citations}


def display_citation_carousel(citations, key_prefix=""):
    """Display citations in a carousel/slider format"""
    if not citations:
        return

    st.markdown("""
    <div class="citation-carousel">
        <div class="citation-carousel-header">
            <div class="citation-carousel-title">
                📚 Source Documents
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Citation selector
    citation_options = [f"📄 {c['section']} - Page {c['page']}" for c in citations]

    selected_idx = st.selectbox(
        "Navigate sources:",
        range(len(citations)),
        format_func=lambda x: citation_options[x],
        key=f"{key_prefix}_citation_select"
    )

    if selected_idx is not None and selected_idx < len(citations):
        citation = citations[selected_idx]

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown(f"""
            <div class="citation-slide">
                <div class="citation-slide-header">
                    <span class="citation-badge">{citation['section']}</span>
                    <span class="citation-page">Page {citation['page']}</span>
                </div>
                <div class="citation-text">{citation['full_text'][:2000]}{'...' if len(citation['full_text']) > 2000 else ''}</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            page_image = get_pdf_page_image(citation['page'])
            if page_image:
                st.markdown(f"""
                <div class="page-image-box">
                    <div class="page-image-label">📖 Manual Page {citation['page']}</div>
                </div>
                """, unsafe_allow_html=True)
                st.image(page_image, use_container_width=True)

        # Navigation hint
        if len(citations) > 1:
            st.caption(f"📑 Showing source {selected_idx + 1} of {len(citations)} - Use dropdown to navigate")


def main():
    initialize_session_state()

    # Navy Header
    st.markdown("""
    <div class="navy-header">
        <h1>⚓ Yanmar SD60 <span class="gold-accent">Sail-Drive</span> Assistant</h1>
        <p>AI-powered troubleshooting with verified citations and visual references</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### ⚓ Navigation")
        st.markdown("---")

        st.markdown("### About")
        st.markdown("""
        Your intelligent assistant for the **Yanmar SD60 Operation Manual**.

        ✓ Instant answers
        ✓ Exact citations
        ✓ Visual references
        """)

        st.markdown("---")
        st.markdown("### Quick Questions")

        sample_questions = [
            ("🛢️", "How do I check the oil level?"),
            ("🌡️", "What causes high oil temperature?"),
            ("🔧", "How do I remove the propeller?"),
            ("📅", "When should I change the oil?"),
            ("⚡", "How do I replace the anode?"),
            ("🛢️", "What lubricating oil should I use?"),
            ("⚙️", "What is the gear shift operation?"),
            ("📋", "What are the specifications?"),
        ]

        for icon, q in sample_questions:
            if st.button(f"{icon} {q}", key=f"sample_{q}"):
                st.session_state.pending_question = q

        st.markdown("---")
        st.warning("⚠️ Always follow safety procedures. Consult authorized Yanmar dealer for complex repairs.")

    # Check vector store
    if not vector_store_exists():
        st.error("""
        **Vector store not found!**

        Run: `python ingest.py`

        Then restart this app.
        """)
        return

    # Load RAG
    if st.session_state.rag_chain is None:
        with st.spinner("🔄 Loading AI assistant..."):
            st.session_state.rag_chain, st.session_state.retriever = load_rag_system()

    if st.session_state.rag_chain is None:
        st.error("Failed to load AI assistant. Check your API key.")
        return

    # Display chat history
    for idx, message in enumerate(st.session_state.messages):
        if message["role"] == "user":
            st.markdown(f"""
            <div class="user-message">
                💬 {message["content"]}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="assistant-message">
                {message["content"]}
            </div>
            """, unsafe_allow_html=True)

            if "citations" in message and message["citations"]:
                with st.expander("📚 View Source Documents & Page Images", expanded=False):
                    display_citation_carousel(message["citations"], key_prefix=f"hist_{idx}")

    # Handle sample question clicks
    if "pending_question" in st.session_state:
        question = st.session_state.pending_question
        del st.session_state.pending_question
        process_question(question)

    # Chat input
    if prompt := st.chat_input("Ask about your Yanmar SD60 Sail-Drive..."):
        process_question(prompt)


def process_question(question: str):
    """Process a user question"""
    # Add user message
    st.session_state.messages.append({"role": "user", "content": question, "citations": []})

    st.markdown(f"""
    <div class="user-message">
        💬 {question}
    </div>
    """, unsafe_allow_html=True)

    # Generate response
    with st.spinner("🔍 Searching the manual..."):
        try:
            result = ask_with_citations(
                question,
                st.session_state.rag_chain,
                st.session_state.retriever
            )
            response = result["answer"]
            citations = result["citations"]

            st.markdown(f"""
            <div class="assistant-message">
                {response}
            </div>
            """, unsafe_allow_html=True)

            # Show citation carousel
            if citations:
                with st.expander("📚 View Source Documents & Page Images", expanded=True):
                    display_citation_carousel(citations, key_prefix=f"new_{len(st.session_state.messages)}")

            # Add to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "citations": citations
            })

        except Exception as e:
            st.error(f"Error: {str(e)}")
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Error processing question: {str(e)}",
                "citations": []
            })


if __name__ == "__main__":
    main()
