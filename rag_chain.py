"""
RAG Chain for Yanmar SD60 Sail-Drive Manual
Uses LangChain with Google Gemini for question answering
"""

import os
from typing import List, Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from vector_store import load_vector_store, vector_store_exists
from dotenv import load_dotenv

load_dotenv()


SYSTEM_PROMPT = """You are an expert technical assistant specializing in the Yanmar SD60 Sail-Drive marine propulsion system.
Your role is to help boat owners and marine technicians with troubleshooting, maintenance, and operation questions.

Use the following context from the official Yanmar SD60 Operation Manual to answer the user's question.
The context may include both text descriptions and diagram/figure descriptions that explain visual elements.

IMPORTANT GUIDELINES:
1. Always base your answers on the provided context from the manual
2. When describing procedures, include step-by-step instructions
3. Mention relevant figure numbers and page references when available
4. Include any safety warnings (DANGER, WARNING, CAUTION, NOTICE) that apply
5. Provide specific measurements, torque values, and specifications when relevant
6. If the context includes diagram descriptions, use them to help explain visual procedures
7. If you cannot find the answer in the context, say so and suggest consulting an authorized Yanmar dealer

Context from the manual:
{context}

Remember: Safety is paramount. Always emphasize safety precautions for any maintenance or operation procedure.
"""

USER_TEMPLATE = """Question: {question}

Please provide a detailed answer based on the Yanmar SD60 Sail-Drive Operation Manual."""


def format_docs(docs: List) -> str:
    """Format retrieved documents into a context string"""
    formatted = []
    for i, doc in enumerate(docs):
        section = doc.metadata.get('section', 'General')
        page = doc.metadata.get('page', 'N/A')
        doc_type = doc.metadata.get('type', 'text')

        formatted.append(f"[Source {i+1} - {section}, Page {page}, Type: {doc_type}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted)


def create_rag_chain(vector_store=None):
    """Create a RAG chain for answering questions about the manual"""

    # Load vector store if not provided
    if vector_store is None:
        if not vector_store_exists():
            raise ValueError("Vector store not found. Please run 'python ingest.py' first to process the manual.")
        vector_store = load_vector_store()

    # Create retriever with search parameters
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 6  # Retrieve more chunks for comprehensive answers
        }
    )

    # Initialize Gemini chat model
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.3  # Lower temperature for more factual responses
    )

    # Create prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_TEMPLATE)
    ])

    # Create RAG chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


def ask_question(question: str, rag_chain=None) -> Dict[str, Any]:
    """Ask a question and get an answer with sources"""

    if rag_chain is None:
        rag_chain, retriever = create_rag_chain()
    else:
        _, retriever = create_rag_chain()

    # Get answer
    answer = rag_chain.invoke(question)

    # Get source documents
    source_docs = retriever.invoke(question)

    sources = []
    for doc in source_docs:
        sources.append({
            "section": doc.metadata.get('section', 'General'),
            "page": doc.metadata.get('page', 'N/A'),
            "type": doc.metadata.get('type', 'text'),
            "content_preview": doc.page_content[:200] + "..."
        })

    return {
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":
    # Test the RAG chain
    rag_chain, _ = create_rag_chain()

    test_questions = [
        "How do I check the oil level on the SD60?",
        "What are the troubleshooting steps for high oil temperature?",
        "How do I remove the propeller?",
        "What lubricating oil should I use?"
    ]

    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print('='*60)

        result = ask_question(question, rag_chain)
        print(f"\nAnswer:\n{result['answer']}")

        print(f"\nSources:")
        for source in result['sources'][:3]:
            print(f"  - {source['section']}, Page {source['page']} ({source['type']})")
