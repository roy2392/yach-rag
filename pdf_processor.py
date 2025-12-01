"""
PDF Processor for Yanmar SD60 Sail-Drive Manual
Uses Gemini Vision to extract text and describe diagrams from scanned PDF pages
"""

import os
import fitz  # PyMuPDF
from typing import List, Dict, Any
from dataclasses import dataclass
import google.generativeai as genai
from PIL import Image
import io
import time
from dotenv import load_dotenv

load_dotenv()

# Configure Gemini
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


@dataclass
class DocumentChunk:
    """Represents a chunk of document content with metadata"""
    content: str
    page_number: int
    chunk_type: str  # 'text' or 'image_description'
    section: str = ""


class PDFProcessor:
    """Process PDF documents using Gemini Vision for OCR and diagram descriptions"""

    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.model = genai.GenerativeModel('gemini-2.0-flash')
        self.doc = fitz.open(pdf_path)

    def get_page_as_image(self, page_num: int, zoom: float = 2.0) -> Image.Image:
        """Convert a PDF page to a PIL Image"""
        page = self.doc[page_num]
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
        return Image.open(io.BytesIO(img_bytes))

    def process_page_with_vision(self, page_num: int) -> str:
        """Use Gemini Vision to extract text and describe diagrams from a page"""
        image = self.get_page_as_image(page_num)

        prompt = """You are analyzing a page from the Yanmar SD60 Sail-Drive Operation Manual.

Please extract and provide:

1. **ALL TEXT** on this page - transcribe it exactly as written, including:
   - Headers and section titles
   - Body text and paragraphs
   - Table contents
   - Warning/caution/notice labels
   - Figure labels and callouts
   - Any specifications or measurements

2. **DIAGRAM DESCRIPTIONS** - For any technical illustrations, diagrams, or figures:
   - Describe what component or procedure is shown
   - List all numbered callouts (1, 2, 3, etc.) and what they point to
   - Explain any visual steps in procedures
   - Note measurements, torque values, or specifications visible
   - Describe the spatial relationship between components

Format your response as:
---TEXT---
[All extracted text from the page]

---DIAGRAMS---
[Detailed descriptions of any diagrams/figures]

If this is a blank page or contains minimal content, just indicate that.
Be thorough - this content will be used to help users troubleshoot their sail-drive."""

        try:
            response = self.model.generate_content([prompt, image])
            return response.text
        except Exception as e:
            print(f"  Error processing page {page_num + 1}: {e}")
            # Add a small delay on error (rate limiting)
            time.sleep(2)
            return ""

    def identify_section(self, text: str) -> str:
        """Identify which section of the manual the text belongs to"""
        sections = [
            ("TROUBLESHOOTING", "TROUBLESHOOTING"),
            ("SPECIFICATIONS", "SPECIFICATIONS"),
            ("ELECTRIC INSTALLATION", "ELECTRIC INSTALLATION"),
            ("PERIODIC MAINTENANCE", "PERIODIC MAINTENANCE"),
            ("MAINTENANCE PROCEDURES", "MAINTENANCE PROCEDURES"),
            ("SAIL-DRIVE OPERATION", "SAIL-DRIVE OPERATION"),
            ("BEFORE YOU OPERATE", "BEFORE YOU OPERATE"),
            ("PRODUCT OVERVIEW", "PRODUCT OVERVIEW"),
            ("SAFETY", "SAFETY"),
            ("INTRODUCTION", "INTRODUCTION"),
            ("TABLE OF CONTENTS", "TABLE OF CONTENTS"),
        ]
        text_upper = text.upper()
        for keyword, section_name in sections:
            if keyword in text_upper:
                return section_name
        return "GENERAL"

    def process_document(self) -> List[DocumentChunk]:
        """Process entire PDF using Gemini Vision"""
        chunks = []
        current_section = "INTRODUCTION"

        print(f"Processing {self.doc.page_count} pages with Gemini Vision...")
        print("(This may take a few minutes due to API rate limits)")

        for page_num in range(self.doc.page_count):
            print(f"  Processing page {page_num + 1}/{self.doc.page_count}...", end=" ")

            # Process page with Gemini Vision
            content = self.process_page_with_vision(page_num)

            if not content or len(content.strip()) < 50:
                print("(minimal content)")
                continue

            # Check for blank page indicator
            if "blank page" in content.lower() or "intentionally left blank" in content.lower():
                print("(blank page)")
                continue

            # Update current section
            detected_section = self.identify_section(content)
            if detected_section != "GENERAL":
                current_section = detected_section

            # Add chunk
            chunks.append(DocumentChunk(
                content=content.strip(),
                page_number=page_num + 1,
                chunk_type="vision_extracted",
                section=current_section
            ))
            print(f"OK ({current_section})")

            # Small delay to respect API rate limits
            time.sleep(0.5)

        self.doc.close()
        return chunks

    def create_enhanced_chunks(self, chunks: List[DocumentChunk], chunk_size: int = 1500) -> List[Dict[str, Any]]:
        """Create enhanced chunks suitable for vector store with metadata"""
        enhanced_chunks = []

        for chunk in chunks:
            content = chunk.content

            # Split large content into smaller chunks
            if len(content) > chunk_size:
                # Try to split at logical boundaries
                parts = content.split('\n\n')
                current_chunk = ""

                for part in parts:
                    if len(current_chunk) + len(part) < chunk_size:
                        current_chunk += part + "\n\n"
                    else:
                        if current_chunk.strip():
                            enhanced_chunks.append({
                                "content": current_chunk.strip(),
                                "metadata": {
                                    "page": chunk.page_number,
                                    "section": chunk.section,
                                    "type": chunk.chunk_type,
                                    "source": "Yanmar SD60 Sail-Drive Operation Manual"
                                }
                            })
                        current_chunk = part + "\n\n"

                if current_chunk.strip():
                    enhanced_chunks.append({
                        "content": current_chunk.strip(),
                        "metadata": {
                            "page": chunk.page_number,
                            "section": chunk.section,
                            "type": chunk.chunk_type,
                            "source": "Yanmar SD60 Sail-Drive Operation Manual"
                        }
                    })
            else:
                enhanced_chunks.append({
                    "content": content,
                    "metadata": {
                        "page": chunk.page_number,
                        "section": chunk.section,
                        "type": chunk.chunk_type,
                        "source": "Yanmar SD60 Sail-Drive Operation Manual"
                    }
                })

        return enhanced_chunks


def process_manual(pdf_path: str = "SD60_OPM_0ASDM-G00200.pdf", include_images: bool = True) -> List[Dict[str, Any]]:
    """Main function to process the Yanmar manual"""
    processor = PDFProcessor(pdf_path)
    chunks = processor.process_document()
    enhanced_chunks = processor.create_enhanced_chunks(chunks)

    print(f"\nProcessed {len(enhanced_chunks)} chunks from the manual")
    return enhanced_chunks


if __name__ == "__main__":
    chunks = process_manual()
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i+1} ---")
        print(f"Section: {chunk['metadata']['section']}")
        print(f"Page: {chunk['metadata']['page']}")
        print(f"Content: {chunk['content'][:300]}...")
