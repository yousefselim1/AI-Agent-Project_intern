# ingest.py
import fitz
import os
from src.settings import CHUNK_SIZE_WORDS

from typing import List

# --- Wrapper expected by the blueprint ---
def ingest_pdf(pdf_path, **context):
    text = extract_text_from_pdf(str(pdf_path))
    chunks = chunk_text(text)
    return {
        "pdf_path": str(pdf_path),
        "text": text,
        "chunks": chunks,
        "work_dir": context.get("work_dir"),
    }

def extract_text_from_pdf(path: str) -> str:
    doc = fitz.open(path)
    pages_text = []
    for page in doc:
        pages_text.append(page.get_text("text"))
    return "\n".join(pages_text)

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS) -> List[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

# if __name__ == "__main__":
#     # quick test
#     text = extract_text_from_pdf("../data/english_book.pdf")
#     chunks = chunk_text(text)
#     print("Chunks:", len(chunks))
