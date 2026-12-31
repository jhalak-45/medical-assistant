import fitz
import re
from pathlib import Path


def extract_text_from_pdf(pdf_path):
    document = fitz.open(pdf_path)
    pages = []
    for page_number, page in enumerate(document):
        pages.append({"page": page_number + 1, "text": page.get_text("text")})
    document.close()
    return pages


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def create_chunks(pages, chunk_size=200, overlap=50):
    """
    chunk_size is in WORDS, not tokens.
    all-MiniLM-L6-v2 has a 256-token limit (~180-200 words),
    so 200 words is the safe ceiling. 500 words caused silent truncation.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    for page_data in pages:
        text = clean_text(page_data["text"])
        words = text.split()
        if not words:
            continue

        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end]).strip()
            if chunk_text:
                chunks.append({"text": chunk_text, "page": page_data["page"]})
            if end >= len(words):
                break
            start += chunk_size - overlap

    return chunks


def process_pdf(pdf_path):
    pages = extract_text_from_pdf(pdf_path)
    chunks = create_chunks(pages)
    print(f"PDF processing completed: {len(pages)} pages, {len(chunks)} chunks")
    return chunks


if __name__ == "__main__":
    pdf_path = Path("data/medical_document.pdf")
    chunks = process_pdf(pdf_path)
    print("\nFirst chunk:\n", chunks[0]["text"])
    print("\nPage:", chunks[0]["page"])