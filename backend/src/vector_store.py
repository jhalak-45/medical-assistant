from sentence_transformers import SentenceTransformer
import chromadb

from src.ingest import process_pdf

print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./database")

collection = client.get_or_create_collection(
    name="medical_knowledge",
    metadata={"hnsw:space": "cosine"},
)


def generate_embeddings(texts):
    return embedding_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).tolist()


def store_chunks(chunks, reset=False):
    if not chunks:
        raise ValueError("No text chunks found.")

    if reset:
        # Remove stale IDs from a previous ingest of a different document.
        existing = collection.get(include=[])
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
        print(f"Cleared {len(existing['ids'])} old chunks.")

    texts = [c["text"] for c in chunks]
    embeddings = generate_embeddings(texts)
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"page": c["page"]} for c in chunks]

    collection.upsert(
        ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas
    )
    print(f"Stored {len(chunks)} chunks.")


if __name__ == "__main__":
    chunks = process_pdf("data/medical_document.pdf")
    store_chunks(chunks, reset=True)
    print("Vector database ready.")