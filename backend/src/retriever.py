
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DB_PATH = PROJECT_ROOT / "database"

COLLECTION_NAME = "medical_knowledge"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

DEFAULT_TOP_K = 5
DEFAULT_MIN_SIMILARITY = 0.30


# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

print("Loading SentenceTransformer model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME
)

print("Embedding model loaded successfully!")


# ==========================================
# CONNECT TO CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print("Connected to ChromaDB successfully!")
print("Total documents:", collection.count())


# ==========================================
# DOCUMENT RETRIEVAL
# ==========================================

def retrieve_documents(
    query,
    top_k=DEFAULT_TOP_K,
    min_similarity=DEFAULT_MIN_SIMILARITY
):

    if not query or not isinstance(query, str):
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if not 0 <= min_similarity <= 1:
        raise ValueError("min_similarity must be between 0 and 1.")

    # Generate query embedding
    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    # Retrieve documents
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_documents = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    ids = results.get("ids", [[]])[0]

    for doc_id, document, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances
    ):

        similarity = 1.0 - distance

        if similarity >= min_similarity:

            retrieved_documents.append({
                "id": doc_id,
                "document": document,
                "metadata": metadata or {},
                "distance": distance,
                "similarity": similarity
            })

    return retrieved_documents
