from src.retriever import retrieve_documents
from src.reranker import rerank_documents

question = "What are the symptoms of diabetes?"

# Retrieve 10 candidate chunks
documents = retrieve_documents(
    question,
    top_k=10,
    min_similarity=0.65
)

print("\nBefore reranking:")
for doc in documents:
    print("Page:", doc["page"])
    print("Similarity:", round(doc["similarity"], 3))

# Rerank and select top 3
ranked_documents = rerank_documents(
    question,
    documents,
    top_k=3
)

print("\nAfter reranking:")

for doc in ranked_documents:
    print("\nPage:", doc["page"])
    print("Rerank score:", round(doc["rerank_score"], 3))
    print("Text:", doc["text"][:300])