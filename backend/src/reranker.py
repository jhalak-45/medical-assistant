from sentence_transformers import CrossEncoder

print("Loading Cross-Encoder model...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank_documents(question, documents, top_k=3):
    if not documents:
        return []

    pairs = [[question, d["text"]] for d in documents]
    scores = reranker.predict(pairs)

    for d, s in zip(documents, scores):
        d["rerank_score"] = float(s)

    ranked = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]