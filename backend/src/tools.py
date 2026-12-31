
from langchain_core.tools import tool

from src.retriever import retrieve_documents


# ==========================================
# MEDICAL KNOWLEDGE RETRIEVAL TOOL
# ==========================================

@tool
def search_medical_knowledge(query: str) -> str:
    """
    Search the medical knowledge database.

    Use this tool when the user asks questions
    that require information from the uploaded
    medical PDF documents.

    Args:
        query: Medical question or search query.

    Returns:
        Relevant medical document passages with
        similarity scores and source metadata.
    """

    try:

        # Retrieve relevant documents
        results = retrieve_documents(
            query=query,
            top_k=5,
            min_similarity=0.30
        )

        # Handle empty retrieval
        if not results:
            return (
                "No sufficiently relevant information "
                "was found in the medical knowledge database. "
                "Do not invent medical information."
            )

        # Format retrieved documents
        formatted_results = []

        for i, result in enumerate(results, start=1):

            document = result.get("document", "")

            metadata = result.get("metadata", {})

            similarity = result.get("similarity", 0)

            source = metadata.get(
                "source",
                "Unknown source"
            )

            page = metadata.get(
                "page",
                "Unknown page"
            )

            formatted_results.append(
                f"""
DOCUMENT {i}

Source: {source}
Page: {page}
Similarity: {similarity:.4f}

Content:
{document}
"""
            )

        return "\n\n".join(formatted_results)

    except Exception as e:

        return f"Medical retrieval failed: {str(e)}"


# ==========================================
# EXPORT AVAILABLE TOOLS
# ==========================================

medical_tools = [
    search_medical_knowledge
]
