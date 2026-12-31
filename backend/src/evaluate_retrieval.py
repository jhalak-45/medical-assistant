from src.retriever import retrieve_documents

test_questions = [
    "What is diabetes?",
    "What are the symptoms of diabetes?",
    "What causes hypertension?",
    "Who won the FIFA World Cup?",
    "What is the capital of Nepal?",
]

for question in test_questions:
    print("\n" + "=" * 60)
    print("QUESTION:", question)

    results = retrieve_documents(question, top_k=5, min_similarity=None)

    if not results:
        print("No chunks retrieved — collection may be empty.")
        continue

    print(f"Retrieved {len(results)} chunks:")
    for result in results:
        print(f"\nPage: {result['page']} | sim: {result['similarity']:.3f}")
        print("Text:", result["text"][:250])