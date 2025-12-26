# Boolean_query.py

def run_advanced_query(tfidf_docs, df, N, pdf_files):
    """
    Advanced Boolean Query Processing
    Supports simple AND, OR, NOT operators.
    Returns top 5 ranked documents based on TF-IDF scoring.
    """
    print("\n📂 Boolean / Advanced Query Mode")
    print("Supported operators: AND, OR, NOT")
    print("Type '/back' to return to main menu")

    while True:
        query = input("🔍 Enter your Boolean query: ").strip()

        # -----------------------------
        # Exit or empty input
        # -----------------------------
        if query.lower() == "/back":
            print("🔙 Returning to main menu")
            break
        elif query == "":
            print("❌ Query cannot be empty! Please enter a valid query or type '/back' to return.")
            continue

        # -----------------------------
        # Parse query (case-insensitive)
        # -----------------------------
        tokens = query.upper().split()  # برای تشخیص AND/OR/NOT
        include = set()  # AND terms
        optional = set()  # OR terms
        exclude = set()  # NOT terms

        current_op = "OR"  # پیشفرض OR
        for t in tokens:
            if t in ["AND", "OR", "NOT"]:
                current_op = t
            else:
                term = t.lower()
                if current_op == "AND":
                    include.add(term)
                elif current_op == "OR":
                    optional.add(term)
                elif current_op == "NOT":
                    exclude.add(term)

        # -----------------------------
        # Scoring documents
        # -----------------------------
        scores = []
        for i, doc_vec in enumerate(tfidf_docs):
            # حذف اسناد حاوی exclude
            if any(term in doc_vec for term in exclude):
                score = 0
            else:
                score = 0
                # AND terms
                if include:
                    if all(term in doc_vec for term in include):
                        score += sum(max(0, doc_vec.get(term, 0)) for term in include)
                    else:
                        score = 0
                # OR terms
                score += sum(max(0, doc_vec.get(term, 0)) for term in optional)

            scores.append((i, score))

        # -----------------------------
        # Top 5 results
        # -----------------------------
        scores.sort(key=lambda x: x[1], reverse=True)
        top_results = scores[:5]

        print("\n--- Boolean Query Top 5 Ranking ---")
        for doc_id, score in top_results:
            print(f"{pdf_files[doc_id]} → score: {score:.3f}")
