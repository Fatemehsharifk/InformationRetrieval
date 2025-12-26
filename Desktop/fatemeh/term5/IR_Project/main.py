# main.py

import PyPDF2
from collections import Counter
import math
import re
from boolean_query import run_advanced_query  # فایل Boolean
from probabilistic_ir import ProbabilisticIR  # Probabilistic IR (BM25)

# -----------------------------
# Preprocessing, TF-IDF, Search
# -----------------------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    tokens = text.split()
    return tokens

def read_pdf(file_path):
    text = ""
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() + " "
    return text

def compute_tfidf_with_df(docs_tokens):
    tf = []
    df = Counter()
    for tokens in docs_tokens:
        counter = Counter(tokens)
        tf.append(counter)
        df.update(counter.keys())
    N = len(docs_tokens)
    tfidf = []
    for doc_tf in tf:
        doc_vec = {}
        for term, freq in doc_tf.items():
            idf = math.log(N / (1 + df[term]))
            doc_vec[term] = freq * idf
        tfidf.append(doc_vec)
    return tfidf, df, N

def compute_query_tfidf(query_tokens, df, N):
    query_tf = Counter(query_tokens)
    query_vec = {}
    for term, freq in query_tf.items():
        idf = math.log(N / (1 + df.get(term, 0)))
        query_vec[term] = freq * idf
    return query_vec

def cosine_similarity(vec1, vec2):
    dot = sum(vec1.get(k, 0) * vec2.get(k, 0) for k in vec1)
    norm1 = math.sqrt(sum(v*v for v in vec1.values()))
    norm2 = math.sqrt(sum(v*v for v in vec2.values()))
    return dot / (norm1 * norm2) if norm1 and norm2 else 0

def search(query, tfidf_docs, df, N):
    query_tokens = preprocess(query)
    query_vec = compute_query_tfidf(query_tokens, df, N)
    
    scores = []
    for i, doc_vec in enumerate(tfidf_docs):
        score = cosine_similarity(query_vec, doc_vec)
        scores.append((i, score))
    
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores

# -----------------------------
# Load PDFs
# -----------------------------
pdf_files = ["data/doc1.pdf", "data/doc2.pdf", "data/doc3.pdf"]

documents = [read_pdf(f) for f in pdf_files]
documents_tokens = [preprocess(doc) for doc in documents]

# TF-IDF
tfidf_docs, df, N = compute_tfidf_with_df(documents_tokens)

# Probabilistic IR (BM25)
bm25_ir = ProbabilisticIR()
bm25_ir.fit(documents)

# -----------------------------
# Interactive Menu
# -----------------------------
def main():
    print("\n📚 Document Ranking Program is ready!")

    while True:
        print("\n--- Menu ---")
        print("1. Simple Query (TF-IDF)")
        print("2. Simple Query (BM25 / Probabilistic IR)")
        print("3. Boolean Query (AND, OR, NOT)")
        print("4. Exit")

        choice = input("Your choice: ").strip()

        if choice == "1":
            query = input("🔍 Enter your simple query (TF-IDF): ")
            results = search(query, tfidf_docs, df, N)

            print("\n--- Simple Query TF-IDF Ranking ---")
            for doc_id, score in results[:5]:
                print(f"{pdf_files[doc_id]} → score: {score:.3f}")

        elif choice == "2":
            query = input("🔍 Enter your simple query (BM25): ")
            results = bm25_ir.query(query, top_n=5)

            print("\n--- Simple Query BM25 Ranking ---")
            for doc_id, score in results:
                print(f"{pdf_files[doc_id]} → score: {score:.3f}")

        elif choice == "3":
            run_advanced_query(tfidf_docs, df, N, pdf_files)

        elif choice == "4":
            print("👋 Exiting the program")
            break

        else:
            print("❌ Invalid choice! Please enter 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()
