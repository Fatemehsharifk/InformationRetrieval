# probabilistic_ir.py

import math
import re
from collections import Counter, defaultdict

class ProbabilisticIR:
    """
    Simple Probabilistic IR system using BM25 ranking.
    Supports simple queries and is extendable for Boolean queries.
    """

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs_tokens = []
        self.N = 0
        self.avgdl = 0
        self.df = Counter()
        self.doc_lens = []
        self.inverted_index = defaultdict(list)

    def preprocess(self, text):
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        tokens = text.split()
        return tokens

    def fit(self, documents):
        """
        Build BM25 index for a list of documents
        documents: list of string
        """
        self.N = len(documents)
        self.docs_tokens = [self.preprocess(doc) for doc in documents]
        self.doc_lens = [len(tokens) for tokens in self.docs_tokens]
        self.avgdl = sum(self.doc_lens) / self.N

        # Compute document frequencies
        for i, tokens in enumerate(self.docs_tokens):
            unique_terms = set(tokens)
            for term in unique_terms:
                self.df[term] += 1
                self.inverted_index[term].append(i)

    def bm25_score(self, query_tokens, doc_tokens, doc_len):
        score = 0.0
        for term in query_tokens:
            if term not in self.df:
                continue
            f = doc_tokens.count(term)
            df = self.df[term]
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))  # BM25 idf
            denom = f + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl))
            score += idf * (f * (self.k1 + 1)) / denom
        return score

    def query(self, query, top_n=5):
        """
        Return top_n documents ranked by BM25 score
        """
        query_tokens = self.preprocess(query)
        scores = []
        for i, doc_tokens in enumerate(self.docs_tokens):
            score = self.bm25_score(query_tokens, doc_tokens, self.doc_lens[i])
            scores.append((i, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]

if __name__ == "__main__":
    # Example usage
    docs = [
        "The quick brown fox jumps over the lazy dog",
        "The fox",
        "The dog",
        "Quick brown foxes are fast"
    ]
    ir = ProbabilisticIR()
    ir.fit(docs)
    results = ir.query("quick fox")
    print("Top results:")
    for idx, score in results:
        print(f"Doc {idx}: {docs[idx]} → score {score:.3f}")
