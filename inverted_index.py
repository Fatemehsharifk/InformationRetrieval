#!/usr/bin/env python3
import os, math
from collections import defaultdict
import PyPDF2
import spacy
from graphviz import Digraph

# -------------------------------
# بارگذاری مدل spaCy
# -------------------------------
nlp = spacy.load("en_core_web_sm")

# -------------------------------
# کلاس خواندن PDF
# -------------------------------
class PDFReader:
    @staticmethod
    def extract_text(pdf_path: str) -> str:
        text = ''
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    text += t + ' '
        return text

# -------------------------------
# پردازش متن
# -------------------------------
class TextProcessor:
    @staticmethod
    def tokenize(text: str):
        return nlp(text)

    @staticmethod
    def lemmatize(doc):
        return [token.lemma_.lower() for token in doc if token.is_alpha and not token.is_stop]

# -------------------------------
# ایندکس معکوس و TF-IDF
# -------------------------------
class InvertedIndex:
    def __init__(self):
        self.inverted = defaultdict(lambda: defaultdict(int))
        self.tfidf = {}

    def build(self, docs: dict):
        total_docs = len(docs)
        for doc_id, text in docs.items():
            doc = TextProcessor.tokenize(text)
            lemmas = TextProcessor.lemmatize(doc)
            for lemma in lemmas:
                self.inverted[lemma][doc_id] += 1

        # محاسبه TF-IDF
        for term, tf_dict in self.inverted.items():
            df = len(tf_dict)
            idf = math.log((total_docs + 1) / (df + 1)) + 1
            self.tfidf[term] = {}
            for doc_id, tf in tf_dict.items():
                self.tfidf[term][doc_id] = tf * idf
        return self.inverted, self.tfidf

# -------------------------------
# گره B-Tree
# -------------------------------
class BTreeNode:
    def __init__(self, t, leaf=False):
        self.t = t
        self.keys = []       # کلیدها
        self.values = []     # مقدار مربوط به هر کلید
        self.children = []   # فرزندان
        self.leaf = leaf

# -------------------------------
# کلاس B-Tree
# -------------------------------
class BTree:
    def __init__(self, t=4):
        self.root = BTreeNode(t, leaf=True)
        self.t = t

    def search(self, key, node=None):
        if node is None:
            node = self.root
        i = 0
        while i < len(node.keys) and key > node.keys[i]:
            i += 1
        if i < len(node.keys) and key == node.keys[i]:
            return node.values[i]
        if node.leaf:
            return None
        return self.search(key, node.children[i])

    def insert(self, key, doc_ids, tfidf_val=None):
        value = {"docs": doc_ids, "tfidf": tfidf_val if tfidf_val else {}}
        root = self.root
        if len(root.keys) == (2 * self.t - 1):
            new_root = BTreeNode(self.t, leaf=False)
            new_root.children.append(root)
            self._split_child(new_root, 0)
            self.root = new_root
        self._insert_nonfull(self.root, key, value)

    def _insert_nonfull(self, node, key, value):
        if node.leaf:
            i = len(node.keys) - 1
            while i >= 0 and key < node.keys[i]:
                i -= 1
            if i >= 0 and node.keys[i] == key:
                node.values[i]["docs"].extend(value["docs"])
                node.values[i]["tfidf"].update(value["tfidf"])
                return
            node.keys.insert(i+1, key)
            node.values.insert(i+1, value)
        else:
            i = len(node.keys) - 1
            while i >= 0 and key < node.keys[i]:
                i -= 1
            child_index = i + 1
            child = node.children[child_index]
            if len(child.keys) == (2 * self.t - 1):
                self._split_child(node, child_index)
                if key > node.keys[child_index]:
                    child_index += 1
            self._insert_nonfull(node.children[child_index], key, value)

    def _split_child(self, parent, index):
        t = self.t
        node = parent.children[index]
        new_node = BTreeNode(t, leaf=node.leaf)

        mid = t - 1
        mid_key = node.keys[mid]
        mid_val = node.values[mid]

        # تقسیم کلیدها و مقادیر
        new_node.keys = node.keys[mid+1:]
        new_node.values = node.values[mid+1:]
        node.keys = node.keys[:mid]
        node.values = node.values[:mid]

        # تقسیم فرزندان اگر داخلی بود
        if not node.leaf:
            new_node.children = node.children[mid+1:]
            node.children = node.children[:mid+1]

        # درج کلید و مقدار میانی در والد
        parent.keys.insert(index, mid_key)
        parent.values.insert(index, mid_val)
        parent.children.insert(index+1, new_node)

    # نمایش B-Tree
    def visualize(self, out_file="btree_visual"):
        dot = Digraph(comment="B-Tree")
        dot.attr(size="40,40")
        dot.attr(nodesep="0.6")
        dot.attr(ranksep="1")
        dot.attr(fontsize="10")
        self._add_nodes(dot, self.root, "root")
        dot.render(out_file, format="svg", cleanup=True)
        print(f"B-Tree visualization saved to {out_file}.svg")

    def _add_nodes(self, dot, node, name):
        label = "|".join([str(k) for k in node.keys])
        dot.node(name, label, shape="box", style="filled", color="lightblue")
        if not node.leaf:
            for i, child in enumerate(node.children):
                child_name = f"{name}_{i}"
                dot.edge(name, child_name)
                self._add_nodes(dot, child, child_name)

# -------------------------------
# اجرای اصلی
# -------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="*", help="input pdf files")
    args = parser.parse_args()

    if not args.files:
        print("Error: no files provided.")
        return

    # خواندن فایل‌ها
    docs = {i: PDFReader.extract_text(f) for i, f in enumerate(args.files, 1)}

    # ساخت ایندکس
    index = InvertedIndex()
    inverted, tfidf = index.build(docs)

    # ساخت B-Tree
    btree = BTree(t=4)  # درجه درخت
    for term, doc_ids in inverted.items():
        btree.insert(term, list(doc_ids.keys()), tfidf_val=tfidf[term])

    print(f"\nIndexed {len(inverted)} terms")

    # رابط متنی
    while True:
        print("\nOptions:")
        print("1. Search a word")
        print("2. Add a token")
        print("3. Display B-Tree")
        print("4. Exit")
        choice = input("Enter choice: ")
        if choice == "1":
            word = input("Enter word to search: ").lower()
            result = btree.search(word)
            if result:
                print(f"Found in documents: {result['docs']}")
                print(f"TF-IDF values: {result['tfidf']}")
            else:
                print("Word not found.")
        elif choice == "2":
            word = input("Enter word to add: ").lower()
            doc_id = int(input("Enter document id to associate: "))
            if doc_id not in docs:
                print("Error: document id does not exist.")
            else:
                btree.insert(word, [doc_id])
                print("Token added.")
        elif choice == "3":
            btree.visualize()
        elif choice == "4":
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
