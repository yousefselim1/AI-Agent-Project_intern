# embeddings_index.py
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from typing import List
from src.settings import EMBEDDING_MODEL, FAISS_K

class EmbeddingIndex:

    
    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []

    def build(self, chunks: List[str]):
        self.chunks = chunks
        vectors = self.model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(vectors)
        return True

    def retrieve(self, query: str, k:int=FAISS_K):
        qv = self.model.encode([query], convert_to_numpy=True)
        distances, idx = self.index.search(qv, k)
        return [(self.chunks[i], float(distances[0][j])) for j,i in enumerate(idx[0])]

# if __name__ == "__main__":
    # quick smoke test
    # e = EmbeddingIndex()
    # chunks = ["This is a test sentence about passive voice.", "Another text piece about nouns."]
    # e.build(chunks)
    # print(e.retrieve("passive voice", k=2))
