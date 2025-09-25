from config import FAISS_PATH, META_PATH, TEXT_PATH, EMBEDDING_MODEL_NAME, TOP_K
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

class Retriever:
    def __init__(self):
        self.index = faiss.read_index(str(FAISS_PATH))
        self.meta = np.load(META_PATH, allow_pickle=True)
        self.texts = np.load(TEXT_PATH, allow_pickle=True)
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    def search(self, query: str, k: int = None):
        if k is None:
            k = TOP_K
        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        scores, idxs = self.index.search(q_emb, k)
        idxs = idxs[0]
        scores = scores[0]
        results = []
        for i, s in zip(idxs, scores):
            if i == -1: 
                continue
            results.append({
                "score": float(s),
                "text": str(self.texts[i]),
                "meta": dict(self.meta[i]),
            })
        return results
