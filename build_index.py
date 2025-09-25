from config import SCRIPTS_DIR, FAISS_PATH, META_PATH, TEXT_PATH, EMBEDDING_MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from pathlib import Path
import re

def read_scripts():
    paths = sorted(SCRIPTS_DIR.glob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"No .txt files found in {SCRIPTS_DIR}. Add script1.txt and script2.txt.")
    texts = []
    meta = []
    for p in paths:
        text = p.read_text(encoding="utf-8", errors="ignore")
        # Normalize whitespace a bit
        text = re.sub(r"\r\n?", "\n", text)
        # Chunk
        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            chunk = text[start:end]
            if chunk.strip():
                texts.append(chunk)
                meta.append({"source": p.name, "start": start, "end": end})
            start = end - CHUNK_OVERLAP
            if start < 0: start = 0
            if end == len(text): break
    return texts, meta

def main():
    print("Loading scripts and creating chunks…")
    texts, meta = read_scripts()
    print(f"Total chunks: {len(texts)}")

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)          # cosine via normalized vectors
    index.add(embeddings)

    print(f"Writing FAISS index to {FAISS_PATH}")
    faiss.write_index(index, str(FAISS_PATH))

    print(f"Saving metadata and texts to {META_PATH}, {TEXT_PATH}")
    np.save(META_PATH, np.array(meta, dtype=object), allow_pickle=True)
    np.save(TEXT_PATH, np.array(texts, dtype=object), allow_pickle=True)

    print("Done.")

if __name__ == "__main__":
    Path(SCRIPTS_DIR).mkdir(parents=True, exist_ok=True)
    print('as')
    main()
