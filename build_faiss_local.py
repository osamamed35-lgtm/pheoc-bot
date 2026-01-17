import json
import numpy as np
import faiss
import requests
import os

# Ensure we are in the script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

JSONL_PATH = "pheoc_kb.jsonl"
INDEX_PATH = "pheoc_faiss.index"
META_PATH = "pheoc_metadata.jsonl"

MODEL = "nomic-embed-text"
OLLAMA_URL = "http://localhost:11434/api/embed"


def embed_text(text):
    """Call Ollama embed API and return a 1D float32 numpy array."""
    resp = requests.post(OLLAMA_URL, json={"model": MODEL, "input": text})
    if resp.status_code != 200:
        print("❌ Ollama error:")
        print("Status:", resp.status_code)
        print("Body:", resp.text)
        raise RuntimeError(f"Ollama returned status {resp.status_code}")

    data = resp.json()

    # Ollama usually returns: {"embeddings": [[...]]}
    embs = data.get("embeddings") or data.get("embedding")
    if not embs:
        print("❌ Unexpected Ollama response (no embeddings):", data)
        raise RuntimeError("No embeddings in Ollama response")

    # Handle either [[...]] or [...] structure
    first = embs[0] if isinstance(embs[0], list) else embs
    return np.array(first, dtype="float32")


def main():
    print("Loading knowledge base...")
    rows = []
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    print(f"Total rows: {len(rows)}")

    # Get embedding dim from first row
    print("Getting embedding dimension from first row...")
    dim = len(embed_text(rows[0]["embedding_text"]))
    print("Embedding dimension:", dim)

    index = faiss.IndexFlatL2(dim)
    embeddings = []
    metadata = []

    print("Embedding all rows...")
    for i, r in enumerate(rows):
        text = r.get("embedding_text", "")
        try:
            emb = embed_text(text)
        except Exception as e:
            print(f"❌ Error embedding row {i} (ID={r.get('id')}): {e}")
            print("   Skipping this row.\n")
            continue

        embeddings.append(emb)
        metadata.append(r)

        if (i + 1) % 10 == 0:
            print(f"  Embedded {i+1} / {len(rows)}")

    if not embeddings:
        print("❌ No embeddings created. Exiting.")
        return

    print("Building FAISS index...")
    matrix = np.vstack(embeddings)
    faiss.normalize_L2(matrix)
    index.add(matrix)

    print(f"Saving FAISS index to {INDEX_PATH}...")
    faiss.write_index(index, INDEX_PATH)

    print(f"Saving metadata to {META_PATH}...")
    with open(META_PATH, "w", encoding="utf-8") as f:
        for m in metadata:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print("\n✅ DONE — Local FAISS index is ready!")
    print(f"   Vectors stored: {len(embeddings)}")


if __name__ == "__main__":
    main()