import os
import json
import requests

# ---------- CONFIG ----------
# ✅ Correct: read from environment variable "XAI_API_KEY"
XAI_API_KEY = os.getenv("XAI_API_KEY")

BASE_URL = "https://api.x.ai"
EMBEDDINGS_ENDPOINT = "/v1/embeddings"

# We'll adjust the model later if needed
EMBEDDING_MODEL = "grok-3-mini"

JSONL_PATH = "pheoc_kb.jsonl"
N_TEST_ROWS = 3
# ----------------------------


def load_first_n_texts(path, n=3):
    """Load the first n embedding_text fields from the JSONL file."""
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if len(texts) >= n:
                break
            obj = json.loads(line)
            texts.append(obj["embedding_text"])
    return texts


def create_embeddings_xai(texts):
    """Call xAI / Grok embeddings endpoint for a list of texts."""
    # ✅ Generic message now, no hard-coded key
    if not XAI_API_KEY:
        raise ValueError("XAI_API_KEY is not set. Run: export XAI_API_KEY='YOUR_KEY_HERE'")

    url = f"{BASE_URL}{EMBEDDINGS_ENDPOINT}"
    headers = {
        "Authorization": f"Bearer {XAI_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": EMBEDDING_MODEL,
        "input": texts,
    }

    resp = requests.post(url, headers=headers, json=payload)
    if resp.status_code != 200:
        print("❌ Error from xAI API:")
        print("Status:", resp.status_code)
        print("Body:", resp.text)
        raise SystemExit

    data = resp.json()
    embeddings = [item["embedding"] for item in data.get("data", [])]
    return embeddings


def main():
    print("DEBUG: XAI_API_KEY set? ->", bool(XAI_API_KEY))

    print(f"Loading first {N_TEST_ROWS} texts from {JSONL_PATH} ...")
    texts = load_first_n_texts(JSONL_PATH, N_TEST_ROWS)

    for i, t in enumerate(texts):
        print(f"\nTEXT {i+1} (preview):\n{t[:200]}{'...' if len(t) > 200 else ''}")

    print("\nRequesting embeddings from xAI / Grok...")
    embeddings = create_embeddings_xai(texts)

    for i, emb in enumerate(embeddings):
        print(f"\nEmbedding {i+1}:")
        print("  Length:", len(emb))
        print("  First 5 numbers:", emb[:5])

    print("\n✅ Grok embeddings test complete.")


if __name__ == "__main__":
    main()