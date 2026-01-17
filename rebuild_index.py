import os
import json
import numpy as np
import faiss
import google.generativeai as genai
import time

# Ensure we are in the script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# CONFIG
INDEX_PATH = "pheoc_faiss.index"
META_PATH = "pheoc_metadata.jsonl"
EMBED_MODEL = "models/text-embedding-004"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

def rebuild_index():
    if not GOOGLE_API_KEY:
        print("Error: GOOGLE_API_KEY environment variable not set.")
        print("Please export GOOGLE_API_KEY='your_key_here' and try again.")
        return

    genai.configure(api_key=GOOGLE_API_KEY)
    
    if not os.path.exists(META_PATH):
        print(f"Error: Metadata file {META_PATH} not found.")
        return

    print(f"Reading metadata from {META_PATH}...")
    metadata = []
    with open(META_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                metadata.append(json.loads(line))
    
    if not metadata:
        print("No records found in metadata.")
        return

    print(f"Found {len(metadata)} records. Starting re-embedding with Google Gemini...")
    
    embeddings = []
    
    # Process in batches to be nice to the API, though simple loop is fine for <1000 items
    for i, row in enumerate(metadata):
        text = row.get("embedding_text", "")
        if not text:
            # Fallback
            text = row.get("raw_text", "")
            
        try:
            # Add small delay to avoid hitting rate limits instantly
            time.sleep(0.1) 
            
            result = genai.embed_content(
                model=EMBED_MODEL,
                content=text,
                task_type="retrieval_document"
            )
            vec = result['embedding']
            embeddings.append(vec)
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(metadata)}...")
                
        except Exception as e:
            print(f"Error embedding item {i} (ID: {row.get('id')}): {e}")
            # Depending on strictness, we might want to stop or continue. 
            # For now, let's append a zero-vector or stop? 
            # Let's stop to avoid index misalignment.
            print("Aborting rebuild to prevent index mismatch.")
            return

    # Convert to matrix
    matrix = np.array(embeddings, dtype="float32")
    
    # Normalize L2 (FAISS uses Euclidean, but for cosine similarity we normalize items)
    faiss.normalize_L2(matrix)
    
    # Build Index
    d = matrix.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(matrix)
    
    print(f"Building index with dimension {d}...")
    faiss.write_index(index, INDEX_PATH)
    print(f"Success! Saved new index to {INDEX_PATH} with {index.ntotal} vectors.")

if __name__ == "__main__":
    rebuild_index()
