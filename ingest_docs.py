import os
import json
import pandas as pd
import pypdf
import numpy as np
import faiss
import requests
import re
from datetime import datetime

# Ensure we are in the script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import google.generativeai as genai
import time

# Ensure we are in the script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# CONFIG
JSONL_PATH = "pheoc_kb.jsonl"
INDEX_PATH = "pheoc_faiss.index"
META_PATH = "pheoc_metadata.jsonl"
EMBED_MODEL = "models/text-embedding-004"

# Set up Google GenAI
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

def embed_text(text):
    """Call Google GenAI embed API."""
    if not GOOGLE_API_KEY:
        print("Error: GOOGLE_API_KEY not set.")
        return None
        
    try:
        # Google's embedding model
        result = genai.embed_content(
            model=EMBED_MODEL,
            content=text,
            task_type="retrieval_document"
        )
        vec = result['embedding']
        return np.array(vec, dtype="float32")
    except Exception as e:
        print(f"Embedding error: {e}")
        time.sleep(1) # Rate limit backoff
        return None

def parse_pdf(filepath):
    """Extract text from PDF pages."""
    docs = []
    try:
        reader = pypdf.PdfReader(filepath)
        filename = os.path.basename(filepath)
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if not text or len(text) < 50: continue # Skip empty pages
            
            # Simple chunking by paragraph could go here, but page-level is a safe start for PDFs
            docs.append({
                "id": f"UPLOAD_{filename}_{i+1}",
                "embedding_text": text.strip(),
                "raw_text": text.strip(),
                "domain": "Uploaded Documents",
                "subdomain": "User Upload",
                "content_type": "PDF Page",
                "section_title": f"Page {i+1}",
                "source_document": filename,
                "page_range": str(i+1),
                "keywords": "user upload",
                "role": "General",
                "emergency_phase": "All",
                "hazard_scope": "All-hazards",
                "status": "New"
            })
    except Exception as e:
        print(f"Error parsing PDF {filepath}: {e}")
    return docs

def parse_excel(filepath):
    """Extract from Excel - expects simple textual content or treats rows as records."""
    docs = []
    try:
        filename = os.path.basename(filepath)
        # Read all sheets, treat all strings as content
        xls = pd.read_excel(filepath, sheet_name=None, dtype=str)
        for sheet_name, df in xls.items():
            df = df.fillna("")
            for idx, row in df.iterrows():
                # Concatenate all content in the row
                content = " ".join(row.values)
                if len(content) < 20: continue
                
                docs.append({
                    "id": f"UPLOAD_{filename}_{sheet_name}_{idx}",
                    "embedding_text": content,
                    "raw_text": content,
                    "domain": "Uploaded Documents",
                    "subdomain": sheet_name,
                    "content_type": "Excel Row",
                    "section_title": f"Row {idx+1}",
                    "source_document": filename,
                    "page_range": sheet_name,
                    "keywords": "user upload",
                    "role": "General",
                    "emergency_phase": "All",
                    "hazard_scope": "All-hazards",
                    "status": "New"
                })
    except Exception as e:
        print(f"Error parsing Excel {filepath}: {e}")
    return docs

def ingest_file(filepath):
    """Route file to parser and return chunks."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        return parse_pdf(filepath)
    elif ext in [".xlsx", ".xls"]:
        return parse_excel(filepath)
    return []

def update_knowledge_base(new_rows):
    """Append new rows to JSONL and rebuild/update FAISS."""
    if not new_rows:
        return "No valid content found in file."
    
    # 1. Append to JSONL
    print(f"Appending {len(new_rows)} rows to {JSONL_PATH}...")
    with open(JSONL_PATH, "a", encoding="utf-8") as f:
        for row in new_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            
    # 2. Rebuild Mode (Safest for small local implementation)
    # We could incrementally add, but we need to reload everything to sync metadata list anyway
    
    # Load ALL rows (old + new)
    all_rows = []
    if os.path.exists(JSONL_PATH):
        with open(JSONL_PATH, "r", encoding="utf-8") as f:
            for line in f:
                all_rows.append(json.loads(line))
                
    if not all_rows: return "Knowledge base is empty."
    
    # Embeddings
    embeddings = []
    valid_metadata = []
    
    # Only re-embed if we don't have a cache? 
    # For now, to be safe and simple: re-calculate or check if we can skip?
    # Optimization: We assume this script runs rarely. But re-embedding 1000s of lines is slow.
    # Hack: We will just embed the NEW ones and Append to the existing index if possible,
    # BUT `app.py` loads `pheoc_metadata.jsonl`. We need to regenerate that.
    
    # Better approach for this user script:
    # 1. Load existing index and metadata.
    # 2. Embed ONLY new rows.
    # 3. Add to index.
    # 4. Save index.
    # 5. Append new metadata to `pheoc_metadata.jsonl`.
    
    # Let's try to load existing first
    try:
        index = faiss.read_index(INDEX_PATH)
        # Load existing metadata count to ensure alignment? 
        # FAISS index size must equal metadata length.
    except:
        index = None

    new_embeddings = []
    new_meta_to_save = []
    
    print("Embedding new content...")
    for row in new_rows:
        emb = embed_text(row["embedding_text"])
        if emb is not None:
            new_embeddings.append(emb)
            new_meta_to_save.append(row)
            
    if not new_embeddings:
        return "Failed to generate embeddings for new content."
        
    matrix = np.vstack(new_embeddings)
    faiss.normalize_L2(matrix)
    
    # Initialize index if strictly new
    if index is None:
        dim = matrix.shape[1]
        index = faiss.IndexFlatL2(dim)
        
    index.add(matrix)
    
    # Save Index
    faiss.write_index(index, INDEX_PATH)
    
    # Append Metadata
    with open(META_PATH, "a", encoding="utf-8") as f:
        for m in new_meta_to_save:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
            
    return f"Successfully ingested {len(new_meta_to_save)} chunks."
