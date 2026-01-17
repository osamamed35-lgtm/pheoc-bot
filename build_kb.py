import os
import glob
import ingest_docs

# Ensure we are in the script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

DOCS_DIR = "documents"

def build_kb():
    print(f"🔍 Scanning '{DOCS_DIR}/' for PDF and Excel files...")
    
    # gather files
    files = []
    files.extend(glob.glob(os.path.join(DOCS_DIR, "*.pdf")))
    files.extend(glob.glob(os.path.join(DOCS_DIR, "*.xlsx")))
    files.extend(glob.glob(os.path.join(DOCS_DIR, "*.xls")))
    
    if not files:
        print(f"⚠️  No files found in '{DOCS_DIR}/'.")
        print("Please put your trusted PDF/Excel files there and re-run this script.")
        return

    print(f"Found {len(files)} files. Starting processing...")
    
    all_chunks = []
    
    for i, fpath in enumerate(files):
        print(f"[{i+1}/{len(files)}] Processing: {os.path.basename(fpath)}")
        chunks = ingest_docs.ingest_file(fpath)
        if chunks:
            all_chunks.extend(chunks)
        else:
            print(f"   ⚠️  No text extracted from {os.path.basename(fpath)}")

    if not all_chunks:
        print("❌ No valid chunks generated. Knowledge base not updated.")
        return

    print(f"🧠 Extracted {len(all_chunks)} total text chunks.")
    print("💾 Updating Knowledge Base (Generating Embeddings)...")
    
    # This calls the existing shared function that embeds + saves to JSONL/FAISS
    msg = ingest_docs.update_knowledge_base(all_chunks)
    print(msg)
    print("\n✅ Build Complete! You can now deploy this folder.")
    print("   (The 'pheoc_faiss.index' and 'pheoc_metadata.jsonl' now contain your data).")

if __name__ == "__main__":
    if not os.getenv("GOOGLE_API_KEY"):
        print("❌ Error: GOOGLE_API_KEY is not set.")
        print("Run: export GOOGLE_API_KEY='your_key' && python build_kb.py")
    else:
        build_kb()
