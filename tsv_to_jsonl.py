"""
universal_to_jsonl.py

Convert TSV/CSV/XLSX to JSONL for PHEOC knowledge base.
"""

import pandas as pd
import json
import os

INPUT_PATH = "EOC.xlsx"       # <-- PUT YOUR FILE HERE
OUTPUT_PATH = "pheoc_kb.jsonl"


def load_file(path):
    ext = os.path.splitext(path)[1].lower()

    if ext == ".tsv":
        print("Loading TSV file...")
        return pd.read_csv(path, sep="\t", dtype=str).fillna("")

    elif ext == ".csv":
        print("Loading CSV file...")
        return pd.read_csv(path, dtype=str).fillna("")

    elif ext == ".xlsx":
        print("Loading Excel (XLSX) file...")
        return pd.read_excel(path, dtype=str).fillna("")

    else:
        raise ValueError(f"Unsupported file type: {ext}")


def build_embedding_text(section_title, raw_text):
    section_title = (section_title or "").strip()
    raw_text = (raw_text or "").strip()

    if section_title:
        return f"{section_title}. {raw_text}"
    return raw_text


def main():
    df = load_file(INPUT_PATH)
    print(f"Loaded {len(df)} rows")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f_out:
        for _, row in df.iterrows():

            obj = {
                "id": row.get("ID", ""),
                "embedding_text": build_embedding_text(
                    row.get("Section_Title", ""),
                    row.get("Raw_Text", "")
                ),
                "raw_text": row.get("Raw_Text", ""),
                "domain": row.get("Domain", ""),
                "subdomain": row.get("Subdomain", ""),
                "content_type": row.get("Content_Type", ""),
                "section_title": row.get("Section_Title", ""),
                "source_document": row.get("Source_Document", ""),
                "page_range": row.get("Page_Range", ""),
                "keywords": row.get("Keywords", ""),
                "role": row.get("Role", ""),
                "emergency_phase": row.get("Emergency_Phase", ""),
                "hazard_scope": row.get("Hazard_Scope", ""),
                "status": row.get("Status", ""),
            }

            f_out.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"Done. JSONL created: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()