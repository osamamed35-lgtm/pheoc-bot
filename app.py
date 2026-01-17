import os
import json
import numpy as np
import faiss
import requests
import streamlit as st

# Ensure we are in the script's directory so relative paths work
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ---------- CONFIG ----------
INDEX_PATH = "pheoc_faiss.index"
META_PATH = "pheoc_metadata.jsonl"

# Google Gemini Configuration
import google.generativeai as genai

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
EMBED_MODEL = "models/text-embedding-004"
GEN_MODEL = "models/gemini-flash-latest"

if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

TOP_K_DEFAULT = 5
TOP_K_MAX = 10
HYBRID_ALPHA = 0.7  # weight for semantic score in hybrid mode
# ----------------------------

st.set_page_config(page_title="PHEOC Reference Bot", layout="wide")

st.title("🧭 PHEOC Reference Bot")
st.caption(
    "WHO-aligned reference bot for PHEOC operations. "
    "Answers are grounded in your curated PHEOC knowledge base."
)

# ---------- EMBEDDING & INDEX HELPERS ----------

def embed_with_google(text: str) -> np.ndarray:
    text = text.strip()
    if not text:
        raise ValueError("Empty text passed to embedding function")
    
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY not set.")

    try:
        result = genai.embed_content(
            model=EMBED_MODEL,
            content=text,
            task_type="retrieval_query" # Optimized for query
        )
        vec = np.array(result['embedding'], dtype="float32").reshape(1, -1)
        faiss.normalize_L2(vec)
        return vec
    except Exception as e:
        raise RuntimeError(f"Google embedding error: {e}")


@st.cache_resource
def load_faiss_and_metadata():
    try:
        index = faiss.read_index(INDEX_PATH)
    except Exception as e:
        st.error(
            f"Could not load FAISS index from `{INDEX_PATH}`.\nError: {e}"
        )
        return None, []

    metadata = []
    try:
        with open(META_PATH, "r", encoding="utf-8") as f:
            for line in f:
                metadata.append(json.loads(line))
    except Exception as e:
        st.error(f"Could not load metadata from `{META_PATH}`.\nError: {e}")
        return index, []

    return index, metadata


# ---------- LEXICAL / HYBRID SEARCH HELPERS ----------

def lexical_score_row(row, query_tokens):
    """Simple keyword scorer over section_title + raw_text + keywords."""
    text = " ".join([
        (row.get("section_title") or ""),
        (row.get("raw_text") or ""),
        (row.get("keywords") or ""),
    ]).lower()

    score = 0
    for tok in query_tokens:
        if tok in text:
            score += 1
    return score


def retrieve_semantic(query: str, domain_filter: str | None, top_k: int = 5):
    """Pure semantic search (FAISS + Google embeddings)."""
    index, meta = load_faiss_and_metadata()
    if index is None or not meta:
        return []

    try:
        q_vec = embed_with_google(query)
    except Exception as e:
        st.error(f"Error embedding query: {e}")
        return []

    k_search = min(len(meta), max(top_k * 3, top_k))
    distances, indices = index.search(q_vec, k_search)
    distances, indices = distances[0], indices[0]

    results = []
    for dist, idx in zip(distances, indices):
        if idx < 0 or idx >= len(meta):
            continue
        row = meta[idx]

        domain_val = (row.get("domain") or "").strip()
        if domain_filter and domain_filter != "All":
            if not domain_val.startswith(domain_filter):
                continue

        sem_score = float(1.0 - dist)
        results.append((sem_score, row))

    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_k]


def retrieve_hybrid(query: str, domain_filter: str | None, top_k: int = 5, alpha: float = HYBRID_ALPHA):
    """
    Hybrid search:
      - semantic similarity via FAISS
      - lexical keyword score over fields
      - combined_score = alpha * semantic + (1 - alpha) * normalized_lexical
    """
    index, meta = load_faiss_and_metadata()
    if index is None or not meta:
        return []

    try:
        q_vec = embed_with_google(query)
    except Exception as e:
        st.error(f"Error embedding query: {e}")
        return []

    k_search = min(len(meta), max(top_k * 5, top_k))
    distances, indices = index.search(q_vec, k_search)
    distances, indices = distances[0], indices[0]

    query_tokens = [t.lower() for t in query.split() if t.strip()]
    raw_results = []

    for dist, idx in zip(distances, indices):
        if idx < 0 or idx >= len(meta):
            continue
        row = meta[idx]

        domain_val = (row.get("domain") or "").strip()
        if domain_filter and domain_filter != "All":
            if not domain_val.startswith(domain_filter):
                continue

        sem_score = float(1.0 - dist)
        lex_score = lexical_score_row(row, query_tokens)
        raw_results.append((sem_score, lex_score, row))

    if not raw_results:
        return []

    # Normalize lexical scores
    max_lex = max(r[1] for r in raw_results) or 1.0
    combined_results = []
    for sem_score, lex_score, row in raw_results:
        lex_norm = lex_score / max_lex
        combined = alpha * sem_score + (1.0 - alpha) * lex_norm
        combined_results.append((combined, sem_score, lex_score, row))

    combined_results.sort(key=lambda x: x[0], reverse=True)
    return [(c[0], c[3]) for c in combined_results[:top_k]]


def semantic_search(query: str, domain_filter: str | None, top_k: int = 5, use_hybrid: bool = True):
    """Wrapper to choose between pure semantic vs hybrid search (hybrid default)."""
    if use_hybrid:
        return retrieve_hybrid(query, domain_filter, top_k=top_k)
    else:
        return retrieve_semantic(query, domain_filter, top_k=top_k)


# ---------- LLM SUMMARIZER (RAG WITH CITATIONS) ----------

def generate_llm_answer(question: str, results: list, chat_history: list = []):
    """
    Use Google Gemini to generate a grounded answer from retrieved chunks.
    Expects results as list of (score, row).
    Returns a string with citations like [D2_002].
    """
    if not results:
        return "I could not retrieve any relevant references for this question from your documents."

    if not GOOGLE_API_KEY:
        # Fallback: no API key
        return "LLM summarizer is not configured (GOOGLE_API_KEY). Please set it to see answers."

    # Build Context from Results
    context_chunks = []
    for score, row in results:
        cid = row.get("id")
        src = row.get("source_document")
        pages = row.get("page_range")
        raw_text = row.get("raw_text")
        context_chunks.append(
            f"Reference [{cid}] (Source: {src}, pages {pages}):\n{raw_text}"
        )

    context_text = "\n\n".join(context_chunks)
    
    # Build Chat History Context (Last 3 turns)
    history_text = ""
    if chat_history:
        history_text = "Recent Conversation:\n"
        # Get last 3 pairs (6 messages)
        recent = chat_history[-6:] 
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            history_text += f"{role}: {msg['content']}\n"
        history_text += "\n"

    prompt = f"""
You are an expert Senior Consultant for Public Health Emergency Operations Centres (PHEOC).
Your goal is to explain concepts clearly, professionally, and naturally, using ONLY the trusted documents provided below.

INSTRUCTIONS:
1. **Be Conversational & Professional:** Do not just list facts. Weave the answer into a coherent narrative.
2. **Context Matters:** Look at the Recent Conversation history to understand what "it" or "they" refers to.
3. **Strict Grounding:** Use ONLY the provided 'Reference Documents'. Do NOT use outside knowledge. If the answer isn't there, admit it gracefully.
4. **Citing Sources:** Mention the source document name naturally (e.g., "According to the Emergency Response Framework..."). Do **NOT** use the [ID_NUM] format in your final answer. The IDs are for your internal reference only.
5. **Format:** Use bullet points if listing items, and use bold text for key terms.

{history_text}
Reference Documents:
{context_text}

Current Question:
{question}

Answer:
"""

    try:
        model = genai.GenerativeModel(GEN_MODEL)
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error from Google Gemini API: {e}"


# ---------- UI: CHAT-STYLE ----------

# Allow running even if index/metadata is missing (first run or reset)
index, metadata = load_faiss_and_metadata()
if index is None:
    # Initialize empty index if not found
    index = faiss.IndexFlatL2(768) # Dimension for text-embedding-004 is 768
if metadata is None:
    metadata = []

# Hardcoded defaults for cleaner UI
domain_choice = "All"
top_n = TOP_K_DEFAULT
use_hybrid = True
show_sources = False

# Sidebar: minimal, focused on Knowledge Manager
with st.sidebar:
    if GOOGLE_API_KEY:
        st.success("✅ System Online (Gemini)")
    else:
        st.warning("⚠️ System Offline (No API Key)")

    st.markdown("---")
    st.subheader("📚 Knowledge Base")
    st.caption("Upload trusted documents to power the bot.")
    
    # File Uploader
    uploaded_files = st.file_uploader(
        "Upload new documents (PDF, Excel)", 
        type=["pdf", "xlsx", "xls"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if st.button("Process & Ingest Files"):
            import ingest_docs
            import tempfile
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            new_chunks = []
            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing {uploaded_file.name}...")
                
                # Save to temp
                with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                
                # Parse
                chunks = ingest_docs.ingest_file(tmp_path)
                new_chunks.extend(chunks)
                
                # Cleanup
                os.remove(tmp_path)
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            if new_chunks:
                status_text.text(f"Updating Knowledge Base with {len(new_chunks)} new chunks...")
                msg = ingest_docs.update_knowledge_base(new_chunks)
                st.success(msg)
                st.cache_resource.clear() # Reload FAISS
            else:
                st.warning("No extractable text found in uploaded files.")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Chat input (like our conversation)
user_question = st.chat_input("Ask a PHEOC-related question...")

if user_question:
    # --- Retrieval ---
    results = semantic_search(
        user_question,
        domain_filter=domain_choice if domain_choice != "All" else None,
        top_k=top_n,
        use_hybrid=use_hybrid,
    )

    # --- LLM Answer (or fallback) ---
    answer = generate_llm_answer(user_question, results, st.session_state.chat_history)

    # Save to history
    st.session_state.chat_history.append(
        {"role": "user", "content": user_question, "results": results}
    )
    st.session_state.chat_history.append(
        {"role": "assistant", "content": answer, "results": results}
    )

# Render chat history
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.markdown(msg["content"])

            # Optional: show sources for this answer
            if show_sources and msg.get("results"):
                with st.expander("Show sources used for this answer"):
                    for score, row in msg["results"]:
                        cid = row.get("id")
                        domain_val = row.get("domain")
                        title_val = row.get("section_title")
                        src_doc = row.get("source_document")
                        pages = row.get("page_range")
                        raw_text = row.get("raw_text")

                        st.markdown(
                            f"**ID:** `{cid}`  \n"
                            f"**Domain:** {domain_val}  \n"
                            f"**Section title:** {title_val}  \n"
                            f"**Source:** {src_doc} (pages {pages})"
                        )
                        st.write(raw_text)
                        st.markdown("---")