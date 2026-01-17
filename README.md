# 🧭 PHEOC Reference Bot

A RAG-based (Retrieval-Augmented Generation) chatbot designed for Public Health Emergency Operations Centres (PHEOC). This bot answers questions grounded strictly in your provided reference documents (PDFs, Excel).

## 🚀 Features

*   **Google Gemini Powered**: Uses `gemini-1.5-flash` (or compatible) for high-quality, fast answers.
*   **Persistent Knowledge Base**: Documents are indexed locally using FAISS. No need to re-upload files on restart.
*   **Conversational Memory**: Remembers context from previous questions for a natural chat flow.
*   **Strict Grounding**: Answers are based *only* on your provided documents to prevent hallucinations.
*   **Source Citations**: Clearly states which document the information came from.

## 🛠️ Setup

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/osamamed35-lgtm/pheoc-bot.git
    cd pheoc-bot
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Get a Google API Key**:
    *   Get a key from [Google AI Studio](https://aistudio.google.com/app/apikey).

## 🏃‍♂️ Usage

1.  **Run the application**:
    ```bash
    export GOOGLE_API_KEY="your_actual_key_here"
    streamlit run app.py
    ```

2.  **Chat**: Open the URL provided (usually `http://localhost:8501`) and start asking questions!

## 📚 Managing Knowledge

### Option A: Upload via UI (Temporary)
You can upload PDF or Excel files directly in the sidebar "Knowledge Manager". These will be added to the index immediately.

### Option B: "Bake in" Documents (Permanent)
To permanently add documents to the project (so they are available to everyone who clones the repo):

1.  Place your PDF/Excel files in the `documents/` folder.
2.  Run the build script:
    ```bash
    python build_kb.py
    ```
3.  Commit the updated `pheoc_faiss.index` and `pheoc_metadata.jsonl` files to git.

## 📄 License
[Private / Proprietary]
