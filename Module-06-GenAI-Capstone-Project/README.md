# GenAI Study & Research Assistant (Capstone Project — Module 06)

Built for the **Codomax Digital Solutions** Generative AI Internship by **Akshat Mehta**.

Combines **LLM APIs**, **Prompt Engineering**, **RAG (FAISS Vector DB)**, and **AI Agent Tools (Function Calling)** in one Streamlit app.

## Key Features
- **Prompt Modes:** Study Tutor, Code Helper, Interview Coach, Concise Summarizer.
- **RAG Pipeline:** Upload PDF/TXT -> `pypdf` -> Chunking -> `gemini-embedding-001` -> **FAISS (`IndexFlatIP`)** with similarity scores.
- **AI Agent Tools:** `calculate_math`, `get_current_datetime`, `convert_currency`, `search_wikipedia`.
- **Execution Trace:** Expandable panels for retrieved RAG chunks and Agent tool calls.

## Architecture Diagram
```text
User Query (+ Optional PDF/TXT)
        |
        v
[Streamlit UI: Prompt Mode | Tools | RAG Upload]
        |
   +----+----+
   v         v
[RAG]   [Gemini Agent: gemini-3.5-flash-lite]
   |         |
   +---> [Function Calling: Math/Time/Currency/Wiki]
             |
             v
   Answer + Sources + Tool Trace
```

## Tech Stack
- **Frontend:** Streamlit
- **LLM & Embeddings:** Google Gemini API (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **Vector Store:** FAISS (`faiss-cpu`), NumPy
- **Document Parsing:** `pypdf`
- **External APIs:** `open.er-api.com`, Wikipedia REST API

## Run Locally
```bash
pip install -r requirements.txt
# Add GEMINI_API_KEY="your_key" to .env
streamlit run app.py
```
