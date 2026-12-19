import os
import numpy as np
import faiss
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types

load_dotenv()

# Load API key from Streamlit Cloud secrets OR local .env
api_key = None
if "GEMINI_API_KEY" in st.secrets:
    api_key = st.secrets["GEMINI_API_KEY"]
else:
    api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(page_title="RAG Document Q&A | Codomax Module 04", page_icon="📄", layout="wide")
st.title("📄 RAG Document Q&A Chatbot")
st.caption("Built with Python, Streamlit, Google Gemini Embeddings (`gemini-embedding-001`) & FAISS Vector DB — Module 04")

if not api_key:
    st.error("GEMINI_API_KEY missing! Local `.env` ya Streamlit Secrets mein apni key add karein.")
    st.stop()

client = genai.Client(api_key=api_key)
EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"


def extract_text(uploaded_file) -> str:
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def get_embeddings(texts: list[str], task_type: str) -> np.ndarray:
    vectors = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=768,
            ),
        )
        for emb in res.embeddings:
            vectors.append(emb.values)
    arr = np.array(vectors, dtype="float32")
    faiss.normalize_L2(arr)
    return arr


def build_index(chunks: list[str]):
    embeddings = get_embeddings(chunks, task_type="RETRIEVAL_DOCUMENT")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def retrieve(query: str, index, chunks: list[str], top_k: int = 3):
    q_vec = get_embeddings([query], task_type="RETRIEVAL_QUERY")
    scores, indices = index.search(q_vec, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append((float(score), chunks[idx]))
    return results


# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Upload & Settings")
    uploaded_file = st.file_uploader("Upload PDF or TXT file", type=["pdf", "txt"])
    chunk_size = st.slider("Chunk Size (characters)", 400, 1500, 800, 100)
    top_k = st.slider("Top-K Retrieved Chunks", 1, 5, 3)

    if uploaded_file and st.button("Build Vector Index", type="primary"):
        with st.spinner("Extracting text, creating embeddings & building FAISS index..."):
            raw_text = extract_text(uploaded_file)
            if not raw_text.strip():
                st.warning("Is file se koi readable text nahi mila.")
            else:
                chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=150)
                index = build_index(chunks)
                st.session_state["chunks"] = chunks
                st.session_state["index"] = index
                st.session_state["doc_name"] = uploaded_file.name
                st.session_state["messages"] = []
                st.success(f"Indexed {len(chunks)} chunks from **{uploaded_file.name}**!")

# Main Chat Interface
if "index" not in st.session_state:
    st.info("👈 Left sidebar se koi PDF ya TXT file upload karein aur **Build Vector Index** par click karein.")
else:
    st.success(f"Active Document: **{st.session_state['doc_name']}** ({len(st.session_state['chunks'])} chunks indexed)")

    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("🔍 Retrieved Source Chunks"):
                    for i, (score, chunk) in enumerate(msg["sources"], 1):
                        st.markdown(f"**Chunk {i}** (similarity: `{score:.3f}`)")
                        st.write(chunk)

    query = st.chat_input("Ask a question about your uploaded document...")
    if query:
        st.session_state["messages"].append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Searching vector DB & generating answer..."):
                sources = retrieve(query, st.session_state["index"], st.session_state["chunks"], top_k=top_k)
                context = "\n\n---\n\n".join([f"[Chunk {i}]\n{c}" for i, (_, c) in enumerate(sources, 1)])
                prompt = f"""You are a helpful document Q&A assistant.
Answer the user's question strictly using the context below.
If the answer is not in the context, say clearly that it is not found in the uploaded document.

Context:
{context}

Question: {query}
Answer:"""
                response = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
                answer = response.text or "No response generated."
                st.markdown(answer)
                with st.expander("🔍 Retrieved Source Chunks"):
                    for i, (score, chunk) in enumerate(sources, 1):
                        st.markdown(f"**Chunk {i}** (similarity: `{score:.3f}`)")
                        st.write(chunk)

        st.session_state["messages"].append({"role": "assistant", "content": answer, "sources": sources})
