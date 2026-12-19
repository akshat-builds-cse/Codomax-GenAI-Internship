import os, ast, operator, requests
from datetime import datetime
import numpy as np, faiss, streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try: api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception: api_key = None

st.set_page_config(page_title="GenAI Capstone | Study & Research Assistant", page_icon="🎓", layout="wide")
st.title("🎓 GenAI Study & Research Assistant")
st.caption("Capstone Project: Prompt Engineering + RAG (FAISS) + AI Agent Tools — Codomax Module 06")

if not api_key:
    st.error("GEMINI_API_KEY missing! Local `.env` ya Streamlit Secrets mein add karein.")
    st.stop()

client = genai.Client(api_key=api_key)
CHAT_MODEL, EMBED_MODEL = "gemini-3.5-flash-lite", "gemini-embedding-001"

MODES = {
    "Study Tutor": "Explain concepts clearly with simple examples and key takeaways.",
    "Code Helper": "Write clean, well-commented code and briefly explain how it works.",
    "Interview Coach": "Answer like a sharp interview mentor with crisp bullet points and likely follow-ups.",
    "Concise Summarizer": "Give short, high-signal bullet summaries with zero fluff.",
}

SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg,
}
def _eval(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in SAFE_OPS: return SAFE_OPS[type(n.op)](_eval(n.left), _eval(n.right))
    if isinstance(n, ast.UnaryOp) and type(n.op) in SAFE_OPS: return SAFE_OPS[type(n.op)](_eval(n.operand))
    raise ValueError("Invalid math")

def calculate_math(expression: str) -> dict:
    """Evaluate basic arithmetic expression like '(250 * 4) / 5'."""
    try: return {"expression": expression, "result": _eval(ast.parse(expression, mode="eval").body)}
    except Exception as e: return {"error": str(e)}

def get_current_datetime() -> dict:
    """Return current date, day, and time."""
    n = datetime.now()
    return {"date": n.strftime("%Y-%m-%d"), "day": n.strftime("%A"), "time": n.strftime("%I:%M %p")}

def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    """Convert currency using live exchange rates (e.g. EUR to INR)."""
    try:
        s, d = from_currency.strip().upper(), to_currency.strip().upper()
        rate = requests.get(f"https://open.er-api.com/v6/latest/{s}", timeout=8).json()["rates"][d]
        return {"amount": amount, "from": s, "to": d, "rate": round(rate, 4), "converted": round(amount * rate, 2)}
    except Exception as e: return {"error": str(e)}

def search_wikipedia(topic: str) -> dict:
    """Fetch a concise Wikipedia summary for a topic."""
    try:
        r = requests.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(topic)}", headers={"User-Agent": "CodomaxCapstone/1.0"}, timeout=8).json()
        return {"title": r.get("title", topic), "summary": r.get("extract", "Not found.")}
    except Exception as e: return {"error": str(e)}

TOOLS = [calculate_math, get_current_datetime, convert_currency, search_wikipedia]
TOOL_MAP = {f.__name__: f for f in TOOLS}

def embed(texts: list[str], task_type: str) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), 50):
        res = client.models.embed_content(model=EMBED_MODEL, contents=texts[i:i+50], config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=768))
        vecs.extend([e.values for e in res.embeddings])
    arr = np.array(vecs, dtype="float32")
    faiss.normalize_L2(arr)
    return arr

def index_file(uploaded_file, chunk_size=800, overlap=150):
    if uploaded_file.name.lower().endswith(".pdf"):
        raw = "\n".join([p.extract_text() or "" for p in PdfReader(uploaded_file).pages])
    else:
        raw = uploaded_file.read().decode("utf-8", errors="ignore")
    text = " ".join(raw.split())
    chunks = [text[i:i+chunk_size].strip() for i in range(0, len(text), chunk_size - overlap) if text[i:i+chunk_size].strip()]
    if not chunks: return None, []
    embs = embed(chunks, "RETRIEVAL_DOCUMENT")
    idx = faiss.IndexFlatIP(embs.shape[1])
    idx.add(embs)
    return idx, chunks

def retrieve(query: str, idx, chunks: list[str], top_k: int = 3):
    scores, ids = idx.search(embed([query], "RETRIEVAL_QUERY"), min(top_k, len(chunks)))
    return [(float(s), chunks[i]) for s, i in zip(scores[0], ids[0]) if i != -1]

with st.sidebar:
    st.header("⚙️ Capstone Controls")
    mode = st.selectbox("Prompt Mode", list(MODES.keys()))
    use_tools = st.checkbox("Enable AI Agent Tools", value=True)
    uploaded = st.file_uploader("Optional: Upload PDF/TXT for RAG", type=["pdf", "txt"])
    if uploaded and st.button("Build Knowledge Index", type="primary"):
        with st.spinner("Chunking, embedding & indexing..."):
            idx, chunks = index_file(uploaded)
            if idx:
                st.session_state["idx"], st.session_state["chunks"], st.session_state["doc"] = idx, chunks, uploaded.name
                st.success(f"Indexed {len(chunks)} chunks from {uploaded.name}")
            else:
                st.warning("Is file se readable text nahi mila.")
    if "doc" in st.session_state:
        st.info(f"Active RAG Doc: **{st.session_state['doc']}**")
        if st.button("Remove RAG Doc"):
            for k in ["idx", "chunks", "doc"]: st.session_state.pop(k, None)
            st.rerun()
    if st.button("Clear Chat"):
        st.session_state["messages"] = []
        st.rerun()

if "messages" not in st.session_state: st.session_state["messages"] = []

for m in st.session_state["messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander(f"📄 Retrieved RAG Chunks ({len(m['sources'])})"):
                for i, (sc, ch) in enumerate(m["sources"], 1):
                    st.markdown(f"**Chunk {i}** (sim: `{sc:.3f}`)"); st.write(ch)
        if m.get("tools"):
            with st.expander(f"🛠️ Agent Tool Calls ({len(m['tools'])})"):
                for t in m["tools"]:
                    st.markdown(f"**`{t['name']}`** `{t['args']}`"); st.json(t["result"])

def run_capstone(user_q: str, mode_name: str, enable_tools: bool):
    sources = retrieve(user_q, st.session_state["idx"], st.session_state["chunks"]) if "idx" in st.session_state else []
    rag_block = ("\n\nDocument Context:\n" + "\n---\n".join([c for _, c in sources])) if sources else ""
    sys_inst = f"You are an expert GenAI Study & Research Assistant. Style: {MODES[mode_name]} Use tools for math, time, currency, or Wikipedia facts when helpful. Prioritize Document Context when provided."
    cfg = types.GenerateContentConfig(
        system_instruction=sys_inst,
        tools=TOOLS if enable_tools else None,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True) if enable_tools else None,
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_q + rag_block)])]
    trace = []
    for _ in range(5):
        res = client.models.generate_content(model=CHAT_MODEL, contents=contents, config=cfg)
        if not enable_tools or not res.function_calls:
            return res.text or "No response.", sources, trace
        contents.append(res.candidates[0].content)
        parts = []
        for fc in res.function_calls:
            args = dict(fc.args) if fc.args else {}
            out = TOOL_MAP[fc.name](**args) if fc.name in TOOL_MAP else {"error": "Unknown tool"}
            trace.append({"name": fc.name, "args": args, "result": out})
            parts.append(types.Part.from_function_response(name=fc.name, response=out))
        contents.append(types.Content(role="user", parts=parts))
    return "Max agent steps reached.", sources, trace

if q := st.chat_input("Ask anything, query your uploaded PDF, or trigger Agent tools..."):
    st.session_state["messages"].append({"role": "user", "content": q})
    with st.chat_message("user"): st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Thinking (RAG + Tools)..."):
            ans, sources, trace = run_capstone(q, mode, use_tools)
            st.markdown(ans)
            if sources:
                with st.expander(f"📄 Retrieved RAG Chunks ({len(sources)})"):
                    for i, (sc, ch) in enumerate(sources, 1):
                        st.markdown(f"**Chunk {i}** (sim: `{sc:.3f}`)"); st.write(ch)
            if trace:
                with st.expander(f"🛠️ Agent Tool Calls ({len(trace)})", expanded=True):
                    for t in trace:
                        st.markdown(f"**`{t['name']}`** `{t['args']}`"); st.json(t["result"])
    st.session_state["messages"].append({"role": "assistant", "content": ans, "sources": sources, "tools": trace})
