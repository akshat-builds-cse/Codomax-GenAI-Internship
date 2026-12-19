import os, ast, operator, requests
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None

st.set_page_config(page_title="AI Agent | Codomax Module 05", page_icon="🤖", layout="wide")
st.title("🤖 Multi-Tool AI Agent & Automation")
st.caption("Python + Streamlit + Gemini Function Calling — Module 05")

if not api_key:
    st.error("GEMINI_API_KEY missing!")
    st.stop()

client = genai.Client(api_key=api_key)
CHAT_MODEL = "gemini-3.5-flash-lite"

SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg,
}
def _eval(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in SAFE_OPS: return SAFE_OPS[type(n.op)](_eval(n.left), _eval(n.right))
    if isinstance(n, ast.UnaryOp) and type(n.op) in SAFE_OPS: return SAFE_OPS[type(n.op)](_eval(n.operand))
    raise ValueError("Invalid math")

def calculate_math(expression: str) -> dict:
    """Evaluate a basic arithmetic expression like '(250 * 4) / 5'."""
    try: return {"expression": expression, "result": _eval(ast.parse(expression, mode="eval").body)}
    except Exception as e: return {"error": str(e)}

def get_current_datetime() -> dict:
    """Return current date, day, and time."""
    now = datetime.now()
    return {"date": now.strftime("%Y-%m-%d"), "day": now.strftime("%A"), "time": now.strftime("%I:%M %p")}

def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    """Convert currency using live rates (e.g. EUR to INR)."""
    try:
        s, d = from_currency.strip().upper(), to_currency.strip().upper()
        data = requests.get(f"https://open.er-api.com/v6/latest/{s}", timeout=8).json()
        rate = data["rates"][d]
        return {"amount": amount, "from": s, "to": d, "rate": round(rate, 4), "converted": round(amount * rate, 2)}
    except Exception as e: return {"error": str(e)}

def search_wikipedia(topic: str) -> dict:
    """Get a short Wikipedia summary for a topic."""
    try:
        r = requests.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(topic)}", headers={"User-Agent": "CodomaxAgent/1.0"}, timeout=8)
        d = r.json()
        return {"title": d.get("title", topic), "summary": d.get("extract", "Not found.")}
    except Exception as e: return {"error": str(e)}

TOOLS = [calculate_math, get_current_datetime, convert_currency, search_wikipedia]
TOOL_MAP = {f.__name__: f for f in TOOLS}

if "messages" not in st.session_state: st.session_state["messages"] = []

for m in st.session_state["messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("tools"):
            with st.expander(f"🛠️ Agent Tool Calls ({len(m['tools'])})"):
                for t in m["tools"]:
                    st.markdown(f"**`{t['name']}`** `{t['args']}`")
                    st.json(t["result"])

def run_agent(prompt: str):
    cfg = types.GenerateContentConfig(
        system_instruction="You are an autonomous AI Agent. Use tools for math, time, currency, or Wikipedia facts. Chain tools if needed.",
        tools=TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    trace = []
    for _ in range(5):
        res = client.models.generate_content(model=CHAT_MODEL, contents=contents, config=cfg)
        if not res.function_calls: return res.text or "No response.", trace
        contents.append(res.candidates[0].content)
        parts = []
        for fc in res.function_calls:
            args = dict(fc.args) if fc.args else {}
            out = TOOL_MAP[fc.name](**args) if fc.name in TOOL_MAP else {"error": "Unknown tool"}
            trace.append({"name": fc.name, "args": args, "result": out})
            parts.append(types.Part.from_function_response(name=fc.name, response=out))
        contents.append(types.Content(role="user", parts=parts))
    return "Max steps reached.", trace

if q := st.chat_input("Ask the AI Agent to calculate, convert currency, check time, or search..."):
    st.session_state["messages"].append({"role": "user", "content": q})
    with st.chat_message("user"): st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Running agent..."):
            ans, trace = run_agent(q)
            st.markdown(ans)
            if trace:
                with st.expander(f"🛠️ Agent Tool Calls ({len(trace)})", expanded=True):
                    for t in trace:
                        st.markdown(f"**`{t['name']}`** `{t['args']}`")
                        st.json(t["result"])
    st.session_state["messages"].append({"role": "assistant", "content": ans, "tools": trace})
