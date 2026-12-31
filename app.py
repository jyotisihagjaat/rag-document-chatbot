import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from rag import RagEngine, highlight_page

st.set_page_config(page_title="DocChat AI", page_icon="📄", layout="wide")
st.title("📄 DocChat AI")
st.caption("Answers from your PDFs, with highlighted proof.")


def get_api_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except FileNotFoundError:
        pass  # no secrets file on your computer, .env is used instead
    return os.getenv("GEMINI_API_KEY")


api_key = get_api_key()
if not api_key:
    st.error("GEMINI_API_KEY not found. Add it in Secrets or in .env.")
    st.stop()

st.session_state.setdefault("engine", None)
st.session_state.setdefault("messages", [])

with st.sidebar:
    uploads = st.file_uploader("Upload PDFs", type="pdf",
                               accept_multiple_files=True)
    if st.button("Process documents", type="primary", disabled=not uploads):
        try:
            engine = RagEngine(api_key)
            bar = st.progress(0.0, text="Indexing...")
            engine.add_documents(
                {f.name: f.getvalue() for f in uploads}, bar.progress)
            st.session_state.engine = engine
            st.session_state.messages = []
            st.success(f"Ready! {len(engine.chunks)} chunks indexed.")
        except Exception as error:
            st.error(f"Could not process: {error}")
    mode = st.radio("Search method", ["Hybrid", "Vector", "Keyword"])
    if st.button("Clear chat"):
        st.session_state.messages = []

engine = st.session_state.engine
if engine is None:
    st.info("Upload a PDF and click Process documents to start.")
    st.stop()

chat_tab, eval_tab = st.tabs(["💬 Chat", "📊 Evaluation"])

with chat_tab:
    question = st.chat_input("Ask about your documents")
    if question:
        try:
            with st.spinner("Thinking..."):
                reply, sources = engine.answer(
                    question, st.session_state.messages, mode)
            st.session_state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": reply, "sources": sources},
            ]
        except Exception as error:
            st.error(f"Something went wrong: {error}")

    for m, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("🔍 Proof"):
                    sources = message["sources"]
                    n = st.selectbox(
                        "Source", range(len(sources)), key=f"src{m}",
                        format_func=lambda i: f"[{i + 1}] {sources[i]['file']}, "
                                              f"page {sources[i]['page']}")
                    s = sources[n]
                    st.image(highlight_page(
                        engine.files[s["file"]], s["page"], s["text"]))

with eval_tab:
    st.write("Upload one PDF. Add one test per line: `question | page number`")
    text = st.text_area("Test questions", height=200)
    if st.button("Run evaluation"):
        try:
            tests = []
            for line in text.splitlines():
                if line.strip():
                    q, page = line.rsplit("|", 1)
                    tests.append((q.strip(), int(page)))
            if not tests:
                st.warning("Add at least one test.")
            else:
                with st.spinner("Evaluating..."):
                    st.dataframe(engine.evaluate(tests), hide_index=True)
        except ValueError:
            st.error("Use this format: question | page number")
        except Exception as error:
            st.error(f"Evaluation failed: {error}")
