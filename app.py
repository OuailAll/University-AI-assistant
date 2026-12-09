import time

import streamlit as st

from config_ingest import *
from ingest import build_index
from rag import RAG
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

st.set_page_config(page_title="University RAG Assistant", page_icon="🎓")
st.title("🎓 University RAG Assistant")


@st.cache_resource
def get_rag():
    return RAG()



# ---------- التحقق من وجود الفهرس ----------
if not (INDEX_DIR / "faiss.index").exists():
    st.warning("no index found. Please upload documents and build the index first.")
    st.stop()

rag = get_rag()

# ---------- سجل المحادثة ----------
if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "elapsed" in msg:
            st.caption(f"⏱ {msg['elapsed']:.1f} ثانية")
        for n, s in enumerate(msg.get("sources", []), start=1):
            st.caption(f"[{n}] {s}")

question = st.chat_input("Ask a question")
if question:
    #answer, sources = rag.answer(question,st.session_state.history)
    
    with st.chat_message("user"):
        st.markdown(question)
        
    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            t0 = time.perf_counter()
            answer, sources = rag.answer(question,st.session_state.history)
            st.session_state.history.append({"role": "user", "content": question})
            elapsed = time.perf_counter() - t0
        st.markdown(answer)
        st.caption(f"⏱ {elapsed:.1f} ثانية")
        for n, s in enumerate(sources, start=1):
            st.caption(f"[{n}] {s}")

    st.session_state.history.append(
        {"role": "assistant", "content": answer, "sources": sources,
         "elapsed": elapsed})
