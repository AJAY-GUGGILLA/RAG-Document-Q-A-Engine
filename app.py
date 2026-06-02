
import sys
import os
from pathlib import Path
import streamlit as st
import tempfile

sys.path.insert(0, str(Path(__file__).parent / "src"))

st.set_page_config(
    page_title="RAG Resume Q&A Engine",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 RAG Resume Q&A Engine")
st.markdown(
    "Upload any resume or document, then ask questions about it. "
    "Powered by **LangChain + ChromaDB + HuggingFace** — runs 100% locally, no API key needed."
)
st.divider()


@st.cache_resource(show_spinner=False)
def get_chain(file_bytes, file_name):
    from rag_engine import (
        load_document, split_documents,
        build_vectorstore, build_chain
    )
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=Path(file_name).suffix
    ) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    docs   = load_document(tmp_path)
    chunks = split_documents(docs)
    vs     = build_vectorstore(chunks)
    os.unlink(tmp_path)
    return build_chain(vs)


# SIDEBAR 
with st.sidebar:
    st.header("📄 Upload document")
    uploaded = st.file_uploader(
        "Upload resume (PDF or TXT)",
        type=["pdf", "txt"]
    )
    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown(
        "1. Document is split into chunks\n"
        "2. Each chunk is embedded into vectors\n"
        "3. Your question finds the most relevant chunks\n"
        "4. LLM answers using only those chunks"
    )
    st.markdown("---")
    st.markdown("**Try these questions:**")
    sample_qs = [
        "What are the technical skills?",
        "Describe the ML projects.",
        "What is the education background?",
        "What tools and frameworks are used?",
        "Tell me about the work experience.",
    ]
    for q in sample_qs:
        if st.button(q, use_container_width=True):
            st.session_state["prefill"] = q


# MAIN
if uploaded is None:
    st.info("👈 Upload a resume or document in the sidebar to get started.")
    st.stop()

with st.spinner("Processing document... (first run downloads embedding model ~90MB)"):
    chain = get_chain(uploaded.read(), uploaded.name)

st.success(f"✅ Document ready: **{uploaded.name}**")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prefill = st.session_state.pop("prefill", "")
question = st.chat_input("Ask anything about the document...") or prefill

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            from rag_engine import ask as rag_ask
            result = rag_ask(chain, question)
        st.markdown(result["answer"])
        if result["sources"]:
            st.caption(f"Source: {', '.join(result['sources'])}")
        st.session_state["messages"].append(
            {"role": "assistant", "content": result["answer"]}
        )
