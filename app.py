import streamlit as st
from rag_core import RAGEngine

st.set_page_config(page_title="Pro Local RAG", layout="wide")

st.title("🚀 Professional Local RAG Assistant")

# Initialize session state
if "engine" not in st.session_state:
    st.session_state.engine = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

# Sidebar
with st.sidebar:
    st.header("📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files:
        file_names = [f.name for f in uploaded_files]

        # Only rebuild if new files uploaded
        if file_names != st.session_state.indexed_files:
            with st.spinner("Indexing documents... Please wait."):
                engine = RAGEngine()
                engine.build_index(uploaded_files)

                st.session_state.engine = engine
                st.session_state.indexed_files = file_names

            st.success(f"Indexed {len(engine.chunks)} chunks from {len(file_names)} file(s).")

    if st.button("🗑 Clear Session"):
        st.session_state.clear()
        st.rerun()

# Chat Interface
question = st.chat_input(
    "Ask something about your documents...",
    disabled=st.session_state.engine is None
)

if question:
    st.session_state.chat_history.append(("user", question))

    if st.session_state.engine:
        retrieved = st.session_state.engine.retrieve(question)
        answer = st.session_state.engine.generate_answer(question, retrieved)
    else:
        answer = "Please upload documents first."

    st.session_state.chat_history.append(("assistant", answer))

# Display Chat
for role, msg in st.session_state.chat_history:
    with st.chat_message(role):
        st.write(msg)

# Show sources
if st.session_state.engine and st.session_state.chat_history:
    with st.expander("📚 View Retrieved Sources"):
        retrieved = st.session_state.engine.retrieve(
            st.session_state.chat_history[-2][1]
        )
        for r in retrieved:
            st.markdown(f"**Source:** {r['meta']['source']}")
            st.markdown(f"**Similarity Score:** {r['score']:.4f}")
            st.markdown(f"```\n{r['text'][:500]}\n```")
