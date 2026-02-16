
# RAG--Streamlit

An interactive, document-aware Q&A system built with Streamlit, vector embeddings, FAISS, and LLMs (Llama 3 via Ollama) to retrieve relevant context and generate accurate, context-based responses from your local documents.

## Features
- Upload PDF or TXT documents and index them locally
- Semantic search using Sentence Transformers and FAISS
- Local LLM (Llama 3 via Ollama) for context-based answers
- Chat interface with history and source display

## Requirements
- Python 3.8+
- [Ollama](https://ollama.com/) with Llama 3 model installed and running
- See `requirements.txt` for Python dependencies:
  - streamlit
  - sentence-transformers
  - faiss-cpu
  - pypdf
  - requests
  - numpy
  - torch

## Setup
1. **Install dependencies:**
	```bash
	pip install -r requirements.txt
	```
2. **Start Ollama with Llama 3:**
	```bash
	ollama run llama3
	```
3. **Run the Streamlit app:**
	```bash
	streamlit run app.py
	```

## Usage
1. Open the Streamlit web interface in your browser (usually at http://localhost:8501).
2. Upload your PDF or TXT documents using the sidebar.
3. Ask questions about your documents in the chat input.
4. View retrieved sources and similarity scores for each answer.

## Project Structure
- `app.py` — Streamlit UI and chat logic
- `rag_core.py` — Core RAG engine: chunking, embedding, retrieval, and LLM interaction
- `requirements.txt` — Python dependencies
- `data/` — (Optional) Place to store your documents
- `vectorstore/` — (Optional) Vector index storage

## Notes
- Make sure Ollama and the Llama 3 model are running before starting the app.
- All processing and LLM inference are local; no data leaves your machine.

---
*Developed as a professional local RAG (Retrieval-Augmented Generation) assistant.*
