import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

class RAGEngine:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.chunks = []
        self.metadata = []

    def extract_text(self, uploaded_file):
        if uploaded_file.name.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            text = ""
            for page_num, page in enumerate(reader.pages):
                text += page.extract_text() + "\n"
            return text
        elif uploaded_file.name.endswith(".txt"):
            return uploaded_file.read().decode("utf-8")

    def chunk_text(self, text, chunk_size=600, overlap=120):
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start = end - overlap
        return chunks

    def build_index(self, uploaded_files):
        all_chunks = []
        all_meta = []

        for file in uploaded_files:
            text = self.extract_text(file)
            chunks = self.chunk_text(text)
            for chunk in chunks:
                all_chunks.append(chunk)
                all_meta.append({"source": file.name})

        embeddings = self.model.encode(all_chunks)
        embeddings = np.array(embeddings)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

        self.chunks = all_chunks
        self.metadata = all_meta

    def retrieve(self, question, k=4):
        query_vector = self.model.encode([question])
        distances, indices = self.index.search(query_vector, k)

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            results.append({
                "text": self.chunks[idx],
                "score": float(dist),
                "meta": self.metadata[idx]
            })
        return results

    def generate_answer(self, question, retrieved_chunks):
        context = "\n".join([r["text"] for r in retrieved_chunks])

        prompt = f"""
You are a professional AI document assistant.

Answer using ONLY the context below.
Be precise and structured.
If answer is not found, say: Not found in documents.

Context:
{context}

Question:
{question}

Answer:
"""

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3",
                "prompt": prompt,
                "stream": False
            }
        )

        return response.json()["response"]
