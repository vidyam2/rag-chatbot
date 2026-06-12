import os
import faiss
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

# Set your Groq API key here
import os
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
# Load embedding model
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Load and chunk document
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

chunks = [c.strip() for c in text.split("\n\n") if c.strip()]

# Create embeddings and FAISS index
embeddings = embedder.encode(chunks)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

class Query(BaseModel):
    question: str

@app.get("/")
def root():
    return {"message": "RAG API is running"}

@app.post("/ask")
def ask(query: Query):
    # Embed the question
    q_embedding = embedder.encode([query.question])

    # Search top 2 relevant chunks
    distances, indices = index.search(np.array(q_embedding), k=2)
    context = "\n".join([chunks[i] for i in indices[0]])

    # Call Groq LLM
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "Answer the question using only the provided context."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query.question}"}
        ]
    )

    answer = response.choices[0].message.content
    return {"answer": answer, "context_used": context}