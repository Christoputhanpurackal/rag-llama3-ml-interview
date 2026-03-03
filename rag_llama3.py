from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama

print("Loading PDF...")

# 1️⃣ Read PDF
reader = PdfReader("100-Machine-Learning-Interview-Questions-and-Answers.pdf")

full_text = ""
for page in reader.pages:
    full_text += page.extract_text()

# 2️⃣ Chunk text (with overlap for better context)
chunk_size = 500
overlap = 100
chunks = []

for i in range(0, len(full_text), chunk_size - overlap):
    chunk = full_text[i:i + chunk_size]
    chunks.append(chunk)

print("Total chunks:", len(chunks))

# 3️⃣ Load embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# 4️⃣ Create embeddings
embeddings = model.encode(chunks)
embeddings = np.array(embeddings).astype("float32")

# 5️⃣ Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("System Ready ✅")

# 6️⃣ Chat loop
while True:
    query = input("\nAsk a question (or type 'exit'): ")

    if query.lower() == "exit":
        break

    # Embed question
    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    # Retrieve top 3 chunks
    k = 3
    distances, indices = index.search(query_embedding, k)

    context = "\n\n".join([chunks[i] for i in indices[0]])

    # Generate answer using Llama3
    response = ollama.chat(
        model="llama3",
        messages=[
            {"role": "system", "content": "You are a machine learning interview assistant. Answer clearly and structured."},
            {"role": "user", "content": f"Use the context below to answer.\n\nContext:\n{context}\n\nQuestion: {query}"}
        ]
    )

    print("\nAnswer:\n")
    print(response["message"]["content"])