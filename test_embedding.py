from sentence_transformers import SentenceTransformer
import numpy as np

# 1. Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Read data
with open("data.txt", "r") as f:
    documents = f.readlines()

# 3. Create embeddings
embeddings = model.encode(documents)

# 4. Ask user question
query = input("Ask a question: ")

# 5. Convert question to embedding
query_embedding = model.encode([query])

# 6. Compute similarity (dot product)
similarities = np.dot(embeddings, query_embedding.T)

# 7. Find best match
best_match_index = np.argmax(similarities)

print("\nMost Relevant Sentence:\n")
print(documents[best_match_index])