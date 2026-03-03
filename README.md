# 🧠 RAG-based ML Interview Assistant (Llama 3 + FAISS)

## 🚀 Overview

This project implements a Retrieval-Augmented Generation (RAG) system using:

- Sentence Transformers (Embeddings)
- FAISS (Vector Search)
- Ollama (Llama 3 - Local LLM)
- PDF Knowledge Base

The system answers Machine Learning interview questions based on a custom PDF dataset.

---

## 🏗 Architecture

PDF → Chunking → Embeddings → FAISS → Retrieval → Llama 3 → Final Answer

---

## 🛠 Tech Stack

- Python
- Sentence-Transformers
- FAISS
- Ollama (Llama 3)
- PyPDF

---

## 📦 Installation

1. Clone repository

```
git clone https://github.com/yourusername/rag-llama3-ml-interview.git
cd rag-llama3-ml-interview
```

2. Create virtual environment

```
python -m venv rag_env
rag_env\Scripts\activate
```

3. Install dependencies

```
pip install -r requirements.txt
```

4. Install Ollama & Pull Model

```
ollama pull llama3
```

---

## ▶️ Run Project

```
python rag_llama3.py
```

---

## 💡 Features

- Local LLM (No API cost)
- Semantic Search
- PDF-based Knowledge
- FAISS Vector Database
- Chunk Overlap Strategy

---

## 📌 Future Improvements

- Streamlit UI
- Persistent FAISS Index
- Conversation Memory
- REST API Deployment

---

## 👨‍💻 Author

Christo