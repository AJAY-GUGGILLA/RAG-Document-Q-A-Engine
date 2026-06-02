# 🧠 RAG Resume Q&A Engine

> Ask any question about a resume or document — powered by **LangChain + ChromaDB + HuggingFace Embeddings + Ollama (Mistral)**. Runs 100% locally. Zero API cost.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.1.20-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector--store-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## What this project does

Upload any resume (PDF or TXT) and ask natural language questions:

```
Q: What ML frameworks does this candidate know?
A: The candidate is skilled in Scikit-learn, TensorFlow, XGBoost, and Pandas.

Q: Describe the fraud detection project.
A: The candidate built a fraud detection model achieving 92% precision using SMOTE
   to handle class imbalance, implementing Random Forest and Isolation Forest algorithms.
```

No GPT API needed. No money spent. Fully offline after first setup.

---

## Architecture

```
Document (PDF/TXT)
        │
        ▼
  Text Splitter (LangChain RecursiveCharacterTextSplitter)
        │  500-char chunks, 50-char overlap
        ▼
  HuggingFace Embeddings (all-MiniLM-L6-v2)
        │  converts text → 384-dim vectors
        ▼
  ChromaDB Vector Store  ◄──── persisted locally
        │
        ▼  (similarity search, top-4 chunks)
  Retriever
        │
        ▼
  Ollama LLM (Mistral 7B, local)
        │  prompt: context + question → answer
        ▼
      Answer
```

---

## Tech stack

| Component | Tool | Why |
|---|---|---|
| Orchestration | LangChain | Industry standard for RAG pipelines |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` | Free, fast, 90MB, no API key |
| Vector DB | ChromaDB | Lightweight, local, persistent |
| LLM | Ollama + Mistral 7B | Free, local, no rate limits |
| UI | Streamlit | Fast web interface in pure Python |
| Loaders | LangChain (PDF, TXT) | Handles both formats |

---

## Setup 

### 1. Clone & install

```bash
git clone https://github.com/AJAY-GUGGILLA/rag-resume-qa.git
cd rag-resume-qa
pip install -r requirements.txt
```

### 2. Install Ollama + pull Mistral

```bash
# Linux/Mac
curl -fsSL https://ollama.com/install.sh | sh
ollama pull mistral
```

### 3. Run demo (uses included sample resume)

```bash
python main.py --demo
```

---

## Usage

### CLI — ingest your document

```bash
python main.py --ingest data/your_resume.txt
```

### CLI — ask a single question

```bash
python main.py --query "What are the key technical skills?"
```

### CLI — interactive chat mode

```bash
python main.py --interactive
```

### Web UI (Streamlit)

```bash
streamlit run app.py
# opens http://localhost:8501
```

Upload any PDF/TXT, then chat with it in the browser.

---

## Sample questions to try

- "What projects has the candidate built?"
- "What is the CGPA and university?"
- "What automation tools does the candidate know?"
- "Tell me about the Netflix churn prediction project."
- "What certifications does the candidate have?"
- "Does the candidate have any real-world work experience?"

---


## Project structure

```
rag-resume-qa/
├── main.py              # CLI entry point
├── app.py               # Streamlit web UI
├── requirements.txt
├── src/
│   └── rag_engine.py    # Core RAG logic
├── data/
│   └── sample_resume.txt
└── README.md
```

---

## Future improvements (roadmap)

- [ ] Support DOCX files
- [ ] Add conversation memory (multi-turn chat)
- [ ] Add evaluation metrics (faithfulness, relevance)
- [ ] Deploy to HuggingFace Spaces
- [ ] Switch to FAISS for faster retrieval at scale

---

## Author

**Guggilla Ajay** — AI/ML Engineer  
[LinkedIn](https://linkedin.com/in/ajay-guggilla27) · [GitHub](https://github.com/AJAY-GUGGILLA)

---

## License

MIT — free to use and modify.
