

### Setup
1. Install Python 3.10+ (already have it)
2. Create GitHub repo named: rag-resume-qa
3. Clone it locally
4. Copy all project files into the folder
5. Run: pip install -r requirements.txt

### Install Ollama
1. Go to https://ollama.com and install Ollama
2. Run: ollama pull mistral
   (downloads ~4GB — do this on good internet)
3. Test: ollama run mistral "Say hello"
   (you should see a response)

### Run and test
1. python main.py --ingest data/sample_resume.txt
   (first run downloads HuggingFace model ~90MB)
2. python main.py --query "What are the technical skills?"
3. python main.py --interactive
   Ask 5–6 questions, see it working

### Run the web UI
1. streamlit run app.py
2. Upload data/sample_resume.txt
3. Ask questions in the browser
4. Take a screenshot for your README!



### Polish
1. Test with YOUR actual resume PDF
2. Fix any bugs you find
3. Add a screenshot to the README
   (add this line: ![Demo](demo.png))

### Git push
```bash
git add .
git commit -m "feat: RAG Resume Q&A Engine with LangChain + ChromaDB + Mistral"
git push origin main
```

### Make it visible
1. Add repo description on GitHub:
   "RAG pipeline using LangChain, ChromaDB, HuggingFace Embeddings & Ollama to answer
    questions about any document — runs 100% locally"
2. Add topics: langchain, rag, chromadb, nlp, python, llm, huggingface
3. Pin this repo on your GitHub profile
4. Add the GitHub link to your Naukri and LinkedIn profiles

---
