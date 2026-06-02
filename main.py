"""
main.py — entry point for RAG Resume Q&A Engine
Usage:
    python main.py --ingest data/resume.txt      # first time: build vector store
    python main.py --query "What are the skills?"
    python main.py --interactive                  # chat mode
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag_engine import (
    load_document, split_documents,
    build_vectorstore, load_vectorstore,
    build_chain, ask
)

CHROMA_DIR = "./chroma_store"
BANNER = """
╔══════════════════════════════════════════╗
║   RAG Resume Q&A Engine  v1.0            ║
║   LangChain + ChromaDB + HuggingFace     ║
╚══════════════════════════════════════════╝
"""


def cmd_ingest(file_path: str):
    print(f"[Ingest] Loading: {file_path}")
    docs   = load_document(file_path)
    chunks = split_documents(docs)
    print(f"[Ingest] Split into {len(chunks)} chunks.")
    build_vectorstore(chunks)
    print("[Ingest] Done! Vector store ready.")


def cmd_query(question: str):
    if not Path(CHROMA_DIR).exists():
        print("[Error] No vector store found. Run --ingest first.")
        sys.exit(1)
    vs    = load_vectorstore()
    chain = build_chain(vs)
    result = ask(chain, question)
    print(f"\nQ: {result['question']}")
    print(f"A: {result['answer']}")
    print(f"Source: {', '.join(result['sources'])}")


def cmd_interactive():
    print(BANNER)
    if not Path(CHROMA_DIR).exists():
        print("[Error] No vector store found. Run --ingest first.")
        sys.exit(1)
    vs    = load_vectorstore()
    chain = build_chain(vs)
    print("Type your question (or 'exit' to quit):\n")
    while True:
        try:
            q = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "q"):
            print("Bye!")
            break
        result = ask(chain, q)
        print(f"\nBot: {result['answer']}\n")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Resume Q&A Engine — ask questions about any document"
    )
    parser.add_argument("--ingest",      metavar="FILE", help="Ingest a document (txt or pdf)")
    parser.add_argument("--query",       metavar="Q",    help="Ask a single question")
    parser.add_argument("--interactive", action="store_true", help="Start interactive chat")
    parser.add_argument("--demo",        action="store_true", help="Run demo with sample data")

    args = parser.parse_args()

    if args.ingest:
        cmd_ingest(args.ingest)
    elif args.query:
        cmd_query(args.query)
    elif args.interactive:
        cmd_interactive()
    elif args.demo:
        demo_path = "data/sample_resume.txt"
        if not Path(demo_path).exists():
            print("[Demo] Sample data not found. Run: python main.py --ingest data/your_resume.txt")
            sys.exit(1)
        cmd_ingest(demo_path)
        demo_questions = [
            "What are the technical skills?",
            "What projects has the candidate built?",
            "What is the candidate's education background?",
            "What ML frameworks does the candidate know?",
            "Tell me about the fraud detection project.",
        ]
        vs    = load_vectorstore()
        chain = build_chain(vs)
        print("\n" + "="*50)
        print("DEMO — Answering sample questions:")
        print("="*50)
        for q in demo_questions:
            result = ask(chain, q)
            print(f"\nQ: {result['question']}")
            print(f"A: {result['answer']}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
