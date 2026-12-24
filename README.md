# Aeye: Local AI Assistant

An AI assistant that runs on an Apple Silicon Mac, using Qwen3.5-4B, MLX LM and RAG.
Personal learning project, built with AI assistance.

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

    # download the search model once
    python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"

## Run

Put TXT, MD or PDF files in ~/Desktop/ai-notes, then:

    python ask.py
