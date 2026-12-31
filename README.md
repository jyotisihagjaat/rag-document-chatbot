# 📄 DocChat AI

A RAG chatbot that answers questions from PDFs and shows highlighted proof.

## Features
- Hybrid search: vector + BM25, merged with Reciprocal Rank Fusion
- Source page preview with highlighted text
- Retrieval evaluation with Hit rate@5 and MRR

## Tech stack
Python, Streamlit, ChromaDB, Gemini API, PyMuPDF, rank-bm25

## Run locally
1. `pip install -r requirements.txt`
2. Add `GEMINI_API_KEY=your_key` to a `.env` file
3. `streamlit run app.py`'