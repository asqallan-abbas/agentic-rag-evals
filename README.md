# Agentic RAG with Evaluation Harness
Production-style RAG architecture in miniature: document chunking, hybrid BM25 + vector retrieval, reranking, answer synthesis with citations, and an eval harness scoring faithfulness, answer relevance and context precision.
Why it stands out: most candidates show a chatbot; this shows retrieval quality measurement, the skill companies actually hire for.
Run: python3 agentic_rag.py
Next steps: swap TF-IDF vectors for sentence embeddings, add LangGraph agent loop, vector DB (FAISS/Chroma), LLM generator.
