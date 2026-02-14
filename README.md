# RAG Chatbot for Technical Documents

This project builds a document Q&A chatbot that answers using your PDF content instead of generic responses.

## Features
- PDF ingestion and text extraction.
- Tunable chunking (`chunk_size`, `chunk_overlap`) for retrieval quality.
- Embedding generation and FAISS similarity search.
- Grounded answer generation from retrieved context.
- Supporting snippets (page/chunk/score) returned with each answer.
- Query-based evaluation script with failure-case checks.

## Project Structure
- `app.py`: CLI for build/chat/ask.
- `evaluate.py`: query-based validation script.
- `rag_chatbot/document_loader.py`: PDF loader.
- `rag_chatbot/chunking.py`: chunking logic.
- `rag_chatbot/embedding_index.py`: embeddings + FAISS index.
- `rag_chatbot/llm.py`: local/OpenAI answer generator.
- `rag_chatbot/pipeline.py`: end-to-end orchestration.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Build Index from PDF
```bash
python app.py build \
  --pdf "/absolute/path/to/document.pdf" \
  --index-dir index \
  --chunk-size 700 \
  --chunk-overlap 120
```

Tune chunking:
- Increase `--chunk-size` when context is getting split too aggressively.
- Increase `--chunk-overlap` when answers miss details at chunk boundaries.

## Chat Mode
```bash
python app.py chat --index-dir index --top-k 5
```

## One-shot Question
```bash
python app.py ask \
  --index-dir index \
  --question "What are the system requirements?" \
  --top-k 5
```

## Optional OpenAI Answer Generation
Default mode uses local `google/flan-t5-base`.

To use OpenAI:
```bash
export OPENAI_API_KEY="your_key"
python app.py ask \
  --index-dir index \
  --question "Summarize the deployment steps" \
  --llm-provider openai \
  --openai-model gpt-4o-mini
```

## Evaluation (Query Checks + Failure Cases)
1. Edit `sample_queries.json` with document-specific test queries.
2. Run:
```bash
python evaluate.py --index-dir index --queries-json sample_queries.json --top-k 5
```

The output includes keyword hit rates, retrieved snippets, and failure-case results.
