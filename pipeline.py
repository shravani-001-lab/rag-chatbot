from typing import Dict, List

from .chunking import chunk_pages
from .document_loader import PDFLoader
from .embedding_index import VectorIndex
from .llm import AnswerGenerator


class RAGPipeline:
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_provider: str = "local",
        llm_model: str = "google/flan-t5-base",
        openai_model: str = "gpt-4o-mini",
        max_new_tokens: int = 220,
    ):
        self.index = VectorIndex(model_name=embedding_model)
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.openai_model = openai_model
        self.max_new_tokens = max_new_tokens
        self.generator = None

    def build_from_pdf(
        self,
        pdf_path: str,
        index_dir: str,
        chunk_size: int = 700,
        chunk_overlap: int = 120,
    ) -> Dict[str, int]:
        pages = PDFLoader(pdf_path).load_pages()
        chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.index.build(chunks)
        self.index.save(index_dir)

        return {"pages": len(pages), "chunks": len(chunks)}

    def load_index(self, index_dir: str) -> None:
        self.index.load(index_dir)

    def ask(self, question: str, top_k: int = 5) -> Dict[str, object]:
        if self.generator is None:
            self.generator = AnswerGenerator(
                provider=self.llm_provider,
                model_name=self.llm_model,
                openai_model=self.openai_model,
                max_new_tokens=self.max_new_tokens,
            )

        results = self.index.search(question, top_k=top_k)
        context_parts: List[str] = []
        for score, chunk in results:
            context_parts.append(
                f"[score={score:.4f} page={chunk.page_number} chunk={chunk.chunk_id}] {chunk.text}"
            )

        context = "\n\n".join(context_parts)
        answer = self.generator.generate(question=question, context=context)

        return {
            "question": question,
            "answer": answer,
            "retrieved": self.index.snippets(results),
        }
