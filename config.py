from dataclasses import dataclass


@dataclass
class ChunkingConfig:
    chunk_size: int = 700
    chunk_overlap: int = 120


@dataclass
class RetrievalConfig:
    top_k: int = 5


@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class LLMConfig:
    provider: str = "local"  # local | openai
    model_name: str = "google/flan-t5-base"
    openai_model: str = "gpt-4o-mini"
    max_new_tokens: int = 220
