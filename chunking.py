from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    chunk_id: int
    page_number: int
    text: str


def chunk_pages(pages: List[str], chunk_size: int = 700, chunk_overlap: int = 120) -> List[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: List[Chunk] = []
    stride = chunk_size - chunk_overlap
    chunk_id = 0

    for page_idx, text in enumerate(pages, start=1):
        if not text:
            continue

        start = 0
        length = len(text)
        while start < length:
            end = min(start + chunk_size, length)
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(chunk_id=chunk_id, page_number=page_idx, text=piece))
                chunk_id += 1
            if end >= length:
                break
            start += stride

    return chunks
