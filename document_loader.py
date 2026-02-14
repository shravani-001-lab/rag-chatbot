from pathlib import Path
from typing import List

from pypdf import PdfReader


class PDFLoader:
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def load_pages(self) -> List[str]:
        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.file_path}")

        reader = PdfReader(str(self.file_path))
        pages: List[str] = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = " ".join(text.split())
            pages.append(text)
            if not text:
                print(f"Warning: page {i} appears empty or could not be parsed.")
        return pages
