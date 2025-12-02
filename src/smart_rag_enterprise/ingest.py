from pathlib import Path
from typing import Iterable

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_documents(data_dir: str) -> list[Document]:
    docs: list[Document] = []
    for path in Path(data_dir).glob("**/*"):
        if path.suffix.lower() in [".txt", ".md"]:
            text = path.read_text(encoding="utf-8")
            docs.append(Document(page_content=text, metadata={"source": str(path)}))
        # TODO: add PDF loader
    return docs


def chunk_documents(
    docs: Iterable[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(list(docs))
