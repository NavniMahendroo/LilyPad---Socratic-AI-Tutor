from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Iterable

import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import constants


constants.MAX_DECOMPRESSION_SIZE = 100_000_000


COLLECTION_NAME = "ncert_universal"
EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_DATA_DIR = Path("data")
DEFAULT_CHROMA_DIR = Path("chroma_db_universal")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest all NCERT PDFs into a single unified ChromaDB collection."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Root directory containing data/{subject}/{grade}/*.pdf",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=DEFAULT_CHROMA_DIR,
        help="Directory for persistent ChromaDB storage",
    )
    return parser.parse_args()


def md5_file(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with file_path.open("rb") as file_obj:
        while True:
            data = file_obj.read(chunk_size)
            if not data:
                break
            digest.update(data)
    return digest.hexdigest()


def find_pdfs(data_dir: Path) -> Iterable[Path]:
    return sorted(data_dir.glob("*/*/*.pdf"))


def resolve_subject_grade(pdf_path: Path, data_dir: Path) -> tuple[str, str]:
    relative_path = pdf_path.resolve().relative_to(data_dir.resolve())
    subject = relative_path.parts[0]
    grade = relative_path.parts[1]
    return subject, grade


def already_ingested(collection: chromadb.Collection, file_hash: str) -> bool:
    existing = collection.get(where={"file_hash": file_hash}, limit=1)
    ids = existing.get("ids", [])
    return len(ids) > 0


def ingest_pdf(
    pdf_path: Path,
    data_dir: Path,
    collection: chromadb.Collection,
    embeddings: OllamaEmbeddings,
    splitter: RecursiveCharacterTextSplitter,
) -> int:
    file_hash = md5_file(pdf_path)
    if already_ingested(collection, file_hash):
        print(f"Skipping already ingested file: {pdf_path.name} ({file_hash})")
        return 0

    subject, grade = resolve_subject_grade(pdf_path, data_dir)
    loader = PyPDFLoader(str(pdf_path))
    try:
        pages = loader.load()
    except Exception as exc:
        print(f"Skipping unreadable file: {pdf_path.name} ({exc})")
        return 0

    chunks = splitter.split_documents(pages)

    if not chunks:
        print(f"No chunks produced for: {pdf_path}")
        return 0

    documents: list[str] = []
    metadatas: list[dict[str, object]] = []
    ids: list[str] = []

    for chunk_index, chunk in enumerate(chunks):
        page_number = int(chunk.metadata.get("page", 0))
        documents.append(chunk.page_content)
        metadatas.append(
            {
                "grade": str(grade),
                "subject": subject.lower(),
                "source": pdf_path.name,
                "page": page_number,
                "file_hash": file_hash,
            }
        )
        ids.append(f"{file_hash}_{chunk_index}")

    vectors = embeddings.embed_documents(documents)
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=vectors,
    )

    print(f"Ingested {len(documents)} chunks from: {pdf_path.name}")
    return len(documents)


def run_ingestion(data_dir: Path, persist_dir: Path) -> None:
    data_dir = data_dir.resolve()
    persist_dir = persist_dir.resolve()

    if not data_dir.exists() or not data_dir.is_dir():
        raise ValueError(f"Invalid data directory: {data_dir}")

    persist_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    total_files = 0
    total_chunks = 0
    pdf_paths = list(find_pdfs(data_dir))

    if not pdf_paths:
        print(f"No PDFs found under: {data_dir}")
        return

    for pdf_path in pdf_paths:
        total_files += 1
        total_chunks += ingest_pdf(pdf_path, data_dir, collection, embeddings, splitter)

    print(
        f"Completed ingestion. Files scanned: {total_files}, total chunks added: {total_chunks}."
    )


def main() -> None:
    args = parse_args()
    run_ingestion(data_dir=args.data_dir, persist_dir=args.persist_dir)


if __name__ == "__main__":
    main()