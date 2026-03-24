import argparse
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import constants
constants.MAX_DECOMPRESSION_SIZE = 100_000_000  # Set to 100MB instead of the default

def ingest_pdf(
    pdf_path: str,
    collection_name: str,
    persist_directory: str,
    embedding_model: str,
    ollama_base_url: str,
    grade: str,
    subject: str,
    chapter: str,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    path = Path(pdf_path)
    if not path.exists() or path.suffix.lower() != ".pdf":
        raise ValueError(f"Invalid PDF path: {pdf_path}")

    loader = PyPDFLoader(str(path))
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    for i, chunk in enumerate(chunks):
        chunk.metadata.update(
            {
                "source_file": path.name,
                "chunk_id": i,
                "grade": str(grade),
                "subject": str(subject),
                "chapter": str(chapter),
            }
        )

    embeddings = OllamaEmbeddings(model=embedding_model, base_url=ollama_base_url)

    vectorstore = Chroma(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    vectorstore.add_documents(chunks)

    print(
        f"Ingested {len(chunks)} chunks from '{path.name}' into collection '{collection_name}' at '{persist_directory}' with metadata grade={grade}, subject={subject}, chapter={chapter}."
    )


def parse_args() -> argparse.Namespace:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Ingest an NCERT PDF into ChromaDB.")
    parser.add_argument("--pdf", required=True, help="Path to NCERT PDF file")
    parser.add_argument("--grade", required=True, help="Grade/class (e.g. 9)")
    parser.add_argument("--subject", required=True, help="Subject (e.g. History)")
    parser.add_argument(
        "--chapter",
        default="",
        help="Chapter number (optional; auto-detected from filename if omitted)",
    )
    parser.add_argument(
        "--collection",
        default=os.getenv("CHROMA_COLLECTION", "ncert_books"),
        help="Chroma collection name",
    )
    parser.add_argument(
        "--persist-dir",
        default=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db_universal"),
        help="Directory where ChromaDB is persisted",
    )
    parser.add_argument(
        "--embed-model",
        default=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        help="Ollama embedding model",
    )
    parser.add_argument(
        "--ollama-base-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Base URL for local Ollama server",
    )
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--chunk-overlap", type=int, default=180)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    chapter = args.chapter.strip()
    if not chapter:
        match = re.search(r"(\d{1,2})", Path(args.pdf).stem)
        chapter = match.group(1) if match else "1"

    ingest_pdf(
        pdf_path=args.pdf,
        collection_name=args.collection,
        persist_directory=args.persist_dir,
        embedding_model=args.embed_model,
        ollama_base_url=args.ollama_base_url,
        grade=args.grade,
        subject=args.subject,
        chapter=chapter,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
