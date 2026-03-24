import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# --- Configuration ---
DATA_DIR = "./data"  # Folder containing all your PDFs
CHROMA_PATH = "./chroma_db_universal"
EMBED_MODEL = "nomic-embed-text"

def ingest_everything():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    
    # Initialize/Load the permanent database
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings,
        collection_name="universal_ncert"
    )

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

    # Walk through the data directory: data/{Subject}/{Class_X}/*.pdf
    for root, dirs, files in os.walk(DATA_DIR):
        for file in files:
            if file.endswith(".pdf"):
                path = os.path.join(root, file)
                
                # Extract metadata from folder names
                # Path format: ./data/Science/Class_7/chapter1.pdf
                parts = path.split(os.sep)
                subject = parts[1] # Science
                grade = parts[2].split("_")[-1] # 7
                
                print(f"📄 Processing: Grade {grade} | Subject {subject} | File {file}")

                loader = PyPDFLoader(path)
                pages = loader.load()
                
                for i, page in enumerate(pages):
                    chunks = text_splitter.split_text(page.page_content)
                    for chunk in chunks:
                        # Add to Chroma with Metadata tags
                        vectorstore.add_texts(
                            texts=[chunk],
                            metadatas=[{
                                "grade": str(grade),
                                "subject": subject.lower(),
                                "source": file,
                                "page": i + 1
                            }]
                        )
    print("✅ All books ingested permanently into chroma_db_universal!")

if __name__ == "__main__":
    ingest_everything()