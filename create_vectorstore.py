import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# 1. Load the API key.
project_folder = Path(__file__).resolve().parent
load_dotenv(project_folder / ".env")

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY is missing from your .env file.")


# 2. Read the previously saved chunks.
chunks_path = project_folder / "chunks.json"

chunks = json.loads(
    chunks_path.read_text(encoding="utf-8")
)

print("Chunks loaded:", len(chunks))


# 3. Convert each chunk into a LangChain Document.
documents = []

for chunk in chunks:
    if chunk["text"].strip():
        documents.append(
            Document(
                page_content=chunk["text"],
                metadata={
                    "chunk_id": chunk["chunk_id"],
                    "filename": chunk["filename"],
                    "page_number": chunk["page_number"],
                    "image_path": chunk["image_path"],
                },
            )
        )

if not documents:
    raise ValueError("No non-empty chunks were found.")


# 4. Configure the embedding model.
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
)


# 5. Generate embeddings and build the FAISS index.
vector_store = FAISS.from_documents(
    documents=documents,
    embedding=embedding_model,
)

print("Embeddings and FAISS index created.")


# 6. Save the index and document metadata locally.
index_path = project_folder / "faiss_index"

vector_store.save_local(str(index_path))

# print("Saved index to:", index_path)


