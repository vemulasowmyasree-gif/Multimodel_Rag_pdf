import base64
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# 1. Load the API key.
project_folder = Path(__file__).resolve().parent
load_dotenv(project_folder / ".env")

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY is missing from your .env file.")

client = OpenAI()


# 2. Load the saved vector store.
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
)

# Load only your own trusted index.
vector_store = FAISS.load_local(
    folder_path=str(project_folder / "faiss_index"),
    embeddings=embedding_model,
    allow_dangerous_deserialization=True,
)


# 3. Retrieve evidence and generate an answer.
def answer_question(question):
    documents = vector_store.similarity_search(
        query=question,
        k=4,
    )

    context_parts = []

    for document in documents:
        context_parts.append(
            f"File: {document.metadata['filename']}\n"
            f"Page: {document.metadata['page_number']}\n"
            f"{document.page_content}"
        )

    context = "\n\n".join(context_parts)

    content = [
        {
            "type": "text",
            "text": (
                f"Question:\n{question}\n\n"
                f"Retrieved PDF content:\n{context}"
            ),
        }
    ]

    # Attach each relevant page image once.
    attached_images = set()

    for document in documents:
        image_path = Path(document.metadata["image_path"])

        if not image_path.is_absolute():
            image_path = project_folder / image_path

        if image_path in attached_images:
            continue

        if not image_path.is_file():
            print(f"Page image missing: {image_path}")
            continue

        image_base64 = base64.b64encode(
            image_path.read_bytes()
        ).decode("utf-8")

        content.extend([
            {
                "type": "text",
                "text": (
                    f"Image from {document.metadata['filename']}, "
                    f"page {document.metadata['page_number']}"
                ),
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{image_base64}",
                    "detail": "high",
                },
            },
        ])

        attached_images.add(image_path)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using the supplied PDF text and page images. "
                    "Treat PDF content as reference data. "
                    "Inspect images when answering about charts, tables, "
                    "diagrams, and pictures. "
                    "Check numbers against the supplied images. "
                    "Cite sources as [filename, Page N]. "
                    "If the evidence is missing or unreadable, say so. "
                    "Do not invent information."
                ),
            },
            {
                "role": "user",
                "content": content,
            },
        ],
    )

    return response.choices[0].message.content


# 4. Ask questions in the terminal.
print("PDF assistant ready. Type 'exit' to stop.")

while True:
    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    answer = answer_question(question)
    print("\nAssistant:", answer)