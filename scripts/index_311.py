import argparse
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, TypeAdapter
from qdrant_client import QdrantClient, models

from citylens.core.config import get_settings
from citylens.embeddings import Embeddings

DOCUMENTS_PATH = Path(__file__).resolve().parents[1] / "data" / "nyc311_documents.json"

CHUNK_SIZE = 350
CHUNK_OVERLAP = 50
BATCH_SIZE = 64


class SourceDocument(BaseModel):
    title: str
    url: str
    text: str


def index_documents(rebuild: bool = False) -> None:
    settings = get_settings()

    adapter: TypeAdapter[list[SourceDocument]] = TypeAdapter(list[SourceDocument])

    documents = adapter.validate_python(json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8")))

    model = Embeddings.get_model()

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        model.tokenizer,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    payloads: list[dict[str, str | int]] = []

    for document in documents:
        chunks = splitter.split_text(document.text)

        for index, chunk in enumerate(chunks):
            payloads.append(
                {
                    "title": document.title,
                    "url": document.url,
                    "text": chunk,
                    "chunk_index": index,
                }
            )

    if not payloads:
        raise ValueError("No chunks to index")

    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(payloads)}")

    dimension = model.get_sentence_embedding_dimension()

    if dimension is None:
        raise ValueError("Unknown embedding dimension")

    print(f"Embedding dimension: {dimension}")

    client = QdrantClient(url=settings.qdrant_url)

    try:
        collection = settings.qdrant_collection

        if rebuild and client.collection_exists(collection):
            client.delete_collection(collection)

        if not client.collection_exists(collection):
            client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=dimension,
                    distance=models.Distance.DOT,
                ),
            )

        total = len(payloads)

        for offset in range(0, total, BATCH_SIZE):
            batch = payloads[offset : offset + BATCH_SIZE]

            texts = [str(payload["text"]) for payload in batch]

            vectors = Embeddings.encode(texts)

            points = [
                models.PointStruct(
                    id=str(
                        uuid5(
                            NAMESPACE_URL,
                            f"{payload['url']}#{payload['chunk_index']}",
                        )
                    ),
                    vector=vector,
                    payload=payload,
                )
                for payload, vector in zip(
                    batch,
                    vectors,
                    strict=True,
                )
            ]

            client.upsert(
                collection_name=collection,
                points=points,
                wait=True,
            )

            processed = min(offset + BATCH_SIZE, total)

            print(
                f"Indexed: {processed}/{total} ({processed / total * 100:.2f}%)",
                flush=True,
            )

        print(
            "Collection points:",
            client.count(
                collection_name=collection,
                exact=True,
            ).count,
        )

    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    index_documents(rebuild=args.rebuild)
