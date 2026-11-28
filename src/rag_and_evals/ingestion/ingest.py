import logging
import sys
import time
import uuid
from pathlib import Path

import ollama
from chonkie import RecursiveChunker
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("ingestion")


class IngestionError(Exception):
    pass


class PdfLoader:
    def __init__(self, pdf_path: Path):
        self.pdf_path = pdf_path

    def load(self) -> list[dict]:
        if not self.pdf_path.exists():
            raise IngestionError(f"PDF not found: {self.pdf_path}")
        try:
            reader = PdfReader(str(self.pdf_path))
            pages = []
            for number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if not text:
                    logger.warning("Page %d has no extractable text, skipping", number)
                    continue
                pages.append({"page": number, "text": text})
            logger.info("Loaded %d/%d pages from %s", len(pages), len(reader.pages), self.pdf_path.name)
            return pages
        except IngestionError:
            raise
        except Exception as e:
            logger.exception("Failed to read PDF")
            raise IngestionError(f"PDF read failed: {e}") from e


class Chunker:
    def __init__(self, chunk_size: int = 1000):
        self.chunk_size = chunk_size
        self.chunker = RecursiveChunker(tokenizer="character", chunk_size=chunk_size)

    def chunk(self, pages: list[dict], source: str) -> list[dict]:
        try:
            records = []
            for page in pages:
                for chunk in self.chunker.chunk(page["text"]):
                    records.append({
                        "text": chunk.text,
                        "source": source,
                        "page": page["page"],
                        "chunk_index": len(records),
                        "char_count": chunk.token_count,
                    })
            if not records:
                raise IngestionError("Chunking produced zero chunks")
            sizes = [r["char_count"] for r in records]
            logger.info(
                "Created %d chunks | size=%d | min=%d avg=%.0f max=%d chars",
                len(records), self.chunk_size, min(sizes), sum(sizes) / len(sizes), max(sizes),
                                                           )
            return records
        except IngestionError:
            raise
        except Exception as e:
            logger.exception("Chunking failed")
            raise IngestionError(f"Chunking failed: {e}") from e


class Embedder:
    DOC_PREFIX = "search_document: "

    def __init__(self, model: str, host: str, batch_size: int = 32):
        self.model = model
        self.batch_size = batch_size
        self.client = ollama.Client(host=host)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        try:
            for start in range(0, len(texts), self.batch_size):
                batch = [self.DOC_PREFIX + t for t in texts[start:start + self.batch_size]]
                response = self.client.embed(model=self.model, input=batch)
                vectors.extend(response.embeddings)
                logger.info("Embedded %d/%d chunks", len(vectors), len(texts))
            if len(vectors) != len(texts):
                raise IngestionError(f"Embedding count mismatch: {len(vectors)} vs {len(texts)}")
            logger.info("Embedding done | model=%s | dim=%d", self.model, len(vectors[0]))
            return vectors
        except IngestionError:
            raise
        except Exception as e:
            logger.exception("Embedding failed, is Ollama running and the model pulled?")
            raise IngestionError(f"Embedding failed: {e}") from e


class QdrantStore:
    def __init__(self, url: str, api_key: str, collection: str):
        self.collection = collection
        self.client = QdrantClient(url=url, api_key=api_key)

    def ensure_collection(self, dim: int) -> None:
        try:
            if self.client.collection_exists(self.collection):
                logger.info("Collection '%s' already exists, reusing", self.collection)
                return
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
            logger.info("Created collection '%s' | dim=%d | distance=cosine", self.collection, dim)
        except Exception as e:
            logger.exception("Collection setup failed, is Qdrant running?")
            raise IngestionError(f"Collection setup failed: {e}") from e

    def upsert(self, records: list[dict], vectors: list[list[float]], batch_size: int = 64) -> None:
        try:
            for start in range(0, len(records), batch_size):
                points = [
                    models.PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{r['source']}-{r['chunk_index']}")),
                        vector=v,
                        payload=r,
                    )
                    for r, v in zip(records[start:start + batch_size], vectors[start:start + batch_size])
                ]
                self.client.upsert(collection_name=self.collection, points=points, wait=True)
                logger.info("Upserted %d/%d points", min(start + batch_size, len(records)), len(records))
            count = self.client.count(collection_name=self.collection, exact=True).count
            logger.info("Collection '%s' now holds %d points", self.collection, count)
        except Exception as e:
            logger.exception("Upsert failed")
            raise IngestionError(f"Upsert failed: {e}") from e


class IngestionPipeline:
    def __init__(self, pdf_path: Path, collection: str, chunk_size: int = 1000):
        self.pdf_path = pdf_path
        self.loader = PdfLoader(pdf_path)
        self.chunker = Chunker(chunk_size=chunk_size)
        self.embedder = Embedder(model="nomic-embed-text-v2-moe", host="http://localhost:11434")
        self.store = QdrantStore(url="http://localhost:6333", api_key="th3s3cr3tk3y", collection=collection)

    def run(self) -> list[dict]:
        started = time.perf_counter()
        logger.info("Ingestion started | file=%s", self.pdf_path.name)
        pages = self.loader.load()
        records = self.chunker.chunk(pages, source=self.pdf_path.name)
        vectors = self.embedder.embed([r["text"] for r in records])
        self.store.ensure_collection(dim=len(vectors[0]))
        self.store.upsert(records, vectors)
        logger.info("Ingestion finished in %.1fs", time.perf_counter() - started)
        return records


if __name__ == "__main__":
    pdf = Path(__file__).resolve().parents[2] / "data" / "standard-treatment-guidelines.pdf"
    try:
        IngestionPipeline(pdf_path=pdf, collection="stg_recursive_1000").run()
    except IngestionError as e:
        logger.error("Ingestion aborted: %s", e)
        sys.exit(1)

