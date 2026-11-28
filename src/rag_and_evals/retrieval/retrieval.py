import logging
import sys

import ollama
from qdrant_client import QdrantClient, models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("retrieval")


class RetrievalError(Exception):
    pass


class Retriever:
    QUERY_PREFIX = "search_query: "

    def __init__(
            self,
            collection: str,
            qdrant_url: str = "http://localhost:6333",
            qdrant_api_key: str = "th3s3cr3tk3y",
            embed_model: str = "nomic-embed-text-v2-moe",
            ollama_host: str = "http://localhost:11434",
    ):
        self.collection = collection
        self.embed_model = embed_model
        self.qdrant = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        self.ollama = ollama.Client(host=ollama_host)

    def embed_query(self, question: str) -> list[float]:
        try:
            response = self.ollama.embed(model=self.embed_model, input=[self.QUERY_PREFIX + question])
            return response.embeddings[0]
        except Exception as e:
            logger.exception("Query embedding failed, is Ollama running?")
            raise RetrievalError(f"Query embedding failed: {e}") from e

    def retrieve(self, question: str, k: int = 5) -> list[dict]:
        vector = self.embed_query(question)
        try:
            points = self.qdrant.query_points(
                collection_name=self.collection,
                query=vector,
                limit=k,
                with_payload=True,
            ).points
        except Exception as e:
            logger.exception("Qdrant search failed, is Qdrant running?")
            raise RetrievalError(f"Qdrant search failed: {e}") from e
        results = [
            {
                "rank": rank,
                "score": p.score,
                "page": p.payload.get("page"),
                "chunk_index": p.payload.get("chunk_index"),
                "text": p.payload.get("text", ""),
            }
            for rank, p in enumerate(points, start=1)
        ]
        logger.info("Retrieved %d chunks | pages=%s | q=%s", len(results), [r["page"] for r in results], question[:70])
        return results

    def chunks_on_page(self, page: int) -> int:
        try:
            return self.qdrant.count(
                collection_name=self.collection,
                count_filter=models.Filter(
                    must=[models.FieldCondition(key="page", match=models.MatchValue(value=page))]
                ),
                exact=True,
            ).count
        except Exception as e:
            logger.exception("Qdrant count failed")
            raise RetrievalError(f"Qdrant count failed: {e}") from e


if __name__ == "__main__":
    try:
        retriever = Retriever(collection="stg_recursive_1000")
        for hit in retriever.retrieve("What is the empirical antibiotic, dose and duration for typhoid fever?"):
            logger.info("rank=%d score=%.3f page=%s | %s", hit["rank"], hit["score"], hit["page"], hit["text"])
    except RetrievalError as e:
        logger.error("Retrieval aborted: %s", e)
        sys.exit(1)