import hashlib
import logging
import string
import sys
from pathlib import Path

import mlflow
import numpy as np
from pypdf import PdfReader
from qdrant_client import QdrantClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("ingestion_evals")


class IngestionEvalError(Exception):
    pass


class QdrantReader:
    def __init__(self, url: str, api_key: str, collection: str):
        self.collection = collection
        self.client = QdrantClient(url=url, api_key=api_key)

    def fetch(self) -> tuple[list[dict], np.ndarray]:
        try:
            if not self.client.collection_exists(self.collection):
                raise IngestionEvalError(f"Collection '{self.collection}' not found, run ingestion first")
            payloads, vectors, offset = [], [], None
            while True:
                points, offset = self.client.scroll(
                    collection_name=self.collection,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=True,
                )
                for p in points:
                    payloads.append(p.payload)
                    vectors.append(p.vector)
                if offset is None:
                    break
            if not payloads:
                raise IngestionEvalError(f"Collection '{self.collection}' is empty")
            logger.info("Fetched %d chunks from '%s'", len(payloads), self.collection)
            return payloads, np.array(vectors, dtype=np.float32)
        except IngestionEvalError:
            raise
        except Exception as e:
            logger.exception("Qdrant read failed, is Qdrant running?")
            raise IngestionEvalError(f"Qdrant read failed: {e}") from e


class ParseFidelityEval:
    ALLOWED = set(string.ascii_letters + string.digits + string.whitespace + ".,;:!?()-'\"/%")

    def __init__(self, pdf_path: Path):
        self.pdf_path = pdf_path

    def run(self) -> dict:
        try:
            reader = PdfReader(str(self.pdf_path))
            texts = [(page.extract_text() or "").strip() for page in reader.pages]
            total = len(texts)
            filled = [t for t in texts if t]
            chars = sum(len(t) for t in filled)
            junk = sum(1 for t in filled for c in t if c not in self.ALLOWED)
            metrics = {
                "parse_total_pages": total,
                "parse_empty_pages": total - len(filled),
                "parse_page_coverage_pct": 100 * len(filled) / total if total else 0.0,
                "parse_avg_chars_per_page": chars / len(filled) if filled else 0.0,
                "parse_junk_char_pct": 100 * junk / chars if chars else 0.0,
            }
            logger.info("Parse fidelity | %s", metrics)
            return metrics
        except Exception as e:
            logger.exception("Parse fidelity eval failed")
            raise IngestionEvalError(f"Parse fidelity failed: {e}") from e


class ChunkSizeEval:
    def __init__(self, tiny_floor: int = 100):
        self.tiny_floor = tiny_floor

    def run(self, payloads: list[dict]) -> dict:
        sizes = np.array([len(p["text"]) for p in payloads])
        metrics = {
            "chunk_count": len(sizes),
            "chunk_chars_min": float(sizes.min()),
            "chunk_chars_mean": float(sizes.mean()),
            "chunk_chars_median": float(np.median(sizes)),
            "chunk_chars_p95": float(np.percentile(sizes, 95)),
            "chunk_chars_max": float(sizes.max()),
            "chunk_tiny_pct": 100 * float((sizes < self.tiny_floor).mean()),
        }
        logger.info("Chunk size distribution | %s", metrics)
        return metrics


class BoundaryCoherenceEval:
    END_MARKS = (".", "!", "?", ":", ";", ")")
    START_MARKS = "#-*•("

    def run(self, payloads: list[dict]) -> dict:
        texts = [p["text"].strip() for p in payloads if p["text"].strip()]
        clean_start = sum(1 for t in texts if t[0].isupper() or t[0].isdigit() or t[0] in self.START_MARKS)
        clean_end = sum(1 for t in texts if t.endswith(self.END_MARKS))
        metrics = {
            "boundary_clean_start_pct": 100 * clean_start / len(texts),
            "boundary_clean_end_pct": 100 * clean_end / len(texts),
        }
        logger.info("Boundary coherence | %s", metrics)
        return metrics


class DuplicateRateEval:
    def __init__(self, threshold: float = 0.95, max_chunks: int = 3000):
        self.threshold = threshold
        self.max_chunks = max_chunks

    def run(self, payloads: list[dict], vectors: np.ndarray) -> dict:
        hashes = [hashlib.md5(" ".join(p["text"].lower().split()).encode()).hexdigest() for p in payloads]
        exact = len(hashes) - len(set(hashes))

        if len(vectors) > self.max_chunks:
            logger.warning("Near-duplicate check limited to first %d chunks", self.max_chunks)
            vectors = vectors[: self.max_chunks]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        unit = vectors / np.clip(norms, 1e-12, None)
        sims = unit @ unit.T
        np.fill_diagonal(sims, 0.0)
        near = int((sims.max(axis=1) >= self.threshold).sum())

        metrics = {
            "dup_exact_pct": 100 * exact / len(payloads),
            "dup_near_pct": 100 * near / len(vectors),
        }
        logger.info("Duplicate rate | threshold=%.2f | %s", self.threshold, metrics)
        return metrics


class IngestionEvaluator:
    def __init__(self, pdf_path: Path, collection: str, tracking_uri: str, experiment: str):
        self.pdf_path = pdf_path
        self.collection = collection
        self.reader = QdrantReader(url="http://localhost:6333", api_key="th3s3cr3tk3y", collection=collection)
        self.parse_eval = ParseFidelityEval(pdf_path)
        self.size_eval = ChunkSizeEval()
        self.boundary_eval = BoundaryCoherenceEval()
        self.duplicate_eval = DuplicateRateEval()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)

    def run(self) -> dict:
        logger.info("Ingestion evals started | collection=%s", self.collection)
        payloads, vectors = self.reader.fetch()
        metrics = {}
        metrics.update(self.parse_eval.run())
        metrics.update(self.size_eval.run(payloads))
        metrics.update(self.boundary_eval.run(payloads))
        metrics.update(self.duplicate_eval.run(payloads, vectors))
        self._log(metrics, payloads, vectors)
        return metrics

    def _log(self, metrics: dict, payloads: list[dict], vectors: np.ndarray) -> None:
        try:
            with mlflow.start_run(run_name=self.collection):
                mlflow.log_params({
                    "collection": self.collection,
                    "source": self.pdf_path.name,
                    "embedding_dim": vectors.shape[1],
                    "tiny_floor_chars": self.size_eval.tiny_floor,
                    "near_dup_threshold": self.duplicate_eval.threshold,
                })
                mlflow.log_metrics(metrics)
                mlflow.log_dict(
                    {"chunk_sizes": [len(p["text"]) for p in payloads]},
                    "chunk_sizes.json",
                )
            logger.info("Logged %d metrics to MLflow", len(metrics))
        except Exception as e:
            logger.exception("MLflow logging failed, is the tracking server running?")
            raise IngestionEvalError(f"MLflow logging failed: {e}") from e


if __name__ == "__main__":
    pdf = Path(__file__).resolve().parents[2] / "data" / "standard-treatment-guidelines.pdf"
    try:
        IngestionEvaluator(
            pdf_path=pdf,
            collection="stg_recursive_1000",
            tracking_uri="http://localhost:5001",
            experiment="01_ingestion_evals",
        ).run()
    except IngestionEvalError as e:
        logger.error("Ingestion evals aborted: %s", e)
        sys.exit(1)