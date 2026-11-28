import json
import logging
import math
import sys
from pathlib import Path

import mlflow
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric, ContextualRelevancyMetric
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase

from rag_and_evals.retrieval.retrieval import Retriever, RetrievalError

logger = logging.getLogger("retrieval_evals")


class RetrievalEvalError(Exception):
    pass


class GoldDataset:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> list[dict]:
        if not self.path.exists():
            raise RetrievalEvalError(f"Gold dataset not found: {self.path}")
        try:
            with open(self.path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            logger.info("Loaded %d gold questions from %s", len(rows), self.path.name)
            return rows
        except Exception as e:
            logger.exception("Gold dataset read failed")
            raise RetrievalEvalError(f"Gold dataset read failed: {e}") from e


class RankingMetrics:
    def __init__(self, k: int):
        self.k = k

    def compute(self, retrieved_pages: list[int], gold_page: int, total_relevant: int) -> dict:
        relevance = [1 if page == gold_page else 0 for page in retrieved_pages[: self.k]]
        hits = sum(relevance)
        first = next((i for i, r in enumerate(relevance, start=1) if r), None)
        dcg = sum(r / math.log2(i + 1) for i, r in enumerate(relevance, start=1))
        ideal = min(total_relevant, self.k)
        idcg = sum(1 / math.log2(i + 1) for i in range(1, ideal + 1))
        return {
            "hit": 1.0 if hits else 0.0,
            "precision": hits / self.k,
            "recall": min(hits / total_relevant, 1.0) if total_relevant else 0.0,
            "mrr": 1 / first if first else 0.0,
            "ndcg": dcg / idcg if idcg else 0.0,
        }


class DeepEvalJudge:
    def __init__(self, model: str = "gemma3", base_url: str = "http://localhost:11434"):
        judge = OllamaModel(model=model, base_url=base_url, temperature=0)
        self.metrics = {
            "contextual_precision": ContextualPrecisionMetric(model=judge, include_reason=True, async_mode=False),
            "contextual_recall": ContextualRecallMetric(model=judge, include_reason=True, async_mode=False),
            "contextual_relevancy": ContextualRelevancyMetric(model=judge, include_reason=True, async_mode=False),
        }

    def score(self, row: dict, contexts: list[str]) -> dict:
        test_case = LLMTestCase(
            input=row["question"],
            actual_output=row["answer"],
            expected_output=row["answer"],
            retrieval_context=contexts,
        )
        scores = {}
        for name, metric in self.metrics.items():
            try:
                metric.measure(test_case)
                scores[name] = metric.score
                scores[f"{name}_reason"] = metric.reason
                logger.info("  %s=%.2f", name, metric.score)
            except Exception as e:
                logger.warning("  %s failed, skipping: %s", name, e)
                scores[name] = None
                scores[f"{name}_reason"] = f"judge error: {e}"
        return scores


class RetrievalEvaluator:
    RANK_KEYS = ["hit", "precision", "recall", "mrr", "ndcg"]
    JUDGE_KEYS = ["contextual_precision", "contextual_recall", "contextual_relevancy"]

    def __init__(self, gold_path: Path, collection: str, k: int, tracking_uri: str, experiment: str, judge_limit: int):
        self.collection = collection
        self.k = k
        self.judge_limit = judge_limit
        self.gold = GoldDataset(gold_path)
        self.retriever = Retriever(collection=collection)
        self.ranking = RankingMetrics(k=k)
        self.judge = DeepEvalJudge()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)

    def run(self) -> dict:
        rows = self.gold.load()
        results = []
        for number, row in enumerate(rows, start=1):
            logger.info("Q%d/%d | gold page=%d | %s", number, len(rows), row["page_number"], row["question"][:80])
            hits = self.retriever.retrieve(row["question"], k=self.k)
            total_relevant = self.retriever.chunks_on_page(row["page_number"])
            if total_relevant == 0:
                logger.warning("  No chunks in the index for gold page %d", row["page_number"])
            result = {
                "q_no": number,
                "question": row["question"],
                "gold_page": row["page_number"],
                "retrieved_pages": str([h["page"] for h in hits]),
            }
            result.update(self.ranking.compute([h["page"] for h in hits], row["page_number"], total_relevant))
            logger.info("  hit=%.0f precision=%.2f recall=%.2f mrr=%.2f ndcg=%.2f",
                        result["hit"], result["precision"], result["recall"], result["mrr"], result["ndcg"])
            if number <= self.judge_limit:
                result.update(self.judge.score(row, [h["text"] for h in hits]))
            results.append(result)
        summary = self._summarise(results)
        self._log(summary, results)
        return summary

    def _summarise(self, results: list[dict]) -> dict:
        summary = {}
        for key in self.RANK_KEYS:
            summary[f"{key}_at_{self.k}"] = sum(r[key] for r in results) / len(results)
        for key in self.JUDGE_KEYS:
            values = [r[key] for r in results if r.get(key) is not None]
            if values:
                summary[f"deepeval_{key}"] = sum(values) / len(values)
                summary[f"deepeval_{key}_n"] = len(values)
        logger.info("Summary | %s", summary)
        return summary

    def _log(self, summary: dict, results: list[dict]) -> None:
        try:
            with mlflow.start_run(run_name=f"{self.collection}_k{self.k}"):
                mlflow.log_params({
                    "collection": self.collection,
                    "k": self.k,
                    "embed_model": self.retriever.embed_model,
                    "judge_model": "gemma3",
                    "judge_limit": self.judge_limit,
                    "gold_questions": len(results),
                })
                mlflow.log_metrics(summary)
                columns = sorted({key for r in results for key in r})
                table = {c: [r.get(c) for r in results] for c in columns}
                mlflow.log_table(data=table, artifact_file="retrieval_per_question.json")
            logger.info("Logged retrieval evals to MLflow")
        except Exception as e:
            logger.exception("MLflow logging failed, is the tracking server running?")
            raise RetrievalEvalError(f"MLflow logging failed: {e}") from e


if __name__ == "__main__":
    gold = Path(__file__).resolve().parents[2] / "data" / "gold_dataset.jsonl"
    try:
        RetrievalEvaluator(
            gold_path=gold,
            collection="stg_recursive_1000",
            k=5,
            tracking_uri="http://localhost:5001",
            experiment="02_retrieval_evals",
            judge_limit=10,
        ).run()
    except (RetrievalEvalError, RetrievalError) as e:
        logger.error("Retrieval evals aborted: %s", e)
        sys.exit(1)