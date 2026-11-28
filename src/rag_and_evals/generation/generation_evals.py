import json
import logging
import sys
from pathlib import Path

import mlflow
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase

from rag_and_evals.generation.genration import Generator, GenerationError
from rag_and_evals.retrieval.retrieval import RetrievalError

logger = logging.getLogger("generation_evals")


class GenerationEvalError(Exception):
    pass


class GoldDataset:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> list[dict]:
        if not self.path.exists():
            raise GenerationEvalError(f"Gold dataset not found: {self.path}")
        try:
            with open(self.path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            logger.info("Loaded %d gold questions from %s", len(rows), self.path.name)
            return rows
        except Exception as e:
            logger.exception("Gold dataset read failed")
            raise GenerationEvalError(f"Gold dataset read failed: {e}") from e


class GenerationJudge:
    def __init__(self, model: str = "gemma3", base_url: str = "http://localhost:11434"):
        judge = OllamaModel(model=model, base_url=base_url, temperature=0)
        self.metrics = {
            "answer_relevancy": AnswerRelevancyMetric(model=judge, include_reason=True, async_mode=False),
            "faithfulness": FaithfulnessMetric(model=judge, include_reason=True, async_mode=False),
        }

    def score(self, question: str, answer: str, expected: str, contexts: list[str]) -> dict:
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output=expected,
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


class GenerationEvaluator:
    JUDGE_KEYS = ["answer_relevancy", "faithfulness"]
    REFUSAL = "i don't know based on the provided context"

    def __init__(self, gold_path: Path, collection: str, k: int, tracking_uri: str, experiment: str,
                 limit: int, faithfulness_threshold: float = 0.5):
        self.collection = collection
        self.k = k
        self.limit = limit
        self.faithfulness_threshold = faithfulness_threshold
        self.gold = GoldDataset(gold_path)
        self.generator = Generator(collection=collection, k=k)
        self.judge = GenerationJudge()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)

    def run(self) -> dict:
        rows = self.gold.load()[: self.limit]
        results = []
        for number, row in enumerate(rows, start=1):
            logger.info("Q%d/%d | %s", number, len(rows), row["question"][:80])
            try:
                output = self.generator.answer(row["question"])
            except GenerationError as e:
                logger.warning("  Generation failed for this question, skipping: %s", e)
                continue
            result = {
                "q_no": number,
                "question": row["question"],
                "expected_answer": row["answer"],
                "generated_answer": output["answer"],
                "gold_page": row["page_number"],
                "pages_used": str(output["pages"]),
                "refused": 1.0 if self.REFUSAL in output["answer"].lower() else 0.0,
            }
            result.update(self.judge.score(row["question"], output["answer"], row["answer"], output["contexts"]))
            results.append(result)
        if not results:
            raise GenerationEvalError("No questions were evaluated")
        summary = self._summarise(results)
        self._log(summary, results)
        return summary

    def _summarise(self, results: list[dict]) -> dict:
        summary = {"refusal_rate": sum(r["refused"] for r in results) / len(results)}
        for key in self.JUDGE_KEYS:
            values = [r[key] for r in results if r.get(key) is not None]
            if values:
                summary[f"deepeval_{key}"] = sum(values) / len(values)
                summary[f"deepeval_{key}_n"] = len(values)
        faith = [r["faithfulness"] for r in results if r.get("faithfulness") is not None]
        if faith:
            summary["hallucination_rate"] = sum(1 for v in faith if v < self.faithfulness_threshold) / len(faith)
        logger.info("Summary | %s", summary)
        return summary

    def _log(self, summary: dict, results: list[dict]) -> None:
        try:
            with mlflow.start_run(run_name=f"{self.collection}_k{self.k}_{self.generator.llm_model}"):
                mlflow.log_params({
                    "collection": self.collection,
                    "k": self.k,
                    "llm_model": self.generator.llm_model,
                    "judge_model": "gemma3",
                    "max_context_chars": self.generator.prompt_builder.max_context_chars,
                    "faithfulness_threshold": self.faithfulness_threshold,
                    "questions_evaluated": len(results),
                })
                mlflow.log_metrics(summary)
                mlflow.log_text(self.generator.prompt_builder.SYSTEM, "system_prompt.txt")
                columns = sorted({key for r in results for key in r})
                table = {c: [r.get(c) for r in results] for c in columns}
                mlflow.log_table(data=table, artifact_file="generation_per_question.json")
            logger.info("Logged generation evals to MLflow")
        except Exception as e:
            logger.exception("MLflow logging failed, is the tracking server running?")
            raise GenerationEvalError(f"MLflow logging failed: {e}") from e


if __name__ == "__main__":
    gold = Path(__file__).resolve().parents[2] / "data" / "gold_dataset.jsonl"
    try:
        GenerationEvaluator(
            gold_path=gold,
            collection="stg_recursive_1000",
            k=5,
            tracking_uri="http://localhost:5001",
            experiment="03_generation_evals",
            limit=10,
        ).run()
    except (GenerationEvalError, GenerationError, RetrievalError) as e:
        logger.error("Generation evals aborted: %s", e)
        sys.exit(1)