import logging
import sys

import ollama

from rag_and_evals.retrieval.retrieval import Retriever, RetrievalError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("generation")


class GenerationError(Exception):
    pass


class PromptBuilder:
    SYSTEM = (
        "You are a clinical guidelines assistant. Answer the question using only the context provided. "
        "If the context does not contain the answer, reply exactly: "
        "'I don't know based on the provided context.' "
        "Keep the answer short and cite the page numbers you used."
    )

    def __init__(self, max_context_chars: int = 6000):
        self.max_context_chars = max_context_chars

    def build(self, question: str, hits: list[dict]) -> tuple[str, list[dict]]:
        used, blocks, total = [], [], 0
        for hit in hits:
            block = f"[page {hit['page']}]\n{hit['text']}"
            if total + len(block) > self.max_context_chars:
                logger.warning("Context budget reached, dropped chunks from rank %d onward", hit["rank"])
                break
            blocks.append(block)
            used.append(hit)
            total += len(block)
        context = "\n\n".join(blocks)
        prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        logger.info("Prompt built | chunks=%d/%d | context_chars=%d", len(used), len(hits), total)
        return prompt, used


class Generator:
    def __init__(
            self,
            collection: str,
            llm_model: str = "gemma3",
            ollama_host: str = "http://localhost:11434",
            k: int = 5,
    ):
        self.llm_model = llm_model
        self.k = k
        self.retriever = Retriever(collection=collection)
        self.prompt_builder = PromptBuilder()
        self.ollama = ollama.Client(host=ollama_host)

    def answer(self, question: str) -> dict:
        hits = self.retriever.retrieve(question, k=self.k)
        prompt, used = self.prompt_builder.build(question, hits)
        try:
            response = self.ollama.chat(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": PromptBuilder.SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                options={"temperature": 0},
            )
            text = response.message.content.strip()
        except Exception as e:
            logger.exception("Generation failed, is Ollama running and the model pulled?")
            raise GenerationError(f"Generation failed: {e}") from e
        if not text:
            raise GenerationError("Model returned an empty answer")
        logger.info("Answer generated | chars=%d | %s", len(text), text[:120].replace("\n", " "))
        return {
            "question": question,
            "answer": text,
            "contexts": [h["text"] for h in used],
            "pages": [h["page"] for h in used],
        }


if __name__ == "__main__":
    try:
        # question = "What is the empirical antibiotic, dose and duration for typhoid fever?"
        question = "What is the omeprazole-based triple regimen for eradication of H. pylori?"
        generator = Generator(collection="stg_recursive_1000")
        result = generator.answer(question=question)
        logger.info("Pages used: %s", result["pages"])
        logger.info("Final answer: %s", result["answer"])
    except (GenerationError, RetrievalError) as e:
        logger.error("Generation aborted: %s", e)
        sys.exit(1)