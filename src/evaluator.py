
import json
from pathlib import Path
from collections import defaultdict
from time import perf_counter, sleep
from langchain_google_genai.chat_models import GoogleRateLimitError

from pydantic import BaseModel

from src.config import PROJECT_ROOT
from src.metrics import evaluate_retrieval, mean_metric


class EvaluationQuestion(BaseModel):

    id: str
    category: str
    question: str
    ground_truth: str
    relevant_report_ids: list[str]
    answerable: bool
    required_facts: list[str]


def load_questions(questions_path=None):

    questions_path = Path(questions_path) if questions_path is not None else (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "questions.json"
    )

    with open(
        questions_path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    questions = [
        EvaluationQuestion.model_validate(item)
        for item in data
    ]

    question_ids = [
        question.id
        for question in questions
    ]

    if not questions:
        raise ValueError("Evaluation dataset is empty.")

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate question IDs.")

    return questions


class Evaluator:

    def __init__(self, questions, k=2):

        self.questions = questions
        self.k = k

    def answer_with_retry(self, rag, question, max_attempts=4):

        for attempt in range(max_attempts):

            try:

                return rag.answer(question)

            except GoogleRateLimitError:

                if attempt == max_attempts - 1:
                    raise

                wait_time = 60 * (attempt + 1)

                print(
                    f"  Rate limit reached. "
                    f"Retrying in {wait_time} seconds..."
                )

                sleep(wait_time)

    def evaluate_question(self, rag, question):
        result = self.answer_with_retry(rag, question.question)
        if question.answerable:

            retrieval_metrics = evaluate_retrieval(
                retrieved_ids=result[
                    "retrieved_report_ids"
                ],
                relevant_ids=question.relevant_report_ids,
                k=self.k
            )

        else:

            retrieval_metrics = {
                "precision_at_k": None,
                "recall_at_k": None,
                "f1_score": None,
                "reciprocal_rank": None,
                "hit_at_k": None
            }

        result.update({
            "question_id": question.id,
            "category": question.category,
            "ground_truth": question.ground_truth,
            "relevant_report_ids":
                question.relevant_report_ids,
            "answerable": question.answerable,
            "required_facts": question.required_facts,
            "retrieval_metrics": retrieval_metrics
        })

        return result

    def evaluate_system(self, rag):

        results = []

        start = perf_counter()

        total_questions = len(self.questions)

        for index, question in enumerate(
            self.questions,
            start=1
        ):

            print(
                f"[{index}/{total_questions}] "
                f"{question.id} - "
                f"{question.category}"
            )

            sleep(5)

            result = self.evaluate_question(rag, question)
            retrieval_metrics = result["retrieval_metrics"]

            results.append(result)

            print(
                "  Retrieved:",
                result["retrieved_report_ids"]
            )

            print(
                "  Recall:",
                retrieval_metrics["recall_at_k"]
            )

            print(
                "  Total time:",
                round(result["total_time_seconds"], 4)
            )

        elapsed_time = perf_counter() - start

        summary = self.summarize(results)

        summary["evaluation_time_seconds"] = elapsed_time

        return {
            "summary": summary,
            "results": results
        }

    def summarize(self, results):

        retrieval_metric_names = [
            "precision_at_k",
            "recall_at_k",
            "f1_score",
            "reciprocal_rank",
            "hit_at_k"
        ]

        summary = {
            "system": results[0]["system"],
            "question_count": len(results),
            "answerable_count": sum(
                result["answerable"]
                for result in results
            ),
            "k": self.k
        }

        for metric in retrieval_metric_names:

            summary[f"mean_{metric}"] = mean_metric([
                result["retrieval_metrics"][metric]
                for result in results
            ])

        performance_metrics = [
            "retrieval_time_seconds",
            "generation_time_seconds",
            "total_time_seconds",
            "context_characters",
            "retrieved_document_count"
        ]

        for metric in performance_metrics:

            summary[f"mean_{metric}"] = mean_metric([
                result.get(metric)
                for result in results
            ])

        for token_type in [
            "input_tokens",
            "output_tokens",
            "total_tokens"
        ]:

            summary[f"mean_{token_type}"] = mean_metric([
                (result.get("usage_metadata") or {}).get(
                    token_type
                )
                for result in results
            ])

        summary["indexing_time_seconds"] = (
            results[0].get("indexing_time_seconds")
        )

        categories = defaultdict(list)

        for result in results:

            categories[result["category"]].append(
                result
            )

        summary["category_metrics"] = {}

        for category, items in categories.items():

            category_summary = {
                "question_count": len(items)
            }

            for metric in retrieval_metric_names:

                category_summary[metric] = mean_metric([
                    item["retrieval_metrics"][metric]
                    for item in items
                ])

            category_summary["mean_total_time"] = (
                mean_metric([
                    item["total_time_seconds"]
                    for item in items
                ])
            )

            summary["category_metrics"][category] = (
                category_summary
            )

        return summary

    @staticmethod
    def save(evaluation, filename):

        output_path = (
            PROJECT_ROOT
            / "results"
            / "metrics"
            / filename
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                evaluation,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(f"\nEvaluation saved: {output_path}")

        return output_path
