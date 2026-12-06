
import json
import re

from collections import defaultdict
from statistics import mean
from pathlib import Path

from src.config import PROJECT_ROOT
from src.answer_annotations import get_semantic_annotations

# Preliminary semantic annotations.
# These labels belong only to the baseline experiment.

BASELINE_FAILED_QUESTIONS = {
    "Classic RAG": {
        "Q008",
        "Q009"
    },
    "GraphRAG": {
        "Q005",
        "Q010",
        "Q013"
    }
}


class AnswerEvaluator:

    def __init__(self):

        self.results_dir = (
            PROJECT_ROOT
            / "results"
            / "metrics"
        )

    @staticmethod
    def extract_citations(answer):

        citations = re.findall(
            r"\bCTI-\d+\b",
            answer,
            flags=re.IGNORECASE
        )

        return sorted({
            citation.upper()
            for citation in citations
        })

    @staticmethod
    def evaluate_citation_validity(
        citations,
        retrieved_ids
    ):

        if not citations:
            return None

        retrieved_ids = set(retrieved_ids)

        valid_citations = [
            citation
            for citation in citations
            if citation in retrieved_ids
        ]

        return len(valid_citations) / len(citations)

    @staticmethod
    def evaluate_baseline_answer(result):

        system = result["system"]
        question_id = result["question_id"]
        answerable = result["answerable"]

        if system not in BASELINE_FAILED_QUESTIONS:
            raise ValueError(
                f"Unknown baseline system: {system}"
            )

        expected_ids = {
            f"Q{i:03d}"
            for i in range(1, 21)
        }

        if question_id not in expected_ids:
            raise ValueError(
                f"Unknown baseline question: {question_id}"
            )

        if answerable:

            correct = int(
                question_id not in
                BASELINE_FAILED_QUESTIONS[system]
            )

            return {
                "answer_correctness": correct,
                "abstained": not bool(correct),
                "abstention_correctness": None,
                "overall_correctness": correct
            }

        return {
            "answer_correctness": None,
            "abstained": True,
            "abstention_correctness": 1,
            "overall_correctness": 1
        }

    @staticmethod
    def mean_valid(values):

        valid_values = [
            value
            for value in values
            if value is not None
        ]

        if not valid_values:
            return None

        return mean(valid_values)

    def evaluate_file(self, input_path):

        with open(
            input_path,
            "r",
            encoding="utf-8"
        ) as file:

            evaluation = json.load(file)

        results = evaluation["results"]

        if len(results) != 20:
            raise ValueError(
                "Expected 20 baseline results."
            )

        evaluated_results = []

        for result in results:

            citations = self.extract_citations(
                result["answer"]
            )

            citation_validity = (
                self.evaluate_citation_validity(
                    citations,
                    result["retrieved_report_ids"]
                )
            )

            quality_metrics = (
                self.evaluate_baseline_answer(result)
            )

            quality_metrics.update({
                "citations": citations,
                "citation_count": len(citations),
                "citation_validity": citation_validity
            })

            quality_metrics.update(
                get_semantic_annotations(result)
            )

            if not citations:
                quality_metrics["citation_accuracy"] = None

            evaluated_result = {
                **result,
                "answer_quality": quality_metrics
            }

            evaluated_results.append(
                evaluated_result
            )

        summary = self.summarize(
            evaluated_results
        )

        return {
            "annotation_method":
                "Preliminary semantic baseline annotation",
            "independent_validation": False,
            "retrieval_summary": evaluation["summary"],
            "answer_quality_summary": summary,
            "results": evaluated_results
        }

    def summarize(self, results):

        quality = [
            result["answer_quality"]
            for result in results
        ]

        answerable_results = [
            result
            for result in results
            if result["answerable"]
        ]

        unanswerable_results = [
            result
            for result in results
            if not result["answerable"]
        ]

        summary = {
            "system": results[0]["system"],

            "question_count": len(results),

            "answerable_count":
                len(answerable_results),

            "unanswerable_count":
                len(unanswerable_results),

            "answer_accuracy":
                self.mean_valid([
                    item["answer_correctness"]
                    for item in quality
                ]),

            "overall_accuracy":
                self.mean_valid([
                    item["overall_correctness"]
                    for item in quality
                ]),

            "abstention_accuracy":
                self.mean_valid([
                    item["abstention_correctness"]
                    for item in quality
                ]),

            "false_abstention_rate":
                self.mean_valid([
                    int(
                        result["answer_quality"]["abstained"]
                    )
                    for result in answerable_results
                ]),

            "mean_citation_validity":
                self.mean_valid([
                    item["citation_validity"]
                    for item in quality
                ]),

            "citation_presence_rate":
                mean([
                    int(item["citation_count"] > 0)
                    for item in quality
                ]),

            "mean_fact_coverage":
                self.mean_valid([
                    item["fact_coverage"]
                    for item in quality
                ]),

            "mean_faithfulness":
                self.mean_valid([
                    item["faithfulness"]
                    for item in quality
                ]),

            "mean_citation_accuracy":
                self.mean_valid([
                    item["citation_accuracy"]
                    for item in quality
                ]),

            "hallucination_rate":
                self.mean_valid([
                    item["hallucination"]
                    for item in quality
                ]),

            "faithfulness_evaluated_count":
                sum(
                    item["faithfulness"] is not None
                    for item in quality
                ),

            "citation_accuracy_evaluated_count":
                sum(
                    item["citation_accuracy"] is not None
                    for item in quality
                )
        }

        categories = defaultdict(list)

        for result in results:

            categories[
                result["category"]
            ].append(
                result["answer_quality"]
            )

        summary["category_metrics"] = {}

        for category, items in categories.items():

            summary["category_metrics"][category] = {

                "question_count": len(items),

                "answer_accuracy":
                    self.mean_valid([
                        item["answer_correctness"]
                        for item in items
                    ]),

                "abstention_accuracy":
                    self.mean_valid([
                        item["abstention_correctness"]
                        for item in items
                    ]),

                "overall_accuracy":
                    self.mean_valid([
                        item["overall_correctness"]
                        for item in items
                    ])
            }

        return summary

    def save(self, evaluation, filename):

        output_path = (
            self.results_dir / filename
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

        print(f"\nSaved: {output_path}")

        return output_path
