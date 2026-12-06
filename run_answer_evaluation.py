
import json

from src.config import PROJECT_ROOT
from src.answer_evaluator import AnswerEvaluator


def main():

    input_dir = (
        PROJECT_ROOT
        / "results"
        / "experiments"
        / "baseline_v1"
    )

    evaluator = AnswerEvaluator()

    experiments = [
        (
            "classic_rag_evaluation_k2.json",
            "classic_rag_answer_quality.json"
        ),
        (
            "graph_rag_evaluation_k2_d3.json",
            "graph_rag_answer_quality.json"
        )
    ]

    for input_name, output_name in experiments:

        input_path = input_dir / input_name

        if not input_path.exists():

            raise FileNotFoundError(
                f"Baseline file not found: {input_path}"
            )

        print("\n" + "=" * 60)
        print(f"ANSWER EVALUATION: {input_name}")
        print("=" * 60)

        evaluation = evaluator.evaluate_file(
            input_path
        )

        evaluator.save(
            evaluation,
            output_name
        )

        print(
            json.dumps(
                evaluation["answer_quality_summary"],
                indent=4,
                ensure_ascii=False
            )
        )


if __name__ == "__main__":
    main()
