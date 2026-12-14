
from dataclasses import dataclass
from pathlib import Path

from src.config import PROJECT_ROOT


@dataclass(frozen=True)
class DatasetConfig:

    name: str
    role: str

    reports_path: Path
    questions_path: Path

    graph_v1_path: Path
    graph_v2_path: Path

    baseline_graph_path: Path
    results_dir: Path


def get_dataset_config(
    dataset: str = "pilot"
) -> DatasetConfig:

    dataset = dataset.strip().lower()

    if dataset == "pilot":

        return DatasetConfig(
            name="pilot",
            role="development_pilot",

            reports_path=(
                PROJECT_ROOT / "data" / "raw"
                / "cti_reports.json"
            ),

            questions_path=(
                PROJECT_ROOT / "data" / "raw"
                / "questions.json"
            ),

            graph_v1_path=(
                PROJECT_ROOT / "data" / "processed"
                / "graph.json"
            ),

            graph_v2_path=(
                PROJECT_ROOT / "data" / "processed"
                / "graph_v2.json"
            ),

            baseline_graph_path=(
                PROJECT_ROOT / "results"
                / "experiments" / "baseline_v1"
                / "graph.json"
            ),

            results_dir=(
                PROJECT_ROOT / "results" / "metrics"
            )
        )

    if dataset in ("benchmark", "benchmark_v2"):

        data_dir = (
            PROJECT_ROOT / "data" / dataset
        )

        graph_dir = (
            PROJECT_ROOT / "data" / "processed"
            / dataset
        )

        return DatasetConfig(
            name=dataset,
            role="independent_test",

            reports_path=data_dir / "cti_reports.json",

            questions_path=data_dir / "questions.json",

            graph_v1_path=graph_dir / "graph_v1.json",

            graph_v2_path=graph_dir / "graph_v2.json",

            baseline_graph_path=(
                graph_dir / "graph_v1.json"
            ),

            results_dir=(
                PROJECT_ROOT / "results"
                / "experiments" / dataset
            )
        )

    raise ValueError(
        f"Unknown dataset: {dataset}. "
        "Expected 'pilot', 'benchmark' or 'benchmark_v2'."
    )
