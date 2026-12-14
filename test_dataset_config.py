
from src.dataset_config import get_dataset_config
from src.data_loader import (
    load_reports,
    reports_to_documents
)


def main():

    pilot = get_dataset_config("pilot")

    benchmark = get_dataset_config("benchmark")

    print("=" * 60)
    print("DATASET CONFIGURATION TEST")
    print("=" * 60)

    print("\nPILOT DATASET")

    print("Name:", pilot.name)
    print("Role:", pilot.role)
    print("Reports:", pilot.reports_path)
    print("Questions:", pilot.questions_path)
    print("Graph V1:", pilot.graph_v1_path)
    print("Graph V2:", pilot.graph_v2_path)

    reports = load_reports(
        pilot.reports_path
    )

    documents = reports_to_documents(
        reports
    )

    legacy_reports = load_reports()

    assert len(reports) == 6

    assert len(documents) == 6

    assert [
        report.model_dump()
        for report in reports
    ] == [
        report.model_dump()
        for report in legacy_reports
    ]

    for report, document in zip(
        reports,
        documents
    ):

        assert document.page_content == report.text

        assert (
            document.metadata["report_id"]
            == report.id
        )

    print("\nLoaded reports:", len(reports))
    print("Converted documents:", len(documents))
    print("Backward compatibility: PASSED")

    print("\nBENCHMARK DATASET")

    print("Name:", benchmark.name)
    print("Role:", benchmark.role)
    print("Reports:", benchmark.reports_path)
    print("Questions:", benchmark.questions_path)
    print("Graph V1:", benchmark.graph_v1_path)
    print("Graph V2:", benchmark.graph_v2_path)

    assert (
        pilot.reports_path
        != benchmark.reports_path
    )

    assert (
        pilot.graph_v1_path
        != benchmark.graph_v1_path
    )

    assert (
        pilot.graph_v2_path
        != benchmark.graph_v2_path
    )

    assert (
        pilot.results_dir
        != benchmark.results_dir
    )

    print("\nDataset path isolation: PASSED")

    print(
        "Benchmark reports exist:",
        benchmark.reports_path.exists()
    )

    print(
        "Benchmark questions exist:",
        benchmark.questions_path.exists()
    )

    benchmark_v2 = get_dataset_config("benchmark_v2")
    configs = [pilot, benchmark, benchmark_v2]
    for field in ("reports_path", "questions_path", "graph_v1_path", "graph_v2_path", "baseline_graph_path", "results_dir"):
        assert len({getattr(c, field) for c in configs}) == 3, field
    assert benchmark_v2.reports_path.parent.name == "benchmark_v2"
    assert benchmark_v2.graph_v1_path.parent.name == "benchmark_v2"
    assert benchmark_v2.results_dir.name == "benchmark_v2"
    assert benchmark_v2.baseline_graph_path == benchmark_v2.graph_v1_path
    print("Benchmark V2 path isolation: PASSED")
    print("\nALL TESTS PASSED")


if __name__ == "__main__":

    main()
