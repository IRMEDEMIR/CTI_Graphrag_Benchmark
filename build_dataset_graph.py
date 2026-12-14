import argparse
import json
from src.dataset_config import get_dataset_config
from src.data_loader import load_reports
from src.graph_builder import GraphBuilder
from src.graph_builder_v2 import GraphBuilderV2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["pilot", "benchmark", "benchmark_v2"], required=True)
    parser.add_argument("--stage", choices=["v1", "v2"], required=True)
    args = parser.parse_args()
    config = get_dataset_config(args.dataset)
    output = config.graph_v1_path if args.stage == "v1" else config.graph_v2_path
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    reports = load_reports(config.reports_path)
    if args.stage == "v1":
        builder = GraphBuilder()
        builder.build(reports)
        if builder.extraction_errors:
            raise RuntimeError(f"Extraction failed: {builder.extraction_errors}")
        if not builder.graph.number_of_edges():
            raise RuntimeError("No semantic edges extracted.")
        builder.save(output, overwrite=False)
    else:
        baseline = config.baseline_graph_path
        data = json.loads(baseline.read_text(encoding="utf-8"))
        if data["metadata"].get("extraction_errors"):
            raise RuntimeError("Baseline contains extraction errors.")
        by_id = {r.id: r for r in reports}
        for edge in data["graph"]["edges"]:
            report = by_id.get(edge.get("source_id"))
            if report is None or not edge.get("evidence") or edge["evidence"] not in report.text:
                raise ValueError("Baseline evidence does not match dataset.")
        builder = GraphBuilderV2(baseline_path=baseline)
        builder.build(reports)
        builder.save(reports, output, overwrite=False)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
