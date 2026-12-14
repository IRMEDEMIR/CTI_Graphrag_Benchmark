
import json
import hashlib
from pathlib import Path
from collections import Counter
from statistics import mean, median

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "benchmark_v2"
RAW_DIR = DATA_DIR / "raw_sources"

INPUT_FILES = [
    "mitre_extracted.json",
    "nvd_extracted.json",
    "cisa_extracted.json",
    "external_extracted.json",
]

OUTPUT_PATH = DATA_DIR / "cti_reports_raw.json"
REGISTRY_PATH = DATA_DIR / "source_registry.json"
STATS_PATH = DATA_DIR / "source_statistics.json"

EXPECTED_IDS = {
    f"CTI-{number}"
    for number in range(201, 251)
}

REQUIRED_FIELDS = {
    "id",
    "title",
    "date",
    "source",
    "source_url",
    "accessed_at",
    "source_type",
    "source_document_id",
    "text",
    "content_sha256",
    "entities",
    "relations",
}


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def normalize_url(url):
    return url.strip().lower().rstrip("/")


def load_sources():
    reports = []

    for filename in INPUT_FILES:
        path = RAW_DIR / filename
        records = load_json(path)

        if not isinstance(records, list):
            raise ValueError(
                f"Invalid JSON structure: {filename}"
            )

        reports.extend(records)

        print(
            f"[OK] {filename}: "
            f"{len(records)} sources"
        )

    return sorted(
        reports,
        key=lambda item: item["id"],
    )


def validate_sources(reports):
    errors = []
    warnings = []

    ids = [item["id"] for item in reports]

    urls = [
        normalize_url(item["source_url"])
        for item in reports
    ]

    hashes = [
        item["content_sha256"]
        for item in reports
    ]

    if len(reports) != 50:
        errors.append(
            f"Expected 50 reports, found {len(reports)}"
        )

    if len(ids) != len(set(ids)):
        errors.append("Duplicate report IDs")

    if set(ids) != EXPECTED_IDS:
        errors.append("Unexpected or missing CTI IDs")

    if len(urls) != len(set(urls)):
        errors.append("Duplicate source URLs")

    if len(hashes) != len(set(hashes)):
        errors.append("Duplicate source texts")

    for report in reports:
        report_id = report["id"]

        missing = REQUIRED_FIELDS - set(report)

        if missing:
            errors.append(
                f"{report_id}: missing fields {missing}"
            )
            continue

        text = report["text"]

        if not text.strip():
            errors.append(f"{report_id}: empty text")

        if not report["source_url"].startswith("https://"):
            errors.append(f"{report_id}: invalid URL")

        calculated_hash = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        if calculated_hash != report["content_sha256"]:
            errors.append(
                f"{report_id}: SHA-256 mismatch"
            )

        if not report["date"]:
            warnings.append(
                f"{report_id}: publication date missing"
            )

        word_count = len(text.split())

        if word_count < 50:
            warnings.append(
                f"{report_id}: short text "
                f"({word_count} words)"
            )

        if word_count > 1000:
            warnings.append(
                f"{report_id}: long text "
                f"({word_count} words)"
            )

    # Check overlap with previous datasets.
    previous_paths = [
        ROOT / "data" / "raw" / "cti_reports.json",
        ROOT / "data" / "benchmark" / "cti_reports.json",
    ]

    previous_urls = set()
    previous_document_ids = set()
    previous_hashes = set()

    for path in previous_paths:
        if not path.exists():
            errors.append(
                f"Previous dataset not found: {path}"
            )
            continue

        previous_reports = load_json(path)

        for report in previous_reports:
            if report.get("source_url"):
                previous_urls.add(
                    normalize_url(report["source_url"])
                )

            if report.get("source_document_id"):
                previous_document_ids.add(
                    report["source_document_id"]
                    .strip().lower()
                )

            if report.get("text"):
                previous_hashes.add(
                    hashlib.sha256(
                        report["text"].encode("utf-8")
                    ).hexdigest()
                )

    for report in reports:
        if (
            normalize_url(report["source_url"])
            in previous_urls
        ):
            errors.append(
                f"{report['id']}: previous source URL"
            )

        if (
            report["source_document_id"].strip().lower()
            in previous_document_ids
        ):
            errors.append(
                f"{report['id']}: previous document ID"
            )

        if report["content_sha256"] in previous_hashes:
            errors.append(
                f"{report['id']}: previous source text"
            )

    return errors, warnings


def build_registry(reports):
    registry = []

    for report in reports:
        registry.append({
            "id": report["id"],
            "title": report["title"],
            "source": report["source"],
            "source_url": report["source_url"],
            "source_document_id": (
                report["source_document_id"]
            ),
            "source_type": report["source_type"],
            "date": report["date"],
            "accessed_at": report["accessed_at"],
            "raw_content_sha256": (
                report["content_sha256"]
            ),
            "raw_word_count": len(
                report["text"].split()
            ),
            "collection_status": "collected",
            "content_review_status": "pending",
        })

    return registry


def calculate_statistics(reports):
    lengths = [
        len(report["text"].split())
        for report in reports
    ]

    return {
        "total_reports": len(reports),
        "unique_sources": len({
            normalize_url(report["source_url"])
            for report in reports
        }),
        "total_words": sum(lengths),
        "min_words": min(lengths),
        "max_words": max(lengths),
        "mean_words": round(mean(lengths), 2),
        "median_words": median(lengths),
        "source_distribution": dict(
            Counter(
                report["source"]
                for report in reports
            )
        ),
        "length_distribution": {
            "under_50": sum(
                n < 50 for n in lengths
            ),
            "50_to_150": sum(
                50 <= n <= 150 for n in lengths
            ),
            "151_to_300": sum(
                151 <= n <= 300 for n in lengths
            ),
            "301_to_1000": sum(
                301 <= n <= 1000 for n in lengths
            ),
            "over_1000": sum(
                n > 1000 for n in lengths
            ),
        },
    }


def main():
    reports = load_sources()

    print("-" * 60)

    errors, warnings = validate_sources(reports)

    for warning in warnings:
        print(f"[WARNING] {warning}")

    if errors:
        for error in errors:
            print(f"[ERROR] {error}")

        raise SystemExit(
            "Validation failed. Output not saved."
        )

    registry = build_registry(reports)
    statistics = calculate_statistics(reports)

    save_json(OUTPUT_PATH, reports)
    save_json(REGISTRY_PATH, registry)
    save_json(STATS_PATH, statistics)

    print("-" * 60)
    print("SOURCE VALIDATION PASSED")
    print(f"Reports: {len(reports)}")
    print(f"Errors: {len(errors)}")
    print(f"Warnings: {len(warnings)}")

    print("\nSOURCE STATISTICS")

    print(
        json.dumps(
            statistics,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nOUTPUT FILES")

    print(OUTPUT_PATH)
    print(REGISTRY_PATH)
    print(STATS_PATH)


if __name__ == "__main__":
    main()
