
import json
import re
import hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "benchmark_v2"


def load_json(filename):
    return json.loads(
        (DATA_DIR / filename).read_text(
            encoding="utf-8"
        )
    )


def digest(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def normalize_identifiers(text):
    text = text.upper()

    text = re.sub(
        r"[\(\[]\s*(CVE|CWE)\s*[\)\]]",
        r"\1",
        text,
    )

    text = re.sub(
        r"\s*[-–—]\s*",
        "-",
        text,
    )

    return text


def extract_identifiers(text):
    text = normalize_identifiers(text)

    pattern = (
        r"\b(?:"
        r"CVE-\d{4}-\d+|"
        r"CWE-\d+|"
        r"T\d{4}(?:\.\d{3})?|"
        r"M\d{4}|"
        r"G\d{4}|"
        r"S\d{4}"
        r")\b"
    )

    return set(re.findall(pattern, text))


def main():
    raw = load_json("cti_reports_raw.json")
    cleaned = load_json("cti_reports_cleaned.json")
    candidates = load_json("cti_reports_candidate.json")
    audit = load_json("summary_audit.json")

    expected_ids = {
        f"CTI-{i}" for i in range(201, 251)
    }

    for records in (raw, cleaned, candidates, audit):
        assert len(records) == 50
        assert {r["id"] for r in records} == expected_ids

    raw_map = {r["id"]: r for r in raw}
    clean_map = {r["id"]: r for r in cleaned}
    audit_map = {r["id"]: r for r in audit}

    results = []
    errors = []
    flagged = []

    for report in candidates:
        rid = report["id"]
        source = clean_map[rid]
        original = raw_map[rid]
        log = audit_map[rid]

        text = report["text"]
        source_text = source["text"]

        method = report["preprocessing_method"]
        words = len(text.split())

        issues = []

        if digest(text) != report["content_sha256"]:
            issues.append("Candidate hash mismatch")

        if digest(source_text) != report["cleaned_content_sha256"]:
            issues.append("Cleaned hash mismatch")

        if digest(original["text"]) != report["raw_content_sha256"]:
            issues.append("Raw hash mismatch")

        if words != log["final_words"]:
            issues.append("Audit word count mismatch")

        if method != log["method"]:
            issues.append("Audit method mismatch")

        if method == "cleaned_original":
            if text != source_text:
                issues.append("Preserved text changed")

        elif method == "llm_summary":
            if not 150 <= words <= 300:
                issues.append("Invalid summary length")

        else:
            issues.append("Unknown preprocessing method")

        source_ids = extract_identifiers(source_text)
        summary_ids = extract_identifiers(text)

        added_ids = sorted(summary_ids - source_ids)
        omitted_ids = sorted(source_ids - summary_ids)

        if issues:
            errors.append(rid)

        if added_ids:
            flagged.append(rid)

        results.append({
            "id": rid,
            "title": report["title"],
            "method": method,
            "structural_issues": issues,
            "source_identifiers": sorted(source_ids),
            "candidate_identifiers": sorted(summary_ids),
            "unsupported_identifier_candidates": added_ids,
            "omitted_identifiers": omitted_ids,
            "semantic_review_status": "pending",
        })

        status = "PASS"

        if issues:
            status = "ERROR"
        elif added_ids:
            status = "REVIEW"

        print(f"[{status}] {rid}")

        if added_ids:
            print("  New identifiers:", added_ids)

    methods = Counter(
        r["preprocessing_method"]
        for r in candidates
    )

    validation = {
        "total_reports": len(candidates),
        "total_words": sum(
            len(r["text"].split())
            for r in candidates
        ),
        "preprocessing_distribution": dict(methods),
        "structural_errors": errors,
        "flagged_reports": flagged,
        "semantic_validation_completed": False,
        "reports": results,
    }

    output_path = DATA_DIR / "content_validation.json"

    output_path.write_text(
        json.dumps(
            validation,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("-" * 60)
    print("Reports:", len(candidates))
    print("Structural errors:", len(errors))
    print("Flagged reports:", len(flagged))
    print("Flagged IDs:", flagged)
    print("Semantic validation: PENDING")
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
