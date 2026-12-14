
import json
import time
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "benchmark_v2"
RAW_DIR = DATA_DIR / "raw_sources"

RAW_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RAW_DIR / "nvd_extracted.json"

API_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"

SELECTED_IDS = [
    "CVE-2023-34362",
    "CVE-2023-46805",
    "CVE-2024-21887",
    "CVE-2023-3519",
    "CVE-2023-27997",
    "CVE-2024-21762",
    "CVE-2023-20198",
    "CVE-2023-20273",
    "CVE-2024-3403",
    "CVE-2024-3094",
]


def fetch_cve(cve_id):
    for attempt in range(3):
        try:
            response = requests.get(
                API_URL,
                params={"cveId": cve_id},
                timeout=60,
            )

            response.raise_for_status()

            data = response.json()

            vulnerabilities = data.get(
                "vulnerabilities", []
            )

            if len(vulnerabilities) != 1:
                raise ValueError(
                    f"Unexpected result for {cve_id}"
                )

            cve = vulnerabilities[0]["cve"]

            if cve["id"] != cve_id:
                raise ValueError("CVE ID mismatch")

            if cve.get("vulnStatus") == "Rejected":
                raise ValueError("Rejected CVE")

            return data, cve

        except (requests.RequestException, ValueError) as error:
            print(
                f"[RETRY {attempt + 1}/3] "
                f"{cve_id}: {error}"
            )

            if attempt < 2:
                time.sleep(30)

    raise RuntimeError(
        f"Could not retrieve {cve_id}"
    )


def extract_text(cve):
    descriptions = [
        item["value"].strip()
        for item in cve.get("descriptions", [])
        if item.get("lang") == "en"
    ]

    if not descriptions:
        raise ValueError("No English description")

    parts = [
        f"Vulnerability: {cve['id']}.",
        *descriptions,
    ]

    metrics = cve.get("metrics", {})

    for version in [
        "cvssMetricV40",
        "cvssMetricV31",
        "cvssMetricV30",
        "cvssMetricV2",
    ]:
        entries = metrics.get(version, [])

        if not entries:
            continue

        primary = next(
            (
                item for item in entries
                if item.get("type") == "Primary"
            ),
            entries[0],
        )

        cvss = primary.get("cvssData", {})

        score = cvss.get("baseScore")
        severity = cvss.get(
            "baseSeverity",
            primary.get("baseSeverity")
        )

        if score is not None:
            parts.append(
                f"CVSS version {cvss.get('version')}: "
                f"base score {score}."
            )

        if severity:
            parts.append(
                f"Base severity: {severity}."
            )

        break

    weaknesses = set()

    for weakness in cve.get("weaknesses", []):
        for item in weakness.get("description", []):
            value = item.get("value", "")

            if value.startswith("CWE-"):
                weaknesses.add(value)

    if weaknesses:
        parts.append(
            "Associated weaknesses: "
            + ", ".join(sorted(weaknesses))
            + "."
        )

    return "\n\n".join(parts)


def main():
    sources = []
    failed = []

    accessed_at = datetime.now(
        timezone.utc
    ).date().isoformat()

    for number, cve_id in enumerate(
        SELECTED_IDS, start=221
    ):
        try:
            raw_data, cve = fetch_cve(cve_id)

            raw_path = RAW_DIR / f"{cve_id}.json"

            raw_path.write_text(
                json.dumps(
                    raw_data,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            text = extract_text(cve)

            record = {
                "id": f"CTI-{number}",
                "title": cve_id,
                "date": cve.get("published", "")[:10],
                "source": "NVD",
                "source_url": (
                    "https://nvd.nist.gov/vuln/detail/"
                    + cve_id
                ),
                "accessed_at": accessed_at,
                "source_type": "vulnerability_record",
                "source_document_id": cve_id,
                "text": text,
                "content_sha256": hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest(),
                "entities": [],
                "relations": [],
            }

            sources.append(record)

            print(
                f"[OK] {record['id']} | "
                f"{cve_id} | "
                f"{len(text.split())} words"
            )

        except Exception as error:
            failed.append(cve_id)
            print(f"[ERROR] {cve_id}: {error}")

        if number != 230:
            time.sleep(7)

    if failed:
        print("Failed sources:", failed)
        raise SystemExit(
            "Collection incomplete. Output not saved."
        )

    OUTPUT_PATH.write_text(
        json.dumps(
            sources,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("-" * 60)
    print(f"Extracted sources: {len(sources)}")
    print(f"Failed sources: {len(failed)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
