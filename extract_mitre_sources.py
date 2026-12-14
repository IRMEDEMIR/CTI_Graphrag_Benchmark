import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "benchmark_v2"

INPUT_PATH = (
    DATA_DIR / "raw_sources" / "enterprise-attack.json"
)

OUTPUT_PATH = (
    DATA_DIR / "raw_sources" / "mitre_extracted.json"
)

SELECTED_IDS = [
    "G1015",
    "G1004",
    "T1621",
    "T1098.003",
    "T1087.004",
    "G0032",
    "G0094",
    "G0010",
    "T1490",
    "T1489",
    "S1070",
    "T1195.002",
    "T1553.002",
    "S0562",
    "S0559",
    "S0581",
    "M1049",
    "M1047",
    "M1048",
    "M1050",
]


def load_stix_data():
    with INPUT_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_index(objects):
    index = {}

    for obj in objects:

        if obj.get("revoked", False):
            continue

        if obj.get("x_mitre_deprecated", False):
            continue

        references = obj.get("external_references", [])

        for ref in references:

            if ref.get("source_name") != "mitre-attack":
                continue

            external_id = ref.get("external_id")

            if not external_id:
                continue

            index[external_id] = {
                "object": obj,
                "reference": ref,
            }

    return index


def extract_sources(index):
    sources = []
    missing = []

    accessed_at = datetime.now(timezone.utc).date().isoformat()

    for number, mitre_id in enumerate(
        SELECTED_IDS, start=201
    ):

        entry = index.get(mitre_id)

        if entry is None:
            missing.append(mitre_id)
            continue

        obj = entry["object"]
        ref = entry["reference"]

        description = obj.get("description", "").strip()

        if not description:
            missing.append(mitre_id)
            continue

        record = {
            "id": f"CTI-{number}",
            "title": obj.get("name", ""),
            "date": obj.get("modified", "")[:10],
            "source": "MITRE ATT&CK",
            "source_url": ref.get("url", ""),
            "accessed_at": accessed_at,
            "source_type": obj.get("type", ""),
            "source_document_id": mitre_id,
            "stix_id": obj.get("id", ""),
            "text": description,
            "content_sha256": hashlib.sha256(
                description.encode("utf-8")
            ).hexdigest(),
            "entities": [],
            "relations": [],
        }

        sources.append(record)

        print(
            f"[OK] {record['id']} | "
            f"{mitre_id} | "
            f"{record['title']} | "
            f"{len(description.split())} words"
        )

    return sources, missing


def main():
    data = load_stix_data()

    objects = data.get("objects", [])

    print(f"Total STIX objects: {len(objects)}")

    index = build_index(objects)

    print(f"Indexed ATT&CK IDs: {len(index)}")
    print("-" * 60)

    sources, missing = extract_sources(index)

    if missing:
        print("\nMissing or empty sources:", missing)
        raise SystemExit(
            "Extraction incomplete. Output not saved."
        )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            sources,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("-" * 60)
    print(f"Extracted sources: {len(sources)}")
    print(f"Missing sources: {len(missing)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()