
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "data" / "benchmark_v2" / "raw_sources"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

URL = (
    "https://raw.githubusercontent.com/"
    "mitre-attack/attack-stix-data/master/"
    "enterprise-attack/enterprise-attack.json"
)

response = requests.get(URL, timeout=180)
response.raise_for_status()

data = response.json()

output_path = OUTPUT_DIR / "enterprise-attack.json"

with output_path.open("w", encoding="utf-8") as file:
    json.dump(data, file, ensure_ascii=False, indent=2)

objects = data.get("objects", [])

print("MITRE ATT&CK downloaded successfully.")
print(f"Total STIX objects: {len(objects)}")
print(f"Saved to: {output_path}")
