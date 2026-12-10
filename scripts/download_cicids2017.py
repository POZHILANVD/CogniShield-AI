"""Download verified CIC-IDS2017 flow-feature Parquet files (no PCAP payloads)."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


DATASET_ID = "bvsam/cic-ids-2017"
REVISION = "70bac6246d99cf046186a02e1cce6883e2ffe7ea"
FILES = (
    ("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet", 22188516, "022ab31ab239f07e11a6458ee771eea0317a001d68398242cb36f5a4be66f972"),
    ("Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv.parquet", 15688379, "a49a5f5230ef15fbd60079a93db12c5a549913dfed66a142592c27c7264b08d7"),
    ("Friday-WorkingHours-Morning.pcap_ISCX.csv.parquet", 19352181, "e3cb0a243142fca1cfe0cd69437fa930a047f550c71353d34afbf618bd120427"),
    ("Monday-WorkingHours.pcap_ISCX.csv.parquet", 57011041, "fd6f986b33712f1986e6057c60f88b729d6e39a93bd107a6b0a53ae33958a22e"),
    ("Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv.parquet", 24090104, "453bcb6400cf1cff4bd00404a3134f23e28b8541c7346566d984c733f3e62362"),
    ("Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv.parquet", 17249369, "86ccdefdcd9c85e5d8fa159412d7402a66e97b9d9453c17de0156ac0c6999cc7"),
    ("Tuesday-WorkingHours.pcap_ISCX.csv.parquet", 45553171, "9fda00044283648f09ce6257a6bddc39c4e3a967d7a609ff808247727a4fcabb"),
    ("Wednesday-workingHours.pcap_ISCX.csv.parquet", 67414946, "3dd43daf2148052d76c2b8daa742a911e066c4d3cd4ba4ce933e53ccd1544592"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(output_dir: Path, filename: str, expected_size: int, expected_sha256: str) -> None:
    destination = output_dir / filename
    if destination.exists():
        if destination.stat().st_size == expected_size and sha256_file(destination) == expected_sha256:
            print(f"Verified existing file: {destination}")
            return
        raise ValueError(f"Existing file failed integrity verification: {destination}")

    url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/machine_learning/{filename}"
    request = Request(url, headers={"User-Agent": "CogniShield-CICIDS2017-downloader/1.0"})
    partial = destination.with_suffix(destination.suffix + ".part")
    downloaded = 0
    digest = hashlib.sha256()
    completed = False

    try:
        with urlopen(request, timeout=90) as response, partial.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                digest.update(chunk)
                downloaded += len(chunk)

        if downloaded != expected_size:
            raise ValueError(
                f"Unexpected size for {filename}: expected {expected_size}, received {downloaded}"
            )
        if digest.hexdigest() != expected_sha256:
            raise ValueError(f"SHA-256 verification failed for {filename}")

        partial.replace(destination)
        completed = True
        print(f"Downloaded and verified: {destination}")
    finally:
        if not completed and partial.exists():
            partial.unlink()


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    default_dir = Path(os.environ.get("COGNISHIELD_RAW_DATA_DIR", project_root / "raw_data"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for filename, size, digest in FILES:
        download_file(args.output_dir, filename, size, digest)

    manifest = {
        "dataset_id": DATASET_ID,
        "revision": REVISION,
        "source": f"https://huggingface.co/datasets/{DATASET_ID}",
        "citation": "Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani, ICISSP 2018.",
        "files": [
            {"filename": name, "size_bytes": size, "sha256": digest}
            for name, size, digest in FILES
        ],
    }
    manifest_path = args.output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Dataset manifest: {manifest_path}")


if __name__ == "__main__":
    main()
