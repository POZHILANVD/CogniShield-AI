"""Download one pinned CICIDS2018 flow capture for external evaluation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


DATASET_ID = "c01dsnap/CIC-IDS2018"
REVISION = "236baa10495af451de38485123a90f60e7632bbd"
FILENAME = "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"
FILE_SIZE = 107_842_858
FILE_SHA256 = "b0534c5d7d8b41e03df71c6966c995d116a8ed28e61f377c8b14cdf5d28f4edf"
SOURCE_PAGE = f"https://huggingface.co/datasets/{DATASET_ID}/tree/{REVISION}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    output_dir: Path,
    filename: str = FILENAME,
    expected_size: int = FILE_SIZE,
    expected_sha256: str = FILE_SHA256,
) -> Path:
    destination = output_dir / filename
    if destination.exists():
        if (
            destination.stat().st_size != expected_size
            or sha256_file(destination) != expected_sha256
        ):
            raise ValueError(f"Existing file failed integrity verification: {destination}")
        print(f"Verified existing file: {destination}")
        return destination

    url = (
        f"https://huggingface.co/datasets/{DATASET_ID}/resolve/"
        f"{REVISION}/{filename}"
    )
    request = Request(url, headers={"User-Agent": "CogniShield-CICIDS2018-evaluator/1.0"})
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
                f"Unexpected size: expected {expected_size}, received {downloaded}"
            )
        if digest.hexdigest() != expected_sha256:
            raise ValueError("SHA-256 verification failed.")

        partial.replace(destination)
        completed = True
        print(f"Downloaded and verified: {destination}")
        return destination
    finally:
        if not completed and partial.exists():
            partial.unlink()


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    default_dir = Path(
        os.environ.get(
            "COGNISHIELD_EXTERNAL_DATA_DIR",
            str(project_root / "external_data"),
        )
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    capture = download_file(args.output_dir)
    manifest = {
        "dataset_id": DATASET_ID,
        "revision": REVISION,
        "source_page": SOURCE_PAGE,
        "filename": FILENAME,
        "size_bytes": FILE_SIZE,
        "sha256": FILE_SHA256,
        "citation": (
            "CSE-CIC-IDS2018 dataset; cite the dataset and original source when "
            "using or redistributing these data."
        ),
    }
    manifest_path = args.output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified capture: {capture}")
    print(f"Dataset manifest: {manifest_path}")


if __name__ == "__main__":
    main()
