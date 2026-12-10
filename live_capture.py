"""Ingest authorized CICIDS-compatible flow CSV records into CogniShield.

This bridge does not capture packets or scan networks. Use it only with flow
records exported from network segments that you are authorized to monitor.
"""

import argparse
import csv
from http.cookiejar import CookieJar
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPCookieProcessor, Request, build_opener

from core.feature_schema import resolve_feature_positions
from dotenv import load_dotenv


def _validate_api_url(api_url: str) -> str:
    parsed = urlparse(api_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("API URL must be an absolute HTTP or HTTPS URL.")
    if parsed.scheme != "https" and parsed.hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        raise ValueError("Non-loopback telemetry endpoints require HTTPS.")
    return api_url.rstrip("/")


def _request_json(opener, api_url: str, path: str, payload=None):
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = Request(f"{api_url}{path}", data=body, headers=headers)
    with opener.open(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def _iter_csv_rows(
    path: Path, follow: bool, poll_seconds: float
) -> Iterator[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        first_line = source.readline()
        if not first_line:
            raise ValueError("The flow CSV is empty.")
        headers = next(csv.reader([first_line]))
        headers = [header.strip() for header in headers]
        if not headers or any(not header for header in headers):
            raise ValueError("The flow CSV must have non-empty column names.")

        while True:
            row_start = source.tell()
            line = source.readline()
            if not line:
                if not follow:
                    return
                time.sleep(poll_seconds)
                continue
            if not line.endswith(("\n", "\r")) and follow:
                source.seek(row_start)
                time.sleep(poll_seconds)
                continue
            if not line.strip():
                continue

            parsed_rows = list(csv.reader([line]))
            if len(parsed_rows) != 1 or len(parsed_rows[0]) != len(headers):
                raise ValueError(
                    f"Malformed flow row near byte offset {row_start}; "
                    "expected one value for each CSV column."
                )
            yield dict(zip(headers, parsed_rows[0], strict=True))


def _prepare_feature_vector(
    row: dict[str, str],
    feature_columns: list[str],
    row_number: int,
    feature_aliases: dict[str, list[str]] | None = None,
) -> list[float]:
    positions = resolve_feature_positions(
        list(row),
        feature_columns,
        feature_aliases or {},
        source_description=f"Flow row {row_number}",
    )
    row_values = list(row.values())
    try:
        features = [float(row_values[position]) for position in positions]
    except ValueError as exc:
        raise ValueError(f"Flow row {row_number} contains a non-numeric feature.") from exc
    if not all(math.isfinite(value) for value in features):
        raise ValueError(f"Flow row {row_number} contains a non-finite feature.")
    return features


def main() -> int:
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="Authorized flow CSV")
    parser.add_argument(
        "--authorized",
        action="store_true",
        help="Confirm that you are authorized to ingest these network-flow records",
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("COGNISHIELD_API_URL", "http://127.0.0.1:8000"),
    )
    parser.add_argument(
        "--sensor-id", default=os.getenv("COGNISHIELD_SENSOR_ID", "local-flow-sensor")
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.25,
        help="Minimum seconds between API submissions (0-60)",
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help="Wait for an authorized exporter to append additional complete CSV rows",
    )
    parser.add_argument(
        "--max-flows",
        type=int,
        default=10000,
        help="Maximum rows to submit (1-100000); use 0 only for --follow",
    )
    args = parser.parse_args()

    if not args.authorized:
        parser.error("pass --authorized only after confirming monitoring permission")
    if not args.csv.is_file():
        parser.error(f"flow CSV does not exist: {args.csv}")
    if not args.sensor_id.strip() or len(args.sensor_id) > 64:
        parser.error("--sensor-id must contain between 1 and 64 characters")
    if not math.isfinite(args.interval) or not 0 <= args.interval <= 60:
        parser.error("--interval must be between 0 and 60 seconds")
    if args.max_flows < 0 or args.max_flows > 100000:
        parser.error("--max-flows must be between 0 and 100000")
    if args.max_flows == 0 and not args.follow:
        parser.error("--max-flows 0 is permitted only with --follow")

    try:
        api_url = _validate_api_url(args.api_url)
    except ValueError as exc:
        parser.error(str(exc))

    username = os.getenv("COGNISHIELD_AUTH_USERNAME", "")
    password = os.getenv("COGNISHIELD_AUTH_PASSWORD", "")
    if not username or not password:
        parser.error(
            "Set COGNISHIELD_AUTH_USERNAME and COGNISHIELD_AUTH_PASSWORD "
            "in the process environment."
        )

    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    try:
        _request_json(
            opener,
            api_url,
            "/api/auth/login",
            {"username": username, "password": password},
        )
        schema = _request_json(opener, api_url, "/api/telemetry/schema")
        feature_columns = schema["feature_columns"]
        feature_aliases = schema.get("feature_aliases", {})
        if not isinstance(feature_columns, list) or not feature_columns:
            raise ValueError("API returned an invalid telemetry feature schema.")
        if not isinstance(feature_aliases, dict):
            raise ValueError("API returned invalid telemetry feature aliases.")

        submitted = 0
        for row_number, row in enumerate(
            _iter_csv_rows(args.csv, args.follow, max(args.interval, 0.1)), start=2
        ):
            if args.max_flows and submitted >= args.max_flows:
                break
            features = _prepare_feature_vector(
                row, feature_columns, row_number, feature_aliases
            )
            result = _request_json(
                opener,
                api_url,
                "/api/telemetry/flows",
                {
                    "features": features,
                    "sensor_id": args.sensor_id.strip(),
                },
            )["event"]
            submitted += 1
            print(
                f"flow={submitted} attack={result['predicted_attack']} "
                f"severity={result['severity_tier']} "
                f"confidence={result['confidence']:.2f}%"
            )
            if args.interval:
                time.sleep(args.interval)

        print(f"Telemetry ingestion completed; submitted {submitted} flow(s).")
        return 0
    except (HTTPError, URLError) as exc:
        print(f"Telemetry request failed: {exc}", file=sys.stderr)
        return 1
    except (KeyError, json.JSONDecodeError, OSError, ValueError) as exc:
        print(f"Telemetry ingestion failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
