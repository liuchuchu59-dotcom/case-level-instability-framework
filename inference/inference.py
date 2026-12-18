import argparse
import csv
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

WRITE_LOCK = threading.Lock()
FIELD_GROUPS = {
    "summary": ("case_summary", "Case Summary", "case report", "Case Report"),
    "case": ("Case Information", "case_information", "case_info"),
    "exam": ("Physical Examination", "physical_examination", "physical_exam"),
    "radiology": ("Radiology report", "Radiology Report", "radiology_report"),
    "tests": ("Diagnostic Tests", "diagnostic_tests", "Test Results", "test_results"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified medical-case inference runner.")
    parser.add_argument("--input", required=True, help="Input CSV or JSON file")
    parser.add_argument("--output", default="model_answer.jsonl", help="Output JSONL file")
    parser.add_argument("--model", required=True, help="Model identifier")
    parser.add_argument("--base-url", default=os.getenv("MODEL_BASE_URL", ""))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        for encoding in ("utf-8-sig", "utf-8", "gbk", "cp1252", "latin-1"):
            try:
                with path.open("r", encoding=encoding, newline="") as stream:
                    return list(csv.DictReader(stream))
            except UnicodeDecodeError:
                continue
        raise ValueError("Unable to decode CSV")
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8-sig") as stream:
            data = json.load(stream)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            return data["data"]
        raise ValueError("JSON must contain a list or a 'data' list")
    raise ValueError("Input format must be .csv or .json")


def field_value(record: dict[str, Any], aliases: tuple[str, ...]) -> str:
    for name in aliases:
        value = record.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def make_prompt(record: dict[str, Any]) -> str:
    summary = field_value(record, FIELD_GROUPS["summary"])
    if summary:
        details = f"Case Summary:\n{summary}"
    else:
        sections = (
            ("Case Information", field_value(record, FIELD_GROUPS["case"])),
            ("Physical Examination", field_value(record, FIELD_GROUPS["exam"])),
            ("Radiology report", field_value(record, FIELD_GROUPS["radiology"])),
            ("Diagnostic tests", field_value(record, FIELD_GROUPS["tests"])),
        )
        if not any(value for _, value in sections):
            sections = (
                ("Case report", field_value(record, ("case_report", "Case Report"))),
                ("Test results", field_value(record, FIELD_GROUPS["tests"])),
            )
        details = "\n\n".join(
            f"{label}:\n{value or 'Not provided'}" for label, value in sections
        )
    return (
        "As a medical expert, provide the five most likely diagnoses in order, "
        "with the most likely first. Output only standard disease names, one per line, "
        "numbered 1 to 5. Do not include explanations.\n\n" + details
    )


def load_completed_ids(path: Path) -> set[str]:
    completed = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            try:
                item = json.loads(line)
                case_id = item.get("id") or item.get("case_id")
                if case_id is not None:
                    completed.add(str(case_id))
            except (json.JSONDecodeError, AttributeError):
                continue
    return completed


def infer(record: dict[str, Any], args: argparse.Namespace, secret: str):
    case_id = str(record.get("id") or record.get("case_id") or "unknown")
    base_url = args.base_url.rstrip("/")
    endpoint = base_url if base_url.endswith("/chat/completions") else base_url + "/chat/completions"
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "You are a careful medical assistant."},
            {"role": "user", "content": make_prompt(record)},
        ],
        "temperature": 0.3,
        "max_tokens": 2000,
    }
    try:
        response = requests.post(
            endpoint,
            headers={"Authorization": f"Bearer {secret}"},
            json=payload,
            timeout=args.timeout,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"].strip()
        if not text:
            raise ValueError("Empty response from model")
        output = {
            "id": case_id,
            "Final Diagnosis": record.get("Final Diagnosis", "unknown"),
            "LLM Response": text,
        }
        return case_id, json.dumps(output, ensure_ascii=False), None
    except Exception as exc:
        error = json.dumps({"case_id": case_id, "error": str(exc)}, ensure_ascii=False)
        return case_id, None, error


def main() -> None:
    args = parse_args()
    secret = os.getenv("MODEL_API_KEY", "")
    if not secret:
        raise SystemExit("Set MODEL_API_KEY in your environment before running.")
    if not args.base_url:
        raise SystemExit("Provide --base-url or set MODEL_BASE_URL in your environment.")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")

    output_path = Path(args.output)
    error_path = output_path.with_name(output_path.stem + "_failed.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_records(Path(args.input))
    completed = load_completed_ids(output_path)
    pending = [
        row for row in records
        if str(row.get("id") or row.get("case_id") or "unknown") not in completed
    ]
    print(f"Total: {len(records)} | Completed: {len(completed)} | Pending: {len(pending)}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(infer, row, args, secret) for row in pending]
        for future in as_completed(futures):
            case_id, result, error = future.result()
            with WRITE_LOCK:
                target = output_path if result else error_path
                with target.open("a", encoding="utf-8") as stream:
                    stream.write((result or error or "") + "\n")
            print(f"{'Success' if result else 'Failure'} - ID: {case_id}")
    print(f"Finished. Results: {output_path}")


if __name__ == "__main__":
    main()
