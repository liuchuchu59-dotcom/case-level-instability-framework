import os
import json
import csv
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor

import jsonlines
from openai import OpenAI
from tqdm.rich import tqdm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


class Args:
    def __init__(self) -> None:
        self.parseargs()

    def parseargs(self):
        parser = argparse.ArgumentParser(
            description="Evaluate Top-5 differential diagnoses with an LLM judge."
        )
        parser.add_argument(
            "--input_path",
            type=str,
            default=os.path.join(PROJECT_ROOT, "results", "model_answer.jsonl"),
            help="Input JSONL containing model answers.",
        )
        parser.add_argument(
            "--output_path",
            type=str,
            default=os.path.join(PROJECT_ROOT, "results", "model_answer_evaled.jsonl"),
            help="Output JSONL for evaluation results.",
        )
        parser.add_argument(
            "--raw_data_path",
            type=str,
            default=os.path.join(PROJECT_ROOT, "YOUR_File"),
            help=(
                "Optional raw dataset in JSON or CSV format, used as a fallback source of "
                "reference diagnoses. If the file does not exist, the script will use "
                "diagnoses embedded in each input item."
            ),
        )
        parser.add_argument("--model_name", type=str, default="gpt-4o")
        parser.add_argument(
            "--api_key",
            type=str,
            default=os.getenv("OPENAI_API_KEY"),
            help="API key. Defaults to the OPENAI_API_KEY environment variable.",
        )
        parser.add_argument(
            "--base_url",
            type=str,
            default=os.getenv("OPENAI_BASE_URL", ""),
        )
        parser.add_argument("--folk_nums", type=int, default=1)
        parser.add_argument("--max_tokens", type=int, default=1500)

        self.pargs = parser.parse_args()
        for key, value in vars(self.pargs).items():
            setattr(self, key, value)


args = Args()
if not args.api_key:
    raise ValueError(
        "API key is missing. Pass --api_key or set the OPENAI_API_KEY environment variable."
    )

client = OpenAI(api_key=args.api_key, base_url=args.base_url)
file_lock = threading.Lock()


eval_prompt_template = """

"""


ground_truth_dict = {}


REFERENCE_KEYS = [
    "Final Diagnosis",
    "final_diagnosis",
    "Final_Diagnosis",
    "ground_truth_diagnosis",
    "ground_truth",
]

NESTED_KEYS = ["data", "metadata", "info", "patient_info", "case_details"]


def ensure_output_dir():
    output_dir = os.path.dirname(args.output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)


def extract_final_diagnosis(item):
    for key in REFERENCE_KEYS:
        value = item.get(key)
        if value not in (None, ""):
            return value

    for nested_key in NESTED_KEYS:
        nested = item.get(nested_key)
        if isinstance(nested, dict):
            for key in REFERENCE_KEYS:
                value = nested.get(key)
                if value not in (None, ""):
                    return value

    return ""


def _try_parse_json_value(value):
    if not isinstance(value, str):
        return value

    text = value.strip()
    if not text or text[0] not in "[{":
        return value

    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return value


def extract_raw_diagnosis(record):
    if not isinstance(record, dict):
        return ""

    generate_case = _try_parse_json_value(record.get("generate_case"))
    if isinstance(generate_case, dict):
        value = generate_case.get("diagnosis_results")
        if value not in (None, ""):
            return value

    direct_value = record.get("diagnosis_results")
    if direct_value not in (None, ""):
        return direct_value

    return extract_final_diagnosis(record)


def extract_case_id(record, fallback=None):
    if not isinstance(record, dict):
        return fallback

    for key in ["id", "case_id", "caseId", "Case ID", "case id"]:
        value = record.get(key)
        if value not in (None, ""):
            return value

    return fallback


def _add_ground_truth(case_id, record):
    if case_id in (None, ""):
        return 0

    diagnosis = extract_raw_diagnosis(record)
    if diagnosis in (None, ""):
        return 0


    ground_truth_dict[str(case_id)] = diagnosis
    return 1


def load_ground_truth_from_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        raw_data = json.load(f)

    loaded = 0

    if isinstance(raw_data, dict):
        for outer_key, record in raw_data.items():
            if not isinstance(record, dict):
                continue
            case_id = extract_case_id(record, fallback=outer_key)
            loaded += _add_ground_truth(case_id, record)

    elif isinstance(raw_data, list):
        for record in raw_data:
            if not isinstance(record, dict):
                continue
            case_id = extract_case_id(record)
            loaded += _add_ground_truth(case_id, record)

    else:
        raise ValueError("JSON  error")

    return loaded


def load_ground_truth_from_csv(path):
    loaded = 0

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV error")

        for row in reader:
            case_id = extract_case_id(row)
            loaded += _add_ground_truth(case_id, row)

    return loaded


def load_ground_truth():
   
    if not args.raw_data_path:
        print("Don't have raw_data_path")
        return

    if not os.path.exists(args.raw_data_path):
        print(
            f"The original data file cannot be found {args.raw_data_path}；"
            "Only true diagnoses will be extracted from the input JSONL."
        )
        return

    ext = os.path.splitext(args.raw_data_path)[1].lower()

    try:
        if ext == ".json":
            loaded = load_ground_truth_from_json(args.raw_data_path)
        elif ext == ".csv":
            loaded = load_ground_truth_from_csv(args.raw_data_path)
        else:
            print(
                f"Unsupported raw data formats."
                "Currently, raw_data_path only supports.json and.csv."
            )
            return
    except Exception as e:
        print(f"Failed to read the original data: {e}.")
        return

    print(
        f"{loaded} available real diagnoses were loaded from the original data. "
        f"(format: {ext.lstrip('.').upper()})."
    )


def get_case_id(item):
    return item.get("id") or item.get("case_id") or "unknown_id"


def extract_llm_response(item):
    return (
        item.get("llm_top5_diagnoses")
        or item.get("LLM Response")
        or item.get("llm_response")
        or "Not provided"
    )


def resolve_final_diagnosis(item, case_id):

    diagnosis = extract_final_diagnosis(item)
    if diagnosis not in (None, ""):
        return diagnosis

    diagnosis = ground_truth_dict.get(str(case_id), "")
    if diagnosis not in (None, ""):
        return diagnosis

    print(f"[Warning] Case ID: {case_id} No true diagnosis was found.")
    return "Not provided"


def get_gpt_result_with_retry(item):
    try:
        case_id = get_case_id(item)
        llm_response = extract_llm_response(item)
        final_diagnosis = resolve_final_diagnosis(item, case_id)

        prompt_content = eval_prompt_template.format(
            student_answer=llm_response,
            reference_diagnosis=final_diagnosis,
        )

        response = client.chat.completions.create(
            model=args.model_name,
            messages=[{"role": "user", "content": prompt_content}],
            max_tokens=args.max_tokens,
        )
        text = response.choices[0].message.content

        return_text = {
            "id": case_id,
            "Final Diagnosis": final_diagnosis,
            "LLM Response": llm_response,
            "response": text,
        }


        with file_lock:
            with jsonlines.open(args.output_path, mode="a") as writer:
                writer.write(return_text)

    except Exception as e:
        print(f"Error processing Case ID {get_case_id(item)}: {e}")

    return None


def load_processed_ids():
    processed_ids = set()

    if not os.path.exists(args.output_path):
        return processed_ids

    try:
        with jsonlines.open(args.output_path, mode="r") as reader:
            for line in reader:
                case_id = line.get("id") or line.get("case_id")
                if case_id is not None:
                    processed_ids.add(str(case_id))
    except Exception as e:
        print(f"Warning: The output file exists but may contain damaged/incomplete JSONL lines: {e}.")

    return processed_ids


def load_pending_input(processed_ids):
    input_data = []

    with jsonlines.open(args.input_path, mode="r") as reader:
        for item in reader:
            current_id = get_case_id(item)
            if str(current_id) not in processed_ids:
                input_data.append(item)

    return input_data


def main():
    ensure_output_dir()
    load_ground_truth()

    processed_ids = load_processed_ids()
    input_data = load_pending_input(processed_ids)

    print(f"Remaining tasks: {len(input_data)}")

    if not input_data:
        return

    with ThreadPoolExecutor(max_workers=args.folk_nums) as executor:
        list(
            tqdm(
                executor.map(get_gpt_result_with_retry, input_data),
                total=len(input_data),
            )
        )


if __name__ == "__main__":
    main()
