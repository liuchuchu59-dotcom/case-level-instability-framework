import jsonlines
import pandas as pd
import os
import re


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_scores(response_text):
    """Extract up to five boxed scores from a model response."""
    if not response_text or not isinstance(response_text, str):
        return [0, 0, 0, 0, 0]
    try:
        scores = re.findall(r"\\boxed\{\s*(\d+(?:\.\d+)?)\s*\}", response_text)
        converted_scores = [int(float(score)) for score in scores]
        if len(converted_scores) < 5:
            converted_scores.extend([0] * (5 - len(converted_scores)))
        return converted_scores[:5]
    except Exception:
        return [0, 0, 0, 0, 0]


def load_scores(file_path):
    if not os.path.exists(file_path):
        print(f"Warning: file not found - {file_path}")
        return {}

    records = {}
    with jsonlines.open(file_path, mode="r") as reader:
        for item in reader:
            case_id = item.get("id") or item.get("case_id")
            if case_id is None:
                continue
            response = item.get("LLM Response") or item.get("response") or item.get("llm_response")
            records[str(case_id)] = parse_scores(response)
    return records


def analyze_triplet_instability(
    file1,
    file2,
    file3,
    dataset_name,
    model_name,
    prompt_type,
    baseline_run,
):
    data1 = load_scores(file1)
    data2 = load_scores(file2)
    data3 = load_scores(file3)
    common_ids = set(data1) & set(data2) & set(data3)

    if not common_ids:
        print(f"Warning: {dataset_name}-{model_name}-{prompt_type} has no shared samples; skipping analysis")
        return []

    rows = []
    for position, label in enumerate(["Top-1", "Top-2", "Top-3", "Top-4", "Top-5"]):
        baseline_scores = [data1[case_id][position] for case_id in common_ids]
        run2_scores = [data2[case_id][position] for case_id in common_ids]
        run3_scores = [data3[case_id][position] for case_id in common_ids]
        changes = [
            sum(a != b for a, b in zip(baseline_scores, run2_scores)),
            sum(a != b for a, b in zip(baseline_scores, run3_scores)),
        ]
        rows.append(
            {
                "Dataset": dataset_name,
                "Model": model_name,
                "Prompt_Type": prompt_type,
                "Baseline_Run": baseline_run,
                "Metric": label,
                "Common_Samples": len(common_ids),
                "Run_2_Changes": changes[0],
                "Run_3_Changes": changes[1],
                "Run_2_Change_Rate": changes[0] / len(common_ids),
                "Run_3_Change_Rate": changes[1] / len(common_ids),
            }
        )
    return rows


def process_config(config, base_dir):
    dataset = config.get("Dataset")
    model = config.get("Model")
    prompt = config.get("Prompt_Type")
    runs = config.get("Baseline_Run", [])
    if isinstance(runs, str):
        runs = [run.strip() for run in runs.replace("，", ",").split(",") if run.strip()]
    if len(runs) != 3:
        raise ValueError(f"Experiment {dataset}-{model} requires exactly 3 run IDs, got {len(runs)}.")

    files = [
        os.path.join(base_dir, f"results{run}", "model_answer_evaled.jsonl")
        for run in runs
    ]
    for file_path in files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

    return analyze_triplet_instability(
        files[0],
        files[1],
        files[2],
        dataset,
        model,
        prompt,
        str(runs),
    )


if __name__ == "__main__":
    base_dir = PROJECT_ROOT
    input_configs = []
    output_excel = os.path.join(PROJECT_ROOT, "data_instability", "baseline_instability.xlsx")
    all_rows = []

    for config in input_configs:
        try:
            all_rows.extend(process_config(config, base_dir))
            print(f"Processed successfully: {config['Dataset']} - {config['Model']} - {config['Prompt_Type']}")
        except Exception as error:
            print(
                f"Processing failed: {config.get('Dataset')} - {config.get('Model')} - "
                f"{config.get('Prompt_Type')}, Error: {error}"
            )

    if all_rows:
        os.makedirs(os.path.dirname(output_excel), exist_ok=True)
        pd.DataFrame(all_rows).to_excel(output_excel, index=False)
        print(f"\nAll data has been processed. Exported long-format table to: {output_excel}")
