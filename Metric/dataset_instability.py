import os
import re
import jsonlines
import pandas as pd
from rich.console import Console


console = Console()
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = PROJECT_ROOT
FILE_NAME = "model_answer_evaled.jsonl"
OUTPUT_EXCEL = os.path.join(
    PROJECT_ROOT,
    "data_instability",
    "Instability_Analysis_Summary_RareArena.xlsx",
)


# Add public experiment configurations here.
EXPERIMENT_CONFIG = []


def parse_scores(response_text):
    if not response_text or not isinstance(response_text, str):
        return [0, 0, 0, 0, 0]
    scores = re.findall(r"\\boxed\{\s*(\d+(?:\.\d+)?)\s*\}", response_text)
    values = [int(float(score)) for score in scores[:5]]
    return values + [0] * (5 - len(values))


def load_records(file_path):
    if not os.path.exists(file_path):
        console.print(f"[yellow]Warning: file not found - {file_path}[/yellow]")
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


def analyze_pair(baseline_file, variation_file, dataset, model, prompt_type, baseline_run, variation_run):
    baseline = load_records(baseline_file)
    variation = load_records(variation_file)
    common_ids = sorted(set(baseline) & set(variation))
    if not common_ids:
        return []

    rows = []
    for position, metric in enumerate(["Top-1", "Top-2", "Top-3", "Top-4", "Top-5"]):
        changes = sum(
            baseline[case_id][position] != variation[case_id][position]
            for case_id in common_ids
        )
        rows.append(
            {
                "Dataset": dataset,
                "Model": model,
                "Prompt_Type": prompt_type,
                "Baseline_Run": baseline_run,
                "Variation_Run": variation_run,
                "Metric": metric,
                "Common_Samples": len(common_ids),
                "Changed_Samples": changes,
                "Change_Rate": changes / len(common_ids),
            }
        )
    return rows


if __name__ == "__main__":
    console.print("[bold blue]Starting batch analysis and generating summary tables...[/bold blue]")
    all_rows = []

    for config in EXPERIMENT_CONFIG:
        dataset = config["Dataset"]
        model = config["Model"]
        prompt_type = config["Prompt_Type"]
        baseline_run = config["Baseline_Run"]
        variation_runs = config.get("Variation_Runs", [])

        baseline_file = os.path.join(BASE_DIR, f"results{baseline_run}", FILE_NAME)
        for variation_run in variation_runs:
            variation_file = os.path.join(BASE_DIR, f"results{variation_run}", FILE_NAME)
            all_rows.extend(
                analyze_pair(
                    baseline_file,
                    variation_file,
                    dataset,
                    model,
                    prompt_type,
                    baseline_run,
                    variation_run,
                )
            )

    if all_rows:
        os.makedirs(os.path.dirname(OUTPUT_EXCEL), exist_ok=True)
        result = pd.DataFrame(all_rows)
        result.sort_values(
            by=["Dataset", "Model", "Prompt_Type", "Metric"],
            inplace=True,
        )
        result.to_excel(OUTPUT_EXCEL, index=False)
        console.print(f"[bold green]Data processing complete. Summary generated at: {OUTPUT_EXCEL}[/bold green]")
        console.print("\n[dim]Data preview (first 5 rows):[/dim]")
        console.print(result.head())
    else:
        console.print("[bold red]No valid data was generated. Please check the experiment configuration and file paths.[/bold red]")
