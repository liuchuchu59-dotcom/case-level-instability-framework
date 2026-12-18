import json
import re
import os
import pandas as pd
from rich import print

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = PROJECT_ROOT
OUTPUT_FILE = os.path.join(PROJECT_ROOT, "acc", "repeat_acc_summary.csv")


# CHANGE_TYPES = ["baseline", "Synonym", "Syntactic", "Sentence-order", "one-shot"]
CHANGE_TYPES = ["repeated 1", "repeated 2"]

EXPERIMENTS = []





# =============================================================

def calculate_group_metrics(scores_list, total_count):
    if total_count == 0:
        return 0.0, 0.0, 0.0, 0.0
    strict_acc = scores_list.count(2) / total_count
    lenient_acc = (scores_list.count(2) + scores_list.count(1)) / total_count
    weighted_score = sum(scores_list) / (total_count * 2)
    error_rate = scores_list.count(0) / total_count
    return strict_acc, lenient_acc, weighted_score, error_rate


def process_run(dataset, model, prompt_type, run_num, change_type):
    target_path = os.path.join(BASE_DIR, f"results{run_num}", "model_answer_evaled.jsonl")

    try:
        if not os.path.exists(target_path):
            print(f"\n The file cannot be found: {target_path}")
            return None

        with open(target_path, 'r', encoding='utf-8') as f:
            data = []
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    except Exception as e:
        print(f"Reading exception: {e}")
        return None

    top1_raw_scores, top3_raw_scores, top5_raw_scores, error_cases = [], [], [], []

    for obj in data:
        current_id = obj.get('id', 'Unknown')
        response = obj.get('response', '')
        try:
            matches = re.findall(r"\\boxed{(\d+)}", str(response))
            valid_scores = [int(s) for s in matches]
            if not valid_scores: raise ValueError("No boxed score")

            top1_raw_scores.append(min(valid_scores[0], 2))
            top3_raw_scores.append(min(max(valid_scores[:3]), 2))
            top5_raw_scores.append(min(max(valid_scores[:5]), 2))

        except Exception as e:
            error_cases.append({'id': current_id, 'reason': str(e)})
            top1_raw_scores.append(0)
            top3_raw_scores.append(0)
            top5_raw_scores.append(0)

    total_samples = len(data)
    if total_samples == 0: return None

    metrics = {
        "Top-1": calculate_group_metrics(top1_raw_scores, total_samples),
        "Top-3": calculate_group_metrics(top3_raw_scores, total_samples),
        "Top-5": calculate_group_metrics(top5_raw_scores, total_samples)
    }

    results = []
    for top_k, (strict, lenient, weight, err) in metrics.items():
        results.append({
            "Dataset": dataset,
            "Model": model,
            "Prompt_Type": prompt_type,
            "Change_Type": change_type,
            "Run_Num": run_num,
            "Metric_Type": top_k,
            "Strict": f"{strict:.2%}",
            "Lenient": f"{lenient:.2%}",
            "Weighted": f"{weight:.2%}",
            "Error": f"{err:.2%}",
            "Samples": total_samples
        })

    t1_strict, t1_lenient, t1_weight, t1_err = metrics["Top-1"]
    print(
        f"[cyan]{dataset}[/cyan] | {prompt_type} | [yellow]{change_type}[/yellow] (Run {run_num}) | N={total_samples}")
    print(f"   Top-1 -> Strict: {t1_strict:.2%} | Error: {t1_err:.2%}")
    if error_cases:
        print(f"Example of abnormal ID: {[c['id'] for c in error_cases[:3]]}...[/dim]")

    return results


if __name__ == "__main__":
    all_summary_results = []

    print("Start processing the evaluation data.")

    for exp in EXPERIMENTS:
        dataset = exp.get("Dataset")
        model = exp.get("Model")
        prompt_type = exp.get("Prompt_Type")
        runs = exp.get("Runs", [])

        if len(runs) != 2:
            print(f"Warning: The number of Runs in {dataset} is not 5. Please check the configuration!")
            continue

        
        for run_num, change_type in zip(runs, CHANGE_TYPES):
            run_results = process_run(
                dataset=dataset,
                model=model,
                prompt_type=prompt_type,
                run_num=run_num,
                change_type=change_type
            )
            if run_results:
                all_summary_results.extend(run_results)
        print("-" * 50)  

    if all_summary_results:
        final_df = pd.DataFrame(all_summary_results)
        final_df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
        print(f"\nAll test results have been successfully saved to :[/bold green] {OUTPUT_FILE}.")
    else:
        print("\n There is no successfully processed data.")
