# Case-Level Instability Framework

A lightweight framework for running LLM-based differential-diagnosis experiments on medical cases and analyzing the accuracy and stability of ranked predictions across repeated runs or case variations.

> **Privacy note:** Medical case data may contain sensitive information. Use only data you are authorized to process, de-identify it where appropriate, and ensure your selected model/API provider is approved for that data. Do not commit API keys or private patient data to this repository.

## Features

- Run batch inference over case records in CSV or JSON format using a chat-completions-compatible API.
- Resume inference by skipping case IDs already present in the output JSONL file.
- Evaluate ranked top-five diagnoses with an LLM judge and reference diagnoses.
- Summarize repeat-run accuracy and compare prediction stability across runs.
- Export analysis results as CSV or Excel workbooks.

## Repository layout

```text
.
├── Evaluation/
│   └── Evaluation.py             # LLM-based evaluation of generated answers
├── inference/
│   └── inference.py              # Batch case inference
├── Metric/
│   ├── all_acc_mertic.py         # Repeat-run accuracy summaries
│   ├── baseline_instability.py   # Three-run baseline instability analysis
│   └── dataset_instability.py    # Baseline-versus-variation comparisons
└── .gitignore
```

## Requirements

- Python 3.9 or later
- Access to a chat-completions-compatible API for inference and evaluation

Install the Python dependencies:

```bash
python -m pip install requests openai jsonlines tqdm rich pandas openpyxl
```

## Input data

### Inference

`inference/inference.py` accepts a `.csv` or `.json` file. JSON input should be either a list of case objects or an object containing a `data` list. Each case should have an `id` or `case_id` so the runner can track completed records.

The runner looks for case details using these field aliases:

- Summary: `case_summary`, `Case Summary`, `case report`, or `Case Report`
- Structured details: case information, physical examination, radiology report, and diagnostic test fields (see `FIELD_GROUPS` in the script)

It asks the model for five likely diagnoses, ordered from most to least likely. Adapt the field aliases and prompt in `inference/inference.py` to match your dataset schema.

### Evaluation

`Evaluation/Evaluation.py` reads JSONL model answers and writes evaluated JSONL records. By default it expects `Evaluation/results/model_answer.jsonl` and writes `Evaluation/results/model_answer_evaled.jsonl`. Reference diagnoses can be embedded in the input records or loaded from a JSON/CSV raw-data file using `--raw_data_path`.

## Usage

### 1. Run inference

Set the API credentials and endpoint for your provider. The endpoint should be the API base URL; the script appends `/chat/completions` unless that path is already present.

```bash
export MODEL_API_KEY="your-api-key"
export MODEL_BASE_URL="https://your-provider.example/v1"

python inference/inference.py \
  --input path/to/cases.json \
  --output results/run1/model_answer.jsonl \
  --model your-model-name \
  --workers 5 \
  --timeout 120
```

On Windows PowerShell, set the environment variables for the current session with:

```powershell
$env:MODEL_API_KEY = "your-api-key"
$env:MODEL_BASE_URL = "https://your-provider.example/v1"
```

The output is JSON Lines (`.jsonl`), one result per case. Re-running with the same output file skips IDs already present in that file.

### 2. Evaluate model answers

Set the OpenAI-compatible evaluation API credentials:

```bash
export OPENAI_API_KEY="your-api-key"
# Optional for compatible providers:
export OPENAI_BASE_URL="https://your-provider.example/v1"

python Evaluation/Evaluation.py \
  --input_path results/run1/model_answer.jsonl \
  --output_path results/run1/model_answer_evaled.jsonl \
  --raw_data_path path/to/reference_data.json \
  --model_name gpt-4o \
  --folk_nums 1
```

`--raw_data_path` is optional when reference diagnoses are already included in the input records. The script also accepts CSV reference data. See `python Evaluation/Evaluation.py --help` for all options.

### 3. Analyze results

The metric scripts currently define experiment lists in the source code. Before running them, add your run IDs and experiment metadata to the relevant configuration:

- `Metric/all_acc_mertic.py`: populate `EXPERIMENTS` with each dataset, model, prompt type, and the two run IDs to compare. Writes `acc/repeat_acc_summary.csv`.
- `Metric/baseline_instability.py`: populate `input_configs` in the main block with dataset, model, prompt type, and three baseline run IDs. Writes `data_instability/baseline_instability.xlsx`.
- `Metric/dataset_instability.py`: populate `EXPERIMENT_CONFIG` with dataset, model, prompt type, a baseline run ID, and variation run IDs. Writes an Excel summary under `data_instability/`.

These scripts expect evaluation files named `model_answer_evaled.jsonl` in run directories following the `results<run-id>/` naming convention. Adjust the paths and configuration in the scripts if your experiment folders differ.

## Output formats

- Inference and evaluation: JSONL files
- Repeat-run accuracy: CSV
- Instability summaries: Excel (`.xlsx`)

## Notes

- The repository does not include datasets, generated results, dependency lockfiles, or API credentials.
- The metric scripts contain empty experiment configurations; add your own runs before using them.
- API usage may incur costs and is subject to the provider's rate limits and data-handling policies.
