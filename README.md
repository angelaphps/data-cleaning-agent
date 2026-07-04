# Data Cleaning Agent

An AI-powered data cleaning agent that automatically cleans messy datasets using LangChain and LangGraph. The agent uses an LLM to generate and execute Python cleaning code, with a Streamlit UI for interactive cleaning, configuration, and review.

## How It Works

The agent follows a LangGraph workflow with three nodes:

1. **Generate** — LLM writes a `data_cleaner()` function based on your data profile and settings
2. **Execute** — Runs the generated code on your DataFrame
3. **Fix & retry** — If execution fails, the LLM repairs the code (up to 3 attempts)

This combines the flexibility of LLMs with the reliability of pandas operations. The workflow graph can be viewed in the UI and is saved to `outputs/workflow_graph.png`.

## Features

### Cleaning capabilities

Configure these from the Streamlit sidebar (or via `CleaningConfig` in code):

| Option | Description |
|---|---|
| Drop high-missing columns | Remove columns above a missing % threshold (default 40%) |
| Impute missing values | Mean/median for **numeric** columns only; text columns stay null |
| Remove duplicates | Drop duplicate rows |
| Outlier detection | IQR (1.5× Tukey fences) or z-score (|z| > 3.0) on numeric columns |
| Outlier action | **Cap** (winsorize), **flag** (add `_outlier` column), or **remove** rows |
| Standardize dtypes | Convert numeric-string columns; keep text columns as strings |
| Rename columns | snake_case column names |
| Custom instructions | Free-text rules that run **first** (e.g. "Keep only New York rows") |

Outlier thresholds are fixed to standard practice (1.5×IQR and z = 3.0) and passed explicitly to the LLM so results are consistent across runs.

### Streamlit UI

- **Dataset snapshot** — row counts, duplicates, missing cells, per-column previews and data-quality notes
- **Cleaning summary** — spot-check diff with cell changes, removed rows, and row-level detail
- **Full cleaned output** — entire cleaned DataFrame (not just a preview)
- **Generated code** — inspect the LLM-written cleaning function
- **Workflow diagram** — LangGraph node/edge visualization
- **Download** — export cleaned CSV and changes CSV

### Python API

Use programmatically or in pipelines:

```python
import pandas as pd
from langchain_openai import ChatOpenAI
from data_cleaning_agent import CleaningConfig, LightweightDataCleaningAgent

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

config = CleaningConfig(
    detect_outliers=True,
    outlier_method="iqr",      # or "zscore"
    outlier_action="cap",        # or "flag", "remove"
    impute_missing=True,
    remove_duplicates=True,
    standardize_dtypes=True,
    rename_columns=True,
)

agent = LightweightDataCleaningAgent(model=llm, cleaning_config=config, log=True)

df = pd.read_csv("data/sample_data.csv")

agent.invoke_agent(
    data_raw=df,
    user_instructions="Keep only Sales department rows",
)

cleaned_df = agent.get_data_cleaned()
report = agent.get_cleaning_report()   # steps + spot_check diff
code = agent.get_data_cleaner_function()
```

Generated code is saved to `logs/data_cleaner.py` when `log=True`.

## Setup

### Prerequisites

- **Python 3.9+** (not 3.9.7 — Streamlit compatibility issue)
- **Poetry**
- **OpenAI API key**

### Install

```bash
poetry install
cp .env.example .env   # then add your OPENAI_API_KEY
```

If you have multiple Python versions:

```bash
poetry env use python3.11
poetry install
```

## Usage

### Streamlit (local)

```bash
poetry run streamlit run app.py
```

Open http://localhost:8501, upload a CSV, adjust sidebar options, and click **Clean Data**.

Sample data is included at `data/sample_data.csv`.

### Docker

**Prerequisites:** Docker Desktop running.

Build the image:

```bash
docker build -t data-cleaning-agent .
```

Run with your API key from `.env`:

```bash
docker run -p 8501:8501 --env-file .env data-cleaning-agent
```

Open http://localhost:8501.

To run in the background:

```bash
docker run -d -p 8501:8501 --env-file .env --name cleaning-agent data-cleaning-agent
```

Stop and remove:

```bash
docker stop cleaning-agent && docker rm cleaning-agent
```

A `.streamlit/config.toml` is **not required** — the Dockerfile sets `0.0.0.0:8501` via environment variables and command-line flags.

## Project Structure

```
data-cleaning-agent/
├── data_cleaning_agent/
│   ├── __init__.py
│   ├── data_cleaning_agent.py   # Agent, CleaningConfig, LangGraph workflow
│   └── utils.py                 # Profiling, spot-check diff, graph helpers
├── app.py                       # Streamlit UI
├── data/
│   └── sample_data.csv
├── outputs/
│   └── workflow_graph.png       # Saved on first graph render
├── logs/
│   └── data_cleaner.py          # Generated cleaning code (when log=True)
├── Dockerfile
├── .dockerignore
├── pyproject.toml
├── poetry.lock
└── README.md
```

## Outputs

| Path | Description |
|---|---|
| `outputs/workflow_graph.png` | LangGraph workflow diagram |
| `logs/data_cleaner.py` | Last generated cleaning function |
| Streamlit download | Cleaned CSV and changes CSV |

## Notes

- The LLM generates cleaning code; sidebar toggles and custom instructions shape the prompt.
- **Spot check** (in the UI) compares raw vs cleaned data programmatically — use it to verify changes.
- Text columns (`name`, `city`, `department`, etc.) are never imputed or converted to numeric.
- Outlier detection applies to numeric columns only.

The `poetry.lock` file is committed for reproducible dependency versions across local and Docker environments.
