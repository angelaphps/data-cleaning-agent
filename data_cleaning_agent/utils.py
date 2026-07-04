# Utility functions for lightweight data cleaning agent

import re
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.output_parsers import BaseOutputParser

logger = logging.getLogger(__name__)

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs"

# Standard outlier thresholds (Tukey IQR fences and 3-sigma rule)
IQR_MULTIPLIER = 1.5
ZSCORE_THRESHOLD = 3.0


def count_iqr_outliers(series: pd.Series, multiplier: float = IQR_MULTIPLIER) -> int:
    """Count values outside Tukey IQR fences."""
    values = series.dropna()
    if len(values) < 4:
        return 0
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    if iqr <= 0:
        return 0
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return int(((values < lower) | (values > upper)).sum())


def count_zscore_outliers(series: pd.Series, threshold: float = ZSCORE_THRESHOLD) -> int:
    """Count values with |z-score| above threshold."""
    values = series.dropna()
    if len(values) < 2:
        return 0
    std = values.std()
    if std == 0 or pd.isna(std):
        return 0
    z_scores = (values - values.mean()).abs() / std
    return int((z_scores > threshold).sum())


def format_outlier_rules(
    method: str,
    action: str,
    iqr_multiplier: float = IQR_MULTIPLIER,
    zscore_threshold: float = ZSCORE_THRESHOLD,
) -> str:
    """Return exact outlier detection/handling rules for the LLM prompt."""
    if method == "iqr":
        detection = (
            f"IQR (Tukey fences): Q1 = 25th percentile, Q3 = 75th percentile, IQR = Q3 - Q1. "
            f"Outlier if value < Q1 - {iqr_multiplier}*IQR OR value > Q3 + {iqr_multiplier}*IQR."
        )
        lower_fence = f"Q1 - {iqr_multiplier}*IQR"
        upper_fence = f"Q3 + {iqr_multiplier}*IQR"
    else:
        detection = (
            f"Z-score: outlier if abs((value - mean) / std) > {zscore_threshold}. "
            f"Use pandas Series.std() (ddof=1). Skip columns where std is 0 or NaN."
        )
        lower_fence = f"mean - {zscore_threshold}*std"
        upper_fence = f"mean + {zscore_threshold}*std"

    if action == "cap":
        handling = (
            f"Cap/winsorize: replace values below the lower fence with ({lower_fence}); "
            f"replace values above the upper fence with ({upper_fence})."
        )
    elif action == "remove":
        handling = "Remove: drop any row that is an outlier in any numeric column."
    else:
        handling = "Flag: add a boolean `{column}_outlier` column (True where outlier). Do not change values."

    return (
        f"{detection}\n"
        f"Action: {handling}\n"
        f"Do NOT use any other multiplier or threshold."
    )


class PythonOutputParser(BaseOutputParser):
    """Extract Python code from LLM responses."""
    
    def parse(self, text: str):
        """Extract code from ```python``` blocks or return text as-is."""
        python_code_match = re.search(r'```python(.*?)```', text, re.DOTALL)
        if python_code_match:
            return python_code_match.group(1).strip()
        return text


def get_dataframe_summary(df: pd.DataFrame) -> str:
    """
    Generate a simple summary of a DataFrame for the LLM.
    
    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to summarize.
    
    Returns
    -------
    str
        A text summary of the DataFrame.
    """
    lines = [
        "Dataset Summary:",
        "----------------",
        f"Rows: {len(df)}",
        f"Columns: {len(df.columns)}",
        f"Duplicate rows: {df.duplicated().sum()}",
        "",
        "Column Data Types:",
    ]
    lines.extend(f"{col}: {dtype}" for col, dtype in df.dtypes.items())

    lines.extend(["", "Missing Value Percentage:"])
    missing_stats = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
    lines.extend(f"{col}: {val:.2f}%" for col, val in missing_stats.items())

    lines.extend(["", "Column Details:"])
    for col in df.columns:
        series = df[col]
        role = _column_role(series)
        detail = f"  - {col} ({series.dtype}, {role}): {series.nunique(dropna=True)} unique"
        if role == "categorical-text" and series.isna().any():
            detail += ", impute: leave null (text column)"
        if role == "numeric" and series.notna().sum() >= 4:
            iqr_outliers = count_iqr_outliers(series)
            if iqr_outliers:
                detail += f", ~{iqr_outliers} IQR outliers (1.5×IQR)"
            z_outliers = count_zscore_outliers(series)
            if z_outliers:
                detail += f", ~{z_outliers} z-score outliers (|z|>{ZSCORE_THRESHOLD})"
        samples = series.dropna().head(3).tolist()
        if samples:
            detail += f", samples: {samples}"
        lines.append(detail)

    return "\n".join(lines)


def _column_role(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return "unknown"
    if non_null.str.match(r"^-?\d+(\.\d+)?$").mean() >= 0.8:
        return "numeric-string"
    return "categorical-text"


def build_dataset_snapshot(df: pd.DataFrame) -> dict:
    """Build a structured dataset snapshot for the Streamlit UI."""
    n_rows = len(df)
    n_cols = len(df.columns)
    dup_count = int(df.duplicated().sum())
    missing_by_col = df.isna().sum()
    total_missing = int(missing_by_col.sum())
    complete_rows = int((~df.isna().any(axis=1)).sum())
    high_missing_cols = [
        col for col in df.columns
        if n_rows and missing_by_col[col] / n_rows >= 0.4
    ]

    issues = []
    if dup_count:
        issues.append(f"{dup_count} duplicate row(s) — will be removed if dedup is enabled")
    if total_missing:
        cols_with_gaps = int((missing_by_col > 0).sum())
        issues.append(f"{total_missing} missing cell(s) across {cols_with_gaps} column(s)")
    if high_missing_cols:
        issues.append(
            f"{len(high_missing_cols)} column(s) over 40% missing ({', '.join(high_missing_cols)}) — may be dropped"
        )

    columns = []
    for col in df.columns:
        series = df[col]
        role = _column_role(series)
        missing = int(series.isna().sum())
        missing_pct = round(missing / n_rows * 100, 1) if n_rows else 0
        notes = []
        preview = "—"

        if role == "numeric" and series.notna().sum() >= 1:
            values = series.dropna()
            preview = f"min {values.min():g}, max {values.max():g}, mean {values.mean():.1f}"
            if series.notna().sum() >= 4:
                iqr_outliers = count_iqr_outliers(series)
                if iqr_outliers:
                    notes.append(f"~{iqr_outliers} IQR outliers (1.5×IQR)")
                z_outliers = count_zscore_outliers(series)
                if z_outliers:
                    notes.append(f"~{z_outliers} z-score outliers (|z|>{ZSCORE_THRESHOLD})")
        elif role in ("categorical-text", "numeric-string"):
            non_null = series.dropna()
            if not non_null.empty:
                top = non_null.astype(str).value_counts().head(3)
                preview = ", ".join(f"{v} ({c})" for v, c in top.items())
            if role == "categorical-text":
                notes.append("text — leave missing as null")
            if role == "numeric-string":
                notes.append("looks numeric — can convert")

        if missing_pct >= 40:
            notes.append("may be dropped (>40% missing)")

        columns.append({
            "column": col,
            "type": str(series.dtype),
            "role": role,
            "missing": missing,
            "missing_pct": missing_pct,
            "unique": int(series.nunique(dropna=True)),
            "preview": preview,
            "notes": "; ".join(notes) if notes else "—",
        })

    return {
        "rows": n_rows,
        "columns": n_cols,
        "overview": {
            "duplicate_rows": dup_count,
            "total_missing_cells": total_missing,
            "complete_rows": complete_rows,
            "complete_rows_pct": round(complete_rows / n_rows * 100, 1) if n_rows else 0,
            "high_missing_columns": high_missing_cols,
        },
        "issues": issues,
        "column_details": columns,
    }


def summarize_cleaning_changes(raw: pd.DataFrame, cleaned: pd.DataFrame) -> list[str]:
    """Compare raw and cleaned DataFrames and return a list of detected changes."""
    changes = []

    rows_removed = len(raw) - len(cleaned)
    changes.append(f"Rows: {len(raw)} → {len(cleaned)}" + (f" ({rows_removed} removed)" if rows_removed else ""))

    raw_cols = set(raw.columns)
    clean_cols = set(cleaned.columns)
    dropped = sorted(raw_cols - clean_cols)
    added = sorted(clean_cols - raw_cols)
    if dropped:
        changes.append(f"Dropped columns: {', '.join(dropped)}")
    if added:
        changes.append(f"Added columns: {', '.join(added)}")

    shared_cols = raw_cols & clean_cols
    for col in sorted(shared_cols):
        raw_missing = int(raw[col].isna().sum())
        clean_missing = int(cleaned[col].isna().sum())
        if clean_missing < raw_missing:
            changes.append(f"Imputed {raw_missing - clean_missing} missing values in '{col}'")

    for col in sorted(shared_cols):
        if str(raw[col].dtype) != str(cleaned[col].dtype):
            changes.append(f"Converted '{col}': {raw[col].dtype} → {cleaned[col].dtype}")

    if list(raw.columns) != list(cleaned.columns) and not dropped and not added:
        renames = [
            f"{before} → {after}"
            for before, after in zip(raw.columns, cleaned.columns)
            if before != after
        ]
        if renames:
            changes.append(f"Renamed columns: {', '.join(renames)}")

    return changes


def _column_pairs_for_diff(raw: pd.DataFrame, cleaned: pd.DataFrame) -> list[tuple[str, str]]:
    """Map raw column names to cleaned column names for diffing."""
    raw_cols = [c for c in raw.columns if c != "row_index"]
    clean_cols = [c for c in cleaned.columns if c != "row_index"]
    if set(raw_cols) == set(clean_cols):
        return [(c, c) for c in raw_cols]
    pairs = []
    shared = set(raw_cols) & set(clean_cols)
    for col in sorted(shared):
        pairs.append((col, col))
    raw_only = [c for c in raw_cols if c not in shared]
    clean_only = [c for c in clean_cols if c not in shared]
    for raw_col, clean_col in zip(raw_only, clean_only):
        pairs.append((raw_col, clean_col))
    return pairs


def build_spot_check_changes(raw: pd.DataFrame, cleaned: pd.DataFrame, limit: int = 200) -> dict:
    """
    Build row-level before/after details for spot checking.

    Compares by row index so imputations, filters, and in-place edits are captured.
    """
    overview = summarize_cleaning_changes(raw, cleaned)

    raw = raw.reset_index(drop=False).rename(columns={"index": "row_index"})
    cleaned = cleaned.reset_index(drop=False).rename(columns={"index": "row_index"})

    changed_rows = []
    raw_idx = set(raw["row_index"])
    clean_idx = set(cleaned["row_index"])
    col_pairs = _column_pairs_for_diff(raw, cleaned)

    for idx in sorted(raw_idx & clean_idx):
        raw_row = raw.loc[raw["row_index"] == idx].iloc[0]
        clean_row = cleaned.loc[cleaned["row_index"] == idx].iloc[0]
        for raw_col, clean_col in col_pairs:
            before_val = raw_row[raw_col]
            after_val = clean_row[clean_col]
            if pd.isna(before_val) and pd.isna(after_val):
                continue
            if before_val != after_val:
                if pd.isna(before_val):
                    change_type = "imputed"
                elif _column_role(raw[raw_col]) == "numeric":
                    change_type = "numeric adjusted"
                else:
                    change_type = "text modified"
                changed_rows.append({
                    "change_type": change_type,
                    "row_index": int(idx),
                    "column": raw_col,
                    "before_value": None if pd.isna(before_val) else before_val,
                    "after_value": None if pd.isna(after_val) else after_val,
                })

    removed = raw[raw["row_index"].isin(raw_idx - clean_idx)]
    removed_rows = removed.to_dict("records")

    rows_affected = len({c["row_index"] for c in changed_rows})
    columns_touched = sorted({c["column"] for c in changed_rows})
    by_type = {}
    by_column = {}
    for change in changed_rows:
        by_type[change["change_type"]] = by_type.get(change["change_type"], 0) + 1
        by_column[change["column"]] = by_column.get(change["column"], 0) + 1

    changes_by_row = []
    for idx in sorted({c["row_index"] for c in changed_rows}):
        row_changes = [c for c in changed_rows if c["row_index"] == idx]
        raw_row = raw.loc[raw["row_index"] == idx].iloc[0]
        clean_row = cleaned.loc[cleaned["row_index"] == idx].iloc[0]
        changes_by_row.append({
            "row_index": idx,
            "changes": [
                {
                    "column": c["column"],
                    "before": c["before_value"],
                    "after": c["after_value"],
                    "change_type": c["change_type"],
                }
                for c in row_changes
            ],
            "before_row": {k: (None if pd.isna(v) else v) for k, v in raw_row.drop("row_index").items()},
            "after_row": {k: (None if pd.isna(v) else v) for k, v in clean_row.drop("row_index").items()},
        })

    return {
        "overview": overview,
        "changed_rows": changed_rows[:limit],
        "changes_by_row": changes_by_row[:50],
        "removed_rows": removed_rows[:100],
        "total_changed": len(changed_rows),
        "total_removed": len(raw_idx - clean_idx),
        "rows_affected": rows_affected,
        "columns_touched": columns_touched,
        "by_type": by_type,
        "by_column": by_column,
    }


def save_graph_visualization(compiled_graph, output_dir=None, filename="workflow_graph.png", png_data=None):
    """Save the workflow graph as a PNG image to outputs/."""
    if png_data is None:
        try:
            png_data = compiled_graph.get_graph().draw_mermaid_png()
        except Exception as exc:
            logger.warning("Could not render graph PNG: %s", exc)
            return None

    output_dir = Path(output_dir) if output_dir else OUTPUT_PATH
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    with open(output_path, "wb") as f:
        f.write(png_data)
    logger.info("Workflow graph saved to %s", output_path)
    return output_path


def records_to_dataframe(data) -> pd.DataFrame:
    """Convert step-log row data to a DataFrame, handling LLM output variants."""
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, (int, float, bool, str)):
        return pd.DataFrame()
    if isinstance(data, list):
        records = [row for row in data if isinstance(row, dict)]
        return pd.DataFrame(records) if records else pd.DataFrame()
    if isinstance(data, dict):
        if not data:
            return pd.DataFrame()
        if all(isinstance(v, dict) for v in data.values()):
            return pd.DataFrame(data)
        return pd.DataFrame([data])
    return pd.DataFrame()


def _normalize_cleaning_steps(raw_steps) -> list[dict]:
    """Convert LLM cleaning_log entries to a consistent step report format."""
    steps = []
    for item in raw_steps or []:
        if not isinstance(item, dict):
            steps.append({"step": "Cleaning step", "summary": str(item)})
            continue

        step = dict(item)
        rows_removed = step.get("rows_removed")
        if isinstance(rows_removed, (int, float)):
            step.pop("rows_removed", None)
        elif rows_removed is not None:
            removed_df = records_to_dataframe(rows_removed)
            if removed_df.empty:
                step.pop("rows_removed", None)
            else:
                step["rows_removed"] = removed_df.to_dict("records")

        rows_changed = step.get("rows_changed") or []
        normalized = []
        for row in rows_changed:
            if not isinstance(row, dict):
                continue
            normalized.append({
                "row_index": row.get("row_index"),
                "column": row.get("column"),
                "before": row.get("before", row.get("before_value")),
                "after": row.get("after", row.get("after_value")),
            })
        if normalized:
            step["rows_changed"] = normalized
        steps.append(step)
    return steps


def execute_agent_code(state, data_key, code_snippet_key, result_key, error_key, agent_function_name, report_key=None):
    """
    Execute the generated agent code on the data.
    
    Parameters
    ----------
    state : dict
        The current state containing data and code.
    data_key : str
        Key in state where the input data is stored.
    code_snippet_key : str
        Key in state where the generated code is stored.
    result_key : str
        Key to store the result in.
    error_key : str
        Key to store any error message in.
    agent_function_name : str
        Name of the function to execute from the generated code.
    
    Returns
    -------
    dict
        Dictionary with result and error keys.
    """
    logger.info("Executing agent code")
    
    data = state.get(data_key)
    agent_code = state.get(code_snippet_key)
    df = pd.DataFrame.from_dict(data)
    
    # Execute the LLM-generated code in isolated namespace
    # Note: exec() can be risky - only use with trusted LLM-generated code
    local_vars = {}
    global_vars = {"pd": pd, "np": np}
    exec(agent_code, global_vars, local_vars)
    
    # Get the function from executed code
    agent_function = local_vars.get(agent_function_name)
    if not agent_function or not callable(agent_function):
        raise ValueError(f"Function '{agent_function_name}' not found in generated code.")
    
    # Run the function and handle errors
    agent_error = None
    result = None
    cleaning_report = None
    try:
        output = agent_function(df)
        agent_steps = []

        if isinstance(output, tuple) and len(output) == 2:
            cleaned_df, agent_steps = output
        else:
            cleaned_df = output

        if not isinstance(cleaned_df, pd.DataFrame):
            raise ValueError("Cleaning function must return a pandas DataFrame.")

        cleaning_report = {
            "steps": _normalize_cleaning_steps(agent_steps),
            "spot_check": build_spot_check_changes(df, cleaned_df),
        }
        result = cleaned_df.to_dict()
    except Exception as e:
        logger.error(f"Execution failed: {e}")
        agent_error = f"An error occurred during data cleaning: {str(e)}"

    response = {result_key: result, error_key: agent_error}
    if report_key:
        response[report_key] = cleaning_report
    return response


def fix_agent_code(state, code_snippet_key, error_key, llm, prompt_template, function_name, retry_count_key="retry_count"):
    """
    Fix errors in the generated agent code using the LLM.
    
    Parameters
    ----------
    state : dict
        The current state containing code and error information.
    code_snippet_key : str
        Key in state where the broken code is stored.
    error_key : str
        Key in state where the error message is stored.
    llm : LLM
        The language model to use for fixing the code.
    prompt_template : str
        Template for the fix prompt (should have {code_snippet}, {error}, {function_name} placeholders).
    function_name : str
        Name of the function being fixed.
    retry_count_key : str, optional
        Key in state for tracking retry count. Defaults to "retry_count".
    
    Returns
    -------
    dict
        Dictionary with updated code, cleared error, and incremented retry count.
    """
    logger.info("Fixing agent code")
    logger.debug(f"Retry count: {state.get(retry_count_key)}")
    
    code_snippet = state.get(code_snippet_key)
    error_message = state.get(error_key)
    
    # Create the fix prompt
    prompt = prompt_template.format(
        code_snippet=code_snippet,
        error=error_message,
        function_name=function_name,
    )
    
    # Get fixed code from LLM
    response = (llm | PythonOutputParser()).invoke(prompt)
    
    return {
        code_snippet_key: response,
        error_key: None,
        retry_count_key: state.get(retry_count_key) + 1
    }
