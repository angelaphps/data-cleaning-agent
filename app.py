"""Streamlit interface for the Data Cleaning Agent."""

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from data_cleaning_agent import CleaningConfig, LightweightDataCleaningAgent
from data_cleaning_agent.utils import build_dataset_snapshot, records_to_dataframe

load_dotenv()


def _render_spot_check(spot_check: dict):
    """Show a scannable diff of what cleaning changed."""
    changed = spot_check.get("changed_rows") or []
    removed = spot_check.get("removed_rows") or []
    total_changed = spot_check.get("total_changed", len(changed))
    total_removed = spot_check.get("total_removed", len(removed))

    if not changed and not removed and not spot_check.get("overview"):
        st.info("No row-level changes detected.")
        return

    overview = spot_check.get("overview") or []
    if overview:
        st.markdown("**What changed**")
        for line in overview:
            st.markdown(f"- {line}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cell changes", total_changed)
    m2.metric("Rows affected", spot_check.get("rows_affected", 0))
    m3.metric("Rows removed", total_removed)
    m4.metric("Columns touched", len(spot_check.get("columns_touched") or []))

    tab_changes, tab_removed, tab_rows = st.tabs([
        f"Cell changes ({total_changed})",
        f"Removed rows ({total_removed})",
        "Row detail",
    ])

    with tab_changes:
        if not changed:
            st.info("No in-place cell changes.")
        else:
            if total_changed > len(changed):
                st.caption(f"Showing {len(changed)} of {total_changed} cell changes")

            changes_df = pd.DataFrame(changed).rename(columns={
                "row_index": "row",
                "column": "column",
                "change_type": "type",
                "before_value": "before",
                "after_value": "after",
            })

            type_filter = st.selectbox(
                "Filter by type",
                ["All"] + sorted(changes_df["type"].unique()),
                key="spot_check_type_filter",
            )
            if type_filter != "All":
                changes_df = changes_df[changes_df["type"] == type_filter]

            st.dataframe(
                changes_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "row": st.column_config.NumberColumn("row", width="small"),
                    "before": st.column_config.TextColumn("before"),
                    "after": st.column_config.TextColumn("after"),
                },
            )

            csv = changes_df.to_csv(index=False)
            st.download_button(
                "Download changes CSV",
                data=csv,
                file_name="cleaning_changes.csv",
                mime="text/csv",
                key="download_changes_csv",
            )

    with tab_removed:
        if not removed:
            st.info("No rows were removed.")
        else:
            if total_removed > len(removed):
                st.caption(f"Showing {len(removed)} of {total_removed} removed rows")
            removed_df = records_to_dataframe(removed)
            if "row_index" in removed_df.columns:
                removed_df = removed_df.rename(columns={"row_index": "row"})
            st.dataframe(removed_df, use_container_width=True, hide_index=True)

    with tab_rows:
        changes_by_row = spot_check.get("changes_by_row") or []
        if not changes_by_row:
            st.info("No rows with in-place changes.")
        else:
            st.caption("One entry per changed row — only the columns that differ")
            for row in changes_by_row:
                idx = row["row_index"]
                n_changes = len(row["changes"])
                with st.expander(f"Row {idx} — {n_changes} change(s)", expanded=n_changes <= 2):
                    st.dataframe(
                        pd.DataFrame(row["changes"]).rename(columns={
                            "change_type": "type",
                            "before": "before",
                            "after": "after",
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.caption("Full row before")
                    st.dataframe(pd.DataFrame([row["before_row"]]), use_container_width=True)
                    st.caption("Full row after")
                    st.dataframe(pd.DataFrame([row["after_row"]]), use_container_width=True)


st.set_page_config(page_title="Data Cleaning Agent", layout="wide")
st.title("🧹 Data Cleaning Agent")

with st.sidebar:
    st.header("Cleaning Options")
    detect_outliers = st.checkbox("Detect outliers", value=True)
    outlier_method = st.selectbox("Outlier method", ["iqr", "zscore"])
    if outlier_method == "iqr":
        st.caption(f"Tukey fences: Q1 − 1.5×IQR / Q3 + 1.5×IQR")
    else:
        st.caption(f"Z-score: flag if |z| > 3.0")
    outlier_action = st.selectbox("Outlier action", ["cap", "flag", "remove"], format_func=str.capitalize)
    standardize_dtypes = st.checkbox("Standardize data types", value=True)
    rename_columns = st.checkbox("Rename columns (snake_case)", value=True)
    remove_duplicates = st.checkbox("Remove duplicates", value=True)
    impute_missing = st.checkbox("Impute missing values", value=True)
    missing_threshold = st.slider("Drop columns above missing %", 0, 100, 40) / 100
    custom_instructions = st.text_area(
        "Custom instructions (optional)",
        placeholder="e.g. Keep only New York rows; do not impute city",
    )

cleaning_config = CleaningConfig(
    detect_outliers=detect_outliers,
    outlier_method=outlier_method,
    outlier_action=outlier_action,
    standardize_dtypes=standardize_dtypes,
    rename_columns=rename_columns,
    remove_duplicates=remove_duplicates,
    impute_missing=impute_missing,
    remove_high_missing_threshold=missing_threshold,
)


@st.cache_resource
def get_agent(config_key: tuple):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    config = CleaningConfig(**dict(config_key))
    return LightweightDataCleaningAgent(model=llm, log=True, cleaning_config=config)


@st.cache_resource
def get_workflow_graph():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    agent = LightweightDataCleaningAgent(model=llm, log=False)
    png = agent.get_graph_png()
    saved_path = agent.save_graph_to_outputs(png_data=png)
    return png, agent.get_graph_mermaid(), saved_path


config_key = tuple(cleaning_config.__dict__.items())
agent = get_agent(config_key)

st.subheader("Agent Workflow")
png, mermaid, saved_graph_path = get_workflow_graph()
with st.expander("View workflow diagram", expanded=False):
    if png:
        st.image(png, caption="LangGraph workflow", width=450)
        if saved_graph_path:
            st.caption(f"Saved to `{saved_graph_path}`")
    else:
        st.info("Graph PNG unavailable offline.")
    with st.expander("Mermaid diagram source"):
        st.code(mermaid, language="text")

st.divider()

# Upload file
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    # Load data
    df_raw = pd.read_csv(uploaded_file)
    
    st.subheader("Raw Data Preview")
    st.write(f"Shape: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
    st.dataframe(df_raw.head(), use_container_width=True)

    st.subheader("Dataset snapshot")
    snapshot = build_dataset_snapshot(df_raw)
    overview = snapshot.get("overview", {})

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", snapshot["rows"])
    m2.metric("Duplicates", overview.get("duplicate_rows", 0))
    m3.metric("Missing cells", overview.get("total_missing_cells", 0))

    complete_pct = overview.get("complete_rows_pct", 0)
    st.progress(complete_pct / 100 if complete_pct else 0, text=f"{overview.get('complete_rows', 0)} fully complete rows ({complete_pct}%)")

    if snapshot["issues"]:
        st.markdown("**What stands out**")
        for issue in snapshot["issues"]:
            st.markdown(f"- {issue}")

    st.dataframe(
        pd.DataFrame(snapshot["column_details"]),
        use_container_width=True,
        hide_index=True,
        column_config={
            "missing_pct": st.column_config.NumberColumn("missing %", format="%.1f%%"),
            "preview": st.column_config.TextColumn("value preview", width="large"),
        },
    )

    if custom_instructions and custom_instructions.strip():
        st.info(f"Custom instructions will override defaults: _{custom_instructions.strip()}_")

    # Clean button
    if st.button("Clean Data", type="primary"):
        with st.spinner("Cleaning..."):
            agent.invoke_agent(
                data_raw=df_raw,
                user_instructions=custom_instructions.strip() if custom_instructions else None,
            )
            df_cleaned = agent.get_data_cleaned()
            report = agent.get_cleaning_report()
            
            st.success("Done!")

            if report:
                st.subheader("Cleaning Summary")
                spot_check = report.get("spot_check")
                if spot_check:
                    _render_spot_check(spot_check)

                steps = report.get("steps") or []
                if steps:
                    with st.expander("Step log from generated code", expanded=False):
                        st.caption(
                            "This log is written by the LLM and can mislabel steps "
                            "(e.g. city imputation listed under outlier capping). "
                            "Use **Spot check** above for accurate before/after."
                        )
                        for i, step in enumerate(steps, start=1):
                            st.markdown(f"**Step {i}: {step.get('step', 'Unknown')}** — {step.get('summary', '')}")
                            if step.get("columns_dropped"):
                                st.write("Columns dropped:", step["columns_dropped"])
                            if step.get("columns_renamed"):
                                st.json(step["columns_renamed"])
                            if step.get("rows_removed"):
                                removed_df = records_to_dataframe(step["rows_removed"])
                                if not removed_df.empty:
                                    st.dataframe(removed_df, use_container_width=True)
                            if step.get("rows_changed"):
                                changes_df = records_to_dataframe(step["rows_changed"])
                                if not changes_df.empty:
                                    st.dataframe(
                                        changes_df.rename(columns={
                                            "row_index": "row",
                                            "column": "column",
                                            "before": "before",
                                            "after": "after",
                                        }),
                                        use_container_width=True,
                                        hide_index=True,
                                    )
                elif not spot_check:
                    st.info("No changes detected.")
            
            st.subheader("Cleaned Data")
            st.write(f"Shape: {df_cleaned.shape[0]} rows × {df_cleaned.shape[1]} columns")
            st.dataframe(df_cleaned, use_container_width=True)

            st.subheader("Generated Code")
            st.code(agent.get_data_cleaner_function(), language="python")
            
            # Download
            csv = df_cleaned.to_csv(index=False)
            st.download_button(
                "Download Cleaned Data",
                data=csv,
                file_name="cleaned_data.csv",
                mime="text/csv"
            )
