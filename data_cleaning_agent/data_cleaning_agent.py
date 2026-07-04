# Libraries
from dataclasses import dataclass
from typing import Optional, TypedDict
import os
import logging

import pandas as pd

from langchain.prompts import PromptTemplate
from langgraph.types import Checkpointer
from langgraph.graph import StateGraph, END

from .utils import (
    PythonOutputParser,
    get_dataframe_summary,
    execute_agent_code,
    fix_agent_code,
    save_graph_visualization,
    format_outlier_rules,
    IQR_MULTIPLIER,
    ZSCORE_THRESHOLD,
)

# Setup
logger = logging.getLogger(__name__)
AGENT_NAME = "lightweight_data_cleaning_agent"
LOG_PATH = os.path.join(os.getcwd(), "logs/")

OUTLIER_ACTIONS = {
    "flag": "flag outliers in a new `_outlier` column",
    "remove": "remove outlier rows",
    "cap": "cap/winsorize outliers at boundary values",
}


@dataclass
class CleaningConfig:
    """Options for data cleaning steps passed to the LLM prompt."""

    remove_high_missing_threshold: float = 0.4
    impute_missing: bool = True
    remove_duplicates: bool = True
    detect_outliers: bool = True
    outlier_method: str = "iqr"
    outlier_action: str = "cap"
    iqr_multiplier: float = IQR_MULTIPLIER
    zscore_threshold: float = ZSCORE_THRESHOLD
    standardize_dtypes: bool = True
    rename_columns: bool = True
    column_naming_style: str = "snake_case"

    def to_prompt_instructions(self) -> str:
        steps = [f"Remove columns with more than {self.remove_high_missing_threshold:.0%} missing values"]
        if self.impute_missing:
            steps.append(
                "Impute missing values in numeric columns only (mean/median); "
                "leave all text columns (name, city, department, etc.) as null"
            )
        if self.remove_duplicates:
            steps.append("Remove duplicate rows")
        if self.detect_outliers:
            action = OUTLIER_ACTIONS[self.outlier_action]
            steps.append(
                f"Detect outliers using {self.outlier_method.upper()} and {action} "
                f"(see Outlier Rules for exact thresholds)"
            )
        if self.standardize_dtypes:
            steps.append(
                "Standardize data types: convert numeric-string object columns to numeric; "
                "keep categorical-text columns (names, labels, cities, departments) as strings"
            )
        if self.rename_columns:
            steps.append(f"Rename columns to {self.column_naming_style}")
        return "\n".join(f"{i}. {step}" for i, step in enumerate(steps, start=1))

    def outlier_rules_text(self) -> str:
        """Exact outlier thresholds and handling rules for the LLM prompt."""
        if not self.detect_outliers:
            return "Outlier detection is disabled."
        return format_outlier_rules(
            self.outlier_method,
            self.outlier_action,
            self.iqr_multiplier,
            self.zscore_threshold,
        )


class LightweightDataCleaningAgent:
    """
    LLM-powered agent that generates and executes Python code to clean pandas DataFrames.
    
    Uses an LLM to create data cleaning functions based on user instructions. The agent
    automatically retries with error correction if the generated code fails.
    
    Parameters
    ----------
    model : LLM
        Language model for generating cleaning code (e.g., ChatOpenAI).
    log : bool, default=False
        Whether to save generated code to a file.
    log_path : str, optional
        Directory for log files. Defaults to './logs/' if log=True and not specified.
    file_name : str, default="data_cleaner.py"
        Name of the log file when log=True.
    function_name : str, default="data_cleaner"
        Name of the generated cleaning function.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving agent state.
    cleaning_config : CleaningConfig, optional
        Validated configuration for outlier detection, dtype standardization,
        and column renaming.
    
    Attributes
    ----------
    response : dict or None
        Stores the full response after invoke_agent() is called.
    """
    
    def __init__(
        self, 
        model, 
        log=False, 
        log_path=None, 
        file_name="data_cleaner.py", 
        function_name="data_cleaner",
        checkpointer: Checkpointer = None,
        cleaning_config: CleaningConfig = None,
    ):
        self.model = model
        self.log = log
        self.log_path = log_path
        self.file_name = file_name
        self.function_name = function_name
        self.checkpointer = checkpointer
        self.cleaning_config = cleaning_config or CleaningConfig()
        self.response = None
        # Build the LangGraph workflow with code generation, execution, and error fixing nodes
        self._compiled_graph = make_lightweight_data_cleaning_agent(
            model=model,
            log=log,
            log_path=log_path,
            file_name=file_name,
            function_name=function_name,
            checkpointer=checkpointer,
            cleaning_config=self.cleaning_config,
        )
    
    def invoke_agent(self, data_raw: pd.DataFrame, user_instructions: str=None, max_retries:int=3, retry_count:int=0, **kwargs):
        """
        Generate and execute data cleaning code on the provided DataFrame.
        
        Parameters
        ----------
        data_raw : pd.DataFrame
            Raw dataset to clean.
        user_instructions : str, optional
            Custom cleaning instructions. If None, applies the steps defined in
            cleaning_config (missing values, duplicates, outliers, etc.).
        max_retries : int, default=3
            Maximum number of retry attempts if generated code fails.
        retry_count : int, default=0
            Starting retry count (typically left at 0).
        **kwargs
            Additional arguments passed to the underlying graph invoke method.
        
        Returns
        -------
        None
            Results are stored in self.response and accessed via getter methods.
        """
        response = self._compiled_graph.invoke({
            "user_instructions": user_instructions,
            "data_raw": data_raw.to_dict(),
            "max_retries": max_retries,
            "retry_count": retry_count,
        }, **kwargs)
        self.response = response  # Store full workflow response for getter methods
        return None
    
    def get_data_cleaned(self):
        """
        Retrieves the cleaned data stored after running invoke_agent.
        """
        if self.response:
            return pd.DataFrame(self.response.get("data_cleaned"))
        
    def get_data_raw(self):
        """
        Retrieves the raw data.
        """
        if self.response:
            return pd.DataFrame(self.response.get("data_raw"))
    
    def get_data_cleaner_function(self):
        """
        Retrieves the agent's cleaning function code.
        """
        if self.response:
            return self.response.get("data_cleaner_function")

    def get_cleaning_report(self):
        """Retrieves the cleaning summary after running invoke_agent."""
        if self.response:
            return self.response.get("cleaning_report")

    def get_graph_mermaid(self) -> str:
        """Return the agent workflow as a Mermaid diagram."""
        return self._compiled_graph.get_graph().draw_mermaid()

    def get_graph_png(self) -> Optional[bytes]:
        """Return a PNG rendering of the agent workflow, if available."""
        try:
            return self._compiled_graph.get_graph().draw_mermaid_png()
        except Exception:
            return None

    def save_graph_to_outputs(self, output_dir: str = None, filename: str = "workflow_graph.png", png_data: bytes = None) -> Optional[str]:
        """Save the workflow graph PNG to outputs/ and return the file path."""
        saved_path = save_graph_visualization(
            self._compiled_graph,
            output_dir=output_dir,
            filename=filename,
            png_data=png_data,
        )
        return str(saved_path) if saved_path else None


# Agent Factory Function

def make_lightweight_data_cleaning_agent(
    model, 
    log=False, 
    log_path=None, 
    file_name="data_cleaner.py",
    function_name="data_cleaner",
    checkpointer: Checkpointer = None,
    cleaning_config: CleaningConfig = None,
):
    """
    Factory function that creates a compiled LangGraph workflow for data cleaning.
    
    Builds a state graph with three nodes: code generation, execution, and error fixing.
    The workflow automatically retries with corrections if generated code fails.
    
    Parameters
    ----------
    model : LLM
        Language model for generating cleaning code.
    log : bool, default=False
        Whether to save generated code to a file.
    log_path : str, optional
        Directory for log files. Defaults to './logs/' if log=True and not specified.
    file_name : str, default="data_cleaner.py"
        Name of the log file when log=True.
    function_name : str, default="data_cleaner"
        Name of the generated cleaning function.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    cleaning_config : CleaningConfig, optional
        Validated configuration for cleaning steps passed into the LLM prompt.
    
    Returns
    -------
    CompiledStateGraph
        Compiled LangGraph workflow ready to process cleaning requests.
    """
    cleaning_config = cleaning_config or CleaningConfig()

    # Setup Log Directory
    if log:
        if log_path is None:
            log_path = LOG_PATH
        if not os.path.exists(log_path):
            os.makedirs(log_path)    

    # Define state schema for the workflow graph
    class GraphState(TypedDict):
        user_instructions: str
        data_raw: dict
        data_cleaned: dict
        cleaning_report: dict
        data_cleaner_function: str
        data_cleaner_function_path: str
        data_cleaner_function_name: str
        data_cleaner_error: str
        max_retries: int
        retry_count: int

    
    def create_data_cleaner_code(state: GraphState):
        """
        Generate the data cleaning code based on user instructions.
        """
        logger.info("Creating data cleaner code")
        
        data_raw = state.get("data_raw")
        df = pd.DataFrame.from_dict(data_raw)
        dataset_summary = get_dataframe_summary(df)
        
        data_cleaning_prompt = PromptTemplate(
            template="""
            You are a Data Cleaning Agent. Create a {function_name}() function to clean the data.

            PRIORITY — User Instructions (MUST implement; run FIRST before default steps):
            {user_instructions}

            If instructions mention filtering (e.g. "New York only", "keep Boston rows"):
            - Filter rows to match BEFORE any other cleaning
            - Log removed rows in log_step() as rows_removed
            - Do NOT impute or alter rows that will be filtered out

            Default Cleaning Steps (apply after user instructions unless they conflict):
            {cleaning_steps}

            Outlier Rules (use EXACTLY — do not change thresholds or formulas):
            {outlier_rules}

            Dataset Summary:
            {dataset_summary}

            Return Python code in ```python``` format with a single function:

            def {function_name}(data_raw):
                import pandas as pd
                import numpy as np
                data = data_raw.copy()
                cleaning_log = []

                def log_step(step, summary, rows_removed=None, rows_changed=None,
                             columns_dropped=None, columns_renamed=None):
                    entry = {{"step": step, "summary": summary}}
                    if rows_removed is not None and len(rows_removed):
                        entry["rows_removed"] = rows_removed.reset_index().rename(
                            columns={{"index": "row_index"}}).head(50).to_dict("records")
                        entry["total_removed"] = len(rows_removed)
                    if rows_changed:
                        entry["rows_changed"] = rows_changed[:50]
                        entry["total_changes"] = len(rows_changed)
                    if columns_dropped:
                        entry["columns_dropped"] = list(columns_dropped)
                    if columns_renamed:
                        entry["columns_renamed"] = columns_renamed
                    cleaning_log.append(entry)

                # Call log_step() after each cleaning step
                return data, cleaning_log

            Important:
            - Return (data_cleaned, cleaning_log)
            - After EACH cleaning step, call log_step() with a short summary and affected rows
            - Create a NEW rows_changed list for each step — never accumulate across steps
            - Step names in log_step() must match the operation (e.g. "Impute missing values", not "Cap outliers")
            - For imputation/outlier changes, rows_changed should be a list of dicts:
              {{"row_index": int, "column": str, "before": value, "after": value}}
            - For dropped duplicates/outliers/filters, pass the removed rows as rows_removed DataFrame
            - rows_removed must be a DataFrame of actual removed rows — never pass an integer count
            - Use pandas and numpy only. Do not import scipy or sklearn.
            - Columns marked categorical-text must stay as strings — never call pd.to_numeric on them
            - Apply outlier detection only to numeric columns (select_dtypes(include="number"))
            - Imputation rules:
              - ONLY impute numeric columns (mean/median)
              - NEVER impute text columns (name, city, department, id) — leave missing values as null/NaN
              - Do NOT fill text gaps with "Unknown" or mode values
              - Outlier detection applies ONLY to numeric columns — never to strings
            - Implement outlier detection exactly as specified in Outlier Rules above
            - Copy the input DataFrame before modifying it
            - Handle empty columns gracefully
            """,
            input_variables=["user_instructions", "dataset_summary", "function_name", "cleaning_steps", "outlier_rules"]
        )

        data_cleaning_agent = data_cleaning_prompt | model | PythonOutputParser()
        
        user_instructions = state.get("user_instructions")
        if user_instructions and user_instructions.strip():
            instructions_text = (
                "MANDATORY — implement exactly before any default cleaning:\n"
                f"{user_instructions.strip()}"
            )
        else:
            instructions_text = "No custom instructions — follow the default cleaning steps."

        response = data_cleaning_agent.invoke({
            "user_instructions": instructions_text,
            "dataset_summary": dataset_summary,
            "function_name": function_name,
            "cleaning_steps": cleaning_config.to_prompt_instructions(),
            "outlier_rules": cleaning_config.outlier_rules_text(),
        })
        
        # Simple logging if enabled
        file_path = None
        if log:
            file_path = os.path.join(log_path, file_name)
            with open(file_path, 'w') as f:
                f.write(response)
            logger.info(f"Code saved to: {file_path}")
   
        return {
            "data_cleaner_function": response,
            "data_cleaner_function_path": file_path,
            "data_cleaner_function_name": function_name,
        }
        
    def execute_data_cleaner_code(state):
        """
        Execute the generated cleaning code on the data.
        """
        return execute_agent_code(
            state=state,
            data_key="data_raw",
            result_key="data_cleaned",
            error_key="data_cleaner_error",
            code_snippet_key="data_cleaner_function",
            agent_function_name=state.get("data_cleaner_function_name"),
            report_key="cleaning_report",
        )
        
    def fix_data_cleaner_code(state: GraphState):
        """
        Fix errors in the generated data cleaning code.
        """
        data_cleaner_prompt = """
        You are a Data Cleaning Agent. Fix the broken {function_name}() function.
        
        Return Python code in ```python``` format with the corrected function definition.
        The function must return (data_cleaned, cleaning_log).
        cleaning_log must contain dict entries from log_step() with rows_removed and rows_changed where applicable.
        Do not convert categorical text columns to numeric with pd.to_numeric.
        Never impute text columns with "Unknown" or mode values.
        Create a fresh rows_changed list per log_step() call.
        If user instructions require filtering, apply that filter first.
        Use the exact outlier thresholds from the original prompt (IQR 1.5× or z-score 3.0).
        
        Broken code: 
        {code_snippet}

        Error:
        {error}
        """

        return fix_agent_code(
            state=state,
            code_snippet_key="data_cleaner_function",
            error_key="data_cleaner_error",
            llm=model,  
            prompt_template=data_cleaner_prompt,
            function_name=state.get("data_cleaner_function_name"),
        )

    # Build the workflow graph
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("create_data_cleaner_code", create_data_cleaner_code)
    workflow.add_node("execute_data_cleaner_code", execute_data_cleaner_code)
    workflow.add_node("fix_data_cleaner_code", fix_data_cleaner_code)
    
    # Set entry point
    workflow.set_entry_point("create_data_cleaner_code")
    
    # Add edges
    workflow.add_edge("create_data_cleaner_code", "execute_data_cleaner_code")
    workflow.add_edge("fix_data_cleaner_code", "execute_data_cleaner_code")
    
    # Conditional routing: retry with fixes if error occurs and retries remain
    def should_retry(state):
        has_error = state.get("data_cleaner_error") is not None
        can_retry = (
            state.get("retry_count") is not None
            and state.get("max_retries") is not None
            and state["retry_count"] < state["max_retries"]
        )
        return "fix_code" if (has_error and can_retry) else "end"
    
    workflow.add_conditional_edges(
        "execute_data_cleaner_code",
        should_retry,
        {
            "fix_code": "fix_data_cleaner_code",
            "end": END,
        },
    )
    
    # Compile the workflow
    app = workflow.compile(checkpointer=checkpointer, name=AGENT_NAME)
    
    return app
