from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
from openai import OpenAI

# ── LLM Configuration ──────────────────────────────────────────────
_API_KEY = os.environ.get(
    "DASHSCOPE_API_KEY",
    "sk-bf85ac3a17ea424db31e74742bc42961",
)
_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_MODEL = "qwen3.6-plus"


def _call_llm(messages: list[dict], temperature: float = 0.2) -> str:
    client = OpenAI(api_key=_API_KEY, base_url=_BASE_URL)
    resp = client.chat.completions.create(
        model=_MODEL,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content


def _extract_code(text: str) -> str:
    if "```python" in text:
        return text.split("```python")[1].split("```")[0].strip()
    if "```" in text:
        return text.split("```")[1].split("```")[0].strip()
    return text.strip()


_CODEGEN_SYSTEM = (
    "You are a Python data-analysis code generator.\n"
    "Given a natural-language question about a CSV dataset, write concise pandas code.\n\n"
    "Rules:\n"
    "- `pd` (pandas) is already imported.\n"
    "- `csv_path` variable already contains the path to the CSV file.\n"
    "- Read the CSV with `df = pd.read_csv(csv_path)`.\n"
    "- Store the final output in a variable named `result`.\n"
    "- Prefer returning a pandas DataFrame or Series.\n"
    "- Output ONLY raw Python code. No markdown fences, no explanations."
)

_ANSWER_SYSTEM = (
    "You are a data-analysis assistant.\n"
    "Given a question and the JSON execution result from a pandas analysis, "
    "write a clear, concise natural-language answer.\n\n"
    "Rules:\n"
    "- Base your answer ONLY on the provided result data.\n"
    "- Include specific numbers from the result.\n"
    "- Be concise but informative.\n"
    "- Do not add information not present in the result."
)


def _to_serializable(result: Any) -> Any:
    if isinstance(result, pd.DataFrame):
        return result.to_dict(orient="records")
    if isinstance(result, pd.Series):
        return result.to_dict()
    return result


# ── Graph Nodes ─────────────────────────────────────────────────────

def codegen_node(state: dict[str, Any]) -> dict[str, Any]:
    question = state["question"]
    csv_path = state["csv_path"]
    retry_count = state.get("retry_count", 0)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _CODEGEN_SYSTEM},
        {"role": "user", "content": f"Question: {question}\nCSV path: {csv_path}"},
    ]
    if retry_count > 0 and state.get("generated_code") and state.get("evaluation_reason"):
        messages.append({"role": "assistant", "content": state["generated_code"]})
        messages.append({
            "role": "user",
            "content": (
                f"The above code failed with:\n{state['evaluation_reason']}\n\n"
                "Please fix the code and return corrected Python only."
            ),
        })

    raw = _call_llm(messages)
    code = _extract_code(raw)
    return {"generated_code": code}


def execute_node(state: dict[str, Any]) -> dict[str, Any]:
    env: dict[str, Any] = {}
    env["pd"] = pd
    env["csv_path"] = state["csv_path"]
    env["question"] = state["question"]

    try:
        exec(state["generated_code"], env)
        if "result" not in env:
            raise ValueError("Generated code did not define result.")
        result = env["result"]
        execution_result = _to_serializable(result)
        return {
            "execution_result": execution_result,
            "raw_result": result,
            "execution_error": None,
        }
    except Exception as exc:
        return {
            "execution_result": None,
            "raw_result": None,
            "execution_error": f"{type(exc).__name__}: {exc}",
        }


def evaluate_node(state: dict[str, Any]) -> dict[str, Any]:
    execution_error = state.get("execution_error")
    raw_result = state.get("raw_result")
    evaluation = "PASS"
    reason = "Execution succeeded."

    if execution_error:
        evaluation = "FAIL"
        reason = execution_error
    elif raw_result is None:
        evaluation = "FAIL"
        reason = "No result returned."
    elif isinstance(raw_result, pd.DataFrame) and raw_result.empty:
        evaluation = "FAIL"
        reason = "Result dataframe is empty."
    elif not isinstance(raw_result, (pd.DataFrame, pd.Series, list, dict, int, float, str)):
        evaluation = "FAIL"
        reason = f"Unsupported result type: {type(raw_result).__name__}"

    return {
        "evaluation": evaluation,
        "evaluation_reason": reason,
    }


def should_retry(state: dict[str, Any]) -> str:
    if state.get("evaluation") == "FAIL" and state.get("retry_count", 0) < 1:
        return "retry"
    return "respond"


def retry_node(state: dict[str, Any]) -> dict[str, Any]:
    return {"retry_count": state.get("retry_count", 0) + 1}


def answer_node(state: dict[str, Any]) -> dict[str, Any]:
    if state.get("evaluation") == "FAIL":
        return {
            "final_answer": (
                f"I could not answer the question because execution failed: "
                f"{state.get('evaluation_reason')}"
            ),
        }

    rows = state.get("execution_result")
    question = state.get("question", "")
    result_str = (
        json.dumps(rows, ensure_ascii=False, indent=2)
        if not isinstance(rows, str)
        else rows
    )

    answer = _call_llm([
        {"role": "system", "content": _ANSWER_SYSTEM},
        {"role": "user", "content": f"Question: {question}\nResult:\n{result_str}"},
    ])
    if answer and answer.strip():
        return {"final_answer": answer.strip()}
    return {"final_answer": str(rows)}
