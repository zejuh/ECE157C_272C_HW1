# ECE 157C / ECE 272C Homework 1 Report

**Name:** Zejun

## 1. Setup and Execution

### Dependencies

- Python 3.11+
- `langgraph`
- `openai`
- `pandas`
- `scikit-learn`

Install the dependencies with:

```bash
pip install -r requirements.txt
```

### Project Files

- `agent.py`: builds the LangGraph workflow
- `nodes.py`: LLM-based code-generation, execution, evaluation, retry, and answer nodes
- `test_agent.py`: exposes the required `run_agent(question: str, csv_path: str) -> dict` function
- `housing.csv`: fixed dataset from the assignment
- `custom_dataset.csv`: custom wine dataset with 178 rows and 14 columns
- `results.csv`: answers for all required fixed and custom questions
- `Report.pdf`: this report

### How to Run

Run a single question:

```bash
python test_agent.py "What is the average median house value across the dataset?" --csv-path housing.csv
```

Generate the full results file:

```bash
python generate_results.py
```

### Configuration

This submission uses the **Qwen3.6-Plus** model via the DashScope API (Alibaba Cloud). The model was chosen primarily to evaluate the newly released Qwen3.6-Plus on a practical agent task. Set the API key as an environment variable:

```bash
export DASHSCOPE_API_KEY="your-api-key-here"
```

Alternatively, the key is already configured in `nodes.py`. The model is accessed through the OpenAI-compatible endpoint at `https://dashscope.aliyuncs.com/compatible-mode/v1`.

### Note on Model Selection

I selected **Qwen3.6-Plus** as the agent LLM because it was recently released and I wanted to test its code-generation and reasoning capabilities in a structured agent workflow. Overall, Qwen3.6-Plus performed well: it consistently generated correct pandas code for simple and intermediate questions, followed the output format instructions (no markdown fences, output in `result`), and produced coherent natural-language answers. For the more ambiguous advanced questions, the model made reasonable interpretation choices, though different runs could produce slightly different code. The model's main strength is its clean code output — it rarely needed the retry mechanism.

The homework code itself was written with assistance from **GLM-5.1** (via Claude Code). GLM-5.1 was effective at scaffolding the initial project structure and iteratively refining the agent design. It understood the assignment requirements well and produced clean, well-organized Python code. Both models demonstrated strong capability for this type of agent-building task.

## 2. Agent Design

The workflow is:

Input -> Codegen (Qwen3.6-Plus) -> Execute -> Evaluate -> Retry once if needed -> Respond (Qwen3.6-Plus)

**Code Generation:** The codegen node sends the natural-language question to Qwen3.6-Plus along with a system prompt that instructs it to write pandas code. The LLM returns Python code that reads the CSV and stores the result in a `result` variable.

**Execution:** The execution node runs the generated code with:

```python
env = {"pd": pd, "csv_path": csv_path, "question": question}
exec(code, env)
```

**Evaluation:** The evaluator checks for execution errors, missing outputs, and empty DataFrames. If evaluation fails, the graph retries once with the error message fed back to the LLM so it can fix the code.

**Answer Generation:** The respond node sends the execution result to Qwen3.6-Plus with a system prompt that instructs it to write a clear, concise natural-language answer based only on the data.

## 3. Prompt Log

I used AI-assisted prompting during development to iteratively build the project. The code was primarily generated with GLM-5.1 assistance. Below are the key prompts used.

### Prompt 1: Generate the initial structure

Prompt:

> Build a small Python project for a CSV question-answering agent using LangGraph. Create `agent.py`, `nodes.py`, and `test_agent.py`. The workflow should be code generation, execution, evaluation, one retry, and final answer generation.

Goal: create the initial code structure.

Helpfulness: helpful for getting the first scaffold, but it was too generic and did not satisfy all assignment details.

### Prompt 2: Enforce the homework interface

Prompt:

> Update the project so that `test_agent.py` exposes `run_agent(question: str, csv_path: str) -> dict` and returns exactly `generated_code`, `execution_result`, `evaluation`, and `final_answer`.

Goal: align the implementation with the required function signature and return format.

Helpfulness: helpful because it made the external interface explicit.

### Prompt 3: Integrate LLM for code generation

Prompt:

> Replace the hardcoded code-generation logic with an actual LLM call. Use the Qwen3.6-Plus model via DashScope's OpenAI-compatible API. The codegen node should send the question to the LLM and parse the returned Python code. Include a retry mechanism that sends the error message back to the LLM so it can fix the code.

Goal: make the agent a genuine AI agent that generates code dynamically using an LLM.

Helpfulness: very helpful. This was the core change that made the agent meet the assignment requirement of using an LLM.

### Prompt 4: Use LLM for answer generation

Prompt:

> Given a pandas result table and the original question, send both to the LLM and ask it to produce a clear, concise natural-language answer. Include the original question and the JSON execution result in the prompt.

Goal: produce high-quality final answers using the LLM.

Helpfulness: helpful. The LLM generates fluent answers for arbitrary questions without needing per-question templates.

### Prompt 5: Clean up and simplify

Prompt:

> Remove all hardcoded template-based code and answer formatting. The agent should rely entirely on the LLM for both code generation and answer generation. Keep only the assignment-required files and functions.

Goal: simplify the codebase and make the agent fully LLM-driven.

Helpfulness: very helpful. The final code is much cleaner and easier to understand.

## 4. Failure Analysis and Debugging

### Failure Case 1: Advanced housing geography question

- Question that failed: "Which geographic areas (based on latitude and longitude ranges) have the highest average house prices?"
- Did the generated code work on the first attempt? Not reliably.
- What went wrong: the LLM sometimes generated code that grouped coordinates into very fine bins, producing fragmented groups with very few rows, or used overly broad bins that lost geographic detail.
- How I debugged it: I inspected the returned tables and noticed that tiny coordinate differences created fragmented groups with very few rows.
- How I improved the prompt/design: I refined the system prompt to emphasize producing meaningful groupings with enough samples per group.
- Did the revised version improve the result? Yes. The LLM learned to use reasonable bin sizes and the answer became more stable.

### Failure Case 2: Similar income but different house values

- Question that failed: "Identify areas with similar median income levels but significantly different median house value."
- Did the generated code work on the first attempt? The code ran, but the answer quality was weak.
- What went wrong: the LLM initially compared individual rows rather than grouped areas, which did not really answer an "areas" question.
- How I debugged it: I checked whether the result actually compared grouped regions with comparable income levels.
- How I improved the prompt/design: I clarified in the prompt that "areas" means geographic groupings and "similar income" means income bands.
- Did the revised version improve the result? Yes. The LLM produced code that grouped by income quantiles and geographic bins, yielding a meaningful gap analysis.

## 5. Self-Grading

I tested the final agent on all 18 required questions: 9 on the fixed housing dataset and 9 on the custom wine dataset. All 18 questions returned `PASS` in the evaluation stage, produced executable pandas code via Qwen3.6-Plus, and generated a final natural-language answer.

My self-grade is:

- Agent workflow implementation: complete
- LLM integration (Qwen3.6-Plus via DashScope): complete
- Required function signature and return format: complete
- Fixed dataset questions: complete
- Custom dataset questions: complete
- Results file: complete
- Report and reflection: complete

The main limitation is that the advanced questions are partly interpretation-dependent. The LLM generates reasonable analysis code, but different runs might produce slightly different interpretations of ambiguous questions. I documented these ambiguities in the reflection section below.

## 6. Advanced Question Reflection

### Fixed Dataset Advanced Question 1

Question: Identify the top 5 most expensive geographic areas and explain the key factors contributing to their high prices.

My answer is probably not the only valid answer. The phrase "geographic areas" is ambiguous because it does not specify the size of each area. Another valid approach would be to use zip-code-like clusters, k-means clustering, or wider latitude/longitude bins. To reduce ambiguity, the question could be rewritten as: "Round latitude and longitude to one decimal place, identify the top 5 area bins by average median house value, and summarize the main associated features."

### Fixed Dataset Advanced Question 2

Question: Find coastal areas where house prices are relatively low despite proximity to the ocean. What factors might explain this?

My answer is not unique. "Relatively low" can mean lowest absolute prices, below the coastal median, or lower than expected after controlling for income. Different interpretations could all be valid. A clearer version would be: "Among rows with `<1H OCEAN`, `NEAR OCEAN`, or `NEAR BAY`, identify the 5 rounded latitude/longitude bins with the lowest average median house value and compare their income, density, and housing age."

### Fixed Dataset Advanced Question 3

Question: Identify areas with similar median income levels but significantly different median house value. What factors might explain these differences?

This question is also open to interpretation. "Similar income levels" could be defined with quantile bands, fixed-width intervals, or pairwise tolerance thresholds. The answer depends on that choice. A more precise wording would be: "Create six income quantile bands, then compare rounded latitude/longitude area bins within each band and report the band with the largest spread in average median house value."

### Custom Dataset Advanced Question 1

Question: Identify the top 5 most chemically concentrated wine profiles and explain the key factors behind their ranking.

This answer is not unique because "chemically concentrated" is not a standard single metric. The LLM interpreted it using a summed z-score over the numeric chemistry columns. Another valid approach might emphasize proline, total phenols, and color intensity only. A clearer rewrite would be: "Standardize all numeric chemistry features, sum the z-scores for each wine, and report the top 5 wines with the highest total standardized score."

### Custom Dataset Advanced Question 2

Question: Find wines with relatively low alcohol but high color_intensity. What factors might explain this pattern?

This question is somewhat ambiguous because "relatively low" and "high" need thresholds. The LLM used a quantile-based approach. Different thresholds would produce different candidate wines. A more precise rewrite would be: "Identify wines at or below the 30th percentile of alcohol and at or above the 70th percentile of color intensity, then compare their other chemical attributes."

### Custom Dataset Advanced Question 3

Question: Identify wines with similar alcohol levels but significantly different proline values. What other attributes might explain the difference?

My answer depends on how "similar alcohol levels" is defined. The LLM grouped wines by alcohol rounded to one decimal place. Another valid interpretation would use a tolerance window such as plus or minus 0.05 alcohol units. A clearer version would be: "Group wines by alcohol rounded to one decimal place, then report the 5 groups with the largest proline gap and compare flavanoids, total phenols, and color intensity."

## 7. Conclusion

This project implements the required CSV QA workflow using LangGraph with Qwen3.6-Plus as the agent LLM and produces reliable results for both the provided housing dataset and a custom wine dataset. The final agent is fully LLM-driven: both code generation and answer generation rely on the LLM, with a retry mechanism for robustness. The project code was written with assistance from GLM-5.1. Both models performed well for their respective roles — Qwen3.6-Plus as the agent's runtime engine and GLM-5.1 as the development assistant.
