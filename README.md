# Architecture Decision Support — LLM prototype

A prototype that uses large language models (LLMs) to recommend a software architecture from system
requirements, and then evaluates how good and how reliable that recommendation is.

    requirements -> structured prompt -> LLM -> validated architecture (JSON)
                 -> evaluation: requirement coverage + scenario-based LLM judge + weights
                 -> experiments: consistency · structured vs plain prompt · model comparison · requirement changes

## What it does

- **Requirements** are entered in a form or loaded from a sample scenario. Each one gets an ID:
  `F1, F2, …` (functional) and `Q1, Q2, …` (quality / non-functional).
- **Generation:** a structured prompt asks the model for one recommended architecture as JSON: style, components,
  decisions (with rationale, trade-offs and the requirement IDs they serve), assumptions, risks and rejected options.
  The output is validated; invalid output is sent back to the model once with the error.
- **Evaluation** in two layers:
  - *Coverage* (code): which requirement IDs are cited by at least one decision; invented IDs are flagged.
  - *Judge* (a second LLM, ATAM-inspired): scores maintainability, scalability, performance, security and
    reliability from 1 to 5, each with a quality scenario and a justification.
  - *Weighted score*: the weights in the sidebar combine the five scores.
- **Experiments:** repeat a run to check consistency, compare with a plain (unstructured) prompt, compare several
  models with the same judge, and run scenarios with changed requirements.
- **Batch runner:** a whole experiment (models × scenarios × repeats) from a JSON plan, exported to CSV tables.
- Every run is saved as JSON in `runs/` and can be reopened without any API call.

Supported providers: Google Gemini, Groq, OpenRouter, Mistral, Ollama (local), Anthropic, OpenAI, plus a demo mode
with synthetic output.

## Installation (Windows)

Requires Python 3.11+.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS / Linux use `python3 -m venv .venv` and `.venv/bin/python` instead.

## API keys

Copy `keys.example` to `keys` and fill in the keys you have, one `NAME=value` per line. The app reads this file on
start; a key can also be pasted in the sidebar. The `keys` file is in `.gitignore`: never commit or share it.

| Provider | Cost | Get a key | Notes |
|---|---|---|---|
| Demo | free | – | Synthetic output, only for trying the interface. |
| Google Gemini | free tier | aistudio.google.com | Flash / Flash-Lite models; low daily limits. |
| Groq | free tier | console.groq.com | Open models (gpt-oss, Qwen, …); per-minute and daily limits. |
| OpenRouter | free `:free` models + paid | openrouter.ai | One key for many vendors. |
| Mistral | paid | console.mistral.ai | The API needs a subscription. |
| Ollama | free, local | ollama.com | `ollama pull llama3.1:8b`; no key, slow without a GPU. |
| Anthropic | paid | console.anthropic.com | Prepaid credits. |
| OpenAI | paid | platform.openai.com | Prepaid credits. |

Check a key and list the available models:

```powershell
.\.venv\Scripts\python.exe check_llm.py groq --list
.\.venv\Scripts\python.exe check_llm.py openrouter --list --free
.\.venv\Scripts\python.exe check_llm.py groq openai/gpt-oss-120b
```

## Using the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

1. **Sidebar:** choose the generator (provider and model) and a judge. Use a different model for the judge than
   for the generator. Set the temperature and the quality-attribute weights.
2. **Requirements:** pick a sample scenario and click **Load example**, or write your own requirements (one per
   line), then **Save requirements**.
3. Click **Generate & evaluate architecture**. One run is two API calls (generator + judge) and takes about 5–15 s.
4. Read the result in the tabs:
   - **Architecture**: style, components, decisions with requirement IDs and trade-offs, assumptions, rejected options.
   - **Evaluation**: weighted score, the five scores and the judge's justifications.
   - **Requirement coverage**: which requirements are cited by a decision.
   - **Experiments**: A consistency, B plain-prompt baseline, C model comparison, D requirement changes.
   - **History & sensitivity**: all saved runs, score changes between scenarios, decision diff between two runs.
   - **Export**: the run as JSON or a Markdown report.
5. **Open a saved run** (top of the page) shows any stored run without calling an API.

## Batch experiments

Describe an experiment in a JSON plan (see `experiments/`) and run it from the terminal:

```powershell
.\.venv\Scripts\python.exe run_experiments.py experiments/demo_check.json                # synthetic, no API
.\.venv\Scripts\python.exe run_experiments.py experiments/booking_models.json --dry-run  # how many requests?
.\.venv\Scripts\python.exe run_experiments.py experiments/booking_models.json            # run / resume
.\.venv\Scripts\python.exe run_experiments.py experiments/booking_models.json --export   # rebuild tables only
```

A plan lists the generators, one judge, the scenarios (a sample scenario key or a JSON file such as
`experiments/scenarios/booking_basic_users_5000.json`), the number of repeats, the temperature and whether to also
run the plain-prompt baseline. Running a plan again skips the runs that are already done, so after a rate-limit
error just start it again.

Output in `runs/batch/<plan name>/`:

| File | One row per | Contents |
|---|---|---|
| `runs.csv` | run | style, scores, coverage, counts of components / decisions / assumptions, trade-off measures, baseline difference, time, tokens |
| `summary.csv` | model × scenario | style agreement between repeats, mean and SD of the scores, coverage, structured − baseline |
| `sensitivity.csv` | model | recommended style and score per scenario |
| `failures.log` | failed run | error message |

## Project structure

```
app.py                 Streamlit app
run_experiments.py     batch runner
check_llm.py           test a provider, list its models
examples.py            sample scenarios (online booking levels 1–3, e-commerce, notifications)
advisor/               prompts, schema, LLM client, pipeline, evaluation, experiments, storage
experiments/           batch plans and scenario variants
runs/                  saved runs (JSON) and batch tables (CSV)
tests/                 tests (no network needed)
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

## Limitations

- The judge is an LLM; its scores should be checked against human ratings.
- Coverage checks that a requirement is cited, not that the decision really satisfies it.
- Free tiers and model names change often; every run records the exact model and date.
